"""Worker for ``test_torn_checkpoint.py``: one rank of a 4-rank Gloo job.

``save``: trains a tiny model for 20 steps with gradients all-reduced over
Gloo, checkpoints at step 10 on every rank (and stores a reference copy of
the state), then checkpoints at step 20. On ``--stall-rank`` the step-20
write is replaced by one that writes half of the payload to the ``.tmp``
file, signals the parent and blocks, so the parent can SIGKILL the rank in
the middle of the save. The other ranks finish step 20 and exit.

``resume``: picks the step with ``AsyncCheckpointer.latest_step()``, loads
it, and records whether the loaded state equals the stored reference bit
for bit (tensors and a fixed probe loss).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from pkg.elastic.fault_monitor import AsyncCheckpointer, LocalNVMeAdapter


def _probe(model: nn.Module) -> float:
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        return float((model(torch.randn(16, 8, generator=g)) ** 2).mean())


def _model() -> tuple:
    torch.manual_seed(0)
    model = nn.Linear(8, 8)
    return model, torch.optim.Adam(model.parameters(), lr=1e-2)


def _save(a: argparse.Namespace, root: Path) -> None:
    rank, world = a.rank, a.world
    model, opt = _model()
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(root / "store")), None, retention=8, workers=1)
    g = torch.Generator().manual_seed(100 + rank)
    for step in range(1, 21):
        loss = (model(torch.randn(4, 8, generator=g)) ** 2).mean()
        loss.backward()
        for p in model.parameters():
            dist.all_reduce(p.grad)
            p.grad /= world
        opt.step()
        opt.zero_grad()
        if step == 10:
            ckpt.save(model, opt, 10, rank=rank)
            ckpt._q.join()
            ref = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save({"state": ref, "probe": _probe(model)}, root / f"ref_r{rank}.pt")
            dist.barrier()
        if step == 20:
            if rank == a.stall_rank:

                def _stall(path: Path, payload: bytes, chunk_bytes: int = 0) -> None:
                    with open(path, "wb") as f:
                        f.write(payload[: len(payload) // 2])
                        f.flush()
                    (root / "stalled").touch()
                    time.sleep(600)

                ckpt.local._write_chunked = _stall  # type: ignore[method-assign]
            ckpt.save(model, opt, 20, rank=rank)
            ckpt._q.join()
            (root / f"saved20_r{rank}").touch()


def _resume(a: argparse.Namespace, root: Path) -> None:
    model, opt = _model()
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(root / "store")), None, workers=1)
    out = {"rank": a.rank}
    try:
        latest = ckpt.latest_step()
        out["latest"] = latest
        ckpt.load(model, opt, latest, rank=a.rank)
        ref = torch.load(root / f"ref_r{a.rank}.pt")
        sd = model.state_dict()
        out["state_equal"] = all(torch.equal(sd[k], ref["state"][k]) for k in ref["state"])
        out["probe_equal"] = _probe(model) == ref["probe"]
    except Exception as e:  # recorded for the parent; the rank still exits
        out["error"] = f"{type(e).__name__}: {e}"
    (root / f"resume_r{a.rank}.json").write_text(json.dumps(out))
    ckpt.shutdown(drain=False)
    dist.barrier()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["save", "resume"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--stall-rank", type=int, default=2)
    a = ap.parse_args()
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(a.port))
    dist.init_process_group(
        "gloo", rank=a.rank, world_size=a.world, timeout=datetime.timedelta(seconds=60)
    )
    root = Path(a.root)
    (_save if a.phase == "save" else _resume)(a, root)
    if a.phase == "resume":
        dist.destroy_process_group()
    # After the save phase the stalled rank never reaches a collective again,
    # so the finished ranks exit without tearing down the group together.
    os._exit(0)


if __name__ == "__main__":
    main()
