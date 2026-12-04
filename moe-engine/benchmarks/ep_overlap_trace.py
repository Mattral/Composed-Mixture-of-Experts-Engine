#!/usr/bin/env python3
"""Profile one DistributedMoELayer forward+backward step at expert parallelism
ep and report whether NCCL kernels run at the same time as compute kernels.

    python benchmarks/ep_overlap_trace.py --ep 8 --out /tmp/trace

Each rank runs a few warm-up steps, then one step under torch.profiler
(CPU and CUDA activities), exports a Chrome trace, and measures from the
kernel events: time in NCCL kernels, time in other (compute) kernels, the
CUDA streams each ran on, and the time during which an NCCL kernel and a
compute kernel were both running. This is done twice: with the engine's
dedicated comm stream ("on"), and with it disabled ("off": _CommStream.get
patched to return None, so the collectives run on the current stream).
Engine code is not changed. On CPU (Gloo) there are no CUDA kernels; the run
then only checks the code paths.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pkg.distributed import expert_parallel  # noqa: E402
from pkg.distributed.mesh import build_topology  # noqa: E402
from pkg.distributed.moe_layer import DistributedMoELayer  # noqa: E402

H, F, K, TOKENS = 1024, 4096, 2, 4096


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _intervals(trace: dict) -> list:
    """(start_us, end_us, stream, is_nccl, name) for every GPU kernel event."""
    out = []
    for ev in trace.get("traceEvents", []):
        if ev.get("ph") != "X" or ev.get("cat") != "kernel":
            continue
        name = ev.get("name", "")
        stream = (ev.get("args") or {}).get("stream")
        out.append((ev["ts"], ev["ts"] + ev["dur"], stream, "nccl" in name.lower(), name))
    return out


def _union(iv: list) -> list:
    iv = sorted(iv)
    merged: list = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _total(iv: list) -> float:
    return sum(e - s for s, e in iv)


def _overlap(a: list, b: list) -> float:
    i = j = 0
    t = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            t += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return t


def analyse(trace: dict) -> dict:
    ks = _intervals(trace)
    comm = _union([(s, e) for s, e, _, n, _ in ks if n])
    comp = _union([(s, e) for s, e, _, n, _ in ks if not n])
    return {
        "kernels": len(ks),
        "nccl_kernels": sum(1 for k in ks if k[3]),
        "nccl_streams": sorted({str(k[2]) for k in ks if k[3]}),
        "compute_streams": sorted({str(k[2]) for k in ks if not k[3]}),
        "nccl_us": round(_total(comm), 1),
        "compute_us": round(_total(comp), 1),
        "overlap_us": round(_overlap(comm, comp), 1),
        "nccl_names": sorted({k[4] for k in ks if k[3]})[:5],
    }


def _worker(rank: int, ws: int, port: int, out: str, mode: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=ws)
    if mode == "off":
        expert_parallel._CommStream.get = classmethod(lambda cls, device: None)
    dev = torch.device("cuda", rank) if cuda else torch.device("cpu")
    topo = build_topology(dp_size=1, ep_size=ws, device_type=dev.type)
    torch.manual_seed(1234 + rank)
    layer = DistributedMoELayer(H, F, 8 * ws, K, topo).to(dev)
    x = torch.randn(TOKENS, H, device=dev, requires_grad=True)

    def step() -> None:
        layer.zero_grad(set_to_none=True)
        y = layer(x)
        y.square().mean().backward()

    for _ in range(5):
        step()
    if cuda:
        torch.cuda.synchronize()
    acts = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=acts) as prof:
        step()
        if cuda:
            torch.cuda.synchronize()
    path = Path(out) / f"trace_{mode}_rank{rank}.json"
    prof.export_chrome_trace(str(path))
    summary = analyse(json.loads(path.read_text()))
    summary.update(rank=rank, mode=mode, backend=dist.get_backend())
    (Path(out) / f"summary_{mode}_rank{rank}.json").write_text(json.dumps(summary))
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=8)
    ap.add_argument("--out", default="/tmp/ep_trace")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    result = {"ep": a.ep, "H": H, "F": F, "E": 8 * a.ep, "K": K, "tokens_per_rank": TOKENS}
    for mode in ("on", "off"):
        mp.spawn(_worker, args=(a.ep, _free_port(), a.out, mode), nprocs=a.ep, join=True)
        result[mode] = [
            json.loads((Path(a.out) / f"summary_{mode}_rank{r}.json").read_text())
            for r in range(a.ep)
        ]
    (Path(a.out) / "summary.json").write_text(json.dumps(result, indent=1))
    for mode in ("on", "off"):
        for s in result[mode]:
            print(
                f"[trace] mode={mode} rank={s['rank']} backend={s['backend']} kernels={s['kernels']} "
                f"nccl_us={s['nccl_us']} compute_us={s['compute_us']} overlap_us={s['overlap_us']} "
                f"nccl_streams={s['nccl_streams']} compute_streams={s['compute_streams']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
