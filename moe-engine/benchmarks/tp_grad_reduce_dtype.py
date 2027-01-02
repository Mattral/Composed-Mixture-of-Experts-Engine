"""bf16 vs float32 tensor-parallel gradient all-reduce under FSDP2 (pytorch/pytorch#190626).

Pre-registration: ``docs/evidence/tp_grad_reduce_dtype_prereg.md``.

Under FSDP2 with ``MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32)``,
a parameter that is ``Replicate`` on the TP mesh (a sequence-parallel norm weight,
a router weight) gets its ``Partial -> Replicate`` gradient all-reduce in bf16.
This script measures what that adds, on a tiny MoE language model built with
stock torch TP and FSDP2 APIs (not this repo's engine), on CPU over Gloo:

* variant A, stock torch;
* variant B, ``FSDPParam._get_grad_inner_tensor`` patched at run time to cast the
  gradient to ``reduce_dtype`` before the redistribute (as pytorch/pytorch#190627);
* variant R, the same model and mesh in float64 without mixed precision.

Usage::

    python benchmarks/tp_grad_reduce_dtype.py grads --out DIR
    python benchmarks/tp_grad_reduce_dtype.py train --out DIR

Each part writes one JSON file with every raw number into ``DIR``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

V, H, L, E, K, FFN, S, B = 256, 128, 4, 8, 2, 128, 64, 8
GRAD_LAYOUTS = [(1, 2), (1, 4), (1, 8), (2, 2), (2, 4)]
TRAIN_LAYOUTS = [(1, 8), (2, 4)]
SEEDS = [0, 1, 2]
TRAIN_STEPS, LAST, LR = 300, 20, 1e-3

# ---------------------------------------------------------------------------
# Variant B: upcast before the TP redistribute (the change in #190627).
# ---------------------------------------------------------------------------
UPCAST = {"on": False}
_original = _fsdp_param.FSDPParam._get_grad_inner_tensor


def _get_grad_inner_tensor(self, grad):
    if UPCAST["on"]:
        if isinstance(grad, AsyncCollectiveTensor):
            grad = grad.wait()
        if self.reduce_dtype is not None and grad.dtype != self.reduce_dtype:
            grad = grad.to(self.reduce_dtype)
    return _original(self, grad)


_fsdp_param.FSDPParam._get_grad_inner_tensor = _get_grad_inner_tensor


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(H, FFN, bias=False)
        self.w2 = nn.Linear(FFN, H, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(H, E, bias=False)

    def forward(self, x):
        return self.proj(x)


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = Router()
        self.experts = nn.ModuleList(Expert() for _ in range(E))

    def forward(self, h):  # h: DTensor, Shard(1) on the TP mesh
        logits = self.router(h).to_local()
        top_v, top_i = logits.float().topk(K, dim=-1)
        gates = torch.zeros_like(logits, dtype=torch.float32).scatter(-1, top_i, top_v.softmax(-1))
        y = None
        for e, expert in enumerate(self.experts):
            out = expert(h)  # local sequence shard
            term = gates[..., e : e + 1].to(out.dtype) * out
            y = term if y is None else y + term
        return DTensor.from_local(y, h.device_mesh, [Shard(1)], run_check=False)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(H, eps=1e-5)
        self.moe = MoE()

    def forward(self, x):
        return x + self.moe(self.norm(x))


class TinyMoELM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, H)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.norm = nn.RMSNorm(H, eps=1e-5)
        self.head = nn.Linear(H, V, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def param_class(name: str) -> str:
    if name.endswith("norm.weight"):
        return "norm"
    if ".router." in name:
        return "router"
    return "sharded"  # experts, embedding, head: TP-sharded, the control


def build(seed: int, mesh, dtype):
    torch.manual_seed(seed)
    model = TinyMoELM()
    if dtype == torch.float64:
        model = model.double()
    tp = mesh["tp"]
    parallelize_module(
        model,
        tp,
        {
            "embed": RowwiseParallel(
                input_layouts=Replicate(), output_layouts=Shard(1), use_local_output=False
            ),
            "norm": SequenceParallel(),
            "head": ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate()),
        },
    )
    for blk in model.blocks:
        plan = {"norm": SequenceParallel(), "moe.router.proj": SequenceParallel()}
        for e in range(E):
            plan[f"moe.experts.{e}"] = PrepareModuleInput(
                input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)
            )
            plan[f"moe.experts.{e}.w1"] = ColwiseParallel()
            plan[f"moe.experts.{e}.w2"] = RowwiseParallel(output_layouts=Shard(1))
        parallelize_module(blk, tp, plan)
    kw = {}
    if dtype != torch.float64:
        kw["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
    for blk in model.blocks:
        fully_shard(blk, mesh=mesh["dp"], **kw)
    fully_shard(model, mesh=mesh["dp"], **kw)
    return model


# ---------------------------------------------------------------------------
# Data: a fixed random first-order Markov chain over the vocabulary.
# ---------------------------------------------------------------------------
_CHAIN = None


def chain() -> torch.Tensor:
    global _CHAIN
    if _CHAIN is None:
        g = torch.Generator().manual_seed(1234)
        _CHAIN = torch.softmax(3.0 * torch.randn(V, V, generator=g), dim=-1)
    return _CHAIN


def batch(seed: int, step: int, dp_rank: int, dp: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1_000_003 * seed + step)
    T = chain()
    ids = torch.empty(B, S + 1, dtype=torch.long)
    ids[:, 0] = torch.randint(0, V, (B,), generator=g)
    for t in range(1, S + 1):
        ids[:, t] = torch.multinomial(T[ids[:, t - 1]], 1, generator=g).squeeze(-1)
    n = B // dp
    return ids[dp_rank * n : (dp_rank + 1) * n]


def loss_of(model, ids) -> torch.Tensor:
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits.float().reshape(-1, V), ids[:, 1:].reshape(-1))


def full_grads(model) -> dict:
    out = {}
    for n, p in model.named_parameters():
        g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        out[n] = g.detach().double().cpu()
    return out


def grads_at(seed, mesh, dp_rank, dp, variant) -> dict:
    UPCAST["on"] = variant == "B"
    model = build(seed, mesh, torch.float64 if variant == "R" else torch.float32)
    loss_of(model, batch(seed, 0, dp_rank, dp)).backward()
    g = full_grads(model)
    UPCAST["on"] = False
    return g


def norm(gs: dict, names) -> float:
    return sum(float(gs[n].pow(2).sum()) for n in names) ** 0.5


def diff_norm(a: dict, b: dict, names) -> float:
    return sum(float((a[n] - b[n]).pow(2).sum()) for n in names) ** 0.5


def rel(gs: dict, ref: dict, names) -> float:
    """``‖g − g_R‖ / ‖g_R‖`` over all parameters in ``names`` together."""
    return diff_norm(gs, ref, names) / norm(ref, names)


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------
def _init(rank, world, port, dp, tp):
    torch.set_num_threads(1)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (dp, tp), mesh_dim_names=("dp", "tp"))
    return mesh, mesh["dp"].get_local_rank()


def grads_worker(rank, world, port, dp, tp, out_q):
    mesh, dp_rank = _init(rank, world, port, dp, tp)
    rows = []
    for seed in SEEDS:
        g = {v: grads_at(seed, mesh, dp_rank, dp, v) for v in ("A", "B", "R")}
        if rank == 0:
            row = {"dp": dp, "tp": tp, "seed": seed}
            classes = {}
            for n in g["R"]:
                classes.setdefault(param_class(n), []).append(n)
            for c, names in sorted(classes.items()):
                e_a, e_b = rel(g["A"], g["R"], names), rel(g["B"], g["R"], names)
                row[c] = {
                    "n_params": len(names),
                    "e_A": e_a,
                    "e_B": e_b,
                    "ratio_A_over_B": e_a / e_b if e_b > 0 else None,
                    "A_minus_B_over_R": diff_norm(g["A"], g["B"], names) / norm(g["R"], names),
                    "A_equals_B_bitwise": all(torch.equal(g["A"][n], g["B"][n]) for n in names),
                }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if rank == 0:
        out_q.put(rows)
    dist.destroy_process_group()


def train_worker(rank, world, port, dp, tp, out_q):
    mesh, dp_rank = _init(rank, world, port, dp, tp)
    dp_group = mesh["dp"].get_group()
    runs = []
    for seed in SEEDS:
        for variant in ("A", "B"):
            UPCAST["on"] = variant == "B"
            model = build(seed, mesh, torch.float32)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, foreach=False)
            losses, t0 = [], time.time()
            for step in range(TRAIN_STEPS):
                opt.zero_grad(set_to_none=True)
                loss = loss_of(model, batch(seed, step, dp_rank, dp))
                loss.backward()
                opt.step()
                lv = loss.detach().clone()
                if dp > 1:
                    dist.all_reduce(lv, group=dp_group)
                    lv /= dp
                losses.append(float(lv))
            UPCAST["on"] = False
            if rank == 0:
                run = {
                    "dp": dp,
                    "tp": tp,
                    "seed": seed,
                    "variant": variant,
                    "losses": losses,
                    "last_mean": sum(losses[-LAST:]) / LAST,
                    "seconds": round(time.time() - t0, 1),
                }
                runs.append(run)
                print(
                    json.dumps({k: v for k, v in run.items() if k != "losses"}),
                    flush=True,
                )
    if rank == 0:
        out_q.put(runs)
    dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_layout(worker, dp, tp):
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    world = dp * tp
    mp.start_processes(
        worker, args=(world, _free_port(), dp, tp, q), nprocs=world, start_method="spawn"
    )
    return q.get()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=["grads", "train"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = {
        "torch": torch.__version__,
        "threads_per_rank": 1,
        "backend": "gloo",
        "cpu_count": os.cpu_count(),
        "model": dict(V=V, H=H, L=L, E=E, K=K, FFN=FFN, S=S, B=B),
        "seeds": SEEDS,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if a.part == "grads":
        env["rows"] = [r for dp, tp in GRAD_LAYOUTS for r in run_layout(grads_worker, dp, tp)]
    else:
        env.update(steps=TRAIN_STEPS, last=LAST, lr=LR)
        env["runs"] = [r for dp, tp in TRAIN_LAYOUTS for r in run_layout(train_worker, dp, tp)]
    env["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path = os.path.join(a.out, f"{a.part}.json")
    with open(path, "w") as f:
        json.dump(env, f, indent=1)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
