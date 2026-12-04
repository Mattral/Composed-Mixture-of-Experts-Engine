"""
tests/_differential.py
======================

Support code for ``tests/test_differential.py``: dense single-device
references, a tolerance-checked tensor comparison, and a Gloo multi-process
runner.

The references below deliberately import nothing from ``pkg``. They are
written from the math (softmax top-k routing, SwiGLU experts, plain
``F.linear``), not from the engine, so a bug shared between the engine and
its reference cannot hide. Every reference runs on a single device with no
collectives.

Gradient conventions used by the differential tests
---------------------------------------------------
Each distributed run is compared against one global scalar loss evaluated
on the dense model:

* Outputs that are **replicated** across a group (TP, SP gather): every rank
  evaluates the identical loss term; the loss is not summed over replicas.
* Outputs that are **partitioned** across a group (EP ranks hold different
  tokens): the global loss is the sum of the rank-local loss terms.

Each loss term is ``(output * cotangent).sum()`` with a fixed random
cotangent, so a gradient check is a vector-Jacobian-product check that does
not depend on the forward output being right.

Expected local gradients:

* A **sharded** tensor (expert weights under EP, Column/Row weight shards
  under TP, sequence shards under SP) must hold its slice of the dense
  gradient.
* A **replicated** tensor must hold the full dense gradient, except where a
  test says it compares the group-summed gradient instead (replicated
  parameters whose cross-rank gradient reduction belongs to the data-parallel
  or optimizer layer, not to the op under test).
"""

from __future__ import annotations

import datetime
import json
import os
import queue
import socket
import sys
import time
import traceback
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

# fp32 tolerance from the audit handoff (M0). Do not loosen.
ATOL = 1e-5
RTOL = 1e-4

# Multi-process backend. "gloo" (CPU) is the default and what CI runs.
# MOE_TEST_BACKEND=nccl runs each rank on its own CUDA device: the rank makes
# that device torch's default device, so test inputs, engine modules and the
# dense references all live on it. Cases that need more ranks than there are
# GPUs are skipped.
BACKEND = os.environ.get("MOE_TEST_BACKEND", "gloo")
if BACKEND not in ("gloo", "nccl"):
    raise ValueError(f"MOE_TEST_BACKEND must be 'gloo' or 'nccl', got {BACKEND!r}")
DEVICE_TYPE = "cuda" if BACKEND == "nccl" else "cpu"

# Collective timeout inside workers. A rank that raises before a
# collective (e.g. F4's split-size error on one rank only) would otherwise
# leave its peers blocked for the default 30 minutes.
PG_TIMEOUT_S = 30
# Connect timeout for each rank's TCPStore client (rank 0 hosts the store).
# Longer than PG_TIMEOUT_S: 4-rank NCCL runs on Modal twice timed out
# connecting to the store at 30 s; this shows whether a slow connect ends.
STORE_TIMEOUT_S = int(os.environ.get("MOE_TEST_STORE_TIMEOUT_S", "120"))
# MOE_TEST_STORE_RETRY=1: a case whose ranks time out connecting to the
# store is run once more on a new port. Every attempt is appended as one
# JSON line to MOE_TEST_STORE_EVENTS (if set), so a timeout and its retry
# are counted separately.
STORE_RETRY = os.environ.get("MOE_TEST_STORE_RETRY", "0") == "1"
# Wall-clock budget for one multi-process case, spawn included.
RUN_TIMEOUT_S = 150


# ===========================================================================
# Comparison
# ===========================================================================


def compare(kind: str, name: str, actual: Optional[torch.Tensor], expected: torch.Tensor) -> dict:
    """Compare ``actual`` to ``expected`` at (ATOL, RTOL).

    ``actual is None`` (a gradient autograd never produced) is compared as
    zeros, and noted, so a parameter that legitimately received no tokens
    passes while one that should have trained fails with a clear message.

    Returns a plain picklable dict: kind, name, ok, max_abs, rel, note.
    """
    expected = expected.detach().to(torch.float64)
    note = ""
    if actual is None:
        note = "grad is None"
        actual64 = torch.zeros_like(expected)
    else:
        actual64 = actual.detach().to(torch.float64)
    if actual64.shape != expected.shape:
        return dict(
            kind=kind,
            name=name,
            ok=False,
            max_abs=float("inf"),
            rel=float("inf"),
            note=f"shape {tuple(actual64.shape)} != expected {tuple(expected.shape)}",
        )
    diff = actual64 - expected
    max_abs = float(diff.abs().max()) if diff.numel() else 0.0
    ref_norm = float(expected.norm())
    rel = float(diff.norm()) / ref_norm if ref_norm > 0 else float(diff.norm())
    ok = bool(torch.allclose(actual64, expected, atol=ATOL, rtol=RTOL))
    return dict(kind=kind, name=name, ok=ok, max_abs=max_abs, rel=rel, note=note)


def gen(seed: int) -> torch.Generator:
    """A seeded generator on torch's default device (CPU unless NCCL)."""
    return torch.Generator(device=torch.get_default_device()).manual_seed(seed)


def _map_tensors(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


def all_gather_obj(obj) -> list:
    """``dist.all_gather_object`` that returns the list. Tensors travel as CPU
    copies and arrive on this rank's default device, so no rank ever holds a
    tensor on another rank's GPU."""
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, _map_tensors(obj, lambda t: t.detach().cpu()))
    dev = torch.get_default_device()
    return [_map_tensors(o, lambda t: t.to(dev)) for o in out]


def check(kind: str, name: str, ok: bool, note: str) -> dict:
    """A non-tensor harness assertion, reported like a comparison."""
    return dict(kind=kind, name=name, ok=bool(ok), max_abs=0.0, rel=0.0, note=note)


def distributed_fd_check(
    name: str,
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    cot: torch.Tensor,
    *,
    input_replicated: bool,
    output_replicated: bool,
    eps: float = 1e-6,
) -> dict:
    """Finite-difference check of a collective's VJP across all ranks.

    ``torch.autograd.gradcheck`` cannot be used per rank: each rank would
    perturb only its own input while its output also depends on its peers'.
    Here every rank evaluates one *global* scalar loss and all ranks perturb
    the same global input element in lockstep (so every rank issues the same
    number of collectives):

    * ``input_replicated``: ``x`` is one tensor held identically by every
      rank, so a perturbation is applied on all ranks at once and every rank
      must end up with the full gradient. Otherwise ``x`` is sharded: element
      ``(r, i)`` is perturbed on rank ``r`` only.
    * ``output_replicated``: every rank holds the same output, so the loss is
      ``<cot, fn(x)>`` counted once (``cot`` must then be identical on all
      ranks). Otherwise outputs are partitioned and the loss is the sum of
      every rank's ``<cot_r, fn_r(x)>``.

    The analytical gradient is each rank's ``x.grad`` after backward of its
    local ``<cot, fn(x)>``. Use float64; ``fn`` must be deterministic.
    """
    x = x.detach()
    xa = x.clone().requires_grad_(True)
    (fn(xa) * cot).sum().backward()
    analytical = xa.grad if xa.grad is not None else torch.zeros_like(x)

    def global_loss(xp: torch.Tensor) -> float:
        with torch.no_grad():
            val = (fn(xp) * cot).sum().reshape(1)
            if not output_replicated:
                dist.all_reduce(val)
        return float(val)

    rank = dist.get_rank()
    if input_replicated:
        elements = [(None, i) for i in range(x.numel())]
    else:
        sizes = [None] * dist.get_world_size()
        dist.all_gather_object(sizes, x.numel())
        elements = [(r, i) for r, n in enumerate(sizes) for i in range(n)]

    numeric = torch.zeros_like(x)
    for owner, i in elements:
        mine = owner is None or owner == rank
        losses = []
        for sign in (1.0, -1.0):
            xp = x.clone()
            if mine:
                xp.view(-1)[i] += sign * eps
            losses.append(global_loss(xp))
        if mine:
            numeric.view(-1)[i] = (losses[0] - losses[1]) / (2 * eps)
    return compare("grad", f"{name}: VJP vs finite differences", analytical, numeric)


# ===========================================================================
# Dense references (no pkg imports, no collectives)
# ===========================================================================


def dense_router(
    x: torch.Tensor, gate_w: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Softmax top-k router with renormalized weights, computed in fp64."""
    probs = torch.softmax(x.to(torch.float64) @ gate_w.to(torch.float64), dim=-1)
    vals, idx = torch.topk(probs, k=k, dim=-1)
    weights = (vals / vals.sum(dim=-1, keepdim=True)).to(x.dtype)
    return idx, weights


def capacity_drop_mask(idx: torch.Tensor, capacity: int) -> torch.Tensor:
    """Expert capacity with slot-major priority (ADR-011, F12): each expert
    accepts at most ``capacity`` (token, slot) pairs in total, over all top-k
    slots. Every slot-0 (first-choice) pair is considered before any slot-1
    pair, and so on, each slot in token order, first come first served.
    Returns ``[N, K]``, True where the pair is dropped.

    A plain Python loop, so it shares no code with the engine.
    """
    N, K = idx.shape
    mask = torch.zeros(N, K, dtype=torch.bool)
    taken: Dict[int, int] = {}
    for k in range(K):
        for n in range(N):
            e = int(idx[n, k])
            mask[n, k] = taken.get(e, 0) >= capacity
            taken[e] = taken.get(e, 0) + 1
    return mask


def dense_aux_sums(
    x: torch.Tensor, gate_w: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One MoE layer's auxiliary-loss sums over *all* tokens ``x`` of a
    micro-batch (fp64): router z-loss ``sum_t logsumexp(l_t)^2`` and the
    Switch load-balancing sum ``E * sum_e f_e * sum_t p_te``, where ``f_e``
    is the fraction of the ``N * k`` top-k assignments that go to expert
    ``e`` (not differentiable)."""
    logits = x.to(torch.float64) @ gate_w.to(torch.float64)
    n, e = logits.shape
    probs = torch.softmax(logits, dim=-1)
    idx = torch.topk(probs, k=k, dim=-1).indices
    f = torch.bincount(idx.reshape(-1), minlength=e).to(torch.float64) / (n * k)
    z = (torch.logsumexp(logits, dim=-1) ** 2).sum()
    lb = e * (f * probs.sum(0)).sum()
    return z, lb


def swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
    return F.linear(F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), w_down)


def dense_moe(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    experts: Sequence[Sequence[torch.Tensor]],
    k: int,
    capacity: Optional[int] = None,
) -> torch.Tensor:
    """Dense top-k MoE on one device.

    ``experts[e]`` is ``(w_gate [F, H], w_up [F, H], w_down [H, F])`` for
    global expert ``e``. Dropped (token, slot) pairs get zero combine weight.
    """
    idx, weights = dense_router(x, gate_w, k)
    if capacity is not None:
        weights = weights.masked_fill(capacity_drop_mask(idx, capacity), 0.0)
    out = torch.zeros_like(x)
    for e, (wg, wu, wd) in enumerate(experts):
        rows, slots = (idx == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        contrib = swiglu(x[rows], wg, wu, wd) * weights[rows, slots].unsqueeze(-1)
        out = out.index_add(0, rows, contrib)
    return out


# ===========================================================================
# Multi-process runner
# ===========================================================================


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _store_log(rank: int, port: int, t_spawn: float, stage: str) -> None:
    """One stderr line per rank and stage of process-group setup: seconds
    since the parent spawned the case, with the port and the CPUs visible."""
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = -1
    print(
        f"[harness-store] rank={rank} pid={os.getpid()} port={port} {stage} "
        f"t={time.time() - t_spawn:.2f}s cpus={os.cpu_count()} affinity={aff}",
        file=sys.stderr,
        flush=True,
    )


def _entry(
    worker: Callable,
    rank: int,
    world_size: int,
    port: int,
    cfg: dict,
    q,
    t_spawn: float,
    attempt: int = 1,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    result: dict
    stage = "start"
    try:
        _store_log(rank, port, t_spawn, "start")
        if BACKEND == "nccl":
            torch.cuda.set_device(rank)
            torch.set_default_device(f"cuda:{rank}")
            stage = "cuda_ready"
            _store_log(rank, port, t_spawn, "cuda_ready")
        # Test-only fault injection for the retry path: the store's host
        # stalls on the first attempt, so the other ranks find no store.
        stall = float(os.environ.get("MOE_TEST_FAULT_STALL_MASTER_S", "0"))
        if stall and rank == 0 and attempt == 1:
            time.sleep(stall)
        store = dist.TCPStore(
            "127.0.0.1",
            port,
            world_size,
            is_master=rank == 0,
            timeout=datetime.timedelta(seconds=STORE_TIMEOUT_S),
            wait_for_workers=False,
        )
        stage = "store_connected"
        _store_log(rank, port, t_spawn, "store_connected")
        dist.init_process_group(
            BACKEND,
            store=store,
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=PG_TIMEOUT_S),
        )
        stage = "pg_ready"
        _store_log(rank, port, t_spawn, f"pg_ready backend={dist.get_backend()}")
        result = {"rank": rank, "error": None, "checks": worker(rank, world_size, cfg)}
    except Exception:
        err = traceback.format_exc()[-2500:]
        result = {"rank": rank, "error": err, "checks": [], "stage": stage}
    q.put(result)
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _is_store_timeout(res: Optional[dict]) -> bool:
    """A rank that failed before its store connected, on a connect timeout."""
    if not res or not res.get("error"):
        return False
    return res.get("stage") in ("start", "cuda_ready") and "timed out" in res["error"]


def _store_event(**rec) -> None:
    path = os.environ.get("MOE_TEST_STORE_EVENTS")
    if path:
        rec["test"] = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def run_multiprocess(worker: Callable, world_size: int, cfg: dict) -> Dict[int, Optional[dict]]:
    """Run ``worker(rank, world_size, cfg) -> List[check dict]`` on
    ``world_size`` processes (Gloo on CPU, or NCCL with one GPU per rank).
    Returns ``{rank: result or None}``; ``None`` means the rank never
    reported (hung past the timeout, or died). With MOE_TEST_STORE_RETRY=1, a
    store-connect timeout is retried once on a new port.
    """
    results = _run_once(worker, world_size, cfg, attempt=1)
    if STORE_RETRY and any(_is_store_timeout(r) for r in results.values()):
        results = _run_once(worker, world_size, cfg, attempt=2)
    return results


def _run_once(
    worker: Callable, world_size: int, cfg: dict, attempt: int
) -> Dict[int, Optional[dict]]:
    if BACKEND == "nccl":
        import pytest

        if world_size > torch.cuda.device_count():
            pytest.skip(f"needs {world_size} GPUs, {torch.cuda.device_count()} visible")
        # Lets a 4-GPU run skip the 2-rank cases a 2-GPU run already covered.
        if world_size < int(os.environ.get("MOE_TEST_MIN_WORLD", "0")):
            pytest.skip(f"world size {world_size} below MOE_TEST_MIN_WORLD")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    t_spawn = time.time()
    # The port is one the kernel assigned to a socket bound to 127.0.0.1:0,
    # closed again before the workers start; rank 0 binds it for the store.
    print(
        f"[harness-port] port={port} chosen by binding 127.0.0.1:0 and closing it; "
        f"attempt={attempt} world={world_size} store_timeout={STORE_TIMEOUT_S}s",
        file=sys.stderr,
        flush=True,
    )
    procs = [
        ctx.Process(
            target=_entry, args=(worker, r, world_size, port, cfg, q, t_spawn, attempt), daemon=True
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results: Dict[int, Optional[dict]] = {r: None for r in range(world_size)}
    deadline = time.monotonic() + RUN_TIMEOUT_S
    received = 0
    # finally: a pytest-timeout interrupt in the wait below must not leave
    # workers running (hung NCCL ranks would otherwise outlive the case).
    try:
        while received < world_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                res = q.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                if not any(p.is_alive() for p in procs) and q.empty():
                    break
                continue
            results[res["rank"]] = res
            received += 1
            if _is_store_timeout(res):
                # Its peers are stuck in the same connect, or are the store's
                # host that never came up; stop waiting for them.
                deadline = min(deadline, time.monotonic() + 5.0)
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    timeout = any(_is_store_timeout(r) for r in results.values())
    _store_event(
        attempt=attempt,
        port=port,
        world=world_size,
        store_timeout=timeout,
        stages={
            r: (res or {}).get("stage", "done" if res else "no report")
            for r, res in results.items()
        },
        reported=[r for r, res in results.items() if res is not None],
    )
    return results


def failures_for(results: Dict[int, Optional[dict]], kind: str) -> List[str]:
    """Collect human-readable failures for checks of ``kind``.

    A rank that raised or never reported is a failure for every kind. A run
    that produced no check of ``kind`` at all is also a failure, so a case
    can never pass vacuously.
    """
    out: List[str] = []
    n_checks = 0
    for rank in sorted(results):
        res = results[rank]
        if res is None:
            out.append(f"rank {rank}: no result (hung past {RUN_TIMEOUT_S}s or crashed)")
            continue
        if res["error"]:
            out.append(f"rank {rank}: raised\n{res['error']}")
            continue
        for c in res["checks"]:
            if c["kind"] != kind:
                continue
            n_checks += 1
            if not c["ok"]:
                note = f" ({c['note']})" if c["note"] else ""
                out.append(
                    f"rank {rank} {c['name']}: max_abs={c['max_abs']:.3e} rel={c['rel']:.3e}{note}"
                )
    if not out and n_checks == 0:
        out.append(f"no '{kind}' checks ran")
    return out
