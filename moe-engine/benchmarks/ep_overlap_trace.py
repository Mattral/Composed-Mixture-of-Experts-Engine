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
        out.append((ev["ts"], ev["ts"] + ev["dur"], stream, _is_nccl(name), name))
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


def overlap_between(trace: dict, is_a) -> dict:
    """Overlap = the total time during which at least one kernel of set A and at
    least one kernel of set B (all other kernels) were both running: the
    intersection of the two sets' time ranges. Stream ids are recorded, not
    used: ProcessGroupNCCL launches on its own internal streams."""
    ks = _intervals(trace)
    a = _union([(s, e) for s, e, _, _, n in ks if is_a(n)])
    b = _union([(s, e) for s, e, _, _, n in ks if not is_a(n)])
    return {
        "a_us": round(_total(a), 1),
        "b_us": round(_total(b), 1),
        "overlap_us": round(_overlap(a, b), 1),
        "kernels": [
            {"name": n[:80], "stream": str(st), "ts": s, "dur": round(e - s, 1)}
            for s, e, st, _, n in ks
        ],
    }


def analyse(trace: dict) -> dict:
    ks = _intervals(trace)
    comm = _union([(s, e) for s, e, _, _, name in ks if _is_nccl(name)])
    comp = _union([(s, e) for s, e, _, _, name in ks if not _is_nccl(name)])
    return {
        "kernels": len(ks),
        "nccl_kernels": sum(1 for k in ks if _is_nccl(k[4])),
        "top_kernels": _top_kernels(trace),
        "nccl_streams": sorted({str(k[2]) for k in ks if k[3]}),
        "compute_streams": sorted({str(k[2]) for k in ks if not k[3]}),
        "nccl_us": round(_total(comm), 1),
        "compute_us": round(_total(comp), 1),
        "overlap_us": round(_overlap(comm, comp), 1),
        "nccl_names": sorted({k[4] for k in ks if k[3]})[:5],
        "overlap_definition": "time-range intersection of NCCL kernels and all other kernels",
        "kernel_list": [
            {"name": k[4][:80], "stream": str(k[2]), "ts": k[0], "dur": round(k[1] - k[0], 1)}
            for k in ks
        ],
    }


def stream_controls(out: str, cycles: int = 400_000_000) -> dict:
    """Two controls on one GPU, measured with the same profiler and overlap code.
    Positive: torch.cuda._sleep on stream 1 and a large matmul loop on stream 2,
    launched together; overlap must be > 0. Negative: the same two kernels back
    to back on one stream; overlap must be 0. Set A = the sleep kernels. If
    either control fails, the layer result is not interpreted."""
    dev = torch.device("cuda", 0)
    a = torch.randn(4096, 4096, device=dev)
    res = {}
    for name in ("positive", "negative"):
        s1, s2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
        # Warm-up outside the profiled window, on the streams used below: the
        # first matmul on a stream pays a one-time set-up on the host (seen at
        # 6e699ec as a ~100 ms launch delay, after the other kernel had ended).
        for st in (s1, s2):
            with torch.cuda.stream(st):
                torch.cuda._sleep(1000)
                _ = a @ a / 4096
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            if name == "positive":
                with torch.cuda.stream(s1):
                    torch.cuda._sleep(cycles)
                with torch.cuda.stream(s2):
                    for _ in range(20):
                        a = a @ a / 4096
            else:
                with torch.cuda.stream(s1):
                    torch.cuda._sleep(cycles)
                    for _ in range(20):
                        a = a @ a / 4096
            torch.cuda.synchronize()
        path = Path(out) / f"control_{name}.json"
        prof.export_chrome_trace(str(path))
        # torch.cuda._sleep launches ATen's spin_kernel; match either word.
        r = overlap_between(json.loads(path.read_text()), _is_sleep)
        r["sleep_kernels_found"] = sum(1 for k in r["kernels"] if _is_sleep(k["name"]))
        res[name] = r
    found = all(res[n]["sleep_kernels_found"] > 0 for n in ("positive", "negative"))
    res["valid"] = (
        found and res["positive"]["overlap_us"] > 0 and res["negative"]["overlap_us"] == 0
    )
    res["invalid_reason"] = (
        None
        if res["valid"]
        else "no sleep kernel in the trace"
        if not found
        else "positive overlap is 0 or negative overlap is not 0"
    )
    return res


def _is_nccl(name: str) -> bool:
    """The NCCL-kernel classifier used by the layer analysis and the NCCL controls."""
    return "nccl" in name.lower()


def _top_kernels(trace: dict, n: int = 15) -> list:
    tot: dict = {}
    for s, e, _, _, name in _intervals(trace):
        tot[name] = tot.get(name, 0.0) + (e - s)
    return [
        {"name": k[:100], "total_us": round(v, 1)}
        for k, v in sorted(tot.items(), key=lambda x: -x[1])[:n]
    ]


def _nccl_control_worker(rank: int, ws: int, port: int, out: str) -> None:
    """NCCL controls on the real process group. Positive: all_to_all_single with
    async_op=True while a matmul loop runs; overlap must be > 0. Negative: the
    same collective waited on and synchronised, then the matmul loop; overlap
    must be 0. Classified with _is_nccl, as in the layer analysis."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=ws)
    dev = torch.device("cuda", rank)
    buf_in = torch.randn(16 * 1024 * 1024, device=dev)  # 64 MiB per rank
    buf_out = torch.empty_like(buf_in)
    a = torch.randn(4096, 4096, device=dev)
    dist.all_to_all_single(buf_out, buf_in)  # warm-up: NCCL communicator set-up
    _ = a @ a / 4096  # warm-up: first matmul on this stream (host-side set-up)
    torch.cuda.synchronize()
    res = {}
    for name in ("positive", "negative"):
        dist.barrier()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            work = dist.all_to_all_single(buf_out, buf_in, async_op=True)
            if name == "negative":
                work.wait()
                torch.cuda.synchronize()
            for _ in range(20):
                a = a @ a / 4096
            if name == "positive":
                work.wait()
            torch.cuda.synchronize()
        path = Path(out) / f"nccl_control_{name}_rank{rank}.json"
        prof.export_chrome_trace(str(path))
        r = overlap_between(json.loads(path.read_text()), _is_nccl)
        r["nccl_kernels_found"] = sum(1 for k in r["kernels"] if _is_nccl(k["name"]))
        res[name] = r
    (Path(out) / f"nccl_controls_rank{rank}.json").write_text(json.dumps(res))
    dist.destroy_process_group()


def _is_sleep(name: str) -> bool:
    n = name.lower()
    return "spin_kernel" in n or "sleep" in n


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
    if torch.cuda.is_available():
        result["controls"] = stream_controls(a.out)
        c = result["controls"]
        print(
            f"[trace] control positive overlap_us={c['positive']['overlap_us']} "
            f"negative overlap_us={c['negative']['overlap_us']} valid={c['valid']}",
            flush=True,
        )
    reasons = []
    if torch.cuda.is_available():
        mp.spawn(_nccl_control_worker, args=(a.ep, _free_port(), a.out), nprocs=a.ep, join=True)
        nc = [
            json.loads((Path(a.out) / f"nccl_controls_rank{r}.json").read_text())
            for r in range(a.ep)
        ]
        ok = all(
            c["positive"]["nccl_kernels_found"] > 0
            and c["negative"]["nccl_kernels_found"] > 0
            and c["positive"]["overlap_us"] > 0
            and c["negative"]["overlap_us"] == 0
            for c in nc
        )
        result["nccl_controls"] = {"per_rank": nc, "valid": ok}
        if not result["controls"]["valid"]:
            reasons.append(f"stream control: {result['controls']['invalid_reason']}")
        if not ok:
            reasons.append(
                "NCCL control: positive overlap 0, negative overlap > 0, or no NCCL kernel"
            )
        for c in nc:
            print(
                f"[trace] nccl control positive overlap_us={c['positive']['overlap_us']} "
                f"negative overlap_us={c['negative']['overlap_us']}",
                flush=True,
            )
    for mode in ("on", "off"):
        mp.spawn(_worker, args=(a.ep, _free_port(), a.out, mode), nprocs=a.ep, join=True)
        result[mode] = [
            json.loads((Path(a.out) / f"summary_{mode}_rank{r}.json").read_text())
            for r in range(a.ep)
        ]
    if torch.cuda.is_available():
        for mode in ("on", "off"):
            if any(s["nccl_kernels"] == 0 for s in result[mode]):
                reasons.append(f"layer trace ({mode}): no NCCL kernel on some rank")
    result["controls_valid"] = bool(
        result.get("controls", {}).get("valid") and result.get("nccl_controls", {}).get("valid")
    )
    result["valid"] = torch.cuda.is_available() and not reasons
    result["invalid_reasons"] = reasons
    (Path(a.out) / "summary.json").write_text(json.dumps(result, indent=1))
    print(f"[trace] valid={result['valid']} reasons={reasons}", flush=True)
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
