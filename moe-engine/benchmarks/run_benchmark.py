#!/usr/bin/env python3
"""
benchmarks/run_benchmark.py
===========================

Reproducible micro-benchmark for the moe-engine router and MoE layer.

Measures:
  1. Router forward + backward throughput (tokens/sec)
  2. DistributedMoELayer single-process forward latency
  3. All-to-all overhead vs expert compute ratio
  4. MoE layer vs dense SwiGLU baseline (routing overhead ratio) [v0.3.1]

Run:
  python benchmarks/run_benchmark.py                  # CPU sweep
  python benchmarks/run_benchmark.py --cuda           # GPU sweep (requires CUDA)
  python benchmarks/run_benchmark.py --csv result.csv # Save results

Exit 0 = all benchmarks passed; prints structured JSON summary to stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import pkg.kernels.moe_router as moe_router  # noqa: E402
from pkg.distributed.parallel_mesh import (  # noqa: E402
    DistributedMoELayer,
    _SwiGLUExpert,
    build_topology,
)
from pkg.kernels.moe_router import MoERouter, moe_topk_route  # noqa: E402
from pkg.utils.mfu import compute_mfu_detailed  # noqa: E402


@dataclass
class BenchResult:
    name: str
    device: str
    N: int
    H: int
    E: int
    K: int
    batch_ms_mean: float
    batch_ms_std: float
    tokens_per_sec: float
    mfu_estimate: float  # rough MFU vs H100 peak
    passed: bool
    notes: str = ""
    # Router path that actually ran: "triton", "eager", "reference" (fp64,
    # CPU), "compile" (torch.compile of the eager router) or "" (no router).
    router_path: str = ""


def _time_fn(fn, warmup: int = 3, iters: int = 20, sync_cuda: bool = False):
    """Time a zero-arg callable, return (mean_ms, std_ms)."""
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    mean = sum(times) / len(times)
    variance = sum((t - mean) ** 2 for t in times) / len(times)
    std = variance**0.5
    return mean, std


def bench_router_forward(
    N: int, H: int, E: int, K: int, device: str, iters: int = 20
) -> BenchResult:
    """Benchmark the router forward pass throughput."""
    tokens = torch.randn(N, H, device=device)
    gate_w = torch.randn(H, E, device=device) * (H**-0.5)

    def fwd():
        return moe_topk_route(
            tokens, gate_w, K, force_reference=(device == "cpu"), backend="triton"
        )

    mean_ms, std_ms = _time_fn(fwd, sync_cuda=(device != "cpu"))
    tps = N / (mean_ms / 1000)

    # Rough MFU: router is ~N*H*E FLOPs (matmul only), divide by H100 peak
    mfu = compute_mfu_detailed(
        batch_tokens=N,
        param_dense=H * E,
        param_expert=0,
        num_experts=E,
        top_k=K,
        world_size=1,
        hardware_peak_tflops=989.0,
        step_time_sec=mean_ms / 1000,
    ).mfu

    return BenchResult(
        name="router_fwd",
        device=device,
        N=N,
        H=H,
        E=E,
        K=K,
        batch_ms_mean=mean_ms,
        batch_ms_std=std_ms,
        tokens_per_sec=tps,
        mfu_estimate=mfu,
        passed=True,
        router_path=moe_router.router_path(tokens, gate_w, device == "cpu", "triton"),
    )


def _torch_route(tokens: torch.Tensor, gate_w: torch.Tensor, K: int):
    """Eager PyTorch router on the input's device, fp32: the same math as the
    kernel (matmul, softmax, top-k, renormalise), with no custom kernel."""
    probs = torch.softmax(tokens @ gate_w, dim=-1)
    vals, idx = torch.topk(probs, k=K, dim=-1)
    return idx, vals / vals.sum(dim=-1, keepdim=True)


def bench_router_forward_torch(
    N: int,
    H: int,
    E: int,
    K: int,
    device: str,
    dtype: torch.dtype = torch.float32,
    impl: str = "eager",
) -> BenchResult:
    """GPU baseline for the router forward, on the same device and shapes as
    ``bench_router_forward`` and timed the same way.

    ``impl``: ``"eager"`` (plain PyTorch ops), ``"compile"`` (``torch.compile``
    of the same function; compilation happens in the warm-up calls) or
    ``"triton"`` (this repository's kernel, for the fp16/bf16 inputs).
    """
    tokens = torch.randn(N, H, device=device, dtype=dtype)
    gate_w = (torch.randn(H, E, device=device) * (H**-0.5)).to(dtype)
    if impl == "compile":
        fn = torch.compile(_torch_route)
    elif impl == "triton":

        def fn(t, g, k):
            return moe_topk_route(t, g, k, backend="triton")

    else:
        fn = _torch_route
    mean_ms, std_ms = _time_fn(lambda: fn(tokens, gate_w, K), sync_cuda=True)
    dt = str(dtype).replace("torch.", "")
    name = (
        "router_fwd_torch"
        if (impl, dtype) == ("eager", torch.float32)
        else f"router_fwd_{impl}_{dt}"
    )
    return BenchResult(
        name=name,
        device=device,
        N=N,
        H=H,
        E=E,
        K=K,
        batch_ms_mean=mean_ms,
        batch_ms_std=std_ms,
        tokens_per_sec=N / (mean_ms / 1000),
        mfu_estimate=0.0,
        passed=True,
        router_path=(
            moe_router.router_path(tokens, gate_w, False, "triton") if impl == "triton" else impl
        ),
        notes=f"{impl} {dt} baseline",
    )


def bench_router_fwd_bwd(
    N: int, H: int, E: int, K: int, device: str, iters: int = 20
) -> BenchResult:
    """Benchmark router forward + backward combined."""
    tokens = torch.randn(N, H, device=device, requires_grad=True)
    gate_w = torch.randn(H, E, device=device, requires_grad=True)
    gate_w.data *= H**-0.5

    def fwd_bwd():
        idx, w = moe_topk_route(
            tokens, gate_w, K, force_reference=(device == "cpu"), backend="triton"
        )
        loss = w.sum()
        loss.backward()
        if tokens.grad is not None:
            tokens.grad.zero_()
        if gate_w.grad is not None:
            gate_w.grad.zero_()

    mean_ms, std_ms = _time_fn(fwd_bwd, sync_cuda=(device != "cpu"))
    tps = N / (mean_ms / 1000)
    mfu = compute_mfu_detailed(
        batch_tokens=N,
        param_dense=H * E * 3,
        param_expert=0,
        num_experts=E,
        top_k=K,
        world_size=1,
        hardware_peak_tflops=989.0,
        step_time_sec=mean_ms / 1000,
    ).mfu

    return BenchResult(
        name="router_fwd_bwd",
        device=device,
        N=N,
        H=H,
        E=E,
        K=K,
        batch_ms_mean=mean_ms,
        batch_ms_std=std_ms,
        tokens_per_sec=tps,
        mfu_estimate=mfu,
        passed=True,
        router_path=moe_router.router_path(tokens, gate_w, device == "cpu", "triton"),
    )


def bench_moe_layer(
    B: int, S: int, H: int, F: int, E: int, K: int, device: str, iters: int = 10
) -> BenchResult:
    """Benchmark a full DistributedMoELayer (single-process, no collectives)."""
    topo = build_topology(dp_size=1, ep_size=1, device_type=device)
    layer = DistributedMoELayer(hidden_dim=H, ffn_dim=F, num_experts=E, top_k=K, topology=topo).to(
        device
    )

    x = torch.randn(B, S, H, device=device)

    def fwd():
        with torch.no_grad():
            return layer(x)

    mean_ms, std_ms = _time_fn(fwd, sync_cuda=(device != "cpu"), iters=iters)
    N = B * S
    tps = N / (mean_ms / 1000)

    # Expert FFN FLOPs per active token: 3 GEMMs of size H*F (SwiGLU)
    mfu = compute_mfu_detailed(
        batch_tokens=N,
        param_dense=0,
        param_expert=3 * H * F,  # SwiGLU: gate + up + down
        num_experts=E,
        top_k=K,
        world_size=1,
        hardware_peak_tflops=989.0,
        step_time_sec=mean_ms / 1000,
    ).mfu

    return BenchResult(
        name="moe_layer_fwd",
        device=device,
        N=N,
        H=H,
        E=E,
        K=K,
        batch_ms_mean=mean_ms,
        batch_ms_std=std_ms,
        tokens_per_sec=tps,
        mfu_estimate=mfu,
        passed=True,
        router_path=layer.router.last_profile.router_path if layer.router.last_profile else "",
        notes=f"B={B} S={S} F={F}",
    )


def bench_dense_baseline(
    B: int, S: int, H: int, F: int, device: str, iters: int = 10
) -> BenchResult:
    """Benchmark a single dense SwiGLU FFN block — the MoE-vs-dense reference point.

    This is the ``E=1, K=1`` baseline: identical hidden/FFN dimensions and
    identical compute-per-token as one expert in ``bench_moe_layer``, but with
    zero routing overhead (no MoERouter call, no token sort, no all-to-all).

    Comparing ``bench_moe_layer(B, S, H, F, E, K, ...)`` against
    ``bench_dense_baseline(B, S, H, F, ...)`` with the same ``(B, S, H, F)``
    isolates the cost of routing + dispatch: at ``ep_size=1`` the all-to-all
    is a no-op, so the difference is almost entirely the router kernel call
    and the token sort/scatter in ``DistributedMoELayer.forward``.

    Note this is NOT a "MoE does E times less work" claim — a single MoE
    layer with ``E`` experts holds ``E``x the parameters of this dense
    baseline, but each token still only activates ``K`` experts, so per-token
    FLOPs are comparable to this baseline (up to routing overhead).
    """
    topo = build_topology(dp_size=1, ep_size=1, tp_size=1, device_type=device)
    ffn = _SwiGLUExpert(hidden_dim=H, ffn_dim=F, topology=topo, dtype=torch.float32).to(device)
    x = torch.randn(B, S, H, device=device)

    def fwd():
        with torch.no_grad():
            return ffn(x)

    mean_ms, std_ms = _time_fn(fwd, sync_cuda=(device != "cpu"), iters=iters)
    N = B * S
    tps = N / (mean_ms / 1000)

    mfu = compute_mfu_detailed(
        batch_tokens=N,
        param_dense=3 * H * F,
        param_expert=0,
        num_experts=1,
        top_k=1,
        world_size=1,
        hardware_peak_tflops=989.0,
        step_time_sec=mean_ms / 1000,
    ).mfu

    return BenchResult(
        name="dense_baseline_fwd",
        device=device,
        N=N,
        H=H,
        E=1,
        K=1,
        batch_ms_mean=mean_ms,
        batch_ms_std=std_ms,
        tokens_per_sec=tps,
        mfu_estimate=mfu,
        passed=True,
        notes=f"B={B} S={S} F={F} (single SwiGLU FFN, no router/dispatch)",
    )


def bench_token_conservation(N: int, H: int, E: int, K: int, device: str) -> BenchResult:
    """Validate token conservation invariant holds across 100 random seeds."""
    violations = 0
    for seed in range(100):
        torch.manual_seed(seed)
        tokens = torch.randn(N, H, device=device)
        router = MoERouter(H, E, K).to(device)
        idx, w, cnt = router(tokens)
        if int(cnt.sum().item()) != N * K:
            violations += 1

    return BenchResult(
        name="token_conservation_sweep",
        device=device,
        N=N,
        H=H,
        E=E,
        K=K,
        batch_ms_mean=0.0,
        batch_ms_std=0.0,
        tokens_per_sec=0.0,
        mfu_estimate=0.0,
        passed=(violations == 0),
        notes=f"violations={violations}/100",
    )


def run_router_baselines(device: str) -> List[BenchResult]:
    """Extra router baselines on a GPU: Triton and eager at fp16/bf16, and
    torch.compile of the eager router at fp32. A baseline that cannot run on
    this device is recorded with its error and passed=False; it does not
    fail the run (see main)."""
    results = []
    for N, H, E, K in ROUTER_CONFIGS:
        for impl, dtype in (
            ("triton", torch.float16),
            ("eager", torch.float16),
            ("triton", torch.bfloat16),
            ("eager", torch.bfloat16),
            ("compile", torch.float32),
        ):
            try:
                r = bench_router_forward_torch(N, H, E, K, device, dtype=dtype, impl=impl)
            except Exception as exc:  # noqa: BLE001 - recorded, see docstring
                dt = str(dtype).replace("torch.", "")
                r = BenchResult(
                    f"router_fwd_{impl}_{dt}", device, N, H, E, K, 0, 0, 0, 0, False, str(exc)[:300]
                )
            print(f"  {r.name:<26} N={N}  {r.tokens_per_sec / 1e6:.2f}M tok/s  {r.notes}")
            results.append(r)
    return results


ROUTER_CONFIGS = [
    # (N,    H,   E,  K)  — varied scale
    (512, 256, 16, 2),
    (1024, 512, 32, 2),
    (2048, 1024, 64, 2),
    (4096, 2048, 64, 4),
]


def run_suite(device: str) -> List[BenchResult]:
    results = []
    print(f"\n{'=' * 60}")
    print(f"  moe-engine benchmark suite  |  device={device}")
    print(f"{'=' * 60}\n")

    for N, H, E, K in ROUTER_CONFIGS:
        tag = f"N={N} H={H} E={E} K={K}"
        try:
            r = bench_router_forward(N, H, E, K, device)
            print(
                f"  router_fwd   {tag}  {r.batch_ms_mean:.2f}±{r.batch_ms_std:.2f}ms  "
                f"{r.tokens_per_sec / 1e6:.2f}M tok/s"
            )
            results.append(r)
        except Exception as exc:
            print(f"  router_fwd   {tag}  FAILED: {exc}")
            results.append(
                BenchResult("router_fwd", device, N, H, E, K, 0, 0, 0, 0, False, str(exc))
            )

        if device != "cpu":
            try:
                r = bench_router_forward_torch(N, H, E, K, device)
                print(
                    f"  router_fwd_torch {tag}  {r.batch_ms_mean:.2f}±{r.batch_ms_std:.2f}ms  "
                    f"{r.tokens_per_sec / 1e6:.2f}M tok/s"
                )
                results.append(r)
            except Exception as exc:
                print(f"  router_fwd_torch {tag}  FAILED: {exc}")
                results.append(
                    BenchResult("router_fwd_torch", device, N, H, E, K, 0, 0, 0, 0, False, str(exc))
                )

        try:
            r = bench_router_fwd_bwd(N, H, E, K, device)
            print(
                f"  router_fwd_bwd {tag}  {r.batch_ms_mean:.2f}±{r.batch_ms_std:.2f}ms  "
                f"{r.tokens_per_sec / 1e6:.2f}M tok/s"
            )
            results.append(r)
        except Exception as exc:
            print(f"  router_fwd_bwd {tag}  FAILED: {exc}")
            results.append(
                BenchResult("router_fwd_bwd", device, N, H, E, K, 0, 0, 0, 0, False, str(exc))
            )

    # MoE layer benchmarks
    moe_configs = [
        # (B, S, H,   F,    E,  K)
        (2, 16, 128, 256, 8, 2),
        (2, 32, 256, 512, 16, 2),
        (4, 16, 512, 1024, 32, 2),
    ]
    for B, S, H, F, E, K in moe_configs:
        tag = f"B={B} S={S} H={H} F={F} E={E} K={K}"
        moe_result: Optional[BenchResult] = None
        try:
            r = bench_moe_layer(B, S, H, F, E, K, device)
            moe_result = r
            print(
                f"  moe_layer    {tag}  {r.batch_ms_mean:.2f}±{r.batch_ms_std:.2f}ms  "
                f"{r.tokens_per_sec / 1e3:.1f}k tok/s"
            )
            results.append(r)
        except Exception as exc:
            print(f"  moe_layer    {tag}  FAILED: {exc}")
            results.append(
                BenchResult("moe_layer_fwd", device, B * S, H, E, K, 0, 0, 0, 0, False, str(exc))
            )

        # Dense baseline: same (B,S,H,F), E=1/K=1, no router/dispatch (v0.3.1)
        try:
            d = bench_dense_baseline(B, S, H, F, device)
            ratio_str = ""
            if moe_result is not None and moe_result.passed and d.batch_ms_mean > 0:
                ratio = moe_result.batch_ms_mean / d.batch_ms_mean
                ratio_str = f"  ({ratio:.2f}x dense; MoE holds {E}x the params)"
            print(
                f"  dense_base   {tag}  {d.batch_ms_mean:.2f}±{d.batch_ms_std:.2f}ms  "
                f"{d.tokens_per_sec / 1e3:.1f}k tok/s{ratio_str}"
            )
            results.append(d)
        except Exception as exc:
            print(f"  dense_base   {tag}  FAILED: {exc}")
            results.append(
                BenchResult(
                    "dense_baseline_fwd", device, B * S, H, 1, 1, 0, 0, 0, 0, False, str(exc)
                )
            )

    # Token conservation
    r = bench_token_conservation(512, 128, 32, 2, device)
    print(f"  token_conservation  {r.notes}  {'PASS' if r.passed else 'FAIL'}")
    results.append(r)

    n_pass = sum(1 for r in results if r.passed)
    print(f"\n  {n_pass}/{len(results)} benchmarks passed")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Run GPU benchmarks (requires CUDA)")
    parser.add_argument("--csv", type=str, default=None, help="Save results to CSV file")
    parser.add_argument(
        "--baselines",
        action="store_true",
        help="With --cuda: also time fp16/bf16 and torch.compile router baselines",
    )
    parser.add_argument("--json", type=str, default=None, help="Save results to JSON file")
    args = parser.parse_args()

    all_results: List[BenchResult] = []

    all_results.extend(run_suite("cpu"))

    if args.cuda:
        if not torch.cuda.is_available():
            print("ERROR: --cuda requested but no CUDA device found")
            sys.exit(1)
        # Triton rows must not silently fall back to the reference path.
        moe_router.ROUTER_STRICT = True
        all_results.extend(run_suite("cuda"))
        if args.baselines:
            all_results.extend(run_router_baselines("cuda"))

    # JSON output
    json_data = [asdict(r) for r in all_results]
    if args.json:
        Path(args.json).write_text(json.dumps(json_data, indent=2))
        print(f"\nJSON saved to {args.json}")
    else:
        print("\n" + json.dumps(json_data, indent=2))

    # CSV output
    if args.csv and all_results:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(all_results[0]).keys()))
            w.writeheader()
            for r in all_results:
                w.writerow(asdict(r))
        print(f"CSV saved to {args.csv}")

    # Extra baselines are context, not checks: one that cannot run on this
    # GPU is in the JSON with its error but does not fail the run.
    failed = [
        r
        for r in all_results
        if not r.passed
        and not r.notes.endswith("baseline")
        and not r.name.startswith(
            ("router_fwd_triton_", "router_fwd_eager_", "router_fwd_compile_")
        )
    ]
    if failed:
        print(f"\n{len(failed)} benchmark(s) FAILED:")
        for r in failed:
            print(f"  {r.name} ({r.notes})")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
