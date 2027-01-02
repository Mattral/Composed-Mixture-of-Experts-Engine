# Results & Evidence

Sections are dated; the newest GPU runs (December 2026) are further down, and
[`docs/status.md`](docs/status.md) is the current summary. Each table names
its source file; a number without a file is marked as not kept.

---

## T4 GPU Validation — June 2026

Hardware: **NVIDIA T4** (Turing, 16 GB GDDR6, 8.1 TFLOPS FP32)  
Runtime: Google Colab, CUDA 12.x, PyTorch 2.x, Triton 2.x  
Source data: `moe-engine/benchmarks/gpu_results_t4.json` (committed in the repo)  
Reproduce:
```bash
python benchmarks/run_benchmark.py --cuda --json benchmarks/gpu_results.json
```

This is the first sustained GPU validation of moe-engine. It confirms:

1. The Triton router kernel **compiles and runs correctly** at the largest
   benchmark shape (N=4096, H=2048, E=64, K=4): the router op alone, on one GPU.
2. Token conservation holds on CUDA: **violations=0/100** at N=512, H=128,
   E=32, K=2.
3. Chaos Scenario B (storage stall, a CPU/Gloo test run in the same notebook): 10/10 in June; that log was not kept. CI run 46799754494 (2026-12-02): 10 passed (`docs/evidence/chaos_b_ci_log_46799754494.txt`).
4. Router speedup versus the CPU reference path is 80.1× at N=4096, H=2048 on this T4 host. It is not a kernel speedup: a December 2026 run on a T4 measured eager PyTorch on the same GPU as faster than the Triton kernel (see "Router Kernel — GPU baseline" below). The CPU baseline in this file (0.056 M tok/s) is not the CPU baseline in the A100 table.

---

## Router Kernel — GPU (Triton path, T4, real measurements)

`moe_topk_route` fused forward: `tokens @ gate_w → softmax → top-K → renorm`,
single pass over memory, Triton kernel.

```bash
python benchmarks/run_benchmark.py --cuda --json /tmp/gpu.json
```

### Forward throughput

| N    | H    | E  | K | Latency mean (ms) | Latency std (ms) | Throughput (M tok/s) |
|-----:|-----:|---:|--:|------------------:|-----------------:|---------------------:|
|  512 |  256 | 16 | 2 |            0.2391 |           0.0273 |                2.141 |
| 1024 |  512 | 32 | 2 |            0.2810 |           0.0306 |                3.644 |
| 2048 | 1024 | 64 | 2 |            0.4238 |           0.0216 |                4.832 |
| 4096 | 2048 | 64 | 4 |            0.9195 |           0.0269 |                4.454 |

### Forward + backward throughput

| N    | H    | E  | K | Latency mean (ms) | Latency std (ms) | Throughput (M tok/s) |
|-----:|-----:|---:|--:|------------------:|-----------------:|---------------------:|
|  512 |  256 | 16 | 2 |            0.9630 |           0.0631 |                0.532 |
| 1024 |  512 | 32 | 2 |            0.9613 |           0.0378 |                1.065 |
| 2048 | 1024 | 64 | 2 |            1.3261 |           0.0464 |                1.544 |
| 4096 | 2048 | 64 | 4 |            2.8415 |           0.0466 |                1.441 |

Forward-only takes 3.1–4.0× less time than forward+backward on this T4
(ratios of the two latency tables above). The cause was not measured.

---

## CPU vs GPU Speedup (router_fwd, T4 vs Colab CPU)

All numbers are real measurements from the same benchmark suite.

| N    | H    | E  | K | CPU (M tok/s) | GPU (M tok/s) | **Speedup** |
|-----:|-----:|---:|--:|--------------:|--------------:|------------:|
|  512 |  256 | 16 | 2 |         0.747 |         2.141 |    **2.9×** |
| 1024 |  512 | 32 | 2 |         0.421 |         3.644 |    **8.7×** |
| 2048 | 1024 | 64 | 2 |         0.236 |         4.832 |   **20.4×** |
| 4096 | 2048 | 64 | 4 |         0.056 |         4.454 |   80.1× |

The 80.1× figure matches the ratio of the unrounded `tokens_per_sec` values in `gpu_results_t4.json` for this shape (4,454,377 / 55,599). It is versus the CPU reference path on that host. The GPU baseline (December 2026) is below. Dividing the rounded table cells (4.454 / 0.056) gives about 79.5×.

---

## Router Kernel — CPU Reference Path (real measurements, v0.3.1)

Hardware: Google Colab CPU runtime  
Software: PyTorch CPU build, fp64 reference path (`force_reference=True`)  
Source data: the CPU rows of `benchmarks/gpu_results_t4.json` (the T4 Colab host's CPU)

### Forward throughput

| N    | H    | E  | K | Latency mean (ms) | Latency std (ms) | Throughput (tok/s) |
|-----:|-----:|---:|--:|------------------:|-----------------:|-------------------:|
|  512 |  256 | 16 | 2 |             0.685 |            0.195 |            747,123 |
| 1024 |  512 | 32 | 2 |             2.433 |            0.587 |            420,892 |
| 2048 | 1024 | 64 | 2 |             8.660 |            0.364 |            236,481 |
| 4096 | 2048 | 64 | 4 |            73.670 |            9.794 |             55,599 |

### Forward + backward throughput

| N    | H    | E  | K | Latency mean (ms) | Latency std (ms) | Throughput (tok/s) |
|-----:|-----:|---:|--:|------------------:|-----------------:|-------------------:|
|  512 |  256 | 16 | 2 |             1.448 |            0.099 |            353,537 |
| 1024 |  512 | 32 | 2 |             4.720 |            0.691 |            216,927 |
| 2048 | 1024 | 64 | 2 |            21.391 |            0.930 |             95,741 |
| 4096 | 2048 | 64 | 4 |           136.603 |           17.722 |             29,985 |

---

## Router Kernel — GPU baseline (T4, Modal, December 2026)

Measured on one Tesla T4 (sm_75, driver 620.70) on Modal, torch 2.14.1+cu126,
Triton 3.8.0, commit `ab6616d`; result file
`gpu_runs/results/t4_smoke-ab6616d.json`. Forward pass, mean ± standard
deviation of 20 timed iterations after 3 warm-up iterations, one run. Eager
PyTorch is the same math as the kernel (fp32 matmul, softmax, top-k,
renormalise) with no custom kernel (`router_fwd_torch` in
`benchmarks/run_benchmark.py`). The CPU reference path ran on the Modal host
CPU.

| Shape | Triton (ms) | Eager PyTorch fp32 (ms) | CPU reference path (ms) |
|---|---:|---:|---:|
| N=512, H=256, E=16, K=2 | 0.194 ± 0.018 | 0.113 ± 0.007 | 0.90 ± 0.34 |
| N=1024, H=512, E=32, K=2 | 0.225 ± 0.016 | 0.130 ± 0.004 | 1.28 ± 0.40 |
| N=2048, H=1024, E=64, K=2 | 0.386 ± 0.020 | 0.297 ± 0.003 | 3.16 ± 0.70 |
| N=4096, H=2048, E=64, K=4 | 0.892 ± 0.019 | 0.766 ± 0.015 | 14.72 ± 0.31 |

On this T4 the Triton kernel is slower than eager PyTorch on the same GPU at
every shape: its throughput is 0.58×, 0.58×, 0.77× and 0.86× of eager. The
80.1× (T4) and 56.0× (A100) figures elsewhere in this file compare Triton with
the CPU reference path; they are not kernel speedups. The A100 baseline is in
the next section.

June (Colab) and December (Modal) on the same GPU model:

| Shape | Triton, June → December (ms) | CPU reference path, June → December (ms) |
|---|---:|---:|
| N=512, H=256, E=16, K=2 | 0.239 → 0.194 | 0.69 → 0.90 |
| N=1024, H=512, E=32, K=2 | 0.281 → 0.225 | 2.43 → 1.28 |
| N=2048, H=1024, E=64, K=2 | 0.424 → 0.386 | 8.66 → 3.16 |
| N=4096, H=2048, E=64, K=4 | 0.920 → 0.892 | 73.67 → 14.72 |

Measured: Triton's time is within 3–20% between the two hosts, so the GPU
side did not change. The CPU reference path took 73.67 ms on the Colab host
and 14.72 ms on the Modal host at N=4096 (5.0×), but was slower on the Modal
host at N=512. Inferred: the 80.1× figure depends mostly on how slow the host
CPU is at the largest shape. Both are single runs on shared cloud hosts.

---

## Router Kernel — GPU baseline (A100, Modal, December 2026)

Measured on one NVIDIA A100-SXM4-80GB (sm_80, driver 620.70) on Modal,
torch 2.14.1+cu126, Triton 3.8.0. Two runs: commit `c42acd7`
(`gpu_runs/results/a100_router-c42acd7.json`) and `2e66221`
(`a100_router-2e66221.json`). Forward pass, mean of 20 timed iterations after
3 warm-up iterations. Eager PyTorch and `torch.compile` run the same router
math as the kernel; at fp16 and bf16 the kernel takes half-precision inputs
and computes in fp32.

| Shape | Triton fp32, run 1 / run 2 (ms) | Eager fp32, run 1 / run 2 (ms) | `torch.compile` fp32, run 2 (ms) |
|---|---:|---:|---:|
| N=512, H=256, E=16, K=2 | 0.186 / 0.199 | 0.103 / 0.117 | 0.196 |
| N=1024, H=512, E=32, K=2 | 0.509 / 0.527 | 0.104 / 0.115 | 0.211 |
| N=2048, H=1024, E=64, K=2 | 0.306 / 0.321 | 0.105 / 0.107 | 0.209 |
| N=4096, H=2048, E=64, K=4 | 0.469 / 0.483 | 0.187 / 0.189 | 0.267 |

| Shape | Triton fp16 / eager fp16 (ms) | Triton bf16 / eager bf16 (ms) |
|---|---:|---:|
| N=512, H=256, E=16, K=2 | 0.224 / 0.119 | 0.217 / 0.106 |
| N=1024, H=512, E=32, K=2 | 0.280 / 0.108 | 0.291 / 0.109 |
| N=2048, H=1024, E=64, K=2 | 0.325 / 0.107 | 0.326 / 0.106 |
| N=4096, H=2048, E=64, K=4 | 0.439 / 0.107 | 0.444 / 0.114 |

Eager PyTorch is faster than the Triton kernel at every shape and dtype. In
fp32 the kernel reaches 0.55–0.59×, 0.20–0.22×, 0.33–0.35× and 0.39–0.40× of
eager's throughput. `torch.compile` was slower than eager at these shapes.
The N=1024 Triton time is reproducible (0.509 and 0.527 ms, standard
deviations under 0.01 ms) and slower than N=2048; the July 2026 run measured
about 0.26 ms at that shape with torch 2.8.0. The cause of the difference has
not been investigated.

---

## Router Kernel — GPU baseline (H100, Modal, December 2026)

One NVIDIA H100 80GB HBM3 (sm_90, driver 620.70) on Modal, torch
2.14.1+cu126, Triton 3.8.0, commit `9eb9d14`
(`gpu_runs/results/h100_router-9eb9d14.json`). Router benchmark only in this
run; the kernel tests ran on 1× H100 separately at `da503e4`, 63 passed
(`gpu_runs/results/h100_kernels-da503e4.json`). Forward pass, mean of 20 timed
iterations after 3 warm-up iterations, one run.

| Shape | Triton / eager / `torch.compile`, fp32 (ms) | Triton / eager, fp16 (ms) | Triton / eager, bf16 (ms) |
|---|---:|---:|---:|
| N=512, H=256, E=16, K=2 | 0.185 / 0.113 / 0.183 | 0.204 / 0.110 | 0.203 / 0.113 |
| N=1024, H=512, E=32, K=2 | 0.194 / 0.103 / 0.188 | 0.208 / 0.106 | 0.206 / 0.104 |
| N=2048, H=1024, E=64, K=2 | 0.221 / 0.115 / 0.198 | 0.247 / 0.109 | 0.271 / 0.116 |
| N=4096, H=2048, E=64, K=4 | 0.272 / 0.119 / 0.209 | 0.308 / 0.111 | 0.349 / 0.114 |

The Triton kernel compiles and runs on Hopper. Eager PyTorch is faster at
every shape and dtype; in fp32 the kernel reaches 0.61×, 0.53×, 0.52× and
0.44× of eager's throughput.

---

## Router Kernel — A100 (July 2026, real measurements)

NVIDIA A100-SXM4-80GB on Lightning AI Studio, driver 580.159.03, torch
2.8.0+cu128, CUDA 12.8. This run found and fixed a Turing-vs-Ampere `tl.dot`
minimum tile size defect and a `used_triton` telemetry bug
([ADR-005](docs/adr/ADR-005-gpu-architecture-portability.md)). Cells are the
`tokens_per_sec` values in `moe-engine/benchmarks/gpu_results_a100.json`,
rounded to 3 decimals. Speedup is versus the CPU reference path on the A100
host; this July run had no GPU baseline (the December A100 baseline is in the
section above). Reproduce with
`moe-engine/notebooks/moe_engine_A100_validation.ipynb`.

Forward:

| Config | CPU (M tok/s) | A100 (M tok/s) | Speedup |
|--------|:-------------:|:--------------:|:-------:|
| N=512, H=256, E=16, K=2 | 1.138 | 2.048 | 1.80× |
| N=1024, H=512, E=32, K=2 | 0.697 | 3.938 | 5.65× |
| N=2048, H=1024, E=64, K=2 | 0.496 | 5.851 | 11.80× |
| N=4096, H=2048, E=64, K=4 | 0.183 | 10.240 | 56.0× |

Forward + backward:

| Config | CPU (M tok/s) | A100 (M tok/s) | Speedup |
|--------|:-------------:|:--------------:|:-------:|
| N=512, H=256, E=16, K=2 | 0.416 | 0.575 | 1.38× |
| N=1024, H=512, E=32, K=2 | 0.352 | 1.101 | 3.13× |
| N=2048, H=1024, E=64, K=2 | 0.289 | 2.028 | 7.02× |
| N=4096, H=2048, E=64, K=4 | 0.097 | 3.724 | 38.4× |

## Router throughput figure

![Router forward throughput](docs/figures/router_throughput.svg)

<!-- BEGIN GENERATED: explain-router (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

One row per input shape (N tokens, hidden size H, E experts, top-K). On a log axis of million tokens per second: the green square is eager PyTorch fp32 on the GPU, the blue dot the Triton kernel on the same GPU, and the small grey dot the CPU reference path. Further right is faster. "vs eager" is Triton over eager PyTorch, so a value below 1× means the kernel is slower than plain PyTorch (0.20–0.86× across the December runs). "vs CPU" is Triton over the CPU path and is shown muted: it mostly measures the CPU.

- H100 80GB HBM3, Modal, Dec 2026: 0.44–0.61× eager PyTorch; 2.1–95.7× the CPU path.
- A100-SXM4-80GB, Modal, Dec 2026, run 1: 0.20–0.55× eager PyTorch; 2.6–40.6× the CPU path.
- A100-SXM4-80GB, Modal, Dec 2026, run 2: 0.22–0.59× eager PyTorch; 3.7–50.1× the CPU path.
- T4, Modal, Dec 2026: 0.58–0.86× eager PyTorch; 4.7–16.5× the CPU path.
- T4, Google Colab, June 2026: no eager baseline; 2.9–80.1× the CPU path.
- A100-SXM4-80GB, Lightning AI, July 2026: no eager baseline; 1.8–56.0× the CPU path.

Single-device benchmark; multi-GPU runs test correctness, not speed. Each panel is one run of 20 timed iterations on a shared cloud host. Absolute times: the tables in this file.

</details>
<!-- END GENERATED: explain-router -->

---

## MoE Layer vs Dense Baseline — GPU (T4, real measurements, v0.3.2)

`DistributedMoELayer` forward vs a single `_SwiGLUExpert` (E=1, K=1, no
router call, no token sort, no all-to-all) at the same `(B, S, H, F)`.
Source data: the `moe_layer_fwd` and `dense_baseline_fwd` rows of
`moe-engine/benchmarks/gpu_results_t4.json`.

| B | S |   H |    F |  E | K | MoE (ms) | Dense (ms) | Overhead |  MoE (M tok/s) | Dense (M tok/s) |
|--:|--:|----:|-----:|---:|--:|---------:|-----------:|---------:|---------------:|----------------:|
| 2 | 16 | 128 |  256 |  8 | 2 |    3.307 |      0.151 |  **21.8×** |          0.010 |           0.211 |
| 2 | 32 | 256 |  512 | 16 | 2 |    4.340 |      0.174 |  **24.9×** |          0.015 |           0.367 |
| 4 | 16 | 512 | 1024 | 32 | 2 |    6.378 |      0.244 |  **26.1×** |          0.010 |           0.262 |

**Reading this table correctly:** this is the overhead of routing + dispatch
at `ep_size=1` on a T4, at small batch sizes where kernel launch overhead
dominates. Larger batch sizes (N=2048+) have not been measured here.
The dense baseline also holds 8–32× fewer parameters than the MoE config
it is compared against, so these two models are not equivalent in capacity.

---

## MoE Layer vs Dense Baseline — CPU (real measurements, v0.3.2)

Source data: the CPU `moe_layer_fwd` and `dense_baseline_fwd` rows of
`moe-engine/benchmarks/gpu_results_t4.json`.

| B | S |   H |    F |  E | K | MoE (ms) | Dense (ms) | Overhead |
|--:|--:|----:|-----:|---:|--:|---------:|-----------:|---------:|
| 2 | 16 | 128 |  256 |  8 | 2 |    2.053 |      0.203 |  **10.1×** |
| 2 | 32 | 256 |  512 | 16 | 2 |    6.139 |      0.677 |   **9.1×** |
| 4 | 16 | 512 | 1024 | 32 | 2 |   39.904 |      2.469 |  **16.2×** |

---

## Token Conservation (correctness invariant)

```bash
# CPU
python benchmarks/run_benchmark.py --json /tmp/results.json
python -c "import json; r=json.load(open('/tmp/results.json')); print(next(x for x in r if x['name']=='token_conservation_sweep')['notes'])"
# → violations=0/100

# GPU (T4, real measurement, June 2026)
python benchmarks/run_benchmark.py --cuda --json /tmp/gpu.json
python -c "import json; r=json.load(open('/tmp/gpu.json')); print(next(x for x in r if x['name']=='token_conservation_sweep' and x['device']=='cuda')['notes'])"
# → violations=0/100
```

**Result (CPU + GPU):** `violations=0/100` for N=512, H=128, E=32, K=2.
`tests/test_kernels_numerics.py` checks `(H,E,K)` configurations at
`atol=rtol=1e-5` against the fp64 reference (current counts: `docs/status.md`).

---

## Correctness — Backward Numerical Accuracy

Router backward validated against 64-bit reference. Tolerance: `atol=rtol=1e-5`.

```bash
pytest tests/test_kernels_numerics.py -v
# current case counts: docs/status.md
# one case skips without CUDA (Triton GPU path)
```

---

## Fault Tolerance — Chaos Test Results (June 2026, real measurements)

### Scenario B: Storage Stall

A 10-second injected I/O stall during async checkpoint commit. The async queue
drains without deadlock; training resumes; a `latency_inject` event is emitted
in telemetry. The recorded result is 10/10 (June 2026; that log was not kept;
CI run 46799754494 in December: 10 passed). This job is `workflow_dispatch`
only and does not run on push CI.

```bash
GLOO_SOCKET_IFNAME=lo pytest tests/test_chaos.py -v -k "scenario_b" -m chaos
```

| Scenario | Runs | Passed | **Pass Rate** |
|----------|-----:|-------:|--------------:|
| B (storage stall) | **10** | **10** | **10/10** |

### Scenario A: Node Kill + Recovery

Measured on CPU/Gloo with torch 2.14.1+cpu: with torchrun's default shared
rendezvous store, 2/20 runs recovered on WSL2 Ubuntu 24.04 (2026-12-01) and
1/20 on GitHub's ubuntu-22.04 runners (2026-12-02); with
`TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`, which the harness now sets, 20/20 on
both. The
cause, per-run outcomes and the chart are in
[`docs/status.md`](docs/status.md#chaos-scenario-a). On 4× T4 with NCCL (`c9c551c`):
20/20 recovered within 60 s with a fresh store, and 10/10 within 130 s with
torchrun's default.

```bash
CHAOS_FAULT_TOLERANT=1 GLOO_SOCKET_IFNAME=lo \
  pytest tests/test_chaos.py -v -k "scenario_a" -m chaos --count=20
# add TORCH_DISABLE_SHARE_RDZV_TCP_STORE=0 to reproduce the failure
```

**Historical record (June 2026, i9 workstation):** ~17 of 20 runs resumed.
Failures were attributed to a Gloo `connectFullMesh` race in containers, and
a switch to NCCL was planned as the fix. The torch version and exact count
were not recorded. The December 2026 runs show the same `connectFullMesh`
error comes from stale keys in the shared rendezvous store. On NCCL (4× T4,
`c9c551c` and `f0eb056`) the default store recovered in 15 of 15 runs, more
slowly than with a fresh store; see `docs/status.md`.

---

## Test suite

Current counts per CI job, the evidence behind each component, and the
commands to rerun each job are in [`docs/status.md`](docs/status.md). Per-file
test counts are in [`docs/testing.md`](docs/testing.md).


---

## Telemetry Sample (real output from `train.py --smoke`)

From `configs/smoke.yaml` on CPU, v0.3.3 (captured output; the log file was not kept). The
`mfu` and `sparse_mfu` values were computed against the config's peak at
the time, 989 TFLOPS (H100 BF16), so they say nothing about this CPU run;
the smoke config now uses the T4 FP32 peak (8.1 TFLOPS).

```jsonc
{
  "step": 4,
  "loss": 5.6653,
  "mfu": 2.88e-06,
  "tokens_per_sec": 3509.6,
  "kernel": {
    "sram_bytes_per_block": 49152,
    "achieved_bw_gbps": 0.0086,
    "tokens_per_expert_mean": 16.0,
    "tokens_per_expert_std": 3.83,
    "used_triton": false
  },
  "collective": {
    "all_to_all_dispatch_ms": 0.0,
    "all_to_all_combine_ms": 0.0,
    "expert_compute_ms": 0.4048,
    "comm_compute_overlap_ratio": 0.0
  },
  "memory": {},
  "infra": {
    "async_ckpt_commit_ms": 9.978,
    "active_nodes": 1,
    "ep_world_size": 1,
    "lr": 2.86e-05,
    "grad_accum": 1
  },
  "routing": {
    "expert_load_imbalance": 1.3125,
    "router_z_loss": 2.7999,
    "sparse_mfu": 1.44e-06,
    "dead_expert_count": 0,
    "routing_efficiency": 1.0,
    "active_experts": 4,
    "dropped_token_fraction": 0.0
  },
  "wall_clock_ms": 9.118,
  "sparse_mfu": 1.44e-06,
  "dead_expert_count": 0,
  "routing_efficiency": 1.0,
  "active_experts": 4,
  "dropped_token_fraction": 0.0,
  "rank": 0,
  "ts": 1783163536.69
}
```

The four v0.3.2 fields (`sparse_mfu`, `dead_expert_count`,
`routing_efficiency`, `active_experts`) and the v0.3.3 field
(`dropped_token_fraction`) are present both as top-level typed
`StepRecord` fields (for Prometheus/WandB) and nested inside `routing`
(for backward-compatible JSONL consumers). `dropped_token_fraction=0.0`
here because `capacity_dropping` defaults to `False` — see
`configs/large_scale.yaml` for a config that exercises it.

Low MFU is expected on CPU with `ep_size=1` and no GPU — the reference path
is not optimised for throughput. GPU MFU at production scale (H=4096, 64
experts, 8 GPUs) is the target for v0.4 validation.

---

## v0.3.2 Refactor Summary

The v0.3.2 refactoring (recorded in this session) addressed all P0 items from
MOE_instructions v2.1:

**P0.1 — Architectural cleanup**
- `parallel_mesh.py` (1,165 lines) split into 6 focused modules, each ≤380 lines:
  `mesh.py`, `tensor_parallel.py`, `expert_parallel.py`, `pipeline_parallel.py`,
  `data_parallel.py`, `moe_layer.py`
- Backward-compatible shim preserves all existing test imports
- `pkg/models/moe.py` extracted from `train.py`
- `__all__` added to all `pkg/**/__init__.py`

**P0.2 — Testing & validation**
- `@pytest.mark.cpu` added to all 14 CPU test files (201 tests)
- `@pytest.mark.gpu` registered; applied to GPU-specific tests
- `test_config.py`: 34 new tests covering the full MoEConfig system
- All illustrative numbers in RESULTS.md replaced with real T4 measurements

**P0.3 — Basic DX**
- `Makefile` with `test-cpu`, `test-gpu`, `smoke`, `benchmark`,
  `validate-config`, `lint`, `format`, `clean` targets
- `scripts/validate_config.py`: validates all YAML configs at load time
- `scripts/cli.py`: `typer`-based CLI (`train`, `benchmark`, `validate`)

---

## v0.3.3 Summary — CI Hardening + Advanced Load Balancing

This release fixed real CI failures surfaced by GitHub Actions (each
root-caused rather than patched at the symptom) and closed the remaining
CPU-doable P2.2 gap from the roadmap (advanced load balancing).

**CI fixes:**
- `pydantic>=2.0.0` was never declared in `pyproject.toml`/`requirements.txt`
  — CI installed exactly what was declared, so config validation silently
  degraded to a no-op shim. Made pydantic a **hard runtime dependency** and
  removed the silent-degradation fallback entirely; the module now fails
  loudly on import if pydantic is missing.
- `yaml.safe_load("1e-5")` returns the string `"1e-5"`, not the float — a
  YAML 1.1 grammar quirk. Added `_coerce_env_value()`, which tries native
  `int()`/`float()` before falling back to YAML parsing.
- Hypothesis `deadline` flake from Triton JIT compilation on the first
  property-test example — set `deadline=None` on both test profiles.
- Docker build referenced a non-existent tag
  (`pytorch/pytorch:2.5.1-cuda12.4.1-cudnn9-devel`) — corrected to verified
  tags and added a `runtime-cpu` stage for GPU-less CI smoke testing.
- GPU test job blocked indefinitely ("Waiting for a runner") with no
  self-hosted runner registered — gated behind `workflow_dispatch` with
  explicit boolean inputs so it never blocks the push/PR pipeline.

**P2.2 — Advanced load balancing (CPU-doable portion, now complete):**
- `compute_capacity_drop_mask()` + `_cumcount()` in `pkg/distributed/moe_layer.py`
  — Switch Transformer / GShard-style first-come-first-served expert
  capacity enforcement. Opt-in via `capacity_dropping: bool` (default
  `False`, zero behavior change unless explicitly enabled).
- `dropped_token_fraction` wired through `StepRecord`, Prometheus, and
  `train.py`.
- `configs/large_scale.yaml`: a fine-grained MoE config (E=256, top_k=8)
  with capacity dropping and aux z-loss (4× the experts of `default.yaml`),
  validated end-to-end at toy dimensions only (full-scale GPU
  throughput not yet measured — see Known Limitations).
- 30 new tests (`test_capacity_dropping.py`: 22; `configs/large_scale.yaml`
  coverage in `test_config.py`: 5 additional; plus fixes to 3 pre-existing
  test assertions that had never actually exercised Pydantic validation
  due to the dependency bug above).

**Test suite growth:** 319 → 348 passing tests this release; 235 → 348
across the full v0.3.2 + v0.3.3 refactoring arc.

**Post-release addition (July 2026 handoff audit):** 348 → 368, all from
`tests/test_gpu_portability.py` — permanent coverage for ADR-005's three
A100 fixes plus the ADR-006 device-coercion correction found during that
pass (the audit note itself is not in the repository).

**Post-release addition (August 2026, ADR-007):** 368 → 380, all from
`tests/test_sequence_parallel_v03.py`'s rewrite — fixing a broken fused-SP
algorithm and a batch-corrupting `gather_from_sequence_parallel` bug, plus
non-divisible sequence length support. See ADR-007 and `roadmap.md`'s
"2-Rank CI Blind Spot" section for the four still-open failures this pass
surfaced but did not fix.

**Post-release addition (August 2026, ADR-008 + ADR-009):** 380 → 393.
ADR-008 (4 new tests in `test_tensor_parallel.py`) fixed
`ColumnParallelLinear`'s gather-dimension bug and `_SwiGLUExpert`'s
composition bug. ADR-009 (new file, `tests/test_moe_layer.py`, 14 tests)
fixed three compounding bugs in `DistributedMoELayer`'s dispatch — the most
severe of which (equal-chunk local expert selection under imbalanced
routing) affected every forward pass regardless of parallelism
configuration, not just the distributed cases that surfaced this
investigation. The remaining "2-Rank CI Blind Spot" items, the
`test_pipeline_parallel.py` pair, were fixed on 2026-11-23 (F16) and have run
in push CI since 2026-12-01.

**Current push CI:** see [`docs/status.md`](docs/status.md). The rows above
are the release-by-release history, not the current total.
