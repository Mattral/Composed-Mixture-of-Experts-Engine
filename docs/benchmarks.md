# Benchmarks Guide

**Version:** v0.3.4  
**Last updated:** July 2026

This document explains how to measure performance using moe-engine's built-in
tooling, what each metric means, and how to interpret results correctly.
For the actual measured numbers, see `moe-engine/benchmarks/BENCHMARKS.md`
(per-config tables) and `RESULTS.md` (summary with context).

---

## Benchmark Tooling

### `benchmarks/run_benchmark.py` — Reproducible micro-benchmark suite

Measures router forward/backward throughput, full MoE layer latency versus a
dense baseline, and the token conservation sweep across a range of
configurations. Runs on CPU with no GPU required, or on a real GPU with `--cuda`.

```bash
# CPU sweep (reproducible on any machine, no GPU needed)
cd moe-engine/
python benchmarks/run_benchmark.py \
    --json benchmarks/cpu_results.json \
    --csv  benchmarks/cpu_results.csv

# GPU sweep (requires CUDA + Triton, e.g. T4 or H100)
python benchmarks/run_benchmark.py \
    --cuda \
    --json benchmarks/gpu_results.json \
    --csv  benchmarks/gpu_results.csv

# Parse results programmatically
python -c "
import json
for r in json.load(open('benchmarks/gpu_results.json')):
    status = 'PASS' if r['passed'] else 'FAIL'
    print(f\"{status} {r['name']:28s} device={r['device']}  \"\
          f\"{r['batch_ms_mean']:7.3f}±{r['batch_ms_std']:.3f}ms  \"\
          f\"{r['tokens_per_sec']/1e6:.3f}M tok/s\")
"
```

**What each run does:**

1. **Warmup** — 3 iterations discarded to keep JIT compilation (`triton.jit`)
   out of the measured time.
2. **Measurement** — 20 timed iterations using `time.perf_counter()`, with
   `torch.cuda.synchronize()` after each iteration on GPU.
3. **Statistics** — mean and standard deviation of per-iteration latency.
4. **Throughput** — `N / batch_ms_mean × 1000` tokens/sec derived from mean.
5. **MFU estimate** — rough fraction of H100 SXM5 peak (989 TFLOPS BF16).
   Low values are expected on CPU and on T4 (which is not the target hardware).
6. **Correctness** — token conservation asserted for the sweep test
   (`violations=0/100`).

### Training loop profiling with `--profile`

The `--profile` flag in `train.py` records per-step telemetry and writes a
structured JSON to `benchmarks/` on exit.

```bash
# Single-process CPU smoke run with profiling
python train.py --config configs/smoke.yaml --smoke --profile
# → writes benchmarks/run_<unix_ts>_rank0.json

# Multi-GPU run (4 ranks, local node) with profiling.
# configs/default.yaml is a production-scale shape (H=4096, E=64, dp=8, ep=8) and has not been run.
torchrun --standalone --nproc_per_node=4 \
  train.py --config configs/default.yaml --max-steps 100 --profile
# → rank 0 writes benchmarks/run_<unix_ts>_rank0.json
```

The profile JSON has this shape. The values below are illustrative, not
measured:

```json
{
  "config": { "hidden_dim": 4096, "num_experts": 64, "top_k": 2, "dp": 4, "ep": 2 },
  "steps": 100,
  "mfu_mean": 0.43,
  "mfu_p50": 0.44,
  "step_ms_mean": 412.3,
  "tokens_per_sec_mean": 79847,
  "per_step": [
    {
      "step": 5,
      "step_ms": 414.2,
      "mfu": 0.432,
      "tokens_per_sec": 79203,
      "loss": 4.821,
      "dispatch_ms": 0.38,
      "combine_ms": 0.41,
      "load_imbalance": 1.12
    }
  ]
}
```

### CLI shortcut

```bash
# Via the moe command (editable install from a checkout)
moe benchmark --cuda --json benchmarks/gpu_results.json

# Validate config before benchmarking
moe validate configs/default.yaml
```

---

## Metrics Reference

### MFU (Model FLOPs Utilization)

MFU is the fraction of the hardware's theoretical peak FLOP rate that the
training loop actually achieves, end-to-end including all communication and
memory overhead.

```
MFU = achieved_TFLOPS / (world_size × hardware_peak_TFLOPS)

achieved_TFLOPS = total_flops_per_step / step_time_s / 1e12
```

For a MoE model with sparse activation, FLOPs per step are split into:

```
flops_dense  = 2 × batch_tokens × P_dense
             = 2 × (B × S) × (attention + embedding + lm_head params)

flops_sparse = 2 × batch_tokens × (K / E) × P_expert
             = 2 × (B × S) × (top_k / num_experts) × expert_ffn_params
```

The `K/E` factor is essential. Because only `K` of `E` experts activate per
token, the effective FLOPs are a fraction `K/E` of what a dense model would
compute. Omitting this factor produces MFU numbers that are too high that
do not reflect actual hardware utilisation.

Current limit: `train.py` uses `compute_moe_flops` (below), which adds
attention FLOPs (`4H² + 4HS` per layer) although `ToyMoEModel` has no
attention, so the MFU `train.py` reports counts FLOPs the model does not run.
No MFU result is claimed in this repo.

When activation recompute (`torch.utils.checkpoint`) is enabled, multiply the
total FLOPs by 1.5× (3× forward instead of 2× — two forwards and one backward
with each at 1× FLOPs).

```python
# Implemented in pkg/utils/mfu.py
from pkg.utils.mfu import compute_moe_flops, MFUAccountant

flops_per_token = compute_moe_flops(
    hidden_dim=4096, num_layers=32, ffn_dim=14336,
    num_experts=64,  top_k=2,      seq_length=4096,
    batch_tokens=1,  vocab_size=128256,
)

accountant = MFUAccountant(peak_tflops=989.0, mfu_target=0.55)
accountant.start_step()
# ... training step ...
result = accountant.end_step(tokens=batch_size * seq_length)
print(f"MFU: {result.mfu:.1%}  tokens/sec: {result.tokens_per_sec:,.0f}")
```

**Hardware peak TFLOPS reference** — set `telemetry.hardware_peak_tflops` in
your config to the correct value:

| GPU | BF16 TFLOPS | FP8 TFLOPS | Notes |
|-----|------------:|------------|-------|
| H100 SXM5 | 989 | 1,979 | Dense tensor-core peak |
| H100 PCIe | 756 | 1,513 | |
| H100 NVL  | 835 | 1,671 | |
| A100 SXM4 80GB | 312 | — | No FP8 |
| A100 PCIe 80GB | 312 | — | |
| RTX 4090  | 165 | 330 | |
| **T4**    | **65** | — | Used for v0.3.2 validation |

The T4 MFU numbers in the validation run are very low because T4 is a
mid-tier inference card, not a training accelerator. They are not comparable
to H100 or A100 numbers. T4 was used only to confirm the Triton kernel
compiles and runs correctly.

---

### Routing quality metrics

**`expert_load_imbalance = max(dispatch_cnt) / mean(dispatch_cnt)`**

Measures how unevenly tokens are distributed across experts. A value of 1.0
means perfect balance; every expert receives exactly `N×K / E` tokens. Values
above 1.0 indicate that some experts are processing more tokens than average.

Interpretation at `N=2048, E=64, K=2` (64 tokens per expert when balanced):

| Value | Meaning | Action |
|-------|---------|--------|
| 1.0–1.2 | Normal random variation | None needed |
| 1.2–1.5 | Mild imbalance | Monitor; add z-loss if sustained |
| 1.5–2.0 | Significant imbalance | Add `z_loss_weight ≥ 1e-3` to loss |
| > 2.0 | Routing collapse | Strong z-loss; check gate weight init |

**`router_z_loss = mean(log(Σ_e exp(logit_e))²)`**

The auxiliary regularisation loss from Switch Transformer. It penalises large
gate logit magnitudes, which correlates with concentrated (imbalanced) routing.
Small logits → nearly-uniform softmax → more balanced expert assignment.

`train.py` adds the tensor z-loss and the Switch load-balancing loss from every
MoE layer to the training loss when their weights are > 0
(`training.z_loss_weight`, default 0.0; `training.load_balance_weight`,
default 0.01; `collect_aux_losses` in `pkg/distributed/moe_layer.py`, called by `train.py`, ADR-011). The
`routing.router_z_loss` value in telemetry is a logged float for monitoring.

---

### Collective latency

**`all_to_all_dispatch_ms`** and **`all_to_all_combine_ms`**

Measured with real CUDA events on the dedicated EP CUDA stream
(`_CommStream`, a high-priority singleton per device). The start event is
recorded immediately before `dist.all_to_all_single` and the stop event
immediately after. Values reflect only the collective duration.

At `ep_size=1` both are always 0.0 ms (no collective issued). No multi-GPU
latency values are recorded here.

**`expert_compute_ms`** (v0.3)

Wall-clock time of all local expert FFN compute for one step, measured with
`time.perf_counter()` after the dispatch all-to-all completes and before the
combine begins. At `ep_size=1`, this is the dominant cost in the MoE layer.

**`comm_compute_overlap_ratio = dispatch_ms / expert_compute_ms`** (v0.3)

A ratio of two latencies. Despite its name it does not measure overlap: the
dispatch finishes before expert compute starts, and a profiler trace (2× L4,
ep=2, one run) shows no comm/compute overlap. A value above 1.0 means the
dispatch takes longer than the expert compute.

**How the stream is used:** the all-to-alls run on `_CommStream`, a dedicated
high-priority stream. The current stream waits for each collective, and the
host waits on its completion event, before expert compute or the combine
uses the result. Communication and compute are therefore serialized. Chunked
comm/compute pipelining is not implemented.

**Targets (not measured)** — H100 SXM5, EP=8, NVLink. This section and the
"What good looks like" table below are targets; none has been measured here.

| Metric | Target |
|--------|--------|
| dispatch_ms | < 0.6 ms |
| combine_ms | < 0.6 ms |
| expert_compute_ms | 1.0–3.0 ms (depends on E, F, batch) |

If `dispatch_ms > 2 ms` at EP=8, investigate:
- NVLink vs PCIe topology (`nvidia-smi topo -m`)
- NCCL algorithm (`export NCCL_ALGO=RING` may help on ring topologies)
- Packet size alignment (tensor size should be a multiple of 128 bytes)
- NCCL debug logs (`export NCCL_DEBUG=INFO`)

---

### Throughput

**`tokens_per_sec = batch_tokens / step_time_s`**

where `batch_tokens = micro_batch_size × sequence_length × gradient_accumulation_steps`.

No `train.py` throughput has been measured on GPU here.

---

## How to Benchmark Correctly

### 1. Always warm up before measuring

The first 5–15 training steps include:
- Triton kernel JIT compilation (`triton.jit` caches after first call)
- Optimizer state allocation (first `optimizer.step()`)
- NCCL algorithm selection (first collective call)

All of these inflate step time significantly. `MFUAccountant` uses a sliding
window (default 50 steps) so early noisy steps are naturally de-weighted. For
one-shot benchmarks, discard at least 5 iterations.

### 2. Use stable, large batch sizes

MFU scales with batch size up to the point where the GPU is compute-bound.
At small batch sizes (B < 4 for a large model), the GPU is memory-bandwidth-bound
and communication overhead dominates. Compare MFU numbers only at the same
`tokens_per_step` across configurations.

Practical rule: at `H=4096, F=14336`, a batch of at least 512 tokens per GPU is
needed to hide memory-bandwidth overhead and achieve meaningful MFU.

### 3. Record configuration alongside every number

Every benchmark result must be paired with its full configuration. Without
this, numbers are not reproducible. Required fields:

```
world_size, dp, ep, tp, pp
hidden_dim, ffn_dim, num_experts, top_k, dtype
sequence_length, micro_batch_size, gradient_accumulation_steps
GPU model, GPU count, interconnect (NVLink / InfiniBand / PCIe)
torch version, CUDA version, Triton version
```

The `--profile` flag captures most of this automatically in the JSON output.
`python scripts/cli.py info` prints the software versions.

### 4. Run for at least 100 steps after warmup

Step-to-step variance from OS scheduler jitter, NCCL algorithm variation, and
garbage collection is typically 5–15%. Averages over ≥ 100 steps are stable
to within 2%.

### 5. Compare relative, not absolute

CPU reference path MFU is always near 0% (no CUDA hardware). GPU MFU should
be compared between configurations on the same hardware, or against published
numbers on the same GPU model. T4 MFU numbers are not comparable to H100 MFU
numbers — the T4's 65 TFLOPS FP16 peak is about 15× lower than the H100's BF16 peak.

### 6. Token conservation is a correctness check, not a performance metric

`violations=0/100` confirms that the routing dispatch logic is correct: every
input token is dispatched exactly `K` times and no tokens are lost or
duplicated. Run this check any time you modify `pkg/kernels/moe_router.py` or
`pkg/distributed/expert_parallel.py`.

---

## Interpreting Telemetry Output

### Step record structure (v0.3 full envelope)

Illustrative values; they are not measurements.

```jsonc
{
  "step": 42,
  "loss": 4.217,
  "mfu": 0.431,
  "tokens_per_sec": 79203,
  "wall_clock_ms": 412.3,

  "kernel": {
    "sram_bytes_per_block": 49152,    // 48 KiB Triton tile
    "achieved_bw_gbps": 312.4,        // HBM bandwidth used by router kernel
    "tokens_per_expert_mean": 64.0,   // N*K/E
    "tokens_per_expert_std": 8.3,     // std dev across experts this step
    "used_triton": true               // false = fp64 CPU fallback
  },

  "collective": {
    "all_to_all_dispatch_ms": 0.38,
    "all_to_all_combine_ms":  0.41,
    "expert_compute_ms":      1.24,
    "comm_compute_overlap_ratio": 0.31  // dispatch_ms / expert_compute_ms
  },

  "routing": {
    "expert_load_imbalance": 1.08,
    "router_z_loss": 2.87
  },

  "memory": {
    "peak_allocated_gb": 42.1,
    "peak_reserved_gb": 44.0
  },

  "infra": {
    "async_ckpt_commit_ms": 0.0,
    "active_nodes": 8,
    "ep_world_size": 8,
    "lr": 0.0003
  },

  "rank": 0,
  "ts": 1748901234.56
}
```

### What "good" looks like on a single H100 node (8 GPUs, NVLink) — targets (not measured)

Target configuration: `H=4096, E=64, K=2, F=14336, B=8, S=4096, EP=8, TP=1, DP=1`.

| Metric | Target | Below target → |
|--------|--------|----------------|
| MFU | 40–55% | Batch too small / comm-bound |
| tokens_per_sec | 60K–100K | Batch or sequence length too short |
| dispatch_ms | < 0.8 ms | PCIe instead of NVLink |
| combine_ms | < 0.8 ms | PCIe instead of NVLink |
| expert_load_imbalance | < 1.3 | Routing collapse; add z-loss |
| peak_allocated_gb | < 70 GB | OOM → reduce B or S |
| async_ckpt_commit_ms | < 100 ms | NVMe saturation; reduce async_workers |

### Common low-MFU diagnoses

| Symptom | Likely root cause | Fix |
|---------|------------------|-----|
| MFU < 20% with GPU | Batch too small (< 256 tokens/GPU) | Increase B or S |
| MFU < 20% with GPU | Communication-bound (dispatch_ms >> compute) | Reduce EP, check NVLink |
| dispatch_ms > 2 ms at EP=8 | PCIe instead of NVLink | Use NVLink nodes |
| overlap_ratio > 1.0 | Dispatch longer than compute | Reduce EP or increase batch |
| expert_load_imbalance > 1.5 | Routing collapse | `z_loss_weight = 1e-3` |
| step_ms highly variable | GC pressure | `optimizer.zero_grad(set_to_none=True)` |
| peak_allocated_gb ≫ expected | Grad buffers not freed | `zero_grad(set_to_none=True)` |
| `used_triton: false` | Triton not installed or CUDA unavailable | `pip install triton` |
| NaN in loss after step 1 | Router logit overflow | Check gate weight init |

---

## Four-Tier Benchmark Strategy

Matching the four-tier test model from `docs/testing.md`:

| Tier | Hardware | Benchmark command | What it measures |
|------|----------|-------------------|-----------------|
| **0 CPU** | Any machine | `python benchmarks/run_benchmark.py` | Router correctness + CPU throughput baseline |
| **1 GPU** | T4 / RTX 4090 | `python benchmarks/run_benchmark.py --cuda` | Triton kernel correctness + GPU throughput |
| **2 Multi-GPU** | 4–8 × H100 | `torchrun ... train.py --profile` | EP collective latency, TP bandwidth, PP scheduling |
| **3 Cluster** | 64+ × H100 | Full training run with telemetry | MFU at scale, chaos resilience, ckpt throughput |

**Most development happens at Tier 0 and Tier 1.** The token conservation
sweep, numerical correctness tests, and CPU throughput baselines are all
deterministic and fast. Real GPU throughput numbers require at least Tier 1.

---

## T4 GPU Validation Results (June 2026)

The June 2026 T4 run was a single-T4 check of the Triton kernel at the four
router shapes below. These numbers are in `moe-engine/benchmarks/BENCHMARKS.md`.

80.1× versus the CPU reference path at N=4096, H=2048, E=64, K=4 on the T4 host. It is not a kernel speedup: on a T4 in December 2026, eager PyTorch on the same GPU was faster than the Triton kernel at every shape (`RESULTS.md`, "Router Kernel — GPU baseline"). The CPU baseline in this table is 0.056 M tok/s, which differs from the A100 table's 0.183 M tok/s.

| Config | CPU (M tok/s) | T4 (M tok/s) | Speedup |
|--------|:---:|:---:|:---:|
| N=512, H=256, E=16, K=2 | 0.747 | 2.141 | 2.9× |
| N=1024, H=512, E=32, K=2 | 0.421 | 3.644 | 8.7× |
| N=2048, H=1024, E=64, K=2 | 0.236 | 4.832 | 20.4× |
| N=4096, H=2048, E=64, K=4 | 0.056 | 4.454 | 80.1× |

These numbers are from a single T4 card (65 TFLOPS FP16 peak). On one H100 (December 2026, `gpu_runs/results/h100_router-9eb9d14.json`) the Triton kernel reached 0.61×, 0.53×, 0.52× and 0.44× of eager PyTorch's fp32 throughput at these four shapes (`RESULTS.md`, "Router Kernel — GPU baseline (H100)").

The June 2026 T4 notebook cannot be re-run from a checkout (it needs a zip that
is not in the repository). The router benchmark with a GPU baseline runs in the
`t4_smoke` stage of `gpu_runs/modal_app.py` (see `gpu_runs/README.md`).

---

## Adding Real Benchmark Results

If you run a benchmark on real hardware, contribute the results to
`moe-engine/benchmarks/BENCHMARKS.md` with:

1. **Hardware:** GPU model, count, interconnect (NVLink / InfiniBand / PCIe)
2. **Software:** PyTorch version, CUDA version, Triton version, Python version
3. **Config:** exact YAML file or diff from `configs/default.yaml`
4. **Command:** exact command line used to launch
5. **Results:** MFU mean/p50, tokens_per_sec, dispatch_ms, load_imbalance
6. **Caveats:** numa binding, CPU affinity, any non-default environment settings

All GPU numbers in `BENCHMARKS.md` currently come from the T4 validation run.
Single-GPU A100 router cells in `RESULTS.md` are the rounded `tokens_per_sec` values from `moe-engine/benchmarks/gpu_results_a100.json` (forward 56.0× at N=4096, CPU 0.183 M tok/s; forward+backward 38.4×). Multi-GPU runs (NCCL, one node, 2, 4 and 8 GPUs) are correctness and recovery runs with no
throughput numbers ([status.md](status.md)); no multi-node run.
