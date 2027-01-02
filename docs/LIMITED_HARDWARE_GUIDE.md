# Limited Hardware Development Guide

**Version:** v0.3.4  
**Last updated:** July 2026

> **This is the realistic default.** Most contributors will not have
> constant access to a multi-GPU cluster. This guide explains how to make
> full, productive progress on moe-engine with only a laptop or a single T4.

---

## The 80/20 rule for GPU-limited development

**80–90% of moe-engine can be developed and validated on CPU only.**

The core insight from MOE instructions v2.1: the current bottlenecks are
structural and DX-related, not fundamental GPU-compute problems. Configuration
validation, routing invariants, pipeline scheduling, checkpoint logic,
telemetry, and most distributed logic can all be tested on a single CPU core.

The remaining 10–20% that genuinely requires a GPU:
- Triton kernel compilation and real kernel performance numbers
- CUDA event timing (dispatch_ms, combine_ms)
- End-to-end MFU validation at production batch sizes
- GPU memory profiling

---

## Tier 0: CPU-only development (laptop / CI)

### Setup (one-time, 2 minutes)

```bash
# From the repo root
cd moe-engine/
pip install -e ".[dev]"          # installs PyTorch CPU, Pydantic, pytest, etc.
python scripts/validate_config.py configs/   # verify both configs load cleanly
```

### Daily development loop

```bash
# After any change to pkg/:
make test-cpu                     # wider than CI Tier-0; see docs/testing.md

# After changing configs/:
make validate-config              # Pydantic validation, ~0.3s

# After changing train.py:
make smoke                        # end-to-end smoke run, ~5s

# Before committing:
make lint                         # ruff is required. mypy is continue-on-error in CI and reported errors on the latest push.
make format                       # ruff format auto-fix
```

### What you can fully develop and test on CPU

| Feature | CPU test coverage | Test file |
|---------|:-----------------:|-----------|
| Pydantic MoEConfig system | ✅ 38 tests | `test_config.py` |
| Router invariants (conservation, NaN, bounds) | ✅ 7 tests | `test_kernels.py` |
| Numerical correctness vs fp64 ref | ✅ 31 cases | `test_kernels_numerics.py` |
| TP/PP/SP scheduling logic | ✅ 43 tests | `test_tensor_parallel.py`, `test_pipeline_parallel.py`, `test_sequence_parallel_v03.py` |
| Async checkpointing (NVMe + S3 mock) | ✅ 17 tests | `test_elastic.py`, `test_elastic_v02.py` |
| MFU accounting math | ✅ 21 tests | `test_mfu.py`, `test_mfu_v02.py` |
| Telemetry / JSONL output | ✅ 22 tests | `test_telemetry.py` |
| EP dispatch/combine (ep_size=1 no-op) | ✅ via mock | `test_mock_dist.py` |
| End-to-end training loop | ✅ smoke | `test_smoke_e2e.py` |
| Routing quality metrics | ✅ 12 tests | `test_routing_quality.py` |

### What CPU testing does NOT cover

| Feature | Why GPU is needed |
|---------|------------------|
| Triton kernel compilation | `triton.jit` requires CUDA hardware |
| Real CUDA event timing | `torch.cuda.Event` requires CUDA |
| MFU at production scale | Needs batch size >> 512 to be meaningful |
| EP all-to-all real latency | Real collective latency only on multi-GPU |
| GPU memory profiling | `torch.cuda.memory_stats()` |

For these, use a GPU (Section "Tier 1" below).

---

## Tier 1: Single T4 GPU (Google Colab free tier)

**Cost:** Free on Colab; Modal bills per second (`gpu_runs/ledger.md`).

### When to use

- After any change to `pkg/kernels/moe_router.py`
- After any change to `pkg/distributed/expert_parallel.py`
- After any change to `train.py` that affects the training loop
- Before tagging a release

### Setup

Install from git on the GPU machine:

```bash
git clone https://github.com/Mattral/Composed-Mixture-of-Experts-Engine
cd Composed-Mixture-of-Experts-Engine/moe-engine
pip install -e ".[dev]"
pytest tests/test_kernels.py tests/test_kernels_numerics.py tests/test_gpu_portability.py -m "cpu or gpu" -x
python train.py --config configs/smoke.yaml --smoke
```

These are the kernel-test and smoke steps of the `t4_smoke` stage in
`gpu_runs/modal_app.py`, which runs them on a Modal T4. The June 2026 notebook
`moe-engine/notebooks/moe_engine_v032_T4_validation.ipynb` needs a zip that is
not in the repository, so it cannot be re-run from a checkout.

### What T4 validation covers

- Triton kernel compilation at H ∈ {256, 512, 1024, 2048}, E ∈ {16, 32, 64}, K ∈ {2, 4}
- Token conservation sweep: `violations=0/100` on CUDA
- `router_fwd` and `router_fwd_bwd` throughput at all benchmark configs
- `DistributedMoELayer` forward against a dense baseline at small shapes
  (H ≤ 512; `RESULTS.md`)

These are single-T4 kernel and layer checks. The June notebook also ran Chaos
Scenario B, which is a CPU/Gloo test; the chaos runs were CPU/Gloo, except the
NCCL Chaos A runs on 4× T4 listed in [status.md](status.md).

### Interpreting T4 numbers

T4 peak is 65 TFLOPS FP16 (8.1 TFLOPS FP32; no bf16 tensor cores). MFU will be very low. This is expected — T4 is an inference card, not a training accelerator. The T4 run checks correctness and speed versus the CPU reference path. Against eager PyTorch on the same GPU the Triton kernel is slower (0.20–0.86× across T4, A100 and H100; `RESULTS.md`), so eager PyTorch is the default on GPU. It is not an MFU result.

The H100 SXM5 figures cited as targets (989 TFLOPS BF16, ~40–55% MFU at `H=4096, B=8, S=4096, EP=8`) have not been measured in this repo. See `docs/benchmarks.md`.

---

## Tier 2: 4-GPU local node (if available)

With 4 × RTX 3090 / 4090 or similar:

`configs/default.yaml` asks for H=4096, E=64, dp=8, ep=8; that configuration has not been run at that size.

```bash
torchrun --standalone --nproc_per_node=4 \
  train.py --config configs/default.yaml \
  --max-steps 20 --smoke --profile
```

`--smoke` shrinks the model (4 experts). At `world_size=4`, `train.py` reduces
the layout to dp=1 × ep=4 and logs a warning, so this command exercises EP only.
Set `parallelism` in the config to exercise DP (FSDP2), TP or SP; `train.py`
does not use PP. Not required for most development.

---

## Feature development checklist (limited hardware)

Use this checklist when developing a new feature without cluster access:

**Before coding:**
- [ ] Can this be tested on CPU? (Answer is yes for ~90% of features.)
- [ ] Write the CPU tests first (`tests/test_<feature>.py`, mark `@pytest.mark.cpu`).
- [ ] Add `make test-cpu` to the development loop.

**During development:**
- [ ] Run `make test-cpu` after every meaningful change.
- [ ] Run `make smoke` to confirm the training loop end-to-end.
- [ ] Run `make validate-config` after any config schema changes.

**Before PR / merge:**
- [ ] `make lint && make format`
- [ ] `make test-cpu` passes
- [ ] `make validate-config` passes
- [ ] `make smoke` passes
- [ ] If Triton/GPU paths were modified: run the GPU kernel tests and the smoke test (Tier 1 below).

**After merge (when T4 access is available):**
- [ ] The `t4_smoke` stage of `gpu_runs/modal_app.py` (kernel tests, smoke, router benchmark)
- [ ] Archive `gpu_results.json` to `benchmarks/` if numbers changed
- [ ] Update `RESULTS.md` if GPU numbers changed

---

## Which files are safe to modify without GPU access

**Safe (CPU-testable):**
- `pkg/utils/config.py` — config system (`test_config.py`)
- `pkg/distributed/mesh.py` — topology math (CPU tests)
- `pkg/distributed/pipeline_parallel.py` — 1F1B scheduling (`test_pipeline_parallel.py`)
- `pkg/distributed/data_parallel.py` — FSDP2 wrappers (unit testable at dp=1)
- `pkg/elastic/fault_monitor.py` — checkpointing (`test_elastic.py`, `test_elastic_v02.py`, `test_torn_checkpoint.py`)
- `pkg/telemetry/logger.py` — telemetry (`test_telemetry.py`)
- `pkg/utils/mfu.py` — MFU math (`test_mfu.py`, `test_mfu_v02.py`)
- `pkg/models/moe.py` — model architecture (smoke test)
- `docs/`, `tests/`, `configs/` — all CPU-testable

**Requires T4 validation:**
- `pkg/kernels/moe_router.py` — Triton JIT kernels
- `pkg/distributed/expert_parallel.py` — CUDA stream management
- `train.py` — training loop with GPU path

**Requires multi-GPU cluster:**
- Real EP all-to-all performance data
- MFU at production scale (EP=8, H=4096)
- Chaos Scenario A with >2 ranks

---

## Common pitfalls (and how to avoid them)

**Pitfall: Making Triton changes that only fail on real GPU**

The `K: tl.constexpr` bug (v0.3.1 → v0.3.2) only triggered on real GPU
hardware; the CPU reference path has no such requirement. This type of bug is
caught by the GPU kernel tests (`test_triton_kernels_declare_k_as_constexpr`
also checks it on CPU).

Prevention: whenever modifying `pkg/kernels/moe_router.py`, run the GPU kernel
tests and the smoke test on a GPU (Tier 1 above) before merging.

**Pitfall: Assuming CPU timing = GPU timing**

CPU reference path timing (ms per step) is completely unrelated to GPU timing.
The CPU path uses fp64 and is single-threaded. GPU timing requires real CUDA
events. Never extrapolate GPU performance from CPU benchmarks.

**Pitfall: Forgetting `pytestmark = pytest.mark.cpu`**

Tests without `pytestmark` will still run under `pytest -m cpu` only if they
are not marked with `gpu` or `chaos`. But they will be excluded from
`pytest -m cpu` if they have no marker at all when `--strict-markers` is set.
Always add `pytestmark = pytest.mark.cpu` after imports.

**Pitfall: Testing with `ep_size > 1` in a single process**

Real `ep_size > 1` requires `dist.init_process_group`. On CPU, the Gloo tests
in `test_differential.py` run ep=2, 4 and 8 across processes; see that file for
the harness. For single-process multi-rank simulation,
use `MockDistEnv` from `tests/mock_dist.py` (examples in `tests/test_mock_dist.py`),
or use `ep_size=1` (the no-op path).
