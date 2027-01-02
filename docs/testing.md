# Testing Guide

**Version:** v0.3.4  
**Last updated:** 2026-12-01

---

## Philosophy

Tests are written for reality: most contributors do not have constant access
to a multi-GPU cluster. The Tier-0 job finishes in about 10 seconds on CPU.
The multi-process and differential jobs also run on every push and take
about 1 and 8 minutes. GPU and chaos jobs are manual. Current counts per job:
[`docs/status.md`](status.md).

The four-tier model matches the four-tier benchmark strategy in `docs/benchmarks.md`.

---

## Four-Tier Test Model

| Tier | Hardware | Command | Time | When to run |
|------|----------|---------|------|-------------|
| **0 — CPU** | Any machine | `make test-cpu` | ~60s | Every commit |
| **1 — GPU** | T4 / RTX 4090 | `make test-gpu` | ~5 min | Daily on GPU machines |
| **2 — Multi-process** | 2–4 processes, CPU/Gloo | see Tier 2 below | ~1 min + ~8 min | Every commit (push CI) |
| **3 — Chaos** | 2–4 ranks on one machine (CPU/Gloo; NCCL Chaos A ran on 4× T4) | `make chaos-a` / `make chaos-b` | ~5 min | Manual (`workflow_dispatch`) |

### Tier 0: CPU-only (must pass on every commit)

```bash
# CI Tier-0 job. `make test-cpu` is wider: it does not ignore the four
# differential files.
pytest tests/ \
  --ignore=tests/test_chaos.py \
  --ignore=tests/test_smoke_e2e.py \
  --ignore=tests/test_differential.py \
  --ignore=tests/test_comm_ops.py \
  --ignore=tests/test_grad_sync.py \
  --ignore=tests/test_train_step.py \
  -m cpu \
  -k "not (2rank or multiprocess or distributed_invariants)" \
  -q
```

### Tier 1: GPU (Triton kernel, real CUDA)

```bash
make test-gpu

# Equivalent
pytest tests/test_kernels.py tests/test_kernels_numerics.py -m gpu -v

# Key tests:
# test_kernels.py::test_triton_kernels_declare_k_as_constexpr
# test_kernels_numerics.py (31 cases: forward, backward, determinism, edge cases)
```

### Tier 2: Multi-process (CPU, Gloo)

Two push CI jobs run real multi-process tests with `GLOO_SOCKET_IFNAME=lo`:

- `test-multiprocess` runs the tests the Tier-0 name filter deselects
  (`2rank`, `multiprocess`, `distributed_invariants`): 2-rank TP, SP and EP
  layer tests, the 2-process invariants, and pipeline parallelism at 2 and 3
  stages and at dp=2 × pp=2, compared with a dense reference.
- `test-differential` runs `test_differential.py`, `test_comm_ops.py`,
  `test_grad_sync.py` and `test_train_step.py`: EP, TP, SP and FSDP2 layouts
  at 2 and 4 processes against a dense single-device reference.

```bash
# test-multiprocess: Tier-0's files and marker, name filter inverted
GLOO_SOCKET_IFNAME=lo pytest tests/ -m cpu \
  -k "2rank or multiprocess or distributed_invariants" \
  --ignore=tests/test_chaos.py --ignore=tests/test_smoke_e2e.py \
  --ignore=tests/test_differential.py --ignore=tests/test_comm_ops.py \
  --ignore=tests/test_grad_sync.py --ignore=tests/test_train_step.py

# test-differential
GLOO_SOCKET_IFNAME=lo pytest tests/test_differential.py tests/test_comm_ops.py \
  tests/test_grad_sync.py tests/test_train_step.py
```

Linux only (GitHub ubuntu-22.04, WSL Ubuntu). ADR-010 reported that the old
pipeline tests hung on Windows; they have not been run on Windows since the
F16 fix.

### Tier 3: Chaos (fault injection)

```bash
# Scenario B: storage stall (10s I/O delay). Recorded 10/10 in RESULTS.md.
# The Chaos CI job is workflow_dispatch only; its runs are listed in docs/status.md.
make chaos-b

# Scenario A: node kill + recovery; results and limits: docs/status.md#chaos-scenario-a
make chaos-a
```

---

## Test File Reference

| File | Tier | Tests | What it covers |
|------|------|------:|----------------|
| `test_config.py` | 0 | 38 | Full `MoEConfig` Pydantic system, incl. `large_scale.yaml`. Included in the Tier-0 passed count. |
| `test_router.py` | 0 | 39 | `MoERouterInterface` |
| `test_router_losses.py` | 0 | 7 | Aux router losses |
| `test_registry.py` | 0 | 20 | Model registry and factory |
| `test_capacity_dropping.py` | 0 | 35 | Expert capacity dropping |
| `test_mock_dist.py` | 0 | 17 | Mocked collective backend |
| `test_properties.py` | 0 | 9 | Hypothesis property tests |
| `test_kernels.py` | 0/1 | 11 | Router invariants (conservation, NaN, bounds, constexpr) |
| `test_kernels_numerics.py` | 0/1 | 31 | `atol=rtol=1e-5` vs fp64 ref; 30 `(H,E,K)` configs |
| `test_routing_quality.py` | 0 | 16 | Load imbalance, z-loss; stochastic seed sweep |
| `test_tensor_parallel.py` | 0/2 | 25 | Column/Row parallel at tp=1 incl. gather_output modes (ADR-008); 2-rank checks |
| `test_pipeline_parallel.py` | 0/2 | 30 | 1F1B scheduling (25, Tier-0); 2- and 3-stage and dp=2 × pp=2 `mp.spawn` activation flow and gradients vs dense (5, `test-multiprocess`) |
| `test_sequence_parallel_v03.py` | 0/2 | 26 | SP scatter/gather incl. non-divisible-length padding; fused `next_weight` path (ADR-007) |
| `test_distributed.py` | 0 | 5 | `DistributedMoELayer` expert-to-rank mapping |
| `test_distributed_invariants.py` | 2 | 2 | Token conservation + backward NaN (4-process Gloo) — ✅ ADR-009 |
| `test_moe_layer.py` | 0/2 | 18 | DistributedMoELayer per-token correctness (ADR-009) |
| `test_elastic.py` | 0 | 7 | Async checkpointing core (NVMe + S3 mock) |
| `test_elastic_v02.py` | 0 | 30 | Checkpoint retention and resume; the experimental reshard plan, which nothing applies |
| `test_false_recovery.py` | 2 | 1 | `train.py` on 2 Gloo ranks never sends a healthy job into recovery |
| `test_mfu.py` | 0 | 6 | MFU formula correctness |
| `test_mfu_v02.py` | 0 | 17 | `MFUAccountant` streaming tracker |
| `test_telemetry.py` | 0 | 28 | `StructuredLogger` JSONL output; overlap ratio field |
| `test_smoke_e2e.py` | 0 | 3 | End-to-end smoke: config → topology → model → step. Ignored by the Tier-0 job. |
| `test_gpu_portability.py` | 0/1 | 22 | ADR-005's three A100 fixes + ADR-006's device-coercion correction; CPU logic/source tests, 2 hardware-gated `gpu`-tier tests |
| `test_differential.py` | differential | 215 | Multi-process EP/TP/SP vs a dense reference |
| `test_comm_ops.py` | differential | 9 | Collective forward and VJP checks |
| `test_grad_sync.py` | differential | 15 | Gradient sync checks |
| `test_train_step.py` | differential | 4 | Train-step checks vs a dense reference |
| `test_chaos.py` | 3 | 3 | Scenario A (node kill) + Scenario B (storage stall). Manual CI job. |

Counts are `pytest --collect-only` items, including parametrized cases. Summing this table is not a passing total; per-job results are in [`docs/status.md`](status.md).

Full collection and per-job counts: [`docs/status.md`](status.md).

---

## pytest Markers

All markers are registered in `pyproject.toml` under `[tool.pytest.ini_options]`.
`--strict-markers` is set, so unregistered markers are errors.

```toml
markers = [
    "cpu: tests that run on CPU only — the Tier-0 fast suite (pytest -m cpu)",
    "gpu: tests that require a CUDA-capable GPU (pytest -m gpu)",
    "chaos: fault-injection tests; opt-in (pytest -m chaos)",
]
```

Usage:

```bash
pytest tests/ -m cpu          # marker only; not the Tier-0 job command
pytest tests/ -m gpu          # requires CUDA + Triton
pytest tests/ -m chaos        # requires torchrun + Gloo
pytest tests/ -m "cpu or gpu" # both tiers
pytest tests/ -m "not chaos"  # everything except chaos
```

Every test file that runs on CPU has:
```python
pytestmark = pytest.mark.cpu
```
at module level, placed after all imports using `ast.end_lineno` detection to
avoid splitting multi-line `from X import (...)` blocks.

---

## Running Specific Tests

```bash
# Config system only (38 tests, ~0.3s)
pytest tests/test_config.py -v

# Router correctness (11 collected items)
pytest tests/test_kernels.py -v

# Full numerics sweep (31 collected items)
pytest tests/test_kernels_numerics.py -v

# Pipeline scheduling (27 collected items, including 2-rank)
pytest tests/test_pipeline_parallel.py -v

# Elastic/checkpointing (37 collected items)
pytest tests/test_elastic.py tests/test_elastic_v02.py -v

# Telemetry (28 collected items)
pytest tests/test_telemetry.py -v

# Single test by name
pytest tests/test_config.py::TestEnvOverrides::test_hidden_dim_override -v
```

---

## Known Flaky Tests

### `test_routing_quality.py::test_uniform_init_lower_imbalance[2]`

Stochastic test that fails at seed=2. The seed generates an adversarial token
distribution where uniform initialisation produces a locally higher imbalance
than the random baseline. This is a pre-existing issue in the original
codebase and is present in the original repo's CI. It does not reflect a bug
in the refactored code.

Status: **non-blocking**. Marked `xfail(strict=False)` with the mechanism
documented inline; it is one of the 2 xfailed in the Tier-0 summary, not one of the passed, when counting
stable tests. The other is `test_bf16_config_keeps_float32_master_weights` in
`test_supported_dtype.py`, a strict expected failure that records that bf16
configs have no float32 master weights yet. Tracked as a known issue.

### Multi-process tests (`2rank`, `multiprocess`, `distributed_invariants`)

These require `localhost` IPv6 or IPv4 loopback networking. In some container
environments (Docker with restricted networking), they fail with:
`errno: 97 - Address family not supported`.

Fix: `export GLOO_SOCKET_IFNAME=lo` before running.

### Chaos Scenario A

Scenario A results and their limits are in [status.md](status.md#chaos-scenario-a). This job is `workflow_dispatch` only and does not run on push CI.

---

## conftest.py Fixtures

Defined in `tests/conftest.py`:

| Fixture | Scope | Purpose |
|---------|-------|---------|
| `free_port` | function | Ephemeral TCP port for distributed init |
| `free_port_pair` | function | Two distinct ports (for dual-PG tests) |
| `_destroy_dist_after_test` | function, autouse | Clean up `dist.init_process_group` after every test |
| `work_dir` | function | Isolated `tmp_path/work` directory |

The `_destroy_dist_after_test` autouse fixture prevents distributed state
leaking between tests when a test fails before calling `dist.destroy_process_group`.

---

## Adding New Tests

### Required pattern for CPU tests

```python
import pytest
pytestmark = pytest.mark.cpu          # module-level; must be after all imports

def test_my_feature():
    from pkg.distributed.mesh import build_topology
    topo = build_topology(dp_size=1, ep_size=1)
    # ... assert something
```

### Required pattern for GPU tests

```python
import pytest
import torch

pytestmark = pytest.mark.cpu          # still mark as cpu for the easy path

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="requires CUDA")
def test_triton_kernel_on_real_gpu():
    from pkg.kernels.moe_router import MoERouter
    router = MoERouter(hidden_dim=256, num_experts=8, top_k=2).cuda()
    # ...
```

### Required pattern for 2-rank tests

```python
import torch.multiprocessing as mp
import pytest

pytestmark = pytest.mark.cpu

def _worker(rank, world_size, port, result_queue):
    import torch.distributed as dist
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank, world_size=world_size,
    )
    # ... run test logic ...
    result_queue.put(("ok", rank))
    dist.destroy_process_group()

def test_my_2rank_thing(free_port):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 2, free_port, q)) for r in range(2)]
    for p in procs: p.start()
    for p in procs: p.join(timeout=30)
    results = [q.get_nowait() for _ in range(2)]
    assert all(r[0] == "ok" for r in results)
```

---

## CI Configuration

The `.github/workflows/ci.yml` runs:

- On every push and PR: `lint`, `test-cpu` (Tier-0), `test-multiprocess`,
  `test-differential`, `test-config`, `benchmark`.
- `workflow_dispatch` only: `docker` and `test-gpu` (needs a self-hosted CUDA
  runner), with no recorded run; `chaos-b`, which ran once (run 46799754494);
  and `chaos-a` (input `run_chaos_a`). Chaos A results:
  [status.md](status.md#chaos-scenario-a).

See `.github/workflows/ci.yml` for the full pipeline.
