# Status and evidence

This page is the one place for test counts and per-component evidence. Other
docs link here instead of repeating numbers. The counts block and the figure
are generated from [`docs/evidence/evidence.json`](evidence/evidence.json) by
[`docs/figures/make_figures.py`](figures/make_figures.py); CI fails if they
are out of date.

![Evidence matrix](figures/evidence_matrix.svg)

## Test counts

<!-- BEGIN GENERATED: counts (docs/figures/make_figures.py) -->

Counted on push CI run `46579298002` at commit `a95e983` (GitHub ubuntu-22.04, Python 3.11, torch 2.14.1+cpu, Gloo). Full collection: 688 items in 28 test files.

| CI job | Selection | Result |
|---|---|---|
| `test-cpu (Tier-0)` | cpu-marked, single process | 417 passed, 3 skipped, 18 deselected, 1 xfailed |
| `test-multiprocess` | the 18 Tier-0 deselects | 18 passed |
| `test-differential` | 4 differential files | 243 passed |
| `test-config` | test_config.py (also in Tier-0) | 38 passed |
| `benchmark` | CPU sweep + conservation | 15 entries, violations=0/100 |

<!-- END GENERATED: counts -->

The Tier-0 skips are the Triton GPU path and two CUDA-only tests in
`test_gpu_portability.py`. The xfail is seed 2 in `test_routing_quality.py`.

## Per-component evidence

"Push CI" means the `test-cpu`, `test-multiprocess`, `test-differential`,
`test-config` and `benchmark` jobs in
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml). The `docker`,
`test-gpu` and `chaos-b` jobs are `workflow_dispatch` only and have no
recorded run.

| Component | Status | Evidence | Scope and notes |
|---|---|---|---|
| Triton router, forward and backward | ✅ | Push CI (CPU reference path); T4 and A100 notebooks (Triton path) | 31 cases vs an fp64 reference in `test_kernels_numerics.py`. GPU numbers: [`RESULTS.md`](../RESULTS.md) |
| Token conservation | ✅ | Push CI: `benchmark`, `test_router.py`, `test_kernels.py`, `test_distributed_invariants.py` | `sum(dispatch_cnt) == N×K` every forward, single and 2-process |
| Router auxiliary losses | ✅ | Push CI: `test_router_losses.py`, differential `aux-*` layouts | z-loss and Switch load-balancing loss from every layer (ADR-011) |
| EP all-to-all | ✅ CPU/Gloo | Push CI: `test_differential.py`, `test_comm_ops.py`, `test_moe_layer.py` | ep=2 and ep=4, including `E % ep_size != 0` |
| CUDA-stream compute/comm overlap | ❌ | None | Code in `expert_parallel.py`; no test or GPU run with ep > 1 |
| DP via FSDP2 | ✅ CPU/Gloo | Push CI: `test_differential.py`, `test_grad_sync.py` | dp=2; experts sharded over DP (ADR-011); pinned torch 2.14.1 |
| TP | ✅ CPU/Gloo | Push CI: `test_differential.py`, `test_train_step.py`, `*_2rank` in `test_tensor_parallel.py` | tp=2 (ADR-008, ADR-010) |
| SP | ✅ CPU/Gloo | Push CI: `test_differential.py`, `*_2rank` in `test_sequence_parallel_v03.py` | sp=2, non-divisible lengths, fused `next_weight` path (ADR-007) |
| Global-mean objective, grad clipping | ✅ CPU/Gloo | Push CI: `test_layout_*`, `clip-*`, `test_train_step.py` | 7 layouts (ADR-011) |
| Capacity dropping | ✅ | Push CI: `test_capacity_dropping.py`, EP capacity cases | Per expert across slots, before dispatch (ADR-011) |
| PP scheduling | ✅ | Push CI: 25 single-process cases in `test_pipeline_parallel.py` | 1F1B warmup, steady state, cooldown |
| PP across processes | ✅ CPU/Gloo | Push CI: 5 `test_pp_multiprocess_*` tests | 2 and 3 stages, and dp=2 × pp=2; outputs and every stage gradient vs a dense reference. Not combined with EP/TP or `train.py` |
| MFU accounting | ✅ | Push CI: `test_mfu.py`, `test_mfu_v02.py` | MoE-sparse formula |
| `MoEConfig` | ✅ | Push CI: `test_config.py` | Field-level validation errors |
| Checkpointing | ✅ CPU | Push CI: `test_elastic*.py`. Manual: `test_smoke_e2e.py` | Local and `file://` tiers in CI; S3 tier only under moto, manual |
| Elastic recovery | ✅ unit level | Push CI: `test_elastic*.py` | Evict, reshard, reload. SIGKILL path is Chaos A |
| Telemetry | ✅ | Push CI: `test_telemetry.py` | JSONL; TensorBoard, Prometheus, WandB sinks (WandB mocked) |
| `train.py` loop | ✅ CPU, 1 rank | Manual: `test_smoke_e2e.py`, `moe train --smoke` | No CI job runs it |
| `moe` CLI | ✅ | Push CI: `test-cpu` runs `moe --help`, `moe info`, `moe validate` | Editable install from a checkout only |
| Docker, Kubernetes | Not run | None | Manifests only |
| Chaos B (storage stall) | Manual | [`RESULTS.md`](../RESULTS.md): 10/10 | `chaos-b` job has no recorded run |
| Chaos A (node kill) | ✅ Manual, CPU/Gloo | [Chaos scenario A](#chaos-scenario-a): 20/20 with a fresh rendezvous store per restart; 2/20 with torchrun's shared store | Not in CI; not run on NCCL or with `train.py` |
| Multi-GPU, NCCL, multi-node | ❌ | None | |

## Chaos scenario A

![Chaos scenario A](figures/chaos_a.svg)

`torchrun` starts 4 CPU ranks; rank 2 sends itself SIGKILL at step 3; the
agent restarts the group (`--max-restarts=2`), which resumes from the sharded
snapshot and must finish with exact token counts and bit-identical weights.
Per-run outcomes: [`evidence/chaos_a.json`](evidence/chaos_a.json).
Environment: WSL2 Ubuntu 24.04, i9-9900, Python 3.12.3, torch 2.14.1+cpu,
Gloo on loopback, 2026-12-01, commit `ad81c23`.

- **With torchrun's shared rendezvous store (its default): 2/20.** Every
  failure happened after the restart, while the new workers formed their
  process group. torchrun keeps one TCP store across restarts, and the
  process-group keys are not namespaced per restart, so new workers can read
  the dead workers' peer addresses. In 17 of 18 failures some ranks got
  `Connection refused`, retried under a new group name and never met the
  ranks still waiting in their first attempt. In the other one all four ranks
  blocked in their first attempt with no error.
- **With `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`: 20/20,** with no retry in any
  run. The chaos harness, `scripts/launch.sh`, the docker-compose file and
  the Kubernetes config map now set it.
- `train.py` initialises its process group the same way, so the shipped
  launchers carry the setting, but no chaos scenario restarts `train.py`.
- `RESULTS.md` records ~17/20 from a June 2026 run on an i9 workstation.
  Its torch version and exact count were not recorded, so it is kept as a
  historical figure and not charted.

## Running each job locally

From `moe-engine/`:

```bash
# test-cpu (Tier-0)
pytest tests/ -m cpu -k "not (2rank or multiprocess or distributed_invariants)" \
  --ignore=tests/test_chaos.py --ignore=tests/test_smoke_e2e.py \
  --ignore=tests/test_differential.py --ignore=tests/test_comm_ops.py \
  --ignore=tests/test_grad_sync.py --ignore=tests/test_train_step.py

# test-multiprocess: same ignores, filter inverted
GLOO_SOCKET_IFNAME=lo pytest tests/ -m cpu -k "2rank or multiprocess or distributed_invariants" \
  --ignore=tests/test_chaos.py --ignore=tests/test_smoke_e2e.py \
  --ignore=tests/test_differential.py --ignore=tests/test_comm_ops.py \
  --ignore=tests/test_grad_sync.py --ignore=tests/test_train_step.py

# test-differential
GLOO_SOCKET_IFNAME=lo pytest tests/test_differential.py tests/test_comm_ops.py \
  tests/test_grad_sync.py tests/test_train_step.py

# Outside CI
pytest tests/test_smoke_e2e.py
make chaos-b
make chaos-a
```

Platform scope: Linux only (GitHub ubuntu-22.04 and WSL Ubuntu). ADR-010
reported a hang of the old pipeline tests on Windows; not re-run there since
the F16 fix.
