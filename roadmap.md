# moe-engine Roadmap

**Last Updated:** 2026-12-01  
**Version:** v0.3.4 (2026-11-24)  
**Status:** P0, P1 and the CPU-doable part of P2.2 are complete. The October 2026 correctness work (M0–M2, ADR-010, ADR-011) is in v0.3.3. Multi-process pipeline parallelism was fixed in v0.3.4 (F16). Since 2026-12-01 the multi-process tests the Tier-0 filter deselects run in the `test-multiprocess` push CI job. Remaining P2 items require GPU cluster access. Current test counts: [`docs/status.md`](docs/status.md).

## Legend
- ✅ Complete; where it is tested is in the row or in the README status table
- ⚠️ Partial / known issue
- ❌ Not started
- 🔜 In progress

Push CI runs lint, the Tier-0 CPU suite, the multi-process tests Tier-0 deselects, the multi-process differential suite (CPU/Gloo), the config tests and the CPU benchmark. The GPU, Docker, Chaos B and Chaos A jobs are `workflow_dispatch` only. GPU and Docker have no recorded run in this repository's Actions history; Chaos B ran once (run 46799754494, 2026-12-02, 10 passed); Chaos A: see `docs/status.md`. mypy is `continue-on-error` and reports type errors.

---

## v0.1 — Correctness Foundation ✅

All items complete. Core Triton router kernel, token conservation invariant, basic 4D mesh construction.

---

## v0.2 — 4D Parallelism primitives ✅

TP/EP/PP primitives, FSDP2, async two-tier checkpointing, WandB, MFU accounting, structured telemetry. Gradients for any parallel dimension > 1 match a dense reference since the October 2026 fixes (see below).

Key fixes in v0.2.x:
- `RowParallelLinear`: `reduce_scatter+all_gather` → correct `all_reduce`
- `SwiGLUExpert` `w_gate`: plain `nn.Linear` → `ColumnParallelLinear` (TP consistency)
- 2-rank `mp.spawn` numerical correctness tests for TP
- `conftest.py`: `free_port()`, autouse dist cleanup, `work_dir` fixture
- `launch.sh`: `rdzv_backend` read from config, not hardcoded

---

## v0.3 — PP Comms + SP Fusion + T4 Validation ✅ (multi-process PP fixed 2026-11-23)

| Item | Status | Notes |
|---|---|---|
| PP `dist.send`/`recv` inter-stage wiring | ✅ | `run_1f1b_distributed`: Gloo send/recv; activation tagging; 3-phase 1F1B. Did not run correctly across processes until the F16 fix on 2026-11-23 |
| PP 2-rank `mp.spawn` tests | ✅ | Pass since the F16 fix, plus 2- and 3-stage and dp=2 × pp=2 gradient tests vs a dense reference. In the `test-multiprocess` push job since 2026-12-01 |
| SP `next_weight` fusion | ✅ | Zero collectives for a replicated weight (ADR-007, August 2026). The v0.3 description, "halves collectives", was replaced by ADR-007, which removed an incorrect `all_reduce` and fixed `gather_from_sequence_parallel` for batch size > 1. The `*_2rank` tests run in the `test-multiprocess` push job. SP itself is in the push differential job |
| Dispatch/compute latency ratio telemetry | ✅ | `dispatch_ms / expert_compute_ms` in every step record, named `comm_compute_overlap_ratio`; it does not measure overlap (the trace shows none, `docs/status.md`) |
| WandB `WandBSink` + `log_config()` | ✅ | inactive when `WANDB_API_KEY` is absent. A zero-cost claim is not yet validated. |
| Prometheus `/metrics` (15 gauges) | ✅ | optional, port-configurable |
| T4 GPU validation | ✅ single-GPU router | 80.1× versus the CPU reference path at N=4096, not a kernel speedup: eager PyTorch on the same T4 was faster than the Triton kernel (December 2026, `RESULTS.md`). Chaos B 10/10 is a recorded manual run. |
| Triton `K: tl.constexpr` fix (v0.3.2) | ✅ | Bug that prevented all real-GPU runs since v0.1 |
| Real GPU numbers in all docs | ✅ | All "illustrative" entries replaced with real T4 measurements |

---

## v0.3.2 — Architectural Refactoring + P0/P1 Completion ✅

This release addressed all P0 and P1 items from MOE instructions v2.1.

### P0.1 — Architectural Cleanup ✅

| Item | Status | Detail |
|---|---|---|
| Split `parallel_mesh.py` monolith (1,165 lines) | ✅ | 7 focused modules (≤393 lines each) + backward-compat shim |
| `mesh.py` | ✅ | `ParallelTopology`, `build_topology`, process group cache |
| `tensor_parallel.py` | ✅ | `Column/RowParallelLinear`, SP scatter/gather |
| `sequence_parallel.py` | ✅ | SP extracted to own module; re-exported for backward compat |
| `expert_parallel.py` | ✅ | `all_to_all_dispatch/combine`, `_CommStream` |
| `pipeline_parallel.py` | ✅ | `PipelineStage`, `run_1f1b`, `run_1f1b_distributed` |
| `data_parallel.py` | ✅ | `apply_fsdp2` with expert-weight exclusion |
| `moe_layer.py` | ✅ | `DistributedMoELayer`, `_SwiGLUExpert`, `_expert_to_rank` |
| `router.py` | ✅ | High-level `MoERouterInterface`, `RouterStats` dataclass |
| Pydantic `MoEConfig` hierarchy | ✅ | 6 sub-configs, env-var overrides, `ConfigValidationError` |
| `pkg/models/moe.py` extracted | ✅ | `RMSNorm`, `ToyMoEBlock`, `ToyMoEModel`, `build_model` |
| `pkg/models/registry.py` | ✅ | `@register_model`, `build_model_from_config`, `ModelRegistry` |
| `__all__` on all packages | ✅ | 17 `__all__` declarations across `pkg/` |

### P0.2 — Testing & Validation ✅

| Item | Status | Detail |
|---|---|---|
| `@pytest.mark.cpu` on all CPU test files | ✅ | 27 test modules marked `cpu` (`test_chaos.py` is marked `chaos`) |
| `@pytest.mark.gpu`, `@pytest.mark.chaos` registered | ✅ | `pyproject.toml` with `--strict-markers` |
| `test_config.py` | ✅ | 38 tests in the current file; all 38 run inside the Tier-0 job |
| `test_mock_dist.py` / `mock_dist.py` | ✅ | 17 tests; `MockTopology`, `MockDistEnv` |
| `test_properties.py` | ✅ | 9 property-based tests (Hypothesis); token conservation, expert ownership, config invariants |
| **Push CI pytest** | ✅ | Tier-0 and config jobs; later also the differential and multi-process jobs. Current counts: [`docs/status.md`](docs/status.md) |
| Real GPU data in all docs | ✅ | Committed T4 file is `moe-engine/benchmarks/gpu_results_t4.json` → `RESULTS.md`, `BENCHMARKS.md` |

### P0.3 — Basic DX ✅

| Item | Status | Detail |
|---|---|---|
| `Makefile` | ✅ | `test-cpu`, `test-gpu`, `smoke`, `benchmark`, `benchmark-gpu`, `validate-config`, `lint`, `chaos-a`, `chaos-b`, `clean` |
| `scripts/cli.py` (Typer) | ✅ | `train / benchmark / validate / info`; installed as the `moe` command since 2026-12-01 (editable install) |
| `scripts/validate_config.py` | ✅ | Coloured output, exit code 1 on failure |
| Config error messages | ✅ | Field-level path + actionable description |

### P1.1 — Deeper Modularity ✅

| Item | Status | Detail |
|---|---|---|
| `sequence_parallel.py` extracted | ✅ | Own module; backward-compat re-exports |
| `router.py` high-level interface | ✅ | Separates distributed layer from kernel details |
| Model registry/factory pattern | ✅ | `@register_model("toy_moe")`, `build_model_from_config` |
| Module-level docstrings | ✅ | Every module has `__all__`, purpose, and public API docs |

### P1.2 — Testing Maturity ✅

| Item | Status | Detail |
|---|---|---|
| Mocked collective backends | ✅ | `MockTopology` + `MockDistEnv` threading simulation |
| Property-based tests (Hypothesis) | ✅ | 9 tests × 50 examples each |
| CI updated to `-m cpu` | ✅ | `.github/workflows/ci.yml` with 6 jobs at v0.3.2; 10 today, including `test-differential` (October 2026) |
| Limited Hardware Guide | ✅ | `docs/LIMITED_HARDWARE_GUIDE.md` (220 lines) |

### P1.3 — Documentation ✅

| Item | Status | Detail |
|---|---|---|
| ADRs | ✅ | ADR-001 (Triton), ADR-002 (checkpointing), ADR-003 (Pydantic), ADR-004 (4D parallelism). ADR-005 to ADR-011 followed; see `docs/adr/README.md` |
| Sequence diagrams | ✅ | 4 Mermaid diagrams in `docs/ARCHITECTURE.md` |
| `docs/benchmarks.md` | ✅ | full MFU formula, routing metrics, collective latency |
| `docs/testing.md` | ✅ | Four-tier model, markers, fixture reference |
| `docs/quickstart.md` | ✅ | v0.3.2; CLI, registry, troubleshooting |
| `docs/CONTRIBUTING.md` | ✅ | P0/P1/P2 status, PR checklist, code standards |

### P1.4 — DX Polish ✅

| Item | Status | Detail |
|---|---|---|
| `.pre-commit-config.yaml` | ✅ | ruff, mypy, nbqa, detect-secrets |
| `pyproject.toml` dev extras | ✅ | hypothesis, typer, ruff, mypy, pre-commit |
| One-command setup | ✅ | `pip install -e ".[dev]"` + `pre-commit install` |

---

## v0.3.3 — CI Hardening, Load Balancing, Correctness Fixes ✅

Released 2026-11-20 as a pre-release. It covers everything since v0.3.2:
the CI fixes and P2.2 load balancing below, the August 2026 TP/SP/dispatch
fixes (ADR-007 to ADR-009), and the October 2026 correctness work
(M0–M2, ADR-010 and ADR-011).

### CI fixes (root-caused, not patched)

| Bug | Root cause | Fix |
|---|---|---|
| `test_config.py`: 8 tests silently not raising `ConfigValidationError` | `pydantic` was never declared in `pyproject.toml`/`requirements.txt` — CI installed exactly what was declared, so the module ran through the no-validation fallback shim | Added `pydantic>=2.0.0` as a **hard runtime dependency** (not optional); removed the silent-degradation shim entirely — the module now fails loudly and immediately if pydantic is missing, since a silently-broken validator is more dangerous than an import error |
| `test_learning_rate_override`: `TypeError: str - float` | `yaml.safe_load("1e-5")` returns the **string** `"1e-5"`, not the float `1e-05` — a well-known PyYAML 1.1 grammar quirk (exponential notation without a decimal point or explicit sign parses as a string) | Added `_coerce_env_value()`: tries native `int()`/`float()` before falling back to `yaml.safe_load()` for booleans/null/other scalars |
| `test_properties.py`: Hypothesis `FlakyFailure` on `deadline` | First example for any test constructing `MoERouter` can trigger Triton JIT compilation (~1-3s), exceeding the 500ms deadline; Triton caches after first call so this is a one-time cost being tested as if it were steady-state | Set `deadline=None` on both Hypothesis `settings()` profiles — these tests check correctness, not performance |
| `test_uniform_init_lower_imbalance[2]` | Seed 2 generates a genuinely pathological token distribution where near-zero gate weights still produce marginally higher imbalance than sharp init, at E=16 | Marked `xfail(strict=False)` with a precise, mechanism-level explanation — this is a real statistical edge case, not a code bug, and the surrounding seeds all pass |
| Docker build: `pytorch/pytorch:2.5.1-cuda12.4.1-cudnn9-devel not found` | That exact tag combination does not exist on Docker Hub | Rewrote `Dockerfile` to use verified tags (`2.6.0-cuda12.6-cudnn9-{devel,runtime}`), added a `runtime-cpu` stage (`python:3.11-slim`, no CUDA) for CI smoke-testing without a multi-GB GPU image pull |
| GPU test job: stuck "Waiting for a runner" indefinitely | `test-gpu` ran on every `push`, but no self-hosted GPU runner was registered, so the job blocked forever and could stall the pipeline | Gated `docker` and `test-gpu` behind `workflow_dispatch` with explicit boolean inputs (`run_docker`, `run_gpu`) — they never run automatically and never block the push/PR pipeline |
| `docker-compose.yml` / k8s manifests: stale `v0.2` image tags | Never updated after the v0.3.2 rename | Bumped to `v0.3.2`/`v0.3.3` consistently across `docker-compose.yml`, `training-job.yaml`, `training-job-multinode.yaml` |

### P2.2 — Advanced Load Balancing ✅ (CPU-doable portion complete)

| Item | Status | Detail |
|---|---|---|
| Expert capacity dropping | ✅ | `moe_layer.py`. Since M2 (F12): per expert across top-k slots, slot-major priority, dropped before dispatch (ADR-011). 35 tests in `test_capacity_dropping.py` (Tier-0) plus EP cases in the differential job |
| `DistributedMoELayer.capacity_dropping` | ✅ | Opt-in flag, default `False`. `cfg.model.capacity_dropping` reaches every layer since M2 |
| `dropped_token_fraction` telemetry | ✅ | Wired through `StepRecord`, Prometheus gauge, `train.py` |
| `configs/large_scale.yaml` | ✅ | E=256, top_k=8 fine-grained MoE config with capacity dropping + z-loss; validated as a config, run only at toy dimensions; 5 dedicated config tests |
| Router auxiliary losses | ✅ (M2) | Before M2 the z-loss was a detached float read from block 0 and did not train the router (F5). It is now a tensor-valued z-loss plus a Switch load-balancing loss from every MoE layer (ADR-011); `test_router_losses.py` and differential `aux-*` layouts |

---

### Correctness audit fixes — M0, M1, M2 (October 2026) ✅

An October 2026 audit compared the distributed paths against a dense
single-device reference with distinct per-rank weights. Before these fixes,
gradients were wrong whenever any parallel dimension was > 1. Details are in
[ADR-010](docs/adr/ADR-010-backward-correctness-and-replicated-gradients.md),
[ADR-011](docs/adr/ADR-011-layout-independent-global-mean-objective.md) and
[`CHANGELOG.md`](CHANGELOG.md). All verification is CPU/Gloo.

| Item | Status | Evidence |
|---|---|---|
| M0 — differential test harness and `test-differential` CI job | ✅ | `test_differential.py`, `test_comm_ops.py`, `test_grad_sync.py`, `test_train_step.py`: 243 passed (push CI and local, 2026-11-23) |
| F1–F3 — autograd-aware EP, TP and SP collectives (`comm_ops.py`) | ✅ | Differential job; finite-difference VJP checks in `test_comm_ops.py` |
| F4 — `E % ep_size != 0` without crash or hang | ✅ | Differential job (E=5, E=10 at ep=2 and ep=4; invalid-count cases) |
| F21, F14-init — replicated-gradient sync, init broadcast | ✅ | `test_grad_sync.py` |
| F20 — no import-time `GLOO_SOCKET_IFNAME` | ✅ | `test_elastic_v02.py` (Tier-0) |
| F22 — global-mean objective over the global batch | ✅ | `test_layout_*` across single, dp2, ep2, sp2, dp2×ep2, dp2×sp2, ep2×sp2 |
| F24, F25, F26 — FSDP2 fixes at dp = 2 | ✅ | `test_grad_sync.py`, dp2 layouts in the differential job |
| F5 — router auxiliary losses | ✅ | `test_router_losses.py` (Tier-0), `aux-*` layouts |
| F12 — capacity dropping before dispatch | ✅ | `test_capacity_dropping.py` (Tier-0), EP capacity cases |
| F14 — global gradient-norm clipping; experts sharded over DP | ✅ | `clip-*` layouts; dp2×ep2 three-step replica test |
| F18 — seeded, TP-consistent training batches | ✅ | `test_train_step.py` (tp = 2 step vs dense reference) |
| F27 — remove the unparsable `signal-correctness.yml` | ✅ | Workflow removed |
| F16 — multi-process pipeline parallelism | ✅ Fixed in v0.3.4 (2026-11-23) | `test_pp_multiprocess_*` tests, in the `test-multiprocess` push job since 2026-12-01 |

Current verification status, per component: [`docs/status.md`](docs/status.md).

---

## v0.3.4 — Multi-process Pipeline Parallelism ✅

Released 2026-11-24 as a tag. `run_1f1b_distributed` works across processes
(F16): outputs and every stage's gradients match a dense reference at 2 and 3
stages on CPU/Gloo. Details under "Multi-process tests (push CI since 2026-12-01)" below
and in [`CHANGELOG.md`](CHANGELOG.md). The same release carries the
2026-11-23 documentation pass.

---

## v0.4 — Scale Hardening (Planned)

| Item | Priority | Status |
|---|---|---|
| Multi-process pipeline parallelism (`run_1f1b_distributed`, F16) | **P0** | ✅ Fixed 2026-11-23; see below |
| CI job for the multi-process tests the Tier-0 name filter deselects | **P0** | ✅ `test-multiprocess` push job, 2026-12-01; see below |
| Pipeline parallelism combined with DP | P1 | ✅ dp=2 × pp=2 matches a dense reference (push CI) |
| Pipeline parallelism combined with EP or TP | P1 | ❌ Not done |
| Pipeline parallelism in `train.py` | P1 | ❌ Not done |
| Chaos Scenario A recovery | P0 | ✅ CPU/Gloo: 20/20 with a fresh rendezvous store per restart, 2/20 without (2026-12-01; `docs/status.md`). The cause was stale keys in torchrun's shared store, not Gloo. NCCL (4× T4): fresh store 20/20 within 60 s, default 10/10 within 130 s; see `docs/status.md` |
| Real 8-GPU+ benchmark data + MFU validation | P0 | ⚠️ Single GPU: T4, A100, H100. Multi-GPU: correctness runs on 2–8 GPUs in one node (`docs/status.md`). No multi-GPU throughput or MFU data; no multi-node run |
| GPU/NCCL runs of the EP/TP/SP/FSDP2/PP paths | P0 | See [`docs/status.md`](docs/status.md) |
| Nsight/CUPTI roofline integration | P1 | ❌ Needs GPU |
| Expert capacity overflow **re-routing** (vs. dropping) | P1 | ❌ Dropping done (v0.3.3); re-routing to next-best expert needs real EP bandwidth data to tune |
| Non-divisible sequence length in SP | P1 | ✅ ADR-007 |
| Pipeline parallelism in chaos scenarios | P1 | ❌ Not done |
| Console-script entry point for the Typer CLI (`moe`) | P2 | ✅ `moe = pkg.cli:main`; editable install from a checkout only; `test-cpu` runs it |
| Direct CUDA-to-NVMe checkpoint streaming | P2 | ❌ |
| Kubernetes operator (auto-scaling) | P2 | ❌ |
| HuggingFace integration examples | P2 | ❌ |
| Extract reusable components (Triton kernel, async ckpt) as standalone packages | P2 | ❌ |

---

### Multi-process tests (push CI since 2026-12-01)

The Tier-0 job deselects tests whose names match
`2rank or multiprocess or distributed_invariants` (18 on the current tree).
Until 2026-12-01 no CI job ran them. The `test-multiprocess` job now runs
exactly that set: the same files and `cpu` marker as Tier-0, name filter
inverted, CPU/Gloo, torch 2.14.1. The commands are in
[`docs/status.md`](docs/status.md).

Before the job was trusted, the set was run 10 times locally (WSL Ubuntu,
Python 3.12, `OMP_NUM_THREADS=1`, 18 passed each time) and the job passed on
two pushes and on reruns in GitHub Actions. The TP column/row test used the
fixed port 29510; it now takes a free port like the others.

| Test | File | Status | History |
|---|---|---|---|
| `test_column_row_parallel_2rank_numerically_correct` | `test_tensor_parallel.py` | ✅ Passes | Fixed in ADR-008 |
| `test_column_parallel_gather_output_true_2rank`, `..._false_2rank`, `..._false_bias_true_raises_2rank` | `test_tensor_parallel.py` | ✅ Pass | Added in ADR-008 |
| `test_swiglu_expert_2rank_numerically_correct` | `test_tensor_parallel.py` | ✅ Passes | Added in ADR-008 |
| `test_sp_fused_2rank_numerically_correct`, `test_sp_fused_2rank_no_collective_used` | `test_sequence_parallel_v03.py` | ✅ Pass | Fixed / added in ADR-007 |
| `test_sp_nondivisible_2rank_round_trip`, `test_sp_fewer_tokens_than_ranks_2rank`, `test_sp_gather_2rank_batch_dimension_not_corrupted` | `test_sequence_parallel_v03.py` | ✅ Pass | Added in ADR-007 |
| `test_moe_layer_2rank_matches_per_token_reference` | `test_moe_layer.py` | ✅ Passes | Added in ADR-009 |
| `test_token_conservation_distributed`, `test_distributed_backward_no_nan` | `test_distributed_invariants.py` | ✅ Pass | Fixed in ADR-009 |
| `test_pp_multiprocess_2stage_activation_flow`, `test_pp_multiprocess_correct_micro_batch_count` | `test_pipeline_parallel.py` | ✅ Pass | Failed until the F16 fix (2026-11-23) |
| `test_pp_multiprocess_2stage_grads_match_dense`, `test_pp_multiprocess_3stage_shape_change_grads_match_dense` | `test_pipeline_parallel.py` | ✅ Pass | Added with the F16 fix: outputs and every stage's weight gradients vs a dense reference; the 3-stage case changes the activation width |
| `test_pp_multiprocess_dp2_pp2_grads_match_dense` | `test_pipeline_parallel.py` | ✅ Pass | Added 2026-12-01: 4 processes on one DeviceMesh; each DP replica pipelines its own micro-batches, stage gradients summed over DP with `sum_over_data_ranks`; fails if the DP sum is removed |

**F16 fix (2026-11-23).** `run_1f1b_distributed` had three defects, each
enough to stop a multi-process run:

- Non-first stages took the micro-batch count from `len(micro_batches)`,
  which is empty there, so the last stage scheduled no micro-batches. The
  first stage now passes the count down the pipeline before the schedule.
- Non-first stages sized their receive buffer from `micro_batches[0]`. The
  activation header now carries dtype and shape, and the receiver checks the
  stage and micro-batch index in it.
- The last stage looked up each micro-batch's loss with a wrong offset and
  skipped the early ones. The received input stashed for backward was the
  tensor from before `requires_grad_`, so its gradient was always `None` and
  nothing was sent upstream. Losses are now indexed by micro-batch, and the
  stashed input is the leaf whose gradient backward fills.

Scope: CPU/Gloo, 2 and 3 stages of plain `nn.Module`s, Linux. ADR-010
reported that the old pipeline tests hung on Windows; they have not been run
on Windows since the fix.

Until 2026-11-23 a sixteenth test, `test_mock_dist.py::test_all_to_all_2ranks`,
was also deselected by the name filter although it runs in a single process
(threads over `MockDistEnv`). It is now `test_all_to_all_two_threads` and runs
in Tier-0.

ADR-004's table lists "2-rank PP mp.spawn verified", and ADR-010 lists PP
as failing. ADRs are not edited; this section is the current status.

---

### Known issue, not exercised: process-group fallback in `mesh.py`

`tp_process_group` and `pp_process_group` use the DeviceMesh group when the
topology has a mesh, which `build_topology` always builds for more than one
rank. Without a mesh they fall back to `dist.new_group`, and that path has two
defects. No test or code path reaches it today.

- The `pp_process_group` cache key, `(dp_rank * ep_size + ep_rank, pp_size)`,
  leaves out `tp_rank`, so two topologies that differ only in TP rank map to
  the same cached group.
- Each rank calls `dist.new_group` only for its own group. PyTorch requires
  every rank to create every group, in the same order, so with more than one
  group per dimension the fallback can hang or pair the wrong ranks. The TP
  fallback also asserts `world_size == dp × tp × ep`, which is false when
  pp > 1.

The fix is to create all groups of a dimension on every rank, or to drop the
fallback and require a mesh.

## Status Summary (2026-12-01)

Test counts per job: [`docs/status.md`](docs/status.md).

**Push CI (CPU), every push and PR:**
- Routing invariants (conservation, NaN, bounds, normalisation), router
  numerics vs an fp64 reference, single-process 1F1B scheduling, config
  validation, checkpointing (local and `file://` tiers), telemetry, fault
  state machine, capacity dropping, router auxiliary losses, the `moe` CLI
- Multi-process job (Gloo): 2-rank TP, SP and EP layer tests, 2-process
  invariants, pipeline parallelism at 2 and 3 stages and at dp=2 × pp=2
- Differential job (Gloo): EP, TP, SP, FSDP2 at dp = 2 and their
  combinations at 2 and 4 processes match a dense single-device reference
  for outputs, every gradient and post-step parameters
- ruff check and `ruff format --check` pass. mypy is `continue-on-error` and
  reports type errors

**Manual runs on CPU (not in any CI job):**
- `test_smoke_e2e.py` (3 passed), including the S3 tier under moto
- Chaos Scenario B: recorded 10/10 (`RESULTS.md`), and 10/10 again on
  2026-11-23 on a laptop CPU; the `chaos-b` job has no recorded run
- Chaos Scenario A: 2/20 with torchrun's shared rendezvous store, 20/20 with a
  fresh store per restart (2026-12-01, CPU/Gloo; `docs/status.md`)

**Single T4 GPU** (June 2026, Google Colab):
- Triton kernel compiles and runs at H ∈ {256, 512, 1024, 2048}, E ∈ {16, 32, 64}
- 80.1× versus the CPU reference path at N=4096. The T4 host CPU baseline in
  that table is 0.056 M tok/s.
- Token conservation: `violations=0/100` on CUDA

**Single T4 GPU** (December 2026, Modal, torch 2.14.1+cu126):
- Kernel tests 63 passed, 1 skipped (needs 2 GPUs); `violations=0/100`;
  `train.py --smoke` runs
- GPU baseline: eager PyTorch fp32 on the same T4 is faster than the Triton
  forward kernel at all four shapes (Triton at 0.58–0.86× of its throughput).
  Against this host's CPU reference path the ratio is 4.7–16.5×

**Single A100-SXM4-80GB GPU** (July 2026, Lightning AI Studio,
`torch==2.8.0+cu128`; ADR-005):
- The same Triton kernel source runs on Ampere (`sm_80`) after three fixes:
  a `MIN_TRITON_DIM=16` dimension guard, explicit device placement in the
  fp64 reference path, and a single source of truth for `used_triton`
  telemetry
- 56.0× versus the CPU reference path at N=4096 (router forward-only), not a
  kernel speedup: in December 2026 eager PyTorch on an A100 was faster than
  the Triton kernel at every shape (`RESULTS.md`). The A100 table's CPU
  baseline is 0.183 M tok/s.
  38.4× at the same config for forward+backward. The smaller forward rows are
  1.80×, 5.65× and 11.80×. Cells are the rounded `tokens_per_sec` values in
  `moe-engine/benchmarks/gpu_results_a100.json`.

**Not yet verified:**
- Pipeline parallelism combined with EP or TP, or inside `train.py`
- NCCL and multi-GPU status: see [`docs/status.md`](docs/status.md)
- End-to-end MFU at 8+ GPUs. The single-GPU notebooks (T4 and A100) exercise
  one GPU each, whatever topology a config requests
- Production throughput at H=4096 with EP=8, DP=8
- E=256 fine-grained MoE at hardware scale (config validated, wiring tested at
  toy dimensions)
- Real EP all-to-all bandwidth (needed to tune capacity re-routing)
