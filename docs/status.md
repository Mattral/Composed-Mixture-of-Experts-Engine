# Status and evidence

This page is the one place for test counts and per-component evidence. Other
docs link here instead of repeating numbers. The counts block and the figure
are generated from [`docs/evidence/evidence.json`](evidence/evidence.json) by
[`docs/figures/make_figures.py`](figures/make_figures.py); CI fails if they
are out of date.

![Evidence matrix](figures/evidence_matrix.svg)

<!-- BEGIN GENERATED: explain-evidence (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

Each row is a component; each column is a kind of evidence. A filled green circle means a push CI job re-checks it on every push to `main`; a filled blue diamond means it was run once, outside CI (recorded in `docs/status.md`), at the commit on the line below the label when one is given; a hollow grey ring means it has not been run; a blank cell means the column does not apply. The label is the configuration that ran: `dp=2, 4` is two and four data-parallel ranks; `T4 ×2–4, H100 ×4` is two to four T4 GPUs and four H100 GPUs in one node.

As of 2026-12-10, by column: Push CI (CPU, Gloo): 6 re-checked on every push, 3 not run; Manual run (CPU): 3 run once; Single GPU: 2 run once, 1 not run; Multi-GPU (NCCL): 8 run once.

Generated from `docs/evidence/evidence.json` by `docs/figures/make_figures.py`, like the figure.

</details>
<!-- END GENERATED: explain-evidence -->

## Test counts

<!-- BEGIN GENERATED: counts (docs/figures/make_figures.py) -->

Counted on push CI run `47053707361` at commit `b2f8f78` (GitHub ubuntu-22.04, Python 3.11, torch 2.14.1+cpu, Gloo). Full collection: 753 items in 29 test files.

| CI job | Selection | Result |
|---|---|---|
| `test-cpu (Tier-0)` | cpu-marked, single process | 427 passed, 3 skipped, 18 deselected, 1 xfailed |
| `test-multiprocess` | the 18 Tier-0 deselects | 18 passed |
| `test-differential` | 4 differential files | 298 passed |
| `test-config` | test_config.py (also in Tier-0) | 38 passed |
| `benchmark` | CPU sweep + conservation | 15 entries, violations=0/100 |

<!-- END GENERATED: counts -->

The Tier-0 skips are the Triton GPU path and two CUDA-only tests in
`test_gpu_portability.py`. The xfail is seed 2 in `test_routing_quality.py`.
Since the bf16 refusal (after the run above), Tier-0 has a second xfail and the
differential job a first one: strict expected failures that record that bf16
has no float32 master weights and that FSDP2 stops with a bf16 model at dp=2
(`test_supported_dtype.py`, `test_grad_sync.py`).

## Per-component evidence

"Push CI" means the `test-cpu`, `test-multiprocess`, `test-differential`,
`test-config` and `benchmark` jobs in
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml). The `docker`,
`test-gpu`, `chaos-b` and `chaos-a` jobs are `workflow_dispatch` only;
`docker` and `test-gpu` have no recorded run, `chaos-b` ran once (row below).

| Component | Status | Evidence | Scope and notes |
|---|---|---|---|
| Triton router, forward and backward | ✅ | Push CI (CPU reference path); T4 and A100 notebooks (Triton path); kernel tests on 1× H100 at `da503e4` | 31 cases vs an fp64 reference in `test_kernels_numerics.py`. GPU numbers: [`RESULTS.md`](../RESULTS.md) |
| Router backend on GPU | ✅ | Push CI: `test_router_backend.py`; 1× T4 at `fe2331c` | Eager fp32 PyTorch is the default on CUDA; the Triton kernel is opt-in (`MOE_ROUTER_BACKEND=triton` or `backend="triton"`). `MOE_ROUTER_STRICT=1` raises instead of falling back to the reference path. CPU always uses the fp64 reference path. The router profile and each benchmark row record the path that ran. On 1× T4 the MoE layer ran the eager path, Triton rows ran strict, and the kernel tests passed with Triton selected |
| Token conservation | ✅ | Push CI: `benchmark`, `test_router.py`, `test_kernels.py`, `test_distributed_invariants.py` | `sum(dispatch_cnt) == N×K` every forward, single and 2-process |
| Router auxiliary losses | ✅ | Push CI: `test_router_losses.py`, differential `aux-*` layouts | z-loss and Switch load-balancing loss from every layer (ADR-011) |
| EP all-to-all | ✅ CPU/Gloo; ⚠️ NCCL | Push CI: `test_differential.py`, `test_comm_ops.py`, `test_moe_layer.py`. NCCL: [GPU runs](#gpu-runs-modal) | ep=2, ep=4 and ep=8, `E % ep_size != 0`, degenerate routing (a rank with no tokens), and an empty batch on one rank. NCCL: all ep=2 cases pass on 2× T4 and all ep=4 cases, including the degenerate-routing sweep, on 4× T4 (`2e66221`); the empty-batch cases pass on 4× T4 (`fcd9582`); on 4× H100 every 4-rank case passes across two runs, 21 at `fcd9582` and the other 98 at `50b3236` (no engine-code change between them), and the 2-rank empty-batch cases pass at `fcd9582`; the ep=8 degenerate-routing sweep passes on 8× L4 (`9351b62`) |
| Dedicated EP communication stream | ⚠️ Serialized with compute | NCCL ep=2 on 2× T4; profiler trace on 2× L4 (`961d5e3`, merged in `6428f1a`) | EP all-to-alls run on a dedicated stream but are serialized with compute: a profiler trace (2× L4, ep=2, one run) shows no comm/compute overlap, with the stream on or off. The stream ordering was fixed after the first NCCL run hung (fd594c9) |
| DP via FSDP2 | ✅ CPU/Gloo; ✅ NCCL dp=2, 4 | Push CI: `test_differential.py`, `test_grad_sync.py`. NCCL: 2× T4; 4× T4 (`fcd9582`) | dp=2 and dp=4 (`dp4`, `aux-dp4`, `clip-dp4` layouts; dp=4 on NCCL on 4× T4 at `fcd9582`); experts sharded over DP (ADR-011); pinned torch 2.14.1. On 4× T4 the dp2×ep2 and dp2×sp2 layouts and the FSDP2 expert-data-parallel test pass |
| TP | ✅ CPU/Gloo; ✅ NCCL tp=2 | Push CI: `test_differential.py`, `test_train_step.py`, `*_2rank` in `test_tensor_parallel.py`. NCCL: 2× T4 | tp=2 (ADR-008, ADR-010) |
| SP | ✅ CPU/Gloo | Push CI: `test_differential.py`, `*_2rank` in `test_sequence_parallel_v03.py` | sp=2, non-divisible lengths, fused `next_weight` path (ADR-007) |
| Global-mean objective, grad clipping | ✅ CPU/Gloo | Push CI: `test_layout_*`, `clip-*`, `test_train_step.py` | 7 layouts (ADR-011) |
| Capacity dropping | ✅ | Push CI: `test_capacity_dropping.py`, EP capacity cases | Per expert across slots, before dispatch (ADR-011) |
| PP scheduling | ✅ | Push CI: 25 single-process cases in `test_pipeline_parallel.py` | 1F1B warmup, steady state, cooldown |
| PP across processes | ✅ CPU/Gloo; ✅ NCCL | Push CI: 5 `test_pp_multiprocess_*` tests. NCCL: the 3 gradient tests on 4× T4 and on 4× H100 (`fcd9582`) | 2 and 3 stages, and dp=2 × pp=2; outputs and every stage gradient vs a dense reference. Not combined with EP/TP or `train.py` |
| MFU accounting | ✅ | Push CI: `test_mfu.py`, `test_mfu_v02.py` | MoE-sparse formula |
| `MoEConfig` | ✅ | Push CI: `test_config.py` | Field-level validation errors |
| Checkpointing | ✅ CPU; ✅ 4× T4, NCCL: one run, rank 2 killed during its step-150 save | Push CI: `test_elastic*.py`; `test_torn_checkpoint.py` kills one of 4 Gloo ranks during its save. Manual: `test_smoke_e2e.py`. 4× T4 at `c02a8f7`: every rank resumed at step 101, after the newest complete step; re-run losses max \|Δ\| 0.0e+00; the control with the step choice before the fix failed as required ([results](evidence/torn_checkpoint_results.md)) | Local and `file://` tiers in CI; S3 tier only under moto, manual. A resume uses the newest step every rank wrote completely ([before and after the fix](evidence/torn_checkpoint/)). GPU scope: one run, 4× T4, rank 2 only, one kill point. The rule assumes one store that holds every rank's files (one node, or a filesystem shared by all nodes); node-local checkpoint directories on several nodes are not covered |
| Recovery after a dead worker | ✅ `train.py` on 4× T4, NCCL, one run each | Push CI: `test_elastic*.py` (resume from a checkpoint), `test_false_recovery.py` (a healthy 2-rank job is left alone). Manual: [GPU runs](#gpu-runs-modal) | torchrun restarts every rank and each loads the newest complete checkpoint ([sequence and limits](ARCHITECTURE.md#fault-recovery-sequence)). Same number of ranks only; the expert reshard plan is experimental and nothing applies it. A rank that hangs without exiting is not tested |
| Telemetry | ✅ | Push CI: `test_telemetry.py` | JSONL; TensorBoard, Prometheus, WandB sinks (WandB mocked) |
| `train.py` loop | ✅ Smoke run: CPU, 1 rank; 1× T4. ✅ 4× T4, NCCL, dp=2 × ep=2: one 300-step run, tiny model | Manual: `test_smoke_e2e.py`, `moe train --smoke`; 1× T4 smoke run at `ab6616d` and `fe2331c` (`train.py --smoke`, rc 0). 4× T4 at `93009ce`: parity and convergence ran in the evidence harness (`benchmarks/train_evidence.py`), which reuses `train.py`'s `_get_lr`, `load_corpus`, `micro_batch`, `train_step`; kill and resume ran `train.py` itself under torchrun (`benchmarks/kill_resume.py`), every rank logging "Resumed at step 151" ([results](evidence/train_evidence_results.md)) | Tiny model: hidden 128, 2 layers, 8 experts, float32; one run. No CI job runs it |
| `moe` CLI | ✅ | Push CI: `test-cpu` runs `moe --help`, `moe info`, `moe validate` | Editable install from a checkout only |
| Docker, Kubernetes | Not run | None | Manifests only |
| Chaos B (storage stall) | ✅ Manual | `chaos-b` job, run 46799754494 (2026-12-02): 10 passed; [`RESULTS.md`](../RESULTS.md): 10/10 (June) | The job's pass/fail check counted 0/0 until 0bfb3a0 (log lines: [`evidence/chaos_b_ci_log_46799754494.txt`](evidence/chaos_b_ci_log_46799754494.txt)); the pytest summary of that run shows 10 passed |
| Chaos A (node kill) | ✅ Manual, CPU/Gloo; ✅ NCCL, recovery-time difference | [Chaos scenario A](#chaos-scenario-a): 20/20 with a fresh rendezvous store per restart; 2/20 with torchrun's shared store. NCCL on 4× T4: see [GPU runs](#gpu-runs-modal) | Not in CI; the chaos harness does not run `train.py` (a separate kill-and-resume run of `train.py` is in [Multi-GPU training evidence](#gpu-runs-modal)). NCCL, all on 4× T4: at `c9c551c` (backend recorded, `nccl` on `cuda` for all 8 workers of every run), fresh store: 20/20 recovered within 60 s (27.6 / 29.2 / 31.0 s min / median / max); shared store: 10/10 recovered within 130 s (27.8 / 88.8 / 90.7 s). Earlier: fresh store 20/20 within 240 s at `fcd9582` (backend inferred, not recorded); at `f0eb056`, 240 s limit, 17 passed, 1 failed, 1 passed, run 20 not completed, failure detail lost; shared store 5/5 within 120 s at `f0eb056`. On NCCL the fresh store shortens recovery; the shared store had no failures in 15 runs. That the default fails is a CPU/Gloo result only |
| Multi-GPU (NCCL) | ✅ 2, 4 and 8 GPUs, one node (8: EP tests only) | [GPU runs](#gpu-runs-modal) | All 2-rank cases pass on 2× T4 and all 4-rank cases on 4× T4; the EP tests on 8× L4 |
| Multi-node | ❌ | None | |

## Chaos scenario A

![Chaos scenario A](figures/chaos_a.svg)

<!-- BEGIN GENERATED: explain-chaos (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

Top panel, CPU/Gloo (torchrun, 4 CPU ranks, rank 2 SIGKILLs itself at step 3, --max-restarts=2): each row is one setting and environment; the dot is the fraction of runs that recovered and finished with exact token counts and identical weights, and the bar is the Wilson 95% interval for that fraction given the number of runs.

- Shared store (torchrun default), WSL2 (2026-12-01): 2/20, 3–30%.
- Fresh store per restart, WSL2 (2026-12-01): 20/20, 84–100%.
- Shared store, native Ubuntu (2026-12-02): 1/20, 1–24%.
- Fresh store, native Ubuntu (2026-12-02): 20/20, 84–100%.

Bottom panel, NCCL on 4× T4 at `c9c551c`: one dot per run at its time to recover and finish; the orange tick is that arm's per-run limit. Every worker recorded the NCCL backend on a CUDA device.

- Fresh store per restart: 20/20 within 60 s; 27.6 / 29.2 / 31.0 s (min / median / max).
- Shared store (torchrun default): 10/10 within 130 s; 27.8 / 88.8 / 90.7 s (min / median / max).
- Earlier, `f0eb056`, fresh store, 240 s limit: runs 1–17 passed, run 18 failed (cause lost), run 19 passed, run 20 cut off by the step timeout. Per-run times were not recorded.

Earlier CPU record: RESULTS.md records ~17/20 from a June 2026 manual run on an i9 workstation. The torch version and exact count were not recorded, so it is not charted.
Per-run outcomes: `docs/evidence/chaos_a.json` and `gpu_runs/results/`.

</details>
<!-- END GENERATED: explain-chaos -->

`torchrun` starts 4 CPU ranks; rank 2 sends itself SIGKILL at step 3; the
agent restarts the group (`--max-restarts=2`), which resumes from the sharded
snapshot and must finish with exact token counts and bit-identical weights.
Per-run outcomes: [`evidence/chaos_a.json`](evidence/chaos_a.json).
Environments: WSL2 Ubuntu 24.04 on an i9-9900, Python 3.12.3, 2026-12-01,
commit `ad81c23`; and GitHub's ubuntu-22.04 runners (native Linux),
Python 3.11, 2026-12-02, run 46799754494. Both torch 2.14.1+cpu, Gloo on
loopback.

| Setting | WSL2 | Native Ubuntu |
|---|---|---|
| Shared rendezvous store (torchrun default) | 2/20 (3–30%) | 1/20 (1–24%) |
| `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1` | 20/20 (84–100%) | 20/20 (84–100%) |

The failure is not specific to WSL2.

- **With torchrun's shared rendezvous store (its default): 2/20.** Every
  failure happened after the restart, while the new workers formed their
  process group. torchrun keeps one TCP store across restarts, and the
  process-group keys are not namespaced per restart, so new workers can read
  the dead workers' peer addresses. In 17 of 18 failures some ranks got
  `Connection refused`, retried under a new group name and never met the
  ranks still waiting in their first attempt. In the other one all four ranks
  blocked in their first attempt with no error.
- **With `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`: 20/20,** with no retry in any
  run. torch 2.14.1 reads the variable in
  `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py`: at line 1146
  (`use_agent_store` returns False, which the agent passes to workers as
  `TORCHELASTIC_USE_AGENT_STORE`, so rank 0 of each worker generation starts
  its own TCPStore in `rendezvous.py`, `_create_c10d_store`) and at line 1194
  (`next_rendezvous` builds the store info per round instead of reusing the
  TCP store server created in the first round). The chaos harness, `scripts/launch.sh`, the docker-compose file and
  the Kubernetes config map now set it.
- `train.py` initialises its process group the same way, so the shipped
  launchers carry the setting. No chaos scenario restarts `train.py`; the
  kill-and-resume run of the training evidence does, once, under torchrun with
  this setting on 4× T4 (NCCL), as recorded in
  [`evidence/train_evidence_results.md`](evidence/train_evidence_results.md).
- `RESULTS.md` records ~17/20 from a June 2026 run on an i9 workstation.
  Its torch version and exact count were not recorded, so it is kept as a
  historical figure and not charted.

## GPU runs (Modal)

Single node, one container per stage, torch 2.14.1+cu126, NCCL 2.29.3.
Result files, JUnit XML and failure output are in
[`gpu_runs/results/`](../gpu_runs/results/); cost per run is in
[`gpu_runs/ledger.md`](../gpu_runs/ledger.md).

Engine code is the same in every run of 2026-12-03: `moe-engine/pkg` and
`moe-engine/configs` do not differ between `0466845`, `fcd9582`, `f0eb056`,
`c9c551c`, `50b3236`, `da503e4` and the PR #10 head (`git diff --stat`, empty).
Those commits differ only in tests, the test harness and `gpu_runs/`.
The runs' commits are on PR #10; PR #10 head `30ecff3`, squash-merged as
`b2f8f78` (same tree as `30ecff3`).

| Stage | Commit | Result | What it covers |
|---|---|---|---|
| 4× T4, NCCL, `train.py`, one rank killed | `a831769` | ✅ R1–R4 passed (one run) | 2027-01-01. 3,000 steps, rank 2 killed once the log passed step 1,510 (seen at step 1,516; its last logged step was 1,519). torchrun restarted every rank, all resumed at step 1,501, steps 1,501–1,519 ran again with the same losses, exit code 0. The attempts ran 80.7 s and 77.8 s, both past the 30 s after which the old health check misfired. 39.8 s from the kill to the first new step, 30 s of it torchrun waiting before SIGKILL |
| 2× T4, NCCL, `train.py`, nobody killed, after the fix | `eb04127` | ✅ exit code 0 (one run) | 2027-01-01. 2,000 steps, each once on both ranks, 72.3 s; no failed barrier, no rank reported dead, no recovery |
| 2× T4, NCCL, `train.py`, nobody killed, before the fix | `0bb1697` | ❌ crashed after step 900 (one run) | 2027-01-01. Same command. `monitored_barrier` failed at every check because NCCL does not support it; 30 s after the start both healthy ranks were reported dead and went into recovery, the next step hung for about a minute, and the job ended with exit code 1 |
| 2× L4, NCCL, profiler trace | `961d5e3` | ✅ valid; comm/compute overlap 0 | One forward+backward layer step at ep=2 with the comm stream on and off. Stream and NCCL control pairs passed (positive 196.6 ms and 9.7 / 5.1 ms of overlap, negatives 0). The layer step shows 0 µs of overlap on both ranks in both modes |
| 2× L4, NCCL, profiler trace | `6e699ec` | ❌ invalid | Both positive controls showed 0 overlap: the first matmul launched about 100 ms after the other kernel had finished (first-use cold start). Layer result not read |
| 8× L4, NCCL | `9351b62` | ✅ 13 passed, 0 skipped (one run); control failed as required | One run of the ep=8 degenerate-routing sweep (6 cases: forward and gradients, plus 1 capacity check), world size 8, every rank on NCCL. Control: the same forward test on a copy with the expert output ×1.01 failed on all 8 ranks (relative error 1.0e-02). `moe_layer.py` SHA-256 checked against the commit. 8× T4 was tried first and got no container in 10 minutes |
| 4× T4, NCCL, Chaos A | `c9c551c` | ✅ fresh store: 20/20 within 60 s; shared store: 10/10 within 130 s | Time to finish a run with one worker killed: fresh store 27.6 / 29.2 / 31.0 s (min / median / max); shared store 27.8 / 88.8 / 90.7 s (9 runs at 87.5–90.7 s, one at 27.8 s). Every worker of every run recorded `nccl` on a `cuda` device. Each run's record was written as it ended |
| 4× H100, NCCL | `50b3236` | ✅ 98 passed, 179 skipped (2- and 8-rank) | The 4-rank cases that did not run at `fcd9582`, including the one that hit the store timeout there: TP, SP, the FSDP2 layouts incl. dp=4, ep=4 empty-batch and degenerate routing, gradient checks, grad-sync and train-step. 52 store setups, 0 connect timeouts. `pkg/` is identical to `fcd9582` |
| 1× H100 | `da503e4` | ✅ 63 passed, 1 skipped | Triton kernel tests on sm_90 (Triton 3.8.0); the skip needs 2+ GPUs, as on T4 |
| 4× T4, NCCL, Chaos A | `f0eb056` | ⚠️ fresh store, 240 s limit per run: 17 passed, 1 failed, 1 passed, run 20 not completed; shared store: 5/5 recovered within 120 s | The fresh-store step hit its 800 s budget during run 20 and its JUnit was lost, so the failure's detail and that step's backend records are not available. In the shared-store step every worker recorded `nccl` on a `cuda` device; runs took about 78 s each |
| 4× H100, NCCL | `fcd9582` | ❌ 21 passed, 1 failed (stopped at first failure); 2-rank empty batch 6 passed; PP gradients 3 passed | 21 ep=4 forward cases pass. `ep4-E10-k2-bal-drop` failed on a TCPStore connect timeout: no rank, including rank 0, which hosts the store, logged `store_connected`. The other 4-rank cases (layouts incl. dp=4, TP, SP, the ep=4 empty-batch and sweep cases, gradient checks) did not run on H100 |
| 4× T4, NCCL bundle | `fcd9582` | ✅ 19 + 3 passed; Chaos A 20/20 | FSDP2 dp=4 layouts and the 5 empty-batch cases; the PP gradient tests (pp=2, pp=3, dp2×pp2); Chaos A with a fresh store per restart. `CHAOS_BACKEND=nccl` was configured; the backend each worker used was not recorded |
| 4× T4, NCCL bundle | `0466845` | ❌ 19 + 3 passed; Chaos A stopped after 3 errors | 3 Chaos A runs passed, then each errored at teardown (`pgrep` missing in the image; fixed in `fcd9582`) |
| 1× T4 | `ab6616d` | ✅ 63 passed, 1 skipped | Triton kernel tests on CUDA, `train.py --smoke`, router benchmark with an eager PyTorch GPU baseline |
| 2× T4, NCCL | `ab6616d` | ❌ hang | An EP all-to-all hung: CUDA-stream ordering bug, fixed in `fd594c9` |
| 2× T4, NCCL | `865b322` | ❌ 150 passed, 3 failed | Test-harness bugs (CPU generators under a CUDA default device), fixed in `86e0414` |
| 2× T4, NCCL | `12e17cd` | ✅ 161 passed, 105 skipped | Every 2-rank case, including the degenerate-routing sweep added since `ed2e243` |
| 2× T4, NCCL | `ed2e243` | ✅ 153 passed, 90 skipped | Every 2-rank case of the differential, comm-op, grad-sync and train-step tests |
| 4× T4, NCCL | `2e66221` | ✅ sweep 23 passed; 4-rank set 106 passed | Every 4-rank case, with gradient checks, and the degenerate-routing sweep at 2 and 4 ranks. No store timeout; per-rank store connect took 1.6 s median and 2.4 s at most |
| 4× T4, NCCL | `0bf8eec` | ❌ 23 passed, 1 failed (stopped at first failure) | The two `ep4-E5-k1-imbal` cases that hung on `ed2e243` complete. `ep4-E10-k2-imbal-drop` failed on a TCPStore connect timeout before its process group formed |
| 4× T4, NCCL | `ed2e243` | ❌ 85 passed, 6 failed | All 21 4-rank layout tests (dp2×ep2, dp2×sp2, ep2×sp2, with aux losses and clipping) and 22 of 24 ep=4 forward cases pass. 5 EP cases hung (an EP rank with no tokens skipped the backward all-to-alls; fixed in `a629aba`, which CPU CI had missed); 1 TCPStore connect timeout, cause not determined |

The GPU runs found three defects the CPU CI did not: the stream ordering
(CUDA only), the empty-rank backward (also on Gloo, but no CPU case produced
an empty rank until the sweep added in `a629aba`), and the harness's mixing
of CPU generators with a CUDA default device.
On the code before `a629aba`, 17 of the sweep's 23 tests fail on CPU/Gloo
(8 cases × forward and gradients, plus 1 capacity check) and the 6 tests of
the two capmin cases pass; per-test results of two runs:
[`evidence/empty_rank_sweep_pre_a629aba.json`](evidence/empty_rank_sweep_pre_a629aba.json).

<!-- train-evidence:begin -->
### Multi-GPU training evidence (4× Tesla T4, 93009ce)

One pre-registered 300-step run on 4× Tesla T4 over NCCL, dp=2 × ep=2, float32,
tiny model, 233,381-byte corpus.
Parity with a single-device reference: parity within the pre-registered tolerances (max |Δ| 6.0e-07
over 300 steps). Convergence: learned the corpus beyond a unigram model (held-out 2.798 nats against
3.554). Kill one rank and resume: resume after a killed rank works, for this run. Details, controls and
scope: [`evidence/train_evidence_results.md`](evidence/train_evidence_results.md). Not shown by this
run: a kill during a checkpoint write (a separate run below), bf16, larger scale, timing.
<!-- train-evidence:end -->

<!-- torn-checkpoint:begin -->
### Kill during a checkpoint write (4× Tesla T4, c02a8f7)

One pre-registered run on 4× Tesla T4 over NCCL: rank 2 killed while
writing a checkpoint, the other ranks' files of that step already written.
Reading: after one rank was killed while writing a checkpoint, every rank resumed from the newest complete step on 4× Tesla T4 over NCCL, with matching losses, in this run (re-run steps max |Δloss| 0.0e+00, bound 1.0e-04).
The control (the step choice before the fix, same fault) failed T2, as the pre-registration requires: 0 of 4 ranks resumed at step 101, torchrun exit code 1.
The returned file holds the driver's checks, not the workers' logs, so it
does not show which step the control's ranks chose or the error that stopped
them; it shows the exit code and that no step was logged after the restart.
Assumes one store holding every rank's files. Details:
[`evidence/torn_checkpoint_results.md`](evidence/torn_checkpoint_results.md).
<!-- torn-checkpoint:end -->

**Not yet verified**, each with the kind of gap it is:

- Training in bf16 or fp16: not supported. `train.py` refuses both, because
  there are no float32 master weights yet and FSDP2 with dp > 1 stops at the
  first step (seen on CPU, torch 2.14.1+cpu). Every shipped config is float32.
- A TCPStore connect timeout at 4 ranks on Modal: a rank's store client
  could not reach rank 0's store within its connect timeout (30 s at
  `ed2e243` and `0bf8eec`, 120 s at `2e66221` and `fcd9582`, 60 s with one
  retry at `50b3236`). Counts per run, tests run on
  4× T4: 1 of 91 at `ed2e243` (`dp2-tp2` token count), 1 of 24 at `0bf8eec`
  (`ep4-E10-k2-imbal-drop`), 0 of 129 at `2e66221` (120 s store timeout,
  per-rank logging: 220 connects, 2.4 s at most). On 2× T4: 0 of 306 tests.
  On 4× H100: 1 of 22 at `fcd9582` (`ep4-E10-k2-bal-drop`), 0 in 52 store
  setups at `50b3236` (same case passed there). The clean run is consistent
  with the earlier rate (3 in 266 4-rank tests on Modal, about 1%): at that
  rate, zero in 52 has about a 55–60% chance even if nothing changed, so it is
  not evidence of a fix. At `fcd9582` all four ranks
  logged `start` at 2.8 s and none, including rank 0, which hosts the store,
  logged `store_connected`, so rank 0 stalled in CUDA device setup or in
  creating the store (a `cuda_ready` log line now separates the two). Not
  seen on Gloo/CPU, including a 52-minute repro on 2026-12-03 of the whole
  Gloo differential file: 9 runs × 257 tests = 2,313 test executions, idle
  and with 12 busy-loop processes, 0 connect failures, 5.0 s longest connect. The store is
  created by the test harness, not by engine code: `dist.TCPStore(...,
  is_master=rank == 0)` in `_entry`, `moe-engine/tests/_differential.py`
  line 334 at `fcd9582` (line 355 now). Rank 0 hosts it on a port the parent
  takes from `_free_port()` (line 301), a socket bound to `127.0.0.1:0` and
  closed before the workers start. Hypothesis, not a diagnosis:
  `_free_port()` releases the port before rank 0 binds it, so another
  process could take it in between. Observation, not a diagnosis: on CPU, a
  port held by a listener that accepts but never answers made both ranks,
  rank 0 included, hang past a 5 s store timeout. *Cause not determined.*
- FSDP2 at dp > 4. *No test case yet* (needs 8 ranks).
- The Chaos A run 18 failure at `f0eb056` (4× T4, NCCL, fresh store). This
  is a separate item from the harness store timeout above: Chaos A uses
  torchrun's rendezvous, not the differential harness's store. Known: it was
  the 18th of 20 runs; the 17 before it and the 19th passed; the timing (19
  runs and part of a 20th filling the 800 s step budget, at about 28 s per
  passing run) fits a run that used its full 240 s limit, but that is an
  inference. Not known: the error, which rank or generation failed, and the
  backend it used: the step was cut off and its JUnit was not written.
  *Cause not determined; detail lost.*
- A rank that hangs without exiting. *No test case yet.* By PyTorch's defaults the
  other ranks notice after 10 minutes on NCCL (30 on Gloo).
- Multi-node. *Needs hardware:* more than one node.
- Chunked comm/compute pipelining. *Not implemented:* a forward-pass restructure with the host syncs removed.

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
