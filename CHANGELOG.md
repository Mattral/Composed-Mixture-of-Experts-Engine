# Changelog

All notable changes to this project are recorded here. Verification claims
state the environment they were run in; nothing below was run on a GPU, with
NCCL, or across multiple hosts unless it says so.

## Unreleased

### CI
- **`test-multiprocess` job.** Runs on every push the tests the Tier-0 name filter deselects (`2rank`, `multiprocess`, `distributed_invariants`): 2-rank TP, SP and EP layer tests, the 2-process invariants, and multi-process pipeline parallelism. Same files and `cpu` marker as Tier-0 with the filter inverted; CPU/Gloo, torch 2.14.1. Before the docs were changed it passed 10 local runs (WSL Ubuntu, 18 passed each) and its push and rerun attempts in GitHub Actions.
- `test_column_row_parallel_2rank_numerically_correct` used the fixed port 29510; it now takes a free port.
- The lint job fails if the generated status counts or figures are out of date.

### Fixed
- **`train.py` sent healthy multi-GPU jobs into recovery.** Every 50 steps it called `dist.monitored_barrier`, which an NCCL-only process group does not support, so every check failed and 30 s after the start all ranks counted as dead. On 2× T4 (one run, `0bb1697`) both ranks went into recovery at step 900 and the job crashed. The health check and `ElasticTrainerHarness.recover()` are removed; recovery after a dead worker is torchrun's restart plus the newest complete checkpoint, as before. After the fix, one run each: 2,000 steps on 2× T4 with nobody killed (`eb04127`), and 3,000 steps on 4× T4 with rank 2 killed once the log passed step 1,510 (`a831769`). New test: `test_false_recovery.py`. The unread settings `elastic.health_check_interval_s` and `elastic.drop_grace_period_s` are gone; configs that still have them load. A rank that hangs without exiting is found only by a collective's timeout, and on CPU/Gloo that can now take longer than before ([limits](docs/ARCHITECTURE.md#fault-recovery-sequence)).
- **Docs on recovery.** They described eviction, expert resharding and a reload from S3 that `train.py` never did. They now describe the restart, and say that `latest_step()` looks at the local tier only.
- **Resume after a rank was killed while saving.** `AsyncCheckpointer.latest_step()` returned the highest step named by any file under `ckpts/`, including a step a killed rank never finished and that rank's `.tmp` file, so a restart picked a step the killed rank had no file for. A step now counts only when every rank of its `world_size` (recorded by `save()`) wrote both its `.pt` and its `.meta.json`; `load()` fails if the meta file is missing; pruning never deletes the newest complete step; when no step is complete but incomplete ones exist, `latest_step()` logs a warning naming the newest incomplete step and the missing files. The rule assumes one store that holds every rank's files (one node, or a filesystem shared by all nodes); node-local checkpoint directories on several nodes are not covered. On CPU/Gloo (torch 2.14.1+cpu), `test_torn_checkpoint.py` kills one of 4 ranks during its save; before the fix the resume picked the torn step (output in `docs/evidence/torn_checkpoint/`). On 4× T4 with NCCL at `c02a8f7` (one run, rank 2 killed during its save, one kill point), every rank resumed at the newest complete step and the control with the old step choice failed as required: [`docs/evidence/torn_checkpoint_results.md`](docs/evidence/torn_checkpoint_results.md).
- **Chaos scenario A hang after a restart.** torchrun keeps one rendezvous TCP store across restarts by default, and process-group keys are not namespaced per restart, so the restarted workers could read the dead workers' peer addresses and block forming the group. On CPU/Gloo with torch 2.14.1+cpu: 2/20 runs recovered with the default on WSL2 and 1/20 on GitHub's ubuntu-22.04 runners; 20/20 on both with `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`. The chaos harness, `scripts/launch.sh`, the docker-compose file and the Kubernetes config map now set it. Earlier docs attributed the failures to a Gloo race and planned a switch to NCCL. On NCCL (4× T4) the default store recovered in all 15 runs, more slowly: 10/10 at `c9c551c` with a median of 88.8 s, against 20/20 at 29.2 s with a fresh store, and 5/5 at `f0eb056`. No chaos scenario restarts `train.py`.

- **EP all-to-all on CUDA streams.** The count exchange ran on the dedicated comm stream but was read on the current stream without a wait, and the dispatch and combine all-to-alls did not wait for the current stream that wrote their inputs. Under NCCL on 2× T4 (Modal, torch 2.14.1+cu126), `test_ep_forward_matches_dense[ep2-E8-k1-imbal-drop]` hung in an all-to-all (run `ap-6gOLYVHUc2V6fh1andmSz3`). With the fix (865b322), all 2-rank cases of `test_differential.py` pass on NCCL (`ap-UH12tYaOnD461NeFZsBuab`); 4-rank cases have not run on GPUs. Cost of both runs: $0.34.
- **EP rank with no tokens.** `DistributedMoELayer` joined the autograd graph only when a local expert ran, so an EP rank that received no tokens for its experts skipped both backward all-to-alls while its peers entered them: a hang under NCCL (4× T4, `ep4-E5-k1-imbal`, run `ap-WWey2sMdNlcrJA0GgbuyiP`), "Connection closed by peer" on Gloo, and no input gradient for that rank's tokens. Fixed in `a629aba`. A degenerate-routing sweep (every token to one expert at ep=2 and ep=4 with E=4, 5 and 8; fewer tokens than ranks; minimal capacity) now runs in the differential job: 17 of its 23 tests failed on Gloo before the fix, including the evenly split E=4 and E=8 cases, and all pass after it. On 4× T4 with NCCL (`2e66221`, run `ap-znPjEKNfFtZIDxIBQhWi4G`) all 4-rank cases and the sweep pass.
- **NCCL test harness.** Under `MOE_TEST_BACKEND=nccl`, two `test_grad_sync` workers and `train.micro_batch` (via `test_train_step`) drew from CPU generators while CUDA was the default device; this failed three tests on 2× T4 and is fixed in the tests. `run_multiprocess` now terminates its workers when a case is interrupted.
- **Chaos B check.** The `chaos-b` job counted `PASSED` lines that the repo's `-q` default suppresses, so it reported 0/0 and passed. It now counts from the JUnit XML and requires 10 of 10.

### Changed
- **`train.py` refuses `bfloat16` and `float16`.** The model is built in the config dtype, so weights, gradients and AdamW state were stored in bf16 (no float32 master weights), and with dp > 1 FSDP2 stopped at the first forward pass ("FSDP expects uniform original parameter dtype") because the root unit holds bf16 weights next to the fp32 norm weights. Seen on CPU with torch 2.14.1+cpu; no bf16 run was on a GPU. `train.py` now exits before it starts the process group and says why. `configs/default.yaml`, `configs/large_scale.yaml` and the `model.dtype` default are float32. New tests: `test_supported_dtype.py`; two strict expected failures, one for the bf16 weights and one for the FSDP2 stop at dp=2 (`test_grad_sync.py`), which the fix must turn into passes.
- **bf16 on float32 master weights.** `model.dtype: bfloat16` is accepted again, now with parameters, gradients and AdamW state in float32: the model is always built in float32, and `train_step` runs the forward pass under `torch.autocast(dtype=torch.bfloat16)`. Routing runs with autocast off, on float32 input. The TP all-reduce of the experts' partial outputs carries bf16; EP all-to-alls carry float32. `train.py` passes no FSDP2 mixed-precision dtype, so bf16 compute is the same at every layout, including dp = 1 (no FSDP2 there); FSDP2 all-gathers stay float32. `float16` is still refused (no loss scaling). On CPU/Gloo, torch 2.14.1+cpu: seven `bf16-*` layout cases in `test_differential.py` (single, dp2, ep2, sp2, dp2-ep2, dp2-sp2, ep2-sp2) match the float32 dense reference within 3e-2 relative error; the float32 cases stay at their tolerance. One `train_step` of the real model (two layers, auxiliary losses, clipping) in bf16 matches the same step in float32 within the same tolerance (`test_supported_dtype.py`). The two strict expected failures of the refusal above are replaced by passing tests. A bf16 checkpoint from an older dp = 1 run loads into the float32 parameters with a silent upcast. No bf16 run on a GPU.
- **Tested torch version stated.** `requirements.txt`, `pyproject.toml` and the CPU Docker image require `torch>=2.14.1` instead of `>=2.5.0`, which nothing tested, and the GPU Docker image starts from `pytorch/pytorch:2.14.1` instead of 2.6.0 (tag checked on Docker Hub; the image was not built). The A100 notebook's validated stack, torch 2.8.0, is now below the floor, so its install step upgrades torch. CI runs 2.14.1 in the differential, multi-process and Chaos A jobs, and the newest release in the others (2.16.0 on 2027-01-01, run `53150675002`).
- **Router default on GPU.** CUDA tensors now route with eager fp32 PyTorch by default; the Triton kernel is opt-in (`MOE_ROUTER_BACKEND=triton`, or `backend="triton"` on `moe_topk_route` and `MoERouter.forward`). Measured on T4, A100 and H100, eager was faster at every shape. `MOE_ROUTER_STRICT=1` makes a Triton request that cannot run, or a kernel exception, raise instead of falling back to the fp64 reference path. `RouterProfile.router_path` and a `router_path` field on every benchmark row record the path that ran; the benchmark's Triton rows run strict. CPU routing is unchanged (fp64 reference path). On 1× T4 (`fe2331c`): kernel tests pass with Triton selected, `train.py --smoke` runs on the eager path, and the benchmark rows record their path.

### Added
- `test_pp_multiprocess_dp2_pp2_grads_match_dense`: 4 processes, dp=2 × pp=2 on one DeviceMesh. Each DP replica pipelines its own micro-batches, stage gradients are summed over DP with `sum_over_data_ranks`, and outputs and gradients match a dense reference. The test fails if the DP sum is removed. Pipeline parallelism with EP or TP, and inside `train.py`, is still untested.
- `moe` console script (`pkg.cli:main`). It runs `scripts/cli.py` from the source tree, so it works for an editable install from a checkout and exits 1 with a message otherwise. `test-cpu` runs `moe --help`, `moe info` and `moe validate configs/`.

- `MOE_TEST_BACKEND=nccl` runs the differential, comm-op, grad-sync and train-step tests with one CUDA device per rank (default `gloo`, unchanged). Cases needing more ranks than GPUs skip; `MOE_TEST_MIN_WORLD` skips smaller cases.
- `router_fwd_torch` in `benchmarks/run_benchmark.py`: an eager PyTorch fp32 router on the GPU, as a GPU baseline for the Triton kernel. It runs only with `--cuda`.
- **Router GPU baselines measured.** Eager PyTorch on the same GPU is faster than the Triton forward kernel at every shape: Triton at 0.58–0.86× on a T4, 0.20–0.59× on an A100 (two runs) and 0.44–0.61× on an H100, and also slower at fp16 and bf16 on the A100 and H100. The 80.1× and 56.0× figures are ratios against the CPU reference path. The H100 run is the kernel's first on Hopper (benchmark only). Results in `RESULTS.md`; runs in `gpu_runs/ledger.md`.
- `--baselines` for `benchmarks/run_benchmark.py --cuda`: Triton and eager at fp16 and bf16, and `torch.compile` of the eager router at fp32.
- `chaos-a` CI job (`workflow_dispatch`, input `run_chaos_a`): Chaos A 20 times with the shared and 20 times with a fresh rendezvous store, on ubuntu-22.04.
- `gpu_runs/`: a Modal harness for single-node GPU stages, with per-run result files and a cost ledger. `modal` is not a package dependency.

### Documentation
- `docs/status.md` is the one place for test counts and per-component evidence. Its counts block, `docs/figures/evidence_matrix.svg` and `docs/figures/router_throughput.svg` are generated by `docs/figures/make_figures.py` from `docs/evidence/evidence.json` and the committed GPU result JSON. Other docs link to it instead of repeating counts.
- The README is shorter and links into `docs/`. The A100 router tables moved from the README to `RESULTS.md`. The T4 chart `router_throughput_gpu_v0_3_2.png` plotted the CPU and GPU rows as one line labelled GPU; the README uses the generated router chart instead, and the PNG is removed. The T4 notebook still generates its own copy.
- `moe-engine/README.md` (the package readme in `pyproject.toml`) is a short package description that links to the root README, instead of a hand-synced copy of it.

## v0.3.4 — 2026-11-24

Version labels move to 0.3.4 (`pyproject.toml`, `pkg.__version__`, `CITATION.cff`, Docker and Kubernetes image tags, doc headers). `paper/README.md` lists where the v0.3.3-era drafts differ from the code; the drafts themselves are unchanged. Tagged only; no GitHub release.

### Pipeline parallelism (2026-11-23)

#### Fixed
- **F16 — multi-process pipeline parallelism.** `PipelineStage.run_1f1b_distributed` did not run across processes. Three defects, each enough to stop it:
  - Non-first stages took the micro-batch count from their own, empty, `micro_batches` list and scheduled nothing. The first stage now passes the count down the pipeline before the schedule.
  - Non-first stages sized receive buffers from `micro_batches[0]`. The activation header now carries `[stage_id, mb_index, dtype, ndim, shape]`; the receiver checks the stage and micro-batch index and allocates from the header, so a stage may change the activation shape.
  - The last stage looked up losses with a wrong offset and skipped the early micro-batches, and every non-first stage stashed the received tensor from before `requires_grad_`, so no input gradient was ever sent upstream. Losses are indexed by micro-batch, the stashed input is the gradient-tracking leaf, and a stage whose input received no gradient sends zeros so its predecessor never blocks.

#### Added
- `tests/test_pipeline_parallel.py::test_pp_multiprocess_2stage_grads_match_dense` and `test_pp_multiprocess_3stage_shape_change_grads_match_dense`: outputs and every stage's weight gradients against a dense single-process reference, at 2 stages and at 3 stages with a width change. Both fail on the previous code.

#### Verification
CPU + Gloo, torch 2.14.1+cpu, WSL Ubuntu, Python 3.12: all 4 `test_pp_multiprocess_*` tests pass, in 5 repeated runs. All 17 tests the Tier-0 name filter deselects pass. Tier-0 is `417 passed, 3 skipped, 17 deselected, 1 xfailed`. No CI job runs the multi-process pipeline tests. Not verified: Windows (ADR-010 reported a hang there before this fix), NCCL, GPU, pipeline parallelism combined with DP/EP/TP or used from `train.py`.

### Documentation (2026-11-23)

The README, `roadmap.md`, `docs/testing.md` and `docs/ARCHITECTURE.md` were checked against a fresh CPU run of every test file (torch 2.14.1, Gloo) and against `.github/workflows/ci.yml`. Other docs that repeat the Tier-0 count or the CLI commands were updated to match.

- **Test label.** `test_mock_dist.py::test_all_to_all_2ranks` runs in one process (threads over `MockDistEnv`), but the Tier-0 name filter for multi-process tests deselected it, so no CI job ran it. It is renamed `test_all_to_all_two_threads`. Tier-0 was then `417 passed, 3 skipped, 15 deselected, 1 xfailed` (17 deselected after the pipeline tests below were added). The differential job is unchanged at `243 passed`. No test logic changed.
- **Pipeline parallelism.** The two `test_pp_multiprocess_*` tests fail on Linux; multi-process pipeline parallelism is now listed as open in the README, which had marked it 2-rank verified. The cause is described in `roadmap.md`. ADR-010 reports a hang on Windows; that was not re-checked.
- **Sequence parallelism.** The fused `next_weight` path is described as zero collectives for a replicated weight (ADR-007), replacing "halves collectives" in the README and `docs/ARCHITECTURE.md`.
- **FSDP2.** Expert weights are described as sharded over DP (expert-data-parallel, ADR-011), replacing "excluded from sharding".
- **Kernel numerics count.** `test_kernels_numerics.py` has 31 cases; docs that said "30 configs" now say 31 cases.
- **Evidence per row.** Each row of the README status table names the CI job, test file, manual run or ADR behind it. Rows without a test now say so: CUDA-stream overlap, Docker, Kubernetes, the CLI. The `docker`, `test-gpu` and `chaos-b` jobs have no recorded `workflow_dispatch` run.
- **Multi-process tests outside CI.** 15 tests remain deselected by the Tier-0 name filter and run in no CI job: 13 pass and 2 (pipeline) fail. The README, `roadmap.md` and `docs/testing.md` list them and the command to run them.
- **CLI.** `pyproject.toml` declares no console script, so `moe ...` is not installed. The README now uses `python scripts/cli.py ...`.
- **Versions and lists.** The README banner named v0.3.3 (pre-release, 2026-11-20) at the time. The M1, M2 and documentation entries below are grouped under v0.3.3, the tag that contains them. `roadmap.md` gains a section for the October 2026 correctness work. The README lists all eleven ADRs.

## v0.3.3 — 2026-11-20 (pre-release)

Everything since v0.3.2. The August 2026 tensor-parallel, sequence-parallel and dispatch fixes are recorded in ADR-007, ADR-008 and ADR-009; the CI fixes and load-balancing work in `roadmap.md`.

### Documentation (November 2026)

Claim wording in the docs now matches what the repository shows. No new measurements were added. Workflows, Makefiles, and compose files were not changed.

- **Speedups.** On first mention, 80.1× (T4) and 56.0× (A100) are versus the CPU reference path. There is no GPU baseline comparison yet. The CPU baseline differs by host (0.056 M tok/s in the T4 table, 0.183 M tok/s in the A100 table). The 80.1× figure matches the unrounded `tokens_per_sec` ratio in `moe-engine/benchmarks/gpu_results_t4.json` (4,454,377 / 55,599). Dividing the rounded T4 cells (4.454 / 0.056) gives about 79.5×. The A100 router cells are the rounded `tokens_per_sec` values in `moe-engine/benchmarks/gpu_results_a100.json`: forward at N=4096 is 56.0× (CPU 0.183 M tok/s, GPU 10.240 M tok/s); forward+backward at that shape is 38.4×; the smaller forward rows are 1.80×, 5.65×, and 11.80×. T4 figures are unchanged.
- **Not yet validated.** A superlinear speedup claim, a ~40% collective-cost reduction at EP=8, a ~2.7× lower memory-traffic claim, and a zero-cost telemetry claim are marked not yet validated where the living docs stated them as results. The speedup paragraph in `moe-engine/benchmarks/BENCHMARKS.md` says the table is versus the CPU reference path, with no GPU baseline comparison yet. The GPU badge is scoped to single-GPU router kernels (T4, A100). `configs/default.yaml` is a production-scale shape (H=4096, E=64, dp=8, ep=8) and has not been run.
- **Chaos.** Scenario A is recorded as recovering in ~17 of 20 runs. Failures are attributed to a Gloo race in containers. Scenario B is recorded at 10/10 from a manual run. The Chaos job is `workflow_dispatch` only and does not run on push CI.
- **CI.** The GPU, Docker, and Chaos jobs are `workflow_dispatch` only and were skipped on the latest push. Push CI is the CPU suite (Tier-0 416 passed, 3 skipped, 16 deselected, 1 xfailed; differential 243 passed, run 41009438945). mypy is `continue-on-error` and reported errors on that run.
- **Validation scope.** Current validation is single-GPU (T4, A100) and 2-rank CPU. Multi-node and 8+ GPU runs remain open.
- **A100 chart.** `moe-engine/benchmarks/router_throughput_A100.png` is replotted from `moe-engine/benchmarks/gpu_results_a100.json`. The N=4096 forward callout is 56× versus the CPU reference path. The subtitle dates the run July 2026. The JSON was not edited.
- **Scale notes.** The 10K-GPU sentence in `moe-engine/pkg/elastic/fault_monitor.py` is a design target. That scale has not been run.
- A preprint was previously deposited at 10.5281/zenodo.20688837 and is superseded by the current docs.

### M2: MoE semantics (October 2026)

Findings F5, F12, F14, F18, F22 and the new F23–F27 from the October 2026
correctness audit; see
[ADR-011](docs/adr/ADR-011-layout-independent-global-mean-objective.md).
CPU + Gloo only (Windows 11, WSL Ubuntu 24.04, GitHub ubuntu-22.04),
torch 2.14.1.

#### Changed
- **F22 — training objective.** The objective is now the mean over the
  global batch's loss-bearing tokens, independent of the (dp, ep, tp/sp)
  layout, of per-rank token counts and of the gradient-accumulation count.
  Before, each rank's own mean was summed over EP/SP and averaged over DP and
  micro-batches. Micro-batches backpropagate local loss sums;
  `grad_sync.finalize_grads` divides by `grad_sync.global_token_count` once
  per step, and FSDP2 now sums over DP. Supersedes ADR-010's loss convention:
  see [ADR-011](docs/adr/ADR-011-layout-independent-global-mean-objective.md).
  The CI differential job pins `torch==2.14.1`, because the FSDP2 methods
  this relies on depend on the torch version.

- **F5 — router auxiliary losses.** The router z-loss was a detached float
  read from block 0 only, and there was no load-balancing loss, so neither
  trained the router. Every MoE layer now produces tensor-valued z-loss and
  Switch load-balancing sums. The expert fractions are global over the
  micro-batch (DP × EP). `collect_aux_losses` gathers them from every layer,
  and `train.py` adds them with `z_loss_weight` (default 0.0) and the new
  `load_balance_weight` (default 1e-2). See ADR-011, "Router auxiliary
  losses".

- **F12 — capacity dropping.** Over-capacity (token, slot) pairs are now
  removed before dispatch, so they are neither sent nor computed. Before,
  only their combine weights were zeroed, and every pair was still
  dispatched and computed. Capacity is now per expert across all top-k slots
  with slot-major priority (first choices before second choices), per
  sending rank's batch, instead of per slot. `cfg.model.capacity_dropping`
  now reaches every layer. `test_multi_k_independent_per_slot` was rewritten
  to the new semantics. See ADR-011, "Expert capacity and token dropping".

- **F14 — gradient-norm clipping.** `train.py` clipped with
  `torch.nn.utils.clip_grad_norm_(model.parameters())`. Under EP or TP that
  is each rank's local norm, which misses the other ranks' expert and TP
  shards. Ranks also clipped with different coefficients, so replicated
  weights drifted apart. The new `grad_sync.clip_grad_norm_` computes the
  global norm, each parameter counted once over DP, EP and TP shards, and
  applies one coefficient on every rank.

- **F14 — FSDP2 and expert weights (documentation).** `apply_fsdp2` said
  expert weights were excluded from FSDP2. They never were: the root
  `fully_shard` shards them over DP. That is expert-data-parallelism, and it
  is correct, because each DP group holds one EP rank's experts. The
  docstring and comments now say so, and a 4-rank test pins it: experts are
  sharded over DP, identical across DP and distinct across EP, and after
  three full engine steps every replicated weight, router included, is
  identical on every rank. No behaviour change.

- **F18 — training data under tensor parallelism.** `train.py` drew every
  micro-batch with unseeded `torch.randint` on each rank, so the ranks of a
  tensor-parallel group trained on different tokens. `train.micro_batch` now
  draws from a generator seeded by `(training.seed, step, micro-batch, data
  rank)`: TP peers share data, other DP×EP ranks get different data, and
  every batch is reproducible. The step body is now `train.train_step`, and
  a tp = 2 step is tested against a dense reference. The data is still
  synthetic.

#### Removed
- **F27 — `.github/workflows/signal-correctness.yml`.** It was invalid YAML
  from the day it was added (`37d3215`, 2026-02-24): an unquoted
  `name: Alternative: ...` on line 25. GitHub could not parse it, so it never
  ran a job and reported a failed run on every push to any branch. Its checks
  either already run in `ci.yml` or were obsolete:
  - numerics tests: `test_kernels_numerics.py` runs in the Tier-0 CPU job;
  - token conservation: the `benchmark` job's conservation assertion, plus
    `test_router.py` and `test_kernels.py` in Tier-0;
  - Python syntax: `ruff check` in the lint job;
  - "assertion guards" (greps for three source lines): obsolete, since none
    of the three lines exists any more and grepping source text is not a
    behavioural check.

#### Fixed
- **F23 — biased router.** `MoERouter(bias=True)` recomputed its routing
  under `no_grad`, so its combine weights carried no gradient.
- **F24 — FSDP2 without mixed precision.** `apply_fsdp2` passed
  `mp_policy=None`, so FSDP2 raised at the first forward of every fp32 run at
  dp > 1.
- **F25 — FSDP2 with sparse expert use.** DP ranks whose tokens skipped
  different experts reduce-scattered different parameter sets: a hang, or one
  expert's gradient silently summed into another's. Unused parameters now
  reduce zeros.
- **F26 — parameter marks under FSDP2.** FSDP2 replaces parameters with new
  DTensor parameters, which dropped `mark_sequence_parallel`, so at dp > 1
  with tp > 1 SP-region weights were never summed over TP. `apply_fsdp2` now
  restores the marks.

#### Added
- `tests/test_differential.py::test_layout_*`: one global batch with unequal
  loss masks and 2 micro-batches, run under single, dp2, ep2, sp2, dp2×ep2,
  dp2×sp2 and ep2×sp2 and compared against a dense global-mean reference
  (CPU/Gloo; FSDP2 at dp = 2 on CPU/Gloo only). The `aux-*` variants add the
  router auxiliary losses.
- `tests/test_router_losses.py` (Tier-0): biased-router gradients (F23);
  auxiliary-loss values and gradients against a dense reference,
  aggregation over every layer, and config defaults (F5).

### M1: correct gradients under EP/TP/SP (October 2026)

Fixes from the October 2026 correctness audit. Before this, **training was
wrong whenever any parallelism dimension was > 1**: see
[ADR-010](docs/adr/ADR-010-backward-correctness-and-replicated-gradients.md).

#### Fixed
- **F1 — EP backward.** Expert parameters received no gradient and the MoE
  layer's input gradient was 84–100% wrong under expert parallelism. EP
  dispatch/combine now use an autograd-aware all-to-all
  (`pkg/distributed/comm_ops.py`).
- **F2 — TP backward.** `ColumnParallelLinear(gather_output=True)` raised in
  grad mode; the Column→Row MLP's input gradient was wrong. Column/Row now use
  Megatron's conjugate collectives (`copy_to_group`, `reduce_from_group`,
  `gather_along_dim`).
- **F3 — SP.** `gather_from_sequence_parallel` raised during the forward pass
  whenever its input required grad; scatter returned only each rank's chunk
  of the gradient. Both now use `gather_along_dim` / `split_along_dim`.
- **F4 — non-divisible expert counts.** `E % ep_size != 0` crashed or
  deadlocked. `send_counts` now derives from the single expert-ownership rule
  (`ParallelTopology.experts_on_ep_rank`), and invalid counts on any rank make
  every rank abort together instead of hanging.
- **F21 — replicated-parameter gradients.** Router/dense-layer gradients under
  EP, and sequence-parallel replicated weights, were never summed across the
  ranks that saw different data. New `sync_replicated_grads`
  (`pkg/distributed/grad_sync.py`), called by `train.py` before clipping;
  the loss convention is documented in that module.
- **F14-init — replica initialisation.** Replicated parameters are now
  broadcast once after model construction (`broadcast_replicated_params`).
- **F20 — Gloo interface.** Importing `pkg.elastic.fault_monitor` no longer
  forces `GLOO_SOCKET_IFNAME=lo` process-wide.

#### Added
- `tests/test_differential.py`: distributed-vs-dense-reference tests
  (outputs, every parameter gradient, input gradients, post-step params) with
  distinct per-rank seeds; strict-xfail markers tied to finding IDs.
- `tests/test_comm_ops.py`: finite-difference VJP checks of each collective at
  2 ranks in float64. `tests/test_grad_sync.py`: group-membership tests for
  gradient sync and init broadcast.
- CI job `test-differential` running the multi-process Gloo tests on standard
  GitHub runners.

#### Verification
CPU + Gloo, torch 2.14.1+cpu: all 134 differential cases pass on Windows 11
(Python 3.11.9) and WSL Ubuntu 24.04 (Python 3.12.3), and in CI on
ubuntu-22.04 (Python 3.11).

#### Known limitations
- Pipeline parallelism (F16): both multi-process PP tests still fail (Linux:
  stage 1 receives 0 of 6 outputs; Windows: hang). Scheduled for M4.
- A rank that raises for an unrelated reason before EP dispatch can still
  leave its peers blocked; only invalid `send_counts` fail on all ranks.
- Not verified: GPU/NCCL (CUDA-stream paths), FSDP2 in a real dp > 1 run,
  multi-node.
