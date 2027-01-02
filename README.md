<div align="center">

# `moe-engine` · Composed Mixture-of-Experts Engine

**A runtime for Mixture-of-Experts training: 4D parallelism checked against a
dense reference, recovery after a killed worker, and a status page that links
every claim to a result file.**

[![CI](https://github.com/Mattral/Composed-Mixture-of-Experts-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mattral/Composed-Mixture-of-Experts-Engine/actions/workflows/ci.yml)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-3.x-9333ea.svg)](https://triton-lang.org/)

</div>

## What this is

`moe-engine` is the systems layer an MoE model runs on, not a model:
data/expert/tensor/sequence/pipeline parallelism, async checkpointing with
resume after a torchrun restart, MoE telemetry, and an optional Triton router kernel. The design target is large GPU
clusters. Every number in this section comes from a committed result file
(`gpu_runs/results/`, `docs/evidence/`) or a cited CI run. What has been measured:

- **Correctness:** every parallel mode matches a dense single-device reference,
  outputs and every gradient: on CPU on every push, and on NCCL in one node
  (hardware in the table below; per mode in the status figure).
- **Router kernel:** correct on T4, A100 and H100, and slower than
  eager PyTorch on the same GPU (0.20–0.86× of its throughput), so eager
  PyTorch is now the default router on GPU and the kernel is opt-in.
- **Recovery (chaos harness, which does not run `train.py`):** a killed rank
  recovers in 20/20 runs with a fresh rendezvous store per restart, on CPU/Gloo
  and on 4× T4 with NCCL. `train.py` itself: three single kill-and-resume runs
  on 4× T4. torchrun's default
  store recovers in 1–2/20 on CPU/Gloo; on NCCL it recovers 10/10, slower (median
  88.8 s against 29.2 s). An earlier NCCL attempt with the fresh store failed once
  in 19 finished runs (the 20th was cut off); cause not captured.
- **Not yet:** more than 8 GPUs, more than 4 GPUs for modes other than EP, multi-node.

### Where it has run

<!-- BEGIN GENERATED: where-run (docs/figures/make_figures.py) -->

| Hardware | What ran | Result | Commit |
|---|---|---|---|
| H100 ×4 | **Correctness:** 4-rank NCCL correctness suite, two runs (the failure is a test-harness store-connect timeout; that case passed in the second run) | 128 passed, 1 failed | `fcd9582`, `50b3236` |
| L4 ×8 | **Correctness, EP only:** EP degenerate-routing sweep at ep=8 (a broken-code control failed as required) | 13 passed | `9351b62` |
| T4 ×4 | **Correctness:** 4-rank NCCL correctness suite; FSDP2 dp=4, empty-batch EP and PP gradient tests | 151 passed | `2e66221`, `fcd9582` |
| T4 ×2 | **Correctness:** 2-rank NCCL correctness suite | 161 passed | `12e17cd` |
| T4 ×4 | **Recovery:** Chaos A over NCCL: kill one of four workers | fresh store 20/20 within 60 s; torchrun default 10/10 within 130 s | `c9c551c` |
| T4 ×4 | **Recovery:** rank 2 killed during its checkpoint write, one run, one kill point | 5/5 rules passed; control failed as required | `c02a8f7` |
| T4 ×4 | **Training:** one 300-step run, tiny model. Parity, convergence: evidence harness. Kill and resume: `train.py` | 8/8 rules passed; 2/2 controls failed as required | `93009ce` |
| L4 ×2 | **Communication:** Profiler trace of one EP layer step, comm stream on and off | controls valid; layer comm/compute overlap 0 µs | `961d5e3` |
| H100 ×1 | **Single GPU:** Router kernel tests; router benchmark | 63 passed | `da503e4`, `9eb9d14` |
| A100 ×1 | **Single GPU:** Router kernel tests; router benchmark, two runs (single GPU only) | 63 passed in each of 2 runs | `c42acd7`, `2e66221` |
| T4 ×1 | **Single GPU:** Router kernel tests (Triton); router benchmark with an eager PyTorch baseline | 63 passed | `fe2331c` |

All GPU runs are on one node (Modal). Counts are tests that ran; tests that need a different GPU count than the run had were skipped, and full counts are in `docs/status.md`. Results are read from `gpu_runs/results/`; costs are in `gpu_runs/ledger.md`.

<!-- END GENERATED: where-run -->

## Quick start

```bash
git clone https://github.com/Mattral/Composed-Mixture-of-Experts-Engine.git
cd Composed-Mixture-of-Experts-Engine/moe-engine
pip install -e ".[dev]"

moe info                                       # environment and version
moe validate configs/                          # validate the shipped configs
moe train --config configs/smoke.yaml --smoke  # CPU smoke run, a few seconds
make test-cpu                                  # Tier-0 and differential tests
```

The `moe` command needs an install from a checkout (`pip install -e .`),
because it runs `train.py` and `benchmarks/` from the source tree.
Configuration in code and environment overrides: [`docs/quickstart.md`](docs/quickstart.md#configuration-in-code).

## Status at a glance

![What backs each component](docs/figures/evidence_matrix.svg)

| Scenario | What it does; what passing means |
|---|---|
| Chaos A | Kill one of four workers mid-training; pass = training resumes from the last checkpoint with identical weights and token counts |
| Chaos B | Stall checkpoint storage for 10 s; pass = training continues and finishes |

<!-- BEGIN GENERATED: explain-evidence (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

Each row is a component; each column is a kind of evidence. A filled green circle means a push CI job re-checks it on every push to `main`; a filled blue diamond means it was run once, outside CI (recorded in `docs/status.md`), at the commit on the line below the label when one is given; a hollow grey ring means it has not been run; a blank cell means the column does not apply. The label is the configuration that ran: `dp=2, 4` is two and four data-parallel ranks; `T4 ×2–4, H100 ×4` is two to four T4 GPUs and four H100 GPUs in one node.

As of 2026-12-10, by column: Push CI (CPU, Gloo): 6 re-checked on every push, 3 not run; Manual run (CPU): 3 run once; Single GPU: 2 run once, 1 not run; Multi-GPU (NCCL): 8 run once.

Generated from `docs/evidence/evidence.json` by `docs/figures/make_figures.py`, like the figure.

</details>
<!-- END GENERATED: explain-evidence -->

- **Push CI** (every push to `main`): DP (FSDP2), EP, TP, SP and PP across
  processes on CPU/Gloo, each compared with a dense reference for outputs
  and every gradient; router numerics vs an fp64 reference; config, telemetry,
  checkpointing and capacity-dropping tests.
- **Manual runs**: GPU runs, including a training run on 4× T4 (parity and
  convergence in the evidence harness, kill and resume in `train.py`), are
  listed under "Where it has run" above; on CPU,
  the single-rank `train.py` loop and chaos scenarios A and B. The GPU runs found
  two EP bugs that CPU CI had missed; both are fixed.
- **Not run**: multi-node.

Test counts, the CI job behind each row, and the commands to rerun each job
are in **[`docs/status.md`](docs/status.md)**.

## Router kernel on one GPU

![Triton router kernel vs eager PyTorch](docs/figures/router_vs_eager.svg)

<!-- BEGIN GENERATED: explain-router-eager (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

Each dot is one input shape: Triton router throughput divided by eager PyTorch fp32 throughput on the same GPU, on a log axis. Left of the dashed 1× line the kernel is slower than plain PyTorch.

- T4, Modal, Dec 2026 (`ab6616d`): 0.58–0.86×.
- A100-SXM4-80GB, Modal, Dec 2026, run 1 (`c42acd7`): 0.20–0.55×.
- A100-SXM4-80GB, Modal, Dec 2026, run 2 (`2e66221`): 0.22–0.59×.
- H100 80GB HBM3, Modal, Dec 2026 (`9eb9d14`): 0.44–0.61×.

Single-device benchmark, one 20-iteration run per dot; multi-GPU runs test correctness, not speed. No multi-GPU throughput or scaling has been measured. Per-shape throughput, the CPU path and the earlier runs: [`RESULTS.md`](RESULTS.md#router-throughput-figure).

</details>
<!-- END GENERATED: explain-router-eager -->

The 80.1× (T4) and 56.0× (A100) figures in older results compare Triton with
the CPU reference path, which slows down as the shape grows; they are not
kernel speedups. Absolute times and reproduction: [`RESULTS.md`](RESULTS.md),
[ADR-005](docs/adr/ADR-005-gpu-architecture-portability.md).

## Architecture

![moe-engine architecture](docs/figures/architecture.svg)

- The router runs eager PyTorch by default on GPU; the Triton kernel is opt-in, and CPU uses the fp64 reference path.
- The S3 checkpoint tier is tested against a moto mock only, never real S3.

<!-- BEGIN GENERATED: explain-architecture (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

`train.py / moe train` builds the config, the device-mesh topology and the model. Inside each `DistributedMoELayer` a token goes through MoERouter (top-K gate), then All-to-all (dispatch), then SwiGLU experts (TP column/row shards), then All-to-all (combine). Below the layer: `ElasticTrainerHarness`: async checkpoint: host → NVMe → S3; `Telemetry`: JSONL, TensorBoard, Prometheus, WandB.

Drawn by `docs/figures/make_figures.py`; box labels are fixed text, checked for overflow like the other figures.

</details>
<!-- END GENERATED: explain-architecture -->

The device mesh is `(dp × tp × pp × ep)`:

- **DP**: FSDP2 per-parameter sharding; expert weights are sharded over DP
  too (ADR-011).
- **EP**: each rank owns a slice of the experts; autograd-aware all-to-all.
- **TP/SP**: column/row-parallel expert FFNs and sequence-parallel
  scatter/gather, including non-divisible lengths (ADR-007, ADR-008).
- **PP**: `PipelineStage` with a 1F1B schedule over `dist.send`/`recv`; each
  activation carries a header with stage, micro-batch, dtype and shape.

The training objective is the mean over the global batch's loss-bearing
tokens, independent of the parallel layout (ADR-011). Detail:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Known limits

- bf16 is checked on CPU only. With `model.dtype: bfloat16`, weights,
  gradients and AdamW state stay float32 and the forward pass runs under
  bf16 autocast; routing runs in float32. On CPU/Gloo the seven bf16
  layout cases of the differential test (single, dp2, ep2, sp2 and their
  pairs) match the float32 dense reference within a relative error of 3e-2. No bf16 run on a GPU yet. FSDP2
  all-gathers move float32, twice the bytes of bf16. `float16` is refused (no
  loss scaling). Every shipped config uses float32.
- Tested with torch 2.14.1 (pinned in the differential, multi-process and
  Chaos A CI jobs, and in the Modal GPU runs) and, in the other CI jobs that
  install torch, the newest release: 2.16.0 on 2027-01-01 (push CI run `53150675002`).
- The model has no attention layers: embedding, RMSNorm + MoE feed-forward
  blocks and an LM head. Training data is random token ids or raw bytes.
- Pipeline parallelism is tested with DP (dp=2 × pp=2), not with EP or TP,
  and `train.py` does not use it.
- EP all-to-alls run on a dedicated communication stream but are serialized with
  compute: a profiler trace (2× L4, ep=2, one run) shows no comm/compute overlap
  (`6428f1a`). Chunked comm/compute pipelining is not implemented.
- `moe train --nproc N` with N > 1 does not start (it passes the Python
  interpreter to torchrun as the script); run torchrun directly
  ([quickstart](docs/quickstart.md)).
- Recovery is a restart by torchrun with the same number of ranks. `train.py`
  has no health check of its own, so a rank that hangs without exiting is found
  only when a collective times out ([limits](docs/ARCHITECTURE.md#fault-recovery-sequence)).
- Chaos A (node kill) has not been run with `train.py`; the results below are
  per backend, each with its time limit. `train.py` itself has three
  kill-and-resume runs on 4× T4, one run each: the first
  ([results](docs/evidence/train_evidence_results.md)), one with a kill during a
  save and one with longer attempts ([GPU runs](docs/status.md#gpu-runs-modal)). Detail:
  [`docs/status.md`](docs/status.md#chaos-scenario-a).

  ![Chaos scenario A](docs/figures/chaos_a.svg)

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

- `configs/default.yaml` (H=4096, E=64, dp=8, ep=8) and `large_scale.yaml`
  (E=256) are validated as configs and have not been run at that size.
- Claims marked not yet validated: about 2.7× lower memory traffic for the
  single-pass router and zero cost for disabled telemetry sinks.
- Tested on Linux only. Docker and Kubernetes manifests have not been run.

Planned work and priorities: [`roadmap.md`](roadmap.md).

## Repository layout

```
moe-engine/            installable package (pyproject.toml, train.py, Makefile)
  pkg/kernels/         Triton router, forward and analytic backward, CPU fallback
  pkg/distributed/     mesh, EP, TP, SP, PP, FSDP2, autograd collectives, grad sync
  pkg/elastic/         async checkpointing, resume after a torchrun restart
  pkg/telemetry/       structured logger and sinks
  configs/             smoke, default and large_scale YAML
  tests/               32 test files; CI counts per job in docs/status.md
  benchmarks/          benchmark runner and committed GPU/CPU result JSON
  notebooks/           June (T4) and July (A100) 2026 validation notebooks; the T4 one needs a zip not in this repo
  deploy/              Dockerfile, compose, Kubernetes manifests
docs/                  status, architecture, testing, ADRs, audits, figures
RESULTS.md             measured numbers with reproduction commands
roadmap.md             release status and v0.4 plan
CHANGELOG.md           changes since v0.3.2
paper/                 working drafts (not peer reviewed; see paper/README.md)
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/status.md`](docs/status.md) | Test counts, per-component evidence, how to rerun each CI job |
| [`RESULTS.md`](RESULTS.md) | GPU and CPU measurements, chaos runs, telemetry samples |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Data flow, token lifecycle, sequence diagrams |
| [`docs/testing.md`](docs/testing.md) | Test tiers, markers, fixtures |
| [`docs/adr/`](docs/adr/README.md) | Architecture decision records ADR-001 to ADR-011 |
| [`docs/quickstart.md`](docs/quickstart.md) | Longer setup and troubleshooting |
| [`docs/LIMITED_HARDWARE_GUIDE.md`](docs/LIMITED_HARDWARE_GUIDE.md) | Working without a GPU cluster |
| [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) | Workflow, PR checklist, code standards |

ADRs are dated and not edited after acceptance. Where an ADR's status differs
from `docs/status.md`, the ADR records its date and `docs/status.md` records
the current tree.

## License

Apache 2.0. See [`LICENSE`](LICENSE). Please open an issue before larger
changes.
