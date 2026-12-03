<div align="center">

# `moe-engine` · Composed Mixture-of-Experts Engine

**A research runtime for Mixture-of-Experts training: a Triton router kernel,
4D parallelism, checkpointing and recovery, and telemetry.**

[![CI](https://github.com/Mattral/Composed-Mixture-of-Experts-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mattral/Composed-Mixture-of-Experts-Engine/actions/workflows/ci.yml)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-3.x-9333ea.svg)](https://triton-lang.org/)

</div>

## What this is

`moe-engine` is the systems layer an MoE model runs on, not a model: a Triton
router, data/expert/tensor/sequence/pipeline parallelism, async checkpointing
with elastic recovery, and MoE telemetry. The design target is large GPU
clusters. What has been measured:

- **Correctness:** every parallel mode matches a dense single-device reference
  (outputs and every gradient) on CPU at 2–4 processes, on every push. EP, TP,
  SP and FSDP2 also pass on NCCL with 2 and 4 T4 GPUs in one node.
- **Router kernel:** correct on T4 and A100, runs on H100, and is slower than
  eager PyTorch on the same GPU (0.20–0.86× of its throughput), so eager
  PyTorch is now the default router on GPU and the kernel is opt-in.
- **Recovery:** a killed rank recovers in 20/20 runs with a fresh rendezvous
  store per restart (CPU), against 1–2/20 with torchrun's default.
- **Not yet:** more than 4 GPUs, multi-node.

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

## Status at a glance

![What backs each component](docs/figures/evidence_matrix.svg)

| Row or mark | Meaning |
|---|---|
| Chaos A | Kill one of four workers mid-training; pass = training resumes from the last checkpoint with identical weights and token counts |
| Chaos B | Stall checkpoint storage for 10 s; pass = training continues and finishes |
| Dots | Green filled = push CI; amber half = manual run; grey ring = not run; blank = does not apply |

<!-- BEGIN GENERATED: explain-evidence (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

Each row is a component; each column is a kind of evidence. A filled dot means a push CI job checks it on every push to `main`; a half-filled dot means a run outside CI, recorded in `docs/status.md`; a hollow dot means it has not been run; a blank cell means the column does not apply. The label is the configuration that ran (`dp=2` is two data-parallel ranks; `2-4 T4` is two and four T4 GPUs in one node). A second line `@ ...` names the commit(s) the GPU run verified.

As of 2026-12-03, by column: Push CI (CPU, Gloo): 6 push CI, 3 not run; Manual run (CPU): 3 manual; Single GPU: 1 manual, 2 not run; Multi-GPU (NCCL): 7 manual, 1 not run.

Generated from `docs/evidence/evidence.json` by `docs/figures/make_figures.py`, like the figure.

</details>
<!-- END GENERATED: explain-evidence -->

- **Push CI** (every push to `main`): DP (FSDP2), EP, TP, SP and PP across
  processes on CPU/Gloo, each compared with a dense reference for outputs
  and every gradient; router numerics vs an fp64 reference; config, telemetry,
  checkpointing and capacity-dropping tests.
- **Manual runs**: the router kernel on one T4, one A100 and one H100, the
  single-rank `train.py` loop, chaos scenarios A and B, and the
  dense-reference tests on NCCL: all 2-rank cases pass on 2× T4, and all
  4-rank cases on 4× T4 and on 4× H100. These runs found two EP bugs that CPU CI had
  missed; both are fixed.
- **Not run**: timing of the CUDA-stream overlap, multi-node.

Test counts, the CI job behind each row, and the commands to rerun each job
are in **[`docs/status.md`](docs/status.md)**.

## Router kernel on one GPU

![Router forward throughput](docs/figures/router_throughput.svg)

<!-- BEGIN GENERATED: explain-router (docs/figures/make_figures.py) -->
<details>
<summary>About this figure</summary>

One row per input shape (N tokens, hidden size H, E experts, top-K). On a log axis of million tokens per second: the orange dot is the CPU reference path, the blue dot the Triton kernel on the GPU, and the green square eager PyTorch fp32 on the same GPU where it was measured. Further right is faster. "vs CPU" is Triton over the CPU path; "vs eager" is Triton over eager PyTorch, so a value below 1× means the kernel is slower than plain PyTorch.

- T4, Google Colab (June 2026): Triton 2.9–80.1× the CPU path; no eager baseline.
- T4, Modal (December 2026): Triton 4.7–16.5× the CPU path; 0.58–0.86× eager PyTorch.
- A100-SXM4-80GB, Lightning AI (July 2026): Triton 1.8–56.0× the CPU path; no eager baseline.
- A100-SXM4-80GB, Modal (December 2026): Triton 3.7–50.1× the CPU path; 0.22–0.59× eager PyTorch.
- H100 80GB HBM3, Modal (December 2026): Triton 2.1–95.7× the CPU path; 0.44–0.61× eager PyTorch.

The CPU path differs between hosts and slows down as the shape grows, which drives most of the "vs CPU" ratio. Each panel is one run of 20 timed iterations on a shared cloud host. Absolute times: `RESULTS.md`.

</details>
<!-- END GENERATED: explain-router -->

Measured in December 2026, eager PyTorch fp32 on the same GPU is faster than
the Triton forward kernel at all four shapes: Triton reaches 0.58–0.86× of
its throughput on a T4, 0.20–0.59× on an A100 across two runs and
0.44–0.61× on an H100 (also slower at fp16 and bf16). The 80.1× (T4) and 56.0× (A100) figures compare Triton with the CPU
reference path, which slows down as the shape grows; they are not kernel
speedups. Absolute
times, hardware and reproduction: [`RESULTS.md`](RESULTS.md),
[ADR-005](docs/adr/ADR-005-gpu-architecture-portability.md).

## Architecture

```mermaid
flowchart TD
    T["train.py / moe train<br/>config → topology → model"] --> L
    subgraph L["DistributedMoELayer"]
        R["MoERouter<br/>eager PyTorch by default on GPU<br/>Triton opt-in; CPU: fp64 reference"] --> D["all-to-all dispatch"]
        D --> X["SwiGLU experts<br/>TP column/row shards"]
        X --> C["all-to-all combine"]
    end
    L --> E["ElasticTrainerHarness<br/>async checkpoint: host → NVMe → S3<br/>(S3 tested against a moto mock only)"]
    L --> M["Telemetry<br/>JSONL, TensorBoard, Prometheus, WandB"]
```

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

- Pipeline parallelism is tested with DP (dp=2 × pp=2), not with EP or TP,
  and `train.py` does not use it.
- The CUDA-stream overlap in `expert_parallel.py` has never run with ep > 1.
- Chaos A (node kill) on CPU/Gloo, torch 2.14.1: with torchrun's shared
  rendezvous store 2/20 runs recovered on WSL2 and 1/20 on native Ubuntu;
  with a fresh store per restart, which the harness and launchers now set,
  20/20 on both. On NCCL (4× T4, `c9c551c`), 20/20 recovered within 60 s
  with a fresh store (median 29.2 s) and 10/10 within 130 s with the shared
  store (median 88.8 s), so there the fresh store shortens recovery. Not run
  with `train.py`. Detail: [`docs/status.md`](docs/status.md#chaos-scenario-a).
- `configs/default.yaml` (H=4096, E=64, dp=8, ep=8) and `large_scale.yaml`
  (E=256) are validated as configs and have not been run at that size.
- Claims marked not yet validated: about 2.7× lower memory traffic for the
  single-pass router, about 40% lower collective cost at EP=8, and zero cost
  for disabled telemetry sinks.
- Tested on Linux only. Docker and Kubernetes manifests have not been run.

Planned work and priorities: [`roadmap.md`](roadmap.md).

## Configuration

```python
from pkg.utils.config import MoEConfig, ConfigValidationError

cfg = MoEConfig.from_yaml("configs/smoke.yaml")
print(cfg.model.num_experts, cfg.parallelism.world_size)

try:
    MoEConfig.from_dict({"model": {"top_k": 99, "num_experts": 4}})
except ConfigValidationError as e:
    print(e)  # field path and the violated constraint
```

Environment overrides use `MOE_<SECTION>__<FIELD>`, for example
`MOE_TRAINING__LEARNING_RATE=1e-4`. Schema: `pkg/utils/config.py`.

## Repository layout

```
moe-engine/            installable package (pyproject.toml, train.py, Makefile)
  pkg/kernels/         Triton router, forward and analytic backward, CPU fallback
  pkg/distributed/     mesh, EP, TP, SP, PP, FSDP2, autograd collectives, grad sync
  pkg/elastic/         async checkpointing, cluster state machine, recovery
  pkg/telemetry/       structured logger and sinks
  configs/             smoke, default and large_scale YAML
  tests/               29 test files; counts in docs/status.md
  benchmarks/          benchmark runner and committed GPU/CPU result JSON
  notebooks/           T4 and A100 reproduction notebooks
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
