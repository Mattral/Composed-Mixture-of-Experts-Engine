# GPU runs (Modal)

`modal_app.py` runs the GPU stages of the test plan on Modal, one function
per stage. Each function has a hard timeout, no retries, at most one
container, no warm containers and no Volumes. `modal` is needed only to run
this file; it is not a dependency of the `moe-engine` package.

```bash
.venv/bin/modal run gpu_runs/modal_app.py --stage cpu_rehearsal
```

| Stage | Hardware | What it runs |
|---|---|---|
| `cpu_rehearsal` | CPU only | Differential suite on Gloo and kernel tests (CPU path), in the GPU image |
| `t4_smoke` | 1× T4 | Kernel tests incl. Triton, `train.py --smoke` on CUDA, router benchmark with an eager PyTorch GPU baseline |
| `t4x2_nccl` | 2× T4 | Differential suite on NCCL, 2-rank cases; 4-rank cases skip |
| `t4x4_nccl` | 4× T4 | The degenerate-routing sweep (2- and 4-rank), then the 4-rank cases of the differential suite (`MOE_TEST_MIN_WORLD=4`); up to 5 failures, 150 s per test, per-test stderr in the JUnit XML |
| `a100_router` | 1× A100-80GB | Kernel tests incl. Triton, router benchmark with GPU baselines: eager and Triton at fp32/fp16/bf16, `torch.compile` fp32 |
| `h100_router` | 1× H100 | Router benchmark only, with the GPU baselines; 300 s hard timeout (about $0.35) |
| `h100_triton` | 1× H100 | Kernel tests incl. Triton, router benchmark with the GPU baseline |
| `health_t4x2` | 2× T4 | `train.py` for 2,000 steps with nobody killed: longer than the 30 s grace period of the health check `train.py` used to have; 420 s hard timeout (about $0.20) |
| `kill_long_t4x4` | 4× T4 | `benchmarks/kill_resume.py`, 3,000 steps, rank 2 killed once the log passes step 1,510, so both attempts are longer than that grace period; 900 s hard timeout (about $0.70) |

Each run writes `results/<stage>-<commit>.json`: commit, whether the
`moe-engine/` tree had uncommitted changes, GPU type and count, backend,
torch/CUDA/NCCL/Triton versions, per-step command, exit code, duration and
output tail, and an estimated cost from the per-second prices dated in
`modal_app.py`. Each pytest step also writes `<run>.step<i>.junit.xml`, and
any step that exits non-zero writes its full output to
`<run>.step<i>.failed.log`. Cost per run, estimated and billed:
[`ledger.md`](ledger.md). One node only; nothing here is multi-node.

## Training evidence (`train_evidence_modal.py`)

The multi-GPU training evidence run (pre-registration:
[`docs/evidence/train_evidence_prereg.md`](../docs/evidence/train_evidence_prereg.md))
has its own app. Unlike `modal_app.py` it uses one Volume,
`moe-train-evidence-2026-12`, for this task only; both stages copy their
result files there after each step. The Volume is deleted after ingest.

```bash
.venv/bin/modal run gpu_runs/train_evidence_modal.py --stage train_smoke_t4x4
```

```bash
.venv/bin/modal run --detach gpu_runs/train_evidence_modal.py --stage train_main_t4x4 --stop-after 1800
```

| Stage | Hardware | What it runs |
|---|---|---|
| `train_smoke_t4x4` | 4× T4, attached, 600 s cap | Per-rank checks (backend and device on every rank, all-reduce of a known sum, save/load round trip of every model and optimiser tensor), 20-step parity trio and control, short kill/resume (80 steps, kill at 60) and its control; checks the harness on NCCL, not evidence |
| `train_main_t4x4` | 4× T4, detached, 2,700 s cap | The pre-registered runs: A, Ref, Ref′, Ref64, parity control ×1.05, verdict, K, resume control |

Before anything is sent, a preflight refuses to run unless the tree is clean,
HEAD is `origin/main`, every GitHub Actions run on HEAD succeeded, and the
corpus hashes match the pre-registration. Only git-tracked files are uploaded,
and the container compares the SHA-256 of every uploaded file with the pinned
commit before the first run. The corpus is built from the `.md` files under
`docs/`, so its hash matches the pre-registration only up to commit `3a39345`;
later commits change those files and the preflight refuses them. If no container has started `--stop-after`
seconds after launch (default 600), the call is cancelled, the app is stopped,
and the record shows the app state, the call state and the running containers. Each launch writes
`results/<stage>-<commit>.started.json` first and `results/<stage>-<commit>.json`
when the call returns. `ingest_train_evidence.py` turns the stored results into
`docs/evidence/train_evidence_results.md` and the `docs/status.md` section.
