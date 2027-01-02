# Design Rationale and Trade-offs

**Version:** v0.3.4  
**Last updated:** July 2026

This document explains *why* each major design choice was made and what
alternatives were considered. For *what* is implemented, see `ARCHITECTURE.md`.
For the formal record of each decision with consequences and rejected
alternatives, see `docs/adr/`.

> **v0.3.2 note:** The architectural content below (router kernel, TP/EP/PP
> design rationale) is unchanged from v0.3 — those engineering decisions still
> hold. v0.3.2 added: the Pydantic config system (ADR-003), the model registry
> pattern, checkpoint schema versioning, and split the `parallel_mesh.py`
> monolith into focused modules (ADR-004 covers the 4D composition rationale
> that motivated the split). See `docs/adr/README.md` for the full index.

---

## Router Kernel

**Choice:** Triton JIT fused kernel over three separate cuBLAS/PyTorch calls.

**Problem:** The routing pipeline — `matmul → softmax → top-K → renorm` —
requires three separate HBM round-trips if implemented with cuBLAS + PyTorch
ops. The size of that intermediate traffic has not been measured here.

**Solution:** A single Triton kernel tiles across the expert dimension `E` in
SRAM (64×64 floats = 16 KiB, fitting in L1 cache on all Ampere/Hopper SKUs).
All four operations execute in one pass. A ~2.7× reduction in HBM traffic versus a three-pass pipeline is not yet validated.

**Top-K implementation: selection sort vs bitonic sort.**  
For K ∈ {1, 2, 4} and E ≤ 256, K-step selection sort was chosen over bitonic
sort; the two have not been timed against each other. The reasoning: bitonic
sort's `O(E log²E)` compute cost dominates at small K,
and it requires shared-memory bank synchronisation that hurts occupancy at small
block sizes. Selection sort runs entirely in registers. For K ≥ 8 bitonic would
win; that is not our use case.

**CPU fallback:** `_reference_route_fp64` provides identical computation in
fp64 PyTorch. This is used as the numerics ground truth (case count in
[status.md](status.md), `atol=rtol=1e-5`) and as the path on CPU-only machines. The
fallback is not slower than necessary — the double-precision path is tested to
match the Triton path at half-precision tolerances.

**Backward kernel:** The backward is analytic, not autodiff-through-sort.
Differentiating through `argmax` / top-K is undefined (zero gradient almost
everywhere). Instead we propagate `grad_w → grad_v → grad_p → grad_l` using
the softmax Jacobian: `grad_l_i = p_i × (grad_p_i − Σ(grad_p · p))`. This is
numerically stable and matches the fp64 reference to `atol=rtol=1e-5`.

---

## Tensor Parallelism Design

**Choice:** ColumnParallel + RowParallel wrapping the SwiGLU expert FFN.

**SwiGLU sharding consistency.**  
The SwiGLU formula is `w_down(silu(w_gate(x)) × w_up(x))`. The element-wise
multiply requires `w_gate(x)` and `w_up(x)` to have identical shape. If only
`w_up` were ColumnParallel (output shape `[F // tp_size]` before all-gather)
and `w_gate` were plain `nn.Linear` (output shape `[F]`), they would mismatch
at `tp_size > 1`.

**Correct design:** both `w_gate` and `w_up` are `ColumnParallelLinear`. Their
outputs are `[F // tp_size]` on each rank; the element-wise multiply happens in
shard space. `w_down` is `RowParallelLinear`: each rank holds `[H, F // tp_size]`
weights, computes a partial dot product `[F // tp_size] → [H]`, then
`all_reduce(SUM)` across the TP group reconstructs the full hidden dimension.

**RowParallel collective: why all_reduce, not reduce_scatter + all_gather.**  
`RowParallelLinear` computes `x_local @ W_local` where each rank owns a
column-slice `W_local = W[:, rank*F_loc : (rank+1)*F_loc]`. The partial outputs
from all ranks must be *summed* — that is one `all_reduce(SUM)`. A
`reduce_scatter` would scatter *different output chunks* to different ranks,
requiring an `all_gather` to recover: two collectives, 2× latency, zero
correctness benefit. The correct collective is always `all_reduce`.

**DTensor registration:** When `_HAS_DTENSOR` is true and a mesh is available,
both layers register their weight shards as DTensor with the appropriate
`Shard(0)` (column) or `Shard(1)` (row) placement. This integrates with FSDP2
and enables DTensor-aware gradient synchronisation.

**Sequence Parallelism (tp_size > 1).**  
At long context, holding the full `[B, S, H]` activation tensor on every TP
rank costs memory. `scatter_to_sequence_parallel` shards the sequence
dimension across the TP group (each rank holds `[B, S//tp, H]`), and
`gather_from_sequence_parallel` reconstructs it. At `tp_size=1` both are
identity operations with no collective.

**Numerics validation.**  
`test_tensor_parallel.py` includes a 2-rank `mp.spawn` + Gloo test
(`test_column_row_parallel_2rank_numerically_correct`) that:
1. Spawns 2 CPU workers in a real Gloo process group.
2. Builds `ColumnParallel(H→F)` + `RowParallel(F→H)` with sharded weights.
3. Reconstructs full weights via `all_gather` for a reference single-rank matmul.
4. Asserts max absolute difference < 1e-5.

This checks the collectives end-to-end at 2 ranks on CPU/Gloo; NCCL tp=2
runs are in [status.md](status.md).

---

## Pipeline Parallelism Design

**Choice:** 1F1B (one-forward-one-backward) interleave schedule.

**Rationale:** Naive pipeline parallelism bubbles for `(p-1)` micro-batches
at the start and end of each batch. 1F1B reduces the bubble fraction from
`(p-1)/m` to `(p-1)/(m+p-1)` by interleaving forward and backward in
steady-state. For `m = p` (common case), bubble = 50% → 33%.

**v0.3 status:** `PipelineStage.run_1f1b_distributed` implements the full
multi-process schedule with real `dist.send` / `dist.recv` on the PP group.
Activation tagging: every micro-batch is tagged with a `(stage_id, mb_index)`
header tensor sent immediately before the activation, allowing receivers to
match micro-batches without shared state. The multi-process path did not work
until the F16 fix (2026-11-23), which also added dtype and shape to the header.
Since then the `test_pp_multiprocess_*` tests pass, including 2- and 3-stage
and dp=2 × pp=2 gradient comparisons with a dense reference. They run in the
`test-multiprocess` push CI job.

The single-process `run_1f1b` fast-path is preserved for tests and smoke runs.

---

## Expert Parallelism Design

**Choice:** `all_to_all_single` on a dedicated high-priority CUDA stream.

**Communication pattern:** Each token is routed to K of E experts. With EP,
experts are partitioned across ranks. The dispatch phase sends each token to its
target rank; the combine phase returns computed expert outputs to the originating
rank. Both phases use `all_to_all_single` with pre-computed send/recv count
tensors derived from `dispatch_cnt` per rank.

**Communication stream:** EP dispatch and combine run on `_CommStream` (high
priority); expert FFN compute runs on the default CUDA stream. The current
stream waits for each collective and the host waits on its completion event,
so communication and compute are serialized: a profiler trace (2× L4, ep=2,
one run) shows no overlap. Chunked comm/compute pipelining is not implemented.

**Token Conservation invariant:** `sum(dispatch_cnt) == N × K` is asserted
every forward pass. This catches any routing bug immediately rather than letting
NaN propagate silently.

---

## Elastic Checkpointing Design

**Choice:** CPU copy and serialization in the caller's thread → NVMe (256 MB
chunks, O_DIRECT tried) → S3/MinIO, on background threads.

**Why two tiers?**  
NVMe is fast and local; S3 is durable and remote. The training thread pays for
copying the state dict to CPU and serializing it (`AsyncCheckpointer.save()`);
its duration is logged as `infra.async_ckpt_commit_ms`. All disk and network I/O runs in background threads. If a node dies
after committing to NVMe but before S3, the checkpoint is still recoverable from
local disk if the NVMe survives. If the node is completely lost, the files are
still in S3, but a restart does not look for them there by itself:
`latest_step()` reads the local tier only.

**Atomic writes:** Every checkpoint shard is written as a tmp file and renamed
to its final path. Rename is atomic on POSIX filesystems. A partial write (power
failure mid-write) leaves only the tmp file, which is ignored on resume.
The adapter tries `O_DIRECT`, which bypasses the page cache, and falls back to
buffered writes when it can't (a `debug`-level log line when an `O_DIRECT`
write is rejected); it calls `fsync` before the rename in both cases.

**Recovery:** a restart by torchrun with the same number of ranks; each rank
loads the newest complete checkpoint
([sequence and limits](ARCHITECTURE.md#fault-recovery-sequence)).
`ClusterStateMachine.reshard()` computes an expert → rank plan for fewer ranks.
It is experimental: unit tests cover the plan, and nothing applies it.

**Rendezvous backend selection:**  
torchrun does the rendezvous (`--rdzv_backend`); `scripts/launch.sh` takes the
backend from `RDZV_BACKEND` or the config's `elastic.rdzv_backend`.
- `c10d` (default): simpler; no external dependency. No recorded run used
  more than one node.
- `etcd`: stores rendezvous state in an external service; a design target for
  large clusters, not run here. When the `RDZV_BACKEND` environment variable
  is `etcd`, `ElasticTrainerHarness._init_etcd_rendezvous` reads the rendezvous
  epoch from `RDZV_ENDPOINT` for logging.

---

## MFU Accounting Design

**Choice:** MoE-sparse formula with `K/E` expert activation fraction.

Standard dense-model MFU: `flops = 2 × T × P`. For MoE this is wrong — only
`K/E` fraction of expert parameters are active per token. The correct formula:

```
flops_dense  = 2 × T × P_dense
flops_sparse = 2 × T × (K/E) × P_expert
MFU = (flops_dense + flops_sparse) / (step_time × world_size × peak_TFLOPS)
```

`compute_mfu_detailed` returns a `MFUResult` with the dense/sparse breakdown.

Current limit: `train.py` does not use this formula; it uses
`compute_moe_flops`, which adds attention FLOPs (`4H² + 4HS` per layer)
although `ToyMoEModel` has no attention. The MFU `train.py` reports therefore
counts FLOPs the model does not run. No MFU result is claimed.
`MFUAccountant` provides a streaming tracker with a configurable sliding-window
smoothing average (default 50 steps) to reduce noise from GC pauses and
step-time variability.

---

## Observability Design

**Choice:** Three-sink telemetry (JSONL + TensorBoard + Prometheus).

Each sink serves a different operator workflow:
- **JSONL**: machine-parseable; feeds Loki, ELK, or custom dashboards; preserves
  every field including routing quality metrics.
- **TensorBoard**: human inspection during active training; rendered as scalar
  time-series curves.
- **Prometheus**: gauges for dashboards and alerting. The repo ships a scrape
  config (`deploy/docker/prometheus.yml`) and no alert rules.

Thread-safety is enforced by a reentrant lock (`threading.RLock`) on all emit
paths. The lock is reentrant so `close()` can be called from within an emit
context (e.g., from a SIGTERM handler).

**v0.2 routing quality fields:**
- `expert_load_imbalance = max_load / mean_load` — 1.0 is perfect balance;
  values above 1.5 indicate pathological routing; reducible with z-loss.
- `router_z_loss = mean(log(Σ exp(logit_e))²)` — Switch-Transformer z-loss;
  encourages small logit magnitudes, preventing routing collapse.

**v0.3 collective telemetry fields:**
- `expert_compute_ms` — wall-clock time of all local expert FFN compute.
- `comm_compute_overlap_ratio` — `dispatch_ms / expert_compute_ms`, a ratio of
  two latencies; it does not measure overlap. Values > 1.0 mean the dispatch
  takes longer than the expert compute.

---

## WandB Observability Design (v0.3)

**Choice:** `WandBSink` as an optional fourth telemetry sink.

WandB is activated only when `WANDB_API_KEY` is set in the environment.
This keeps the default code path entirely free of external network calls —
a training job that does not set `WANDB_API_KEY` never touches the WandB API.

`WandBSink.log()` emits all numeric `StepRecord` fields under section-prefixed
keys (`collective/dispatch_ms`, `routing/z_loss`, etc.), preserving the same
hierarchical structure as TensorBoard. `log_config()` forwards the full YAML
config to `wandb.config.update()` so every run records its hyperparameters.

`WandBSink.finish()` is called by `StructuredLogger.close()` to mark the run
as complete. This is safe to call even when WandB is inactive (no-op).

---

## Testing Philosophy

**Correctness first, then performance.**  
Every new primitive gets a numerics test before performance work begins.
The Triton backward kernel was validated at `atol=rtol=1e-5` against the fp64
reference (case count: [status.md](status.md)) before any benchmark was run.

**Multi-process tests are mandatory for distributed primitives.**  
Single-process TP tests that only exercise `tp_size=1` give false confidence.
`test_column_row_parallel_2rank_numerically_correct` spawns real Gloo workers
and exercises real collectives. The routing quality tests cover 5 different
random seeds. The elastic tests exercise real file I/O, not mocks.

**Chaos test status.**
Scenario A (node kill): results and their limits are in
[status.md](status.md#chaos-scenario-a). Scenario B is recorded
at 10/10. The Chaos job is `workflow_dispatch` only and does not run on push CI.

---

## Status Summary

| Area | v0.1 | v0.2 | v0.3 | v0.3.2 |
|---|---|---|---|---|
| Triton router (fwd + bwd) | ✅ | ✅ (unchanged) | ✅ (unchanged) | ✅ +`K: tl.constexpr` fix |
| EP all-to-all + overlap¹ | ✅ | ✅ (unchanged) | ✅ +expert_compute_ms, +overlap_ratio | ✅ (unchanged) |
| DP via FSDP2 | ✅ | ✅ (unchanged) | ✅ (unchanged) | ✅ (unchanged) |
| TP ColumnParallel + RowParallel | ⚠️ (tp=1 only) | ✅ v0.2 (2-rank verified) | ✅ v0.3 (unchanged) | ✅ (unchanged) |
| PP 1F1B single-process | ❌ | ✅ v0.2 | ✅ v0.3 (unchanged) | ✅ (unchanged) |
| PP multi-process dist.send/recv | ❌ | ❌ | ✅ v0.3 (run_1f1b_distributed) | ✅ (unchanged) |
| SP scatter/gather | ✅ | ✅ (unchanged) | ✅ v0.3 +fused all-gather path | ✅ extracted to own module |
| MFU + routing metrics | ✅ | ✅ v0.2 | ✅ v0.3 +overlap_ratio¹, +expert_compute_ms | ✅ +sparse_mfu, +dead_expert_count, +routing_efficiency |
| WandB integration | ❌ | ❌ | ✅ v0.3 (WandBSink) | ✅ (unchanged) |
| Prometheus endpoint | ❌ | ✅ v0.2 | ✅ v0.3 | ✅ v0.3.2; 15 gauges today (`pkg/telemetry/logger.py`) |
| Docker + Kubernetes | ❌ | Launch examples (not run) | Launch examples (not run) | Launch examples (not run) |
| Chaos A | ❌ | ⚠️ ~17/20, attributed | ⚠️ ~17/20, attributed | ⚠️ ~17/20, attributed. Current results (CPU/Gloo and NCCL): [status.md](status.md#chaos-scenario-a) |
| Config system | flat dict | flat dict | flat dict | ✅ v0.3.2 Pydantic v2, 38 tests |
| Module architecture | monolith | monolith | monolith | ✅ v0.3.2 split into 7 modules |
| Model registry | ❌ | ❌ | ❌ | ✅ v0.3.2 `@register_model` |
| Checkpoint versioning | unversioned | unversioned | unversioned | ✅ v0.3.2 `CHECKPOINT_SCHEMA_VERSION` |
| Property-based testing | ❌ | ❌ | ❌ | ✅ v0.3.2 Hypothesis, 9 tests |
| Mocked collective backend | ❌ | ❌ | ❌ | ✅ v0.3.2 `MockDistEnv` |

¹ "Overlap" in these rows means the dedicated EP communication stream and the `dispatch_ms / expert_compute_ms` ratio. Communication and compute are serialized; current status: [`status.md`](status.md).

---

## v0.3.2 Design Additions

### Pydantic Config: why now, not earlier

The flat-dict config was tolerable at v0.1–v0.3 because the team was small and
every config field was understood by inspection. As the config surface grew
(6 sections, 30+ fields by v0.3), silent misconfigurations became a real cost:
a `top_k=99` typo would not surface until the router kernel crashed with an
opaque index error, 15 minutes into a training run.

**Decision:** Pydantic v2 `BaseModel` hierarchy with cross-field validators.
See `docs/adr/ADR-003-pydantic-config.md` for full rationale.

**Why not earlier?** Adding strong validation to a flat dict requires touching
every call site that reads `cfg["section"]["field"]`. We deferred this until
the module split (v0.3.2) so both refactors could happen together with one
backward-compatibility shim (`load_config()`) rather than two.

### Model Registry: decoupling train.py from specific architectures

Frontier training frameworks (Megatron-LM, torchTitan) use a registry pattern
so `train.py` never imports a specific model class directly — it reads
`cfg.model.arch` and dispatches. This was deferred from v0.1–v0.3 because
there was only one model (`ToyMoEModel`). The registry exists
(`pkg/models/registry.py`), but `train.py` does not use it: it always builds
`ToyMoEModel` through `pkg.models.moe.build_model`, and `ModelConfig` has no
`arch` field. Adding a second architecture needs a change to `train.py`.

**Trade-off accepted:** a small amount of indirection (`build_model_from_config`
dispatch) in exchange for architecture extensibility. For a single-model
research codebase this would be over-engineering; for an infrastructure
runtime intended to train multiple model families, it is the correct default.

### Checkpoint Schema Versioning: why version 2, not version 1.1

Checkpoints persist across moe-engine version upgrades. A checkpoint written
by v0.3 has no `schema_version` field at all (implicit version 1). Rather
than silently failing to read old metadata fields, `_check_schema_compatibility`
detects the version gap and logs at the appropriate level: `info` for
older-but-compatible checkpoints (missing fields default gracefully), `warning`
for newer-than-runtime checkpoints (potential field loss). This is a
forward/backward compatibility contract, not just a version number — see
`docs/adr/ADR-002-async-two-tier-checkpointing.md` for the original
checkpointing design this versioning extends.

### Module Split: why 7 modules and not 4 or 10

The 1,165-line `parallel_mesh.py` monolith mixed five concerns: topology
construction, TP primitives, EP primitives, PP scheduling, and the MoE layer
orchestration. The split follows the single-responsibility boundary that
already existed in the *testing* structure — `test_tensor_parallel.py`,
`test_pipeline_parallel.py`, and `test_sequence_parallel_v03.py` were already
separate files testing logically separate concerns before the production code
was split to match. This is a deliberate "let the tests lead the architecture"
principle: if your test suite already wants files split a certain way, your
production code probably should be too.

See `docs/adr/ADR-004-4d-parallelism-composition.md` for the full 4D
parallelism design rationale that the split modules implement.
