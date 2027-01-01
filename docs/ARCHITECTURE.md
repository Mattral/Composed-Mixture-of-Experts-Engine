# Architecture Overview

**Version:** v0.3.4  
**Last updated:** July 2026

---

## Purpose

`moe-engine` is a research-grade training runtime for Mixture-of-Experts
models. It is tested on a small test model without attention layers
(`ToyMoEModel`). The design target is large clusters. It is not a model
definition. It is the infrastructure layer: distribution, checkpointing, and
recovery code.

Validation: CPU/Gloo in push CI; NCCL on one node with 2, 4 and 8 GPUs (8 GPUs:
EP tests only); single-GPU kernel tests on T4, A100 and H100. No multi-node run.
Details: [status.md](status.md).

The design premise: at the target scale, nodes die continuously. Every design
decision flows from that premise. That scale has not been run.

---

## What Is Actually Built

| Component | Status | Detail |
|---|---|---|
| **Router — forward** | ✅ CPU path in push CI | Eager PyTorch by default on GPU; the fused Triton kernel (matmul+softmax+topK+renorm, SRAM tile 64×64) is opt-in (`MOE_ROUTER_BACKEND=triton`); CPU uses the fp64 reference path. GPU runs: [status.md](status.md). |
| **Router — backward** | ✅ CPU path in push CI | Analytic ∂/∂logits through softmax→topK→renorm; `atol=rtol=1e-5` on the CPU reference path. GPU runs: [status.md](status.md). |
| **Token conservation invariant** | ✅ CPU benchmark in push CI | `sum(dispatch_cnt) == N×K` asserted every forward. The latest push benchmark reported `violations=0/100`. The GPU sweep is not part of push CI. |
| **Expert load imbalance metric** | ✅ v0.2 | `max_load / mean_load` tracked per step; logged to telemetry |
| **Router auxiliary losses** | ✅ push CI | Tensor-valued z-loss and Switch load-balancing loss from every MoE layer (ADR-011, F5); before M2 the z-loss was a detached float that did not train the router. `test_router_losses.py`, differential `aux-*` layouts |
| **DP+EP device mesh** | ✅ CI-verified (CPU suite) | `init_device_mesh` (PyTorch 2.5+); degenerate 1-rank fallback |
| **EP all-to-all (dispatch + combine)** | ✅ CPU differential job; NCCL on 2× and 4× T4, 4× H100, 8× L4 | `all_to_all_single` on Gloo in push CI, including a rank that receives no tokens. On NCCL the dedicated CUDA stream runs (ordering fixed in `fd594c9`); a profiler trace shows 0 comm/compute overlap ([status.md](status.md)). Counts and GPU runs: `docs/status.md`. |
| **Comm/compute overlap** | ❌ None | EP all-to-alls run on a dedicated stream but are serialized with compute: a profiler trace (2× L4, ep=2, one run) shows no comm/compute overlap. Chunked pipelining is not implemented |
| **Comm/compute overlap ratio** | ✅ v0.3 | `dispatch_ms / expert_compute_ms`, a ratio of two latencies (it does not measure overlap); emitted in `collective` telemetry block |
| **FSDP2 sharding** | ✅ CPU/Gloo and NCCL, dp=2 and dp=4 | `fully_shard` along DP axis; per-param DTensor; float32 parameters; bf16 compute comes from autocast in `train_step`, not from an FSDP2 mixed-precision dtype (see Precision below). Expert weights are sharded over DP too (expert-data-parallel, ADR-011); gradients are summed over DP |
| **Tensor Parallelism** | ✅ v0.2 | `ColumnParallelLinear` + `RowParallelLinear`; both `w_gate` and `w_up` ColumnParallel; `all_reduce` in RowParallel. tp=2 in the push differential job; `*_2rank` tests in the `test-multiprocess` push job (ADR-008) |
| **Sequence Parallelism** | ✅ CPU/Gloo, sp=2 (differential job) | `scatter/gather_sequence_parallel`; active when `tp_size > 1`; non-divisible sequence lengths (ADR-007) |
| **SP `next_weight` fusion** | ✅ CPU/Gloo, 2-rank (push CI) | A replicated weight applied to the local sequence shard needs zero collectives (ADR-007, which replaced the earlier "halves collectives" design). The `*_2rank` tests run in the `test-multiprocess` push job |
| **Pipeline Parallelism (single-process)** | ✅ push CI | `PipelineStage` + 1F1B schedule; warmup/steady/drain phases; 25 single-process tests in `test_pipeline_parallel.py` |
| **Pipeline Parallelism (multi-process)** | ✅ CPU/Gloo, push CI | `run_1f1b_distributed`; `dist.send`/`dist.recv` on PP group; activation header with stage, micro-batch, dtype and shape. Outputs and every stage's gradients match a dense reference at 2 and 3 stages and at dp=2 × pp=2 (`test-multiprocess` job). Not combined with EP/TP or `train.py` |
| **MFU accounting** | ✅ v0.2 | MoE-sparse formula: `(K/E)×P_expert`; `MFUAccountant` streaming tracker. The FLOP count `train.py` uses (`compute_moe_flops`) adds attention FLOPs (`4H² + 4HS` per layer) that `ToyMoEModel`, which has no attention, does not run. No MFU result is claimed |
| **Real CUDA telemetry** | ✅ v0.2 | CUDA events on dispatch + combine; `memory_stats()` peak GB |
| **WandB integration** | ✅ v0.3 | `WandBSink`; active when `WANDB_API_KEY` set; `--wandb-project` flag; `log_config()` records hyperparameters |
| **Pydantic MoEConfig** | ✅ v0.3.2 | Validated hierarchical config; env-var overrides; `ConfigValidationError` with field paths |
| **Async two-tier checkpointing** | ✅ CI-verified (CPU suite) | State dict copied to CPU and serialized in the caller's thread; background threads write NVMe (256 MB chunks, O_DIRECT tried, atomic rename), then S3 (one `put_object` per file) or `file://` |
| **Recovery after a dead worker** | ✅ Manual runs | torchrun restarts every rank and each one loads the newest complete checkpoint; see [Fault Recovery Sequence](#fault-recovery-sequence). Runs: [status.md](status.md#gpu-runs-modal). Resuming on fewer ranks is not implemented. |
| **Expert reshard plan** | Experimental; unit tests in push CI | `ClusterStateMachine.reshard()` computes an expert → rank plan for fewer ranks. Nothing applies it. |
| **Etcd rendezvous** | Not run | torchrun does the rendezvous; `scripts/launch.sh` passes `--rdzv_backend` from `RDZV_BACKEND` or the config's `elastic.rdzv_backend`. When `RDZV_BACKEND=etcd`, `ElasticTrainerHarness` tries to read the rendezvous epoch from etcd (`RDZV_ENDPOINT`, `RDZV_ID`), but the module it imports is not in torch 2.14.1, so it logs a warning and falls back to its c10d label; torchrun's rendezvous is unaffected. The harness takes the backend from the environment, not from the config. etcd has not been run. |
| **Prometheus metrics** | ✅ v0.3 | Optional in-process `/metrics` endpoint; 15 gauges (incl. `expert_compute_ms`, `comm_compute_overlap_ratio`) |
| **Docker + docker-compose** | Not run | Multi-stage image; 1/4/8-GPU compose targets and a monitoring stack, as launch examples (not run). The Docker CI job is `workflow_dispatch` only; runs: [status.md](status.md). |
| **Kubernetes manifests** | Not run | Launch examples (not run): single-node Job, multi-node Indexed Job with etcd rendezvous, PVC |
| **Benchmark suite** | ✅ v0.2 | `benchmarks/run_benchmark.py`; CPU+GPU sweeps; JSON/CSV output |
| **Chaos: storage stall (Scenario B)** | Manual | 10s injected stall. The Chaos job is `workflow_dispatch` only; runs: [status.md](status.md). |
| **Chaos: node kill + recovery (Scenario A)** | Manual | Scenario A results and their limits are in [status.md](status.md#chaos-scenario-a). Not a push CI job. |
| **Nsight/CUPTI integration** | ❌ Planned v0.4 | Requires GPU hardware |
| **Real multi-node benchmark data** | ❌ Planned v0.4 | Requires sustained cluster access |

---

## Component Map (v0.3.2)

The v0.3.2 refactoring split the original 1,165-line `parallel_mesh.py` monolith
into focused single-responsibility modules. Each module now has one concern and
remains reviewable by a single engineer in one sitting.

```
train.py
│
├── pkg/utils/
│   ├── config.py               MoEConfig — Pydantic v2 validated hierarchy
│   │                           ├── ModelConfig       (H, E, K, F, dtype, …)
│   │                           ├── TrainingConfig    (lr, warmup, grad_clip, …)
│   │                           ├── ParallelismConfig (dp, ep, tp, pp sizes)
│   │                           ├── CheckpointConfig  (NVMe dir, S3 URI, …)
│   │                           ├── ElasticConfig     (min/max nodes, rdzv, …)
│   │                           └── TelemetryConfig   (log_dir, MFU target, …)
│   │                           ConfigValidationError (field-level messages)
│   │                           load_config() — legacy shim; new code uses from_yaml()
│   └── mfu.py                  MFUAccountant, MFUResult
│                               compute_mfu / compute_mfu_detailed / compute_moe_flops
│
├── pkg/distributed/
│   ├── __init__.py             Curated public API (__all__ covers all symbols)
│   ├── mesh.py                 ParallelTopology (frozen dataclass)
│   │                           ├── dp_rank / tp_rank / pp_rank / ep_rank (computed)
│   │                           ├── experts_on_this_rank() — round-robin ownership
│   │                           ├── is_first/last_pp_stage()
│   │                           └── validate_world_size()
│   │                           build_topology(dp, ep, tp, pp) — DeviceMesh + PGs
│   │                           tp_process_group() / pp_process_group() (cached)
│   │
│   ├── tensor_parallel.py      ColumnParallelLinear — shards output [out//tp, in]
│   │                           RowParallelLinear    — shards input  [out, in//tp]
│   │                           scatter_to_sequence_parallel(x, topo, next_weight=None)
│   │                           gather_from_sequence_parallel(x, topo)
│   │                           (fused next_weight path: zero collectives — ADR-007)
│   │
│   ├── expert_parallel.py      all_to_all_dispatch(tokens_sorted, send_counts, topo)
│   │                           all_to_all_combine(expert_out, recv_cnts, send_cnts, topo)
│   │                           _CommStream — singleton high-priority CUDA stream per device
│   │                           (returns dispatch_event, recorded when the dispatch ends)
│   │
│   ├── pipeline_parallel.py    PipelineStage(stage_id, num_stages, module, topology)
│   │                           ├── forward_step(mb) — recv → compute → send
│   │                           ├── run_1f1b(micro_batches) — single-process fast path
│   │                           └── run_1f1b_distributed(micro_batches, loss_fn)
│   │                               — real dist.send/recv; 3-phase 1F1B (v0.3)
│   │                               — activation tagging: [stage_id, mb_index] header
│   │
│   ├── data_parallel.py        apply_fsdp2(model, topology, mixed_precision_dtype)
│   │                           (expert weights sharded over DP too — ADR-011)
│   │
│   ├── moe_layer.py            _SwiGLUExpert(H, F, topology, dtype)
│   │                           DistributedMoELayer(H, F, E, K, topology, …)
│   │                           ├── _expert_to_rank(ids) — EP rank lookup table
│   │                           ├── last_dispatch_ms / last_combine_ms
│   │                           ├── last_expert_compute_ms
│   │                           └── last_overlap_ratio = dispatch_ms / compute_ms
│   │
│   └── parallel_mesh.py        ← backward-compat shim only (78 lines)
│                               re-exports everything above; new code should not import here
│
├── pkg/models/
│   └── moe.py                  RMSNorm, ToyMoEBlock, ToyMoEModel
│                               build_model(cfg, topology) — factory, moves to device
│                               count_parameters() — breakdown by component
│
├── pkg/kernels/
│   └── moe_router.py           MoERouter (public interface)
│                               MoERouterFunction (autograd.Function)
│                               _router_fwd_kernel (Triton JIT)
│                               _router_bwd_kernel (Triton JIT)
│                               _reference_route_fp64 (CPU fallback, ground truth)
│                               RouterProfile (sram_bytes, bw_gbps, imbalance, z_loss)
│
├── pkg/elastic/
│   └── fault_monitor.py        AsyncCheckpointer (NVMe + S3 two-tier)
│                               LocalNVMeAdapter / S3Adapter
│                               ClusterStateMachine (experimental, not used by train.py)
│                               ElasticTrainerHarness
│                               _largest_divisor_le (experimental, as above)
│
├── pkg/telemetry/
│   └── logger.py               StructuredLogger (thread-safe JSONL)
│                               StepRecord (full v0.3 envelope with all fields)
│                               PrometheusExporter / WandBSink
│
├── scripts/
│   ├── cli.py                  typer CLI: python scripts/cli.py train / benchmark / validate / info
│   ├── validate_config.py      Standalone YAML validator (used by make validate-config)
│   ├── launch.sh               Multi-node torchrun launcher
│   └── simulate_node_failure.sh  Manual chaos injection helper
│
└── notebooks/
    └── moe_engine_v032_T4_validation.ipynb   June 2026 T4 run (historical; needs a zip that is not in the repo)
```

---

## 4D Parallelism Mesh

```
World = dp_size × tp_size × pp_size × ep_size

  ┌────────────────────────────────────────────────────────────────────┐
  │  DP axis  (FSDP2 per-parameter DTensor sharding along dp mesh)    │
  │  TP axis  (ColumnParallel / RowParallel / SP fused all-gather)    │
  │  PP axis  (PipelineStage 1F1B; real dist.send/recv in v0.3)       │
  │  EP axis  (all_to_all_single on dedicated high-priority CUDA stream│
  └────────────────────────────────────────────────────────────────────┘
```

**Data Parallelism (DP):**
`apply_fsdp2()` makes each router and each `nn.Linear` / `nn.LayerNorm` its own
`fully_shard` unit along the `dp` mesh axis using PyTorch DTensor (tested on
torch 2.14.1). The root `fully_shard(model)` holds the remaining parameters,
including the expert weights, so experts are sharded over the DP ranks that own
the same experts (expert-data-parallel, ADR-011; `data_parallel.py`).

**Precision.** Parameters are always stored in float32: they are the master
weights, and their gradients and the AdamW state are float32 too. With
`model.dtype: bfloat16`, `train_step` runs the forward pass under
`torch.autocast(dtype=torch.bfloat16)`: matrix products run in bf16, while
softmax, the norms' statistics and the loss stay in float32. The residual
stream stays float32 (embedding and RMSNorm outputs are float32), so EP
all-to-alls carry float32; the TP all-reduce of the experts' partial outputs
(`RowParallelLinear`) carries bf16, as their matrix product returns it.
Routing runs with autocast off, on float32 input (fp64 on the CPU reference
path), so top-k choices don't depend on bf16 rounding of the gate logits.
`train.py` passes no FSDP2 mixed-precision dtype, so the same autocast applies
at every layout, including dp = 1 where there is no FSDP2; the cost is float32
all-gathers. (An FSDP2 `param_dtype` of bf16 would give bf16 compute only at
dp > 1, and on torch 2.14.1 it would also cast the router and norms.)
`float16` is refused: it would need loss scaling.

**Tensor Parallelism (TP):**
Expert FFN layers use `ColumnParallelLinear` (splits output features across
`tp_size` ranks, then `all_gather_into_tensor` to full width) and
`RowParallelLinear` (splits input features, then `all_reduce(SUM)` of partial
matrix products). Both `w_gate` and `w_up` in the SwiGLU expert are
`ColumnParallelLinear` so that their element-wise product `silu(gate(x)) * up(x)`
occurs in shard space `[..., F // tp_size]` before `w_down` (RowParallel)
`all_reduce`s to the full hidden dimension `H`. This is the correct factorisation
— ColumnParallel for both gate and up, RowParallel for down — and matches the
Megatron-LM convention. Sequence Parallelism (SP) activates automatically at
`tp_size > 1` via `scatter_to_sequence_parallel` (scatter forward, gather
backward). With the `next_weight` parameter, a replicated weight is applied to
the local sequence shard with zero collectives (ADR-007).

**Pipeline Parallelism (PP):**
`PipelineStage` encapsulates a single pipeline stage's compute and communication.
`run_1f1b(micro_batches)` implements the three-phase 1F1B schedule in
single-process mode — used by the single-process tests in
`test_pipeline_parallel.py` (count: [status.md](status.md)) and as a fast path
when `pp_size == 1`. `run_1f1b_distributed(micro_batches, loss_fn)` — **v0.3** —
implements the full multi-process 1F1B schedule with real `dist.send` /
`dist.recv` on the PP process group axis. Each inter-stage transfer uses
activation tagging: an `int64` header with the stage, micro-batch index, dtype
and shape is sent immediately before the activation tensor so receivers can match micro-batches
correctly across restarts or reordering. The three phases are Warmup (issue
`p-1` forwards without backward), Steady-state (one forward + one backward per
clock tick), and Drain (issue remaining backwards). Multi-process correctness
is checked at 2 and 3 stages and at dp=2 × pp=2 (`test_pp_multiprocess_*`).

**Expert Parallelism (EP):**
Each EP rank owns `E // ep_size` experts; remainder experts are assigned
round-robin to the lowest-indexed EP ranks, so every expert has an owner.
Token dispatch uses `all_to_all_single` on
a dedicated high-priority CUDA stream (`_CommStream`, singleton per device
index). The current stream waits for the dispatch before expert FFN compute starts,
so the two are serialized: a profiler trace (2× L4, ep=2) shows no overlap. A CUDA event
(`dispatch_event`) records the moment the dispatch collective completes; the
combine collective calls `stream.wait_event(dispatch_event)` before sending,
ensuring correct ordering. The ratio `dispatch_ms / expert_compute_ms` is
measured every forward pass and emitted as `collective.comm_compute_overlap_ratio`
in the telemetry record; it is a ratio of two latencies, not a measure of overlap.

---

## Kernel Architecture: Triton Router

On GPU the router runs eager PyTorch by default; this kernel is opt-in
(`MOE_ROUTER_BACKEND=triton` or `backend="triton"`), and CPU uses the fp64
reference path. The kernel was slower than eager PyTorch on T4, A100 and H100;
see [status.md](status.md).

The router kernel (`_router_fwd_kernel`) is a single Triton JIT kernel that fuses:

1. `tokens [N, H] @ gate_w [H, E]` → `logits [N, E]`
2. `softmax(logits, dim=-1)` → `probs [N, E]`
3. `top_k(probs, K)` → `idx [N, K]`, `vals [N, K]`
4. `renormalize(vals)` → `combine_weights [N, K]`

All four operations execute in a single pass over the gating dimension, with
`(BLOCK_N=64, BLOCK_E=64)` tiles held in L1/SRAM (~49 KiB for H=1024).
Global loads are coalesced on the contiguous `H` dimension. Top-K uses
in-SRAM selection sort (K iterations, O(K×E)), chosen over bitonic sort for
K ∈ {1,2,4}; the two have not been timed against each other.

`K` is declared `tl.constexpr` in both the forward and backward kernel
signatures — this was a v0.3.2 bug fix. Without `constexpr`, `tl.static_range`
fails to unroll the top-K loop at Triton compile time on real GPU hardware,
causing a `CompilationError` that is not reproducible on CPU.

The backward kernel (`_router_bwd_kernel`) propagates `grad_w → grad_p → grad_l`
using the analytic softmax Jacobian:
`grad_l_i = p_i × (grad_p_i − Σⱼ(grad_p_j × p_j))`.
Validated against the fp64 PyTorch reference at `atol=rtol=1e-5` in
`tests/test_kernels_numerics.py` (case count: [status.md](status.md)).

On CPU or without Triton, `_reference_route_fp64` provides the identical
computation in fp64 PyTorch — used as the ground truth for all numeric tests.

---

## Token Life-Cycle in One MoE Layer

```
tokens [B, S, H]  →  reshape  →  flat [N, H]   (N = B×S)
        │
        ▼
 MoERouter (Triton kernel or CPU fp64 reference)
        │
        ├── idx  [N, K]              expert indices
        ├── w    [N, K]              renormalised combine weights
        └── dispatch_cnt [E]         tokens per expert (conservation checked)
        │
        ▼
 sort by expert_id → tokens_sorted [N×K, H]   (contiguous send regions)
        │
        ▼  all_to_all_dispatch ─── dedicated CUDA stream ──►  ┐
                                                               │
 expert FFN on this rank ◄── received [total_recv, H]         │  (serialized)
   _SwiGLUExpert: silu(gate(x)) × up(x) → down(·)            │
        │  ◄── expert_compute_ms measured here                 │
        │                                                      │
        └── expert_out [total_recv, H] ─► all_to_all_combine ─┘
                                          (waits for dispatch_event)
        │
        ▼
 weighted scatter → combined [N, H]
   combined[sort_order] += w[k] × slot[k]   for k in range(K)
        │
        ▼  NaN guard (assert)
        │
        ▼
 reshape → output [B, S, H]
```

---

## Checkpoint Architecture: Two-Tier Async

```
Training thread (foreground)
     │
     │  optimizer.step()
     │  harness.checkpoint(model, optimizer, step)
     ▼
 AsyncCheckpointer.save()  ─── runs in the caller's thread:
     │    ├── copy the state dict to CPU (DCP with cpu_offload, or .detach().cpu())
     │    ├── serialize with torch.save into an in-memory buffer
     │    ├── build the .meta.json fields
     │    └── put the job on a bounded queue (waits if the queue is full)
     │
     ▼ (background threads, async_workers=4 default)
     │
     ├── Tier 1: LocalNVMeAdapter
     │    ├── write <file>.tmp in 256 MB chunks (O_DIRECT tried; buffered fallback)
     │    ├── fsync
     │    ├── atomic rename: .tmp → final path
     │    └── the same for .meta.json
     │
     ├── Tier 2 (same thread, after Tier 1): S3Adapter or file://
     │    ├── S3: one boto3 put_object per file; file://: the Tier 1 writes
     │    └── .pt and .meta.json (schema_version, step, rank, hostname, ts,
     │        moe_engine_version, torch_version, world_size, dp_size, ep_size)
     │
     └── prune each tier (keep the `retention` newest complete steps)
```

The training thread pays for the CPU copy and the serialization; `save()`
records its own duration as `infra.async_ckpt_commit_ms`. All disk I/O and
network I/O runs in the background. Atomic rename ensures
every checkpoint on NVMe is either fully present or absent — no partial reads.

After a restart, `train.py` asks `AsyncCheckpointer.latest_step()` for the newest
complete step and loads it. `latest_step()` looks at the NVMe tier only, so a
restart never reads from S3: on a node with an empty NVMe it begins at step 0,
even if S3 holds checkpoints. `load()` can fetch a missing file from S3, but only
for a step the caller names.

---

## Fault Recovery Sequence

Recovery is a restart by torchrun. Nothing inside a running process repairs the
job.

```
A worker process dies
        │
        ▼
torchrun agent → SIGTERM to the other workers, SIGKILL after 30 s
        │
        ▼
torchrun agent → starts every rank again, if --max-restarts allows it
        │  (same number of ranks; torchrun's rendezvous)
        ▼
train.py → new process group, new model
        │
        ▼
AsyncCheckpointer.latest_step() → newest step that every rank wrote completely
        │
        ▼
AsyncCheckpointer.load(model, optimizer, step, rank)
        │
        ▼
Training continues at step + 1; the steps after the checkpoint run again
```

**Limits:**

- torchrun's default is `--max-restarts=0`: a dead worker then ends the job.
  `scripts/launch.sh` and `deploy/k8s/training-job-multinode.yaml` set 10.
  `deploy/k8s/training-job.yaml`, the docker-compose services and the command in
  the Dockerfile do not set it.
- `moe train --nproc N` (N > 1) builds a torchrun command that passes the Python
  interpreter as the training script, so it does not start (known limit, see
  `scripts/cli.py`). Run torchrun directly.
- All ranks have to share `checkpoint.local_dir`. If each node has its own
  directory, no step is complete there and a restart begins at step 0. The
  Kubernetes jobs don't meet this yet: they mount their volume at `/mnt/ckpts`,
  while `configs/default.yaml` writes to `/mnt/nvme/moe-engine/ckpts` and the
  ConfigMap sets no `MOE_CHECKPOINT__LOCAL_DIR`, so their checkpoints stay in
  the container.
- **A rank that hangs without exiting is found late.** torchrun only watches for
  processes that exit. The other ranks notice when a collective they wait in
  passes the process group's timeout; `train.py` sets none, so PyTorch's defaults
  apply: 10 minutes for NCCL, 30 minutes for Gloo (torch 2.14.1). This comes from
  PyTorch's source and documentation; a hung rank has not been tested here.
- Up to v0.3.4 `train.py` also had its own health check every 50 steps. On NCCL it
  could never pass, so it found no hung rank there and sent healthy jobs into a
  recovery that broke them (`gpu_runs/results/health_t4x2-0bb1697.json`). On Gloo
  (CPU only) it could notice, after 30 s, a rank stuck between two steps; such a
  rank is now found after Gloo's timeout.

---

## Telemetry Architecture

Every training step emits one `StepRecord` to three sinks simultaneously:

| Sink | Format | Notes |
|---|---|---|
| JSONL file | newline-delimited JSON | all fields; thread-safe via `RLock`; rank 0 |
| TensorBoard | scalar summaries | `SummaryWriter`; rank 0 only |
| Prometheus | gauges on `/metrics` | optional; port configurable; 15 gauges |

WandB sink (v0.3): active when `WANDB_API_KEY` is set; all numeric fields logged
under section prefixes (`collective/dispatch_ms`, `routing/z_loss`, etc.).
`log_config()` records all hyperparameters as WandB config on run start.

v0.3 `collective` telemetry fields (new):
- `collective.expert_compute_ms` — wall-clock time of expert FFN compute per step
- `collective.comm_compute_overlap_ratio` — `dispatch_ms / expert_compute_ms`

v0.2 `routing` telemetry fields:
- `routing.expert_load_imbalance` — `max_tokens_per_expert / mean_tokens_per_expert`
- `routing.router_z_loss` — `mean(log_sum_exp(logits)²)`, auxiliary regulariser

---

## Key Design Invariants

Each invariant below has a test; those with a location in the middle column are
also asserted at runtime:

| Invariant | Where enforced | Test |
|-----------|---------------|------|
| Token conservation: `sum(dispatch_cnt) == N×K` | `MoERouter.forward()` | `test_kernels.py::test_token_conservation` |
| No NaN in expert indices | `MoERouter.forward()` | `test_router.py::test_no_nan_in_outputs`, `test_properties.py::test_no_nan_property` |
| Index validity: `idx ∈ [0, E)` | `MoERouter.forward()` | `test_properties.py::test_index_validity_property` |
| Weight normalisation: `w.sum(-1) ≈ 1` | not asserted at runtime | `test_kernels.py::test_combine_weights_sum_to_one`, `test_kernels_numerics.py` |
| No NaN in MoE layer output | `DistributedMoELayer.forward()` | `test_distributed_invariants.py` |
| Config valid at load time | `MoEConfig.from_yaml()` | `test_config.py` (38 tests) |
| Checkpoint retention | `AsyncCheckpointer._prune()` | `test_elastic.py::test_async_checkpointer_retention` |

---

## Module Size Budget (post v0.3.2 refactoring)

Per MOE_instructions v2.1: no file in `pkg/distributed/` should exceed ~450 lines.

Line counts from `wc -l` on 2027-01-02:

| Module | Lines | Status |
|--------|------:|--------|
| `mesh.py` | 342 | ✅ |
| `tensor_parallel.py` | 261 | ✅ |
| `sequence_parallel.py` | 256 | ✅ |
| `expert_parallel.py` | 272 | ✅ |
| `pipeline_parallel.py` | 442 | ✅ |
| `data_parallel.py` | 157 | ✅ |
| `grad_sync.py` | 333 | ✅ |
| `comm_ops.py` | 230 | ✅ |
| `router.py` | 242 | ✅ |
| `moe_layer.py` | 568 | Over the ~450-line budget |
| `parallel_mesh.py` (shim) | 78 | ✅ |

Each module is independently importable and testable without a GPU.

---

## Design Principles

**Measure, don't estimate.**
Timing and memory telemetry come from measurements: CUDA events for collective
latency, `torch.cuda.memory_stats()` for peak memory, `time.perf_counter()` for
CPU-path timing, actual elapsed wall-clock time for step duration. Current
limits: `train.py` reads `dispatch_counts` from `RouterProfile`, which has no
such field, so its `dead_expert_count`, `active_experts` and
`routing_efficiency` are always 0, E and 1.0; and its MFU counts attention
FLOPs the model does not run.
The T4 router table in RESULTS.md comes from `moe-engine/benchmarks/gpu_results_t4.json`.
Claims marked not yet validated are not measurements. The A100 table cells in the README are the rounded `tokens_per_sec` values from `moe-engine/benchmarks/gpu_results_a100.json`.

**Fail-fast on invariants.**
Token conservation, index bounds, weight normalisation, config constraints, and
post-combine NaN checks are all asserted in the forward path and at config load
time. Errors fire at the offending layer with a descriptive message, not silently
further downstream as mysterious shape mismatches.

**Single correct collective per pattern.**
`RowParallelLinear` uses `all_reduce(SUM)` — the correct primitive for summing
partial matrix products across TP ranks. `ColumnParallelLinear` uses
`all_gather_into_tensor`. EP dispatch uses `all_to_all_single`. Sequence
Parallelism uses `scatter` (forward) and `all_gather` (backward). Each pattern
uses exactly one collective, correctly chosen.

**Single-process must always work.**
Every distributed primitive degrades gracefully to an identity operation at
`tp_size=1`, `pp_size=1`, `ep_size=1`, or when `dist` is not initialised.
This means 90% of the codebase can be developed and tested on a laptop with
no GPU and no multi-process setup.

**Link, don't duplicate.**
Documentation references source files and test functions rather than re-describing
behaviour inline. When behaviour changes, update one place.

---

## Sequence Diagrams

The following diagrams use [Mermaid](https://mermaid.js.org/) syntax
(rendered automatically on GitHub and most doc platforms).

### Restart After a Dead Worker

```mermaid
sequenceDiagram
    participant TE as torchrun agent
    participant W as Workers (train.py)
    participant AC as AsyncCheckpointer

    Note over W: one worker dies
    TE->>W: SIGTERM to the others, SIGKILL after 30 s
    TE->>W: start every rank again (if --max-restarts allows it)
    W->>W: new process group, new model
    W->>AC: latest_step()
    AC-->>W: newest step that every rank wrote completely
    W->>AC: load(model, optimizer, step, rank)
    W->>W: training continues at step + 1
```

### Async Two-Tier Checkpoint Sequence

```mermaid
sequenceDiagram
    participant TL as Training Loop
    participant AC as AsyncCheckpointer
    participant NVMe as LocalNVMeAdapter
    participant S3 as S3Adapter
    participant BG as Background Thread

    TL->>AC: save(model, optimizer, step=500)
    AC-->>TL: returns after the CPU copy and serialization

    TL->>TL: step 501, 502, ... (training continues)

    AC->>BG: enqueue I/O task
    BG->>NVMe: write .tmp (256 MB chunks, O_DIRECT tried)
    NVMe->>NVMe: fsync
    NVMe->>NVMe: atomic rename .tmp → ckpt_500.pt
    BG-->>AC: Tier-1 commit complete

    BG->>S3: put_object ckpt_500.pt
    S3->>S3: write .meta.json (step, rank, ts, versions, world_size)
    BG-->>AC: Tier-2 commit complete (durable)
    BG->>NVMe: prune each tier (retain the newest N complete steps)
```

### MoE Layer Forward Sequence (single rank, ep_size=1)

```mermaid
sequenceDiagram
    participant TL as Training Loop
    participant ML as DistributedMoELayer
    participant RI as MoERouterInterface
    participant RK as Triton Kernel
    participant EP as ExpertParallel (A2A)
    participant EX as _SwiGLUExpert (FFN)

    TL->>ML: forward(tokens [B,S,H])
    ML->>ML: reshape → flat [N, H]
    ML->>RI: forward(flat)
    RI->>RK: _router_fwd_kernel(tokens, gate_w)
    RK-->>RI: idx [N,K], weights [N,K], dispatch_cnt [E]
    RI->>RI: assert conservation: sum(dispatch_cnt) == N*K
    RI-->>ML: RouterStats(idx, weights, dispatch_cnt, ...)

    ML->>ML: sort tokens by expert → tokens_sorted [N*K, H]
    ML->>EP: all_to_all_dispatch(tokens_sorted, send_counts)
    Note over EP,EX: dispatch completes, then expert FFN (serialized)
    EP-->>ML: received [total_recv, H]  (dedicated stream)

    ML->>EX: expert_ffn(received)       (default stream)
    EX->>EX: silu(gate(x)) * up(x) → down(·)
    EX-->>ML: expert_out [total_recv, H]

    ML->>EP: all_to_all_combine(expert_out, ...)
    EP-->>ML: combined_sorted [total_send, H]

    ML->>ML: weighted scatter → output [N, H]
    ML->>ML: assert not NaN
    ML->>ML: reshape → [B, S, H]
    ML-->>TL: output [B, S, H]
```

### Config Loading and Validation Sequence

```mermaid
sequenceDiagram
    participant User as User / train.py
    participant LC as load_config() / from_yaml()
    participant PY as Pydantic v2
    participant EC as EnvOverrides

    User->>LC: MoEConfig.from_yaml("configs/default.yaml")
    LC->>LC: Path.exists() check → FileNotFoundError if missing
    LC->>LC: yaml.safe_load() → dict
    LC->>EC: _apply_env_overrides(d)
    EC->>EC: scan os.environ for MOE_<SECTION>__<KEY>
    EC-->>LC: dict with overrides applied

    LC->>PY: MoEConfig(**d)
    PY->>PY: ModelConfig validation (top_k ≤ E, hidden%8==0, dtype valid)
    PY->>PY: TrainingConfig validation (warmup < max_steps)
    PY->>PY: CheckpointConfig validation (remote_uri prefix)
    PY->>PY: ElasticConfig validation (min_nodes ≤ max_nodes)

    alt Validation passes
        PY-->>LC: MoEConfig instance
        LC-->>User: cfg (fully validated, typed)
    else Validation fails
        PY-->>LC: ValidationError (field path + message)
        LC-->>User: ConfigValidationError (clear, actionable message)
    end
```
