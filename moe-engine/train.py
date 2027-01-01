"""
train.py
========

Unified training entrypoint for moe-engine v0.3.

Launch via TorchElastic:

    torchrun \\
      --nnodes=$NUM_NODES \\
      --nproc_per_node=$GPUS_PER_NODE \\
      --rdzv_id=moe-run-001 \\
      --rdzv_backend=c10d \\
      --rdzv_endpoint=$RDZV_ENDPOINT \\
      --max_restarts=10 \\
      train.py --config configs/default.yaml

v0.3 changes
------------
* Model definition extracted to pkg/models/moe.py (no longer entangled here).
* Configuration uses MoEConfig (Pydantic-validated) via load_config shim.
  New callers can use ``MoEConfig.from_yaml(path)`` directly.
* Imports consolidated to public pkg.distributed API surface.
* Cleaner separation of bootstrap / model / telemetry / training loop.

v0.2 additions (retained)
--------------------------
* Routing quality telemetry: expert_load_imbalance, router_z_loss per step.
* Comm/compute overlap ratio in collective telemetry block.
* --profile flag: structured benchmark JSON to benchmarks/.
* compute_mfu_detailed for accurate dense + sparse FLOP accounting.
* Warm-up LR schedule with cosine decay.
* Gradient accumulation (gradient_accumulation_steps config key).
* WandB integration (WANDB_API_KEY env var + --wandb-project flag).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from pkg.distributed import (
    apply_fsdp2,
    build_topology,
)
from pkg.distributed.grad_sync import (
    broadcast_replicated_params,
    clip_grad_norm_,
    finalize_grads,
    global_token_count,
)
from pkg.distributed.moe_layer import collect_aux_losses
from pkg.elastic.fault_monitor import (
    ElasticConfig as _ElasticRuntimeConfig,
)
from pkg.elastic.fault_monitor import (
    ElasticTrainerHarness,
)
from pkg.models.moe import build_model, compute_dtype
from pkg.telemetry.logger import StepRecord, StructuredLogger
from pkg.utils.config import MoEConfig, load_config
from pkg.utils.mfu import MFUAccountant, compute_moe_flops

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="moe-engine training entrypoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True, help="Path to YAML config file.")
    p.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config.")
    p.add_argument(
        "--smoke", action="store_true", help="Minimal smoke-test run (2 steps, tiny dimensions)."
    )
    p.add_argument(
        "--profile", action="store_true", help="Write a benchmark JSON to benchmarks/ on exit."
    )
    p.add_argument(
        "--prometheus-port",
        type=int,
        default=0,
        help="Port for Prometheus /metrics endpoint (0=disabled).",
    )
    p.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="WandB project name (requires WANDB_API_KEY env var).",
    )
    p.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging even if WANDB_API_KEY is set.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data and the training step
# ---------------------------------------------------------------------------


def micro_batch(
    seed: int,
    step: int,
    micro: int,
    topology,
    batch: int,
    seq: int,
    vocab: int,
    corpus=None,
):
    """Token ids and targets ``[batch, seq]`` for one micro-batch on this rank.

    Drawn from a generator seeded by ``(seed, step, micro, data rank)``,
    where the data rank is the (dp, ep) position. So every rank of a
    tensor-parallel group gets the **same** tensors (TP splits the model,
    not the data), different data ranks get different ones, and every
    batch is reproducible. (F18: train.py drew unseeded ``torch.randint``
    per rank, so TP peers trained on different tokens.) Synthetic data
    until a real data path exists.
    """
    data_rank = topology.dp_rank * topology.ep_size + topology.ep_rank
    key = (((int(seed) * 1_000_003 + step) * 10_007 + micro) * 4_099 + data_rank) % (2**63)
    g = torch.Generator().manual_seed(key)
    if corpus is not None:
        # ``corpus``: 1-D uint8 tensor of the training bytes (load_corpus).
        # Each row is seq+1 consecutive bytes; targets are ids shifted by one.
        starts = torch.randint(0, corpus.numel() - seq - 1, (batch,), generator=g)
        rows = torch.stack([corpus[s : s + seq + 1] for s in starts.tolist()]).long()
        ids, targets = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        return ids.to(topology.device), targets.to(topology.device)
    ids = torch.randint(0, vocab, (batch, seq), generator=g)
    targets = torch.randint(0, vocab, (batch, seq), generator=g)
    return ids.to(topology.device), targets.to(topology.device)


def load_corpus(path, vocab: int, seq: int):
    """The bytes of ``path`` as a 1-D uint8 tensor (one token per byte)."""
    if vocab < 256:
        raise ValueError(f"training.data_path needs vocab_size >= 256, got {vocab}")
    data = Path(path).read_bytes()
    if len(data) < seq + 2:
        raise ValueError(f"{path}: {len(data)} bytes, need at least sequence_length + 2")
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def train_step(model, optimizer, topology, batches, cfg) -> float:
    """One optimizer step over ``batches`` (one ``(ids, targets)`` per
    micro-batch). Returns this rank's mean CE over its loss-bearing tokens.

    Objective: mean CE over the global batch's loss-bearing tokens plus the
    router auxiliary losses (ADR-011). Each micro-batch backpropagates its
    local SUM; ``finalize_grads`` syncs replicated gradients and divides by
    the global token count once; gradients are clipped by their global norm
    (F14); then the optimizer steps.
    """
    vocab = cfg.model.vocab_size
    z_w, lb_w = cfg.training.z_loss_weight, cfg.training.load_balance_weight
    # bf16: the weights stay float32 (master weights); autocast runs the
    # forward pass's matrix products in bf16. Backward runs outside it, and
    # gradients arrive in the weights' dtype, float32.
    amp_dtype = compute_dtype(cfg)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    local_tokens = 0
    for ids, targets in batches:
        with torch.autocast(
            device_type=ids.device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            logits = model(ids)
            ce_loss = torch.nn.functional.cross_entropy(
                logits.view(-1, vocab).float(),
                targets.view(-1),
                reduction="sum",
            )
            # Router auxiliary losses from every MoE layer (F5): tensor sums
            # over this rank's tokens, normalised with the CE sum by
            # finalize_grads.
            loss = ce_loss
            if z_w > 0.0 or lb_w > 0.0:
                z_sum, lb_sum = collect_aux_losses(model)
                loss = loss + z_w * z_sum + lb_w * lb_sum
        local_tokens += int((targets != -100).sum())  # cross_entropy's ignore_index
        loss.backward()
        total_loss += float(ce_loss.detach().item())  # log CE only

    # Sum replicated params' grads over the EP ranks (and SP-marked params
    # over TP), which saw different tokens (FSDP2 already summed over DP),
    # then divide by the global token count. Must precede clipping.
    finalize_grads(model, topology, global_token_count(local_tokens, topology))
    # Global norm over every DP/EP/TP shard, one coefficient on every rank
    # (F14); torch.nn.utils.clip_grad_norm_ saw only this rank's shards.
    clip_grad_norm_(model, cfg.training.grad_clip, topology)
    optimizer.step()
    return total_loss / max(local_tokens, 1)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


def _get_lr(step: int, warmup_steps: int, max_steps: int, lr: float) -> float:
    """Linear warm-up + cosine decay."""
    if step < warmup_steps:
        return lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Supported precision
# ---------------------------------------------------------------------------


def unsupported_dtype_reason(dtype: str) -> Optional[str]:
    """Why ``train.py`` refuses ``dtype``, or ``None`` if it can train in it.

    ``float32`` and ``bfloat16`` train; with ``bfloat16`` the weights stay
    float32 and autocast computes in bf16 (``pkg.models.moe.compute_dtype``).
    ``float16`` is refused: without loss scaling, small gradients underflow
    to zero in float16's narrow range.
    """
    if dtype in ("float32", "bfloat16"):
        return None
    return (
        f"model.dtype={dtype} is not supported by train.py: float16 needs loss "
        "scaling, which train.py does not have. Set model.dtype: bfloat16 or "
        "float32. See 'Known limits' in README.md."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = parse_args()

    # ----------------------------------------------------------------
    # Config loading (Pydantic-validated).
    # ----------------------------------------------------------------
    # load_config returns a _LegacyConfig shim that also exposes .raw
    # for backward-compatible dict access.  New code should use
    # MoEConfig.from_yaml(args.config) directly.
    legacy_cfg = load_config(args.config)
    cfg = legacy_cfg.typed()  # typed MoEConfig

    # Smoke-test overrides on the typed config's raw dict representation.
    if args.smoke:
        cfg = MoEConfig.from_dict(
            {
                **cfg.to_dict(),
                "model": {
                    **cfg.to_dict()["model"],
                    "hidden_dim": 64,
                    "num_layers": 2,
                    "ffn_dim": 128,
                    "num_experts": 4,
                    "sequence_length": 16,
                    "vocab_size": 256,
                },
                "training": {
                    **cfg.to_dict()["training"],
                    "micro_batch_size": 2,
                    "max_steps": 5,
                    "gradient_accumulation_steps": 1,
                    "warmup_steps": 0,
                },
            }
        )

    reason = unsupported_dtype_reason(cfg.model.dtype)
    if reason is not None:
        sys.exit(reason)

    # ----------------------------------------------------------------
    # Process group bootstrap.
    # ----------------------------------------------------------------
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            world_size=world_size,
            rank=rank,
        )

    par = cfg.parallelism
    dp, ep, tp, pp = (
        par.data_parallel,
        par.expert_parallel,
        par.tensor_parallel,
        par.pipeline_parallel,
    )

    # Auto-reduce parallelism if world_size is smaller than config demands.
    # (default.yaml requests dp=8 x ep=8 = 64 ranks; large_scale.yaml wants
    # 128. Any real single-node job -- 4 or 8 GPUs -- is smaller than that
    # by construction, so this path is the common case, not an edge case.)
    if world_size < dp * tp * pp * ep:
        requested = (dp, ep, tp, pp)
        dp = max(1, world_size // (tp * pp * ep))
        if dp * tp * pp * ep > world_size:
            ep = max(1, world_size // (tp * pp))
            dp = max(1, world_size // (tp * pp * ep))
        logging.warning(
            "Config requested dp=%d ep=%d tp=%d pp=%d (product=%d) but "
            "WORLD_SIZE=%d; auto-reduced to dp=%d ep=%d tp=%d pp=%d "
            "(product=%d). Set parallelism explicitly in the config or via "
            "env-var overrides if this isn't the topology you intended.",
            *requested,
            requested[0] * requested[1] * requested[2] * requested[3],
            world_size,
            dp,
            ep,
            tp,
            pp,
            dp * ep * tp * pp,
        )

    topology = build_topology(
        dp_size=dp,
        ep_size=ep,
        tp_size=tp,
        pp_size=pp,
        device_type="cuda" if torch.cuda.is_available() else "cpu",
    )

    # ----------------------------------------------------------------
    # Model.
    # ----------------------------------------------------------------
    model = build_model(cfg, topology)
    # Ranks may have initialised replicated params differently; make every
    # replica identical before FSDP2 wrapping and optimizer creation (F14-init).
    broadcast_replicated_params(model, topology)
    # No FSDP2 mixed-precision dtype: parameters stay float32 in the
    # all-gathers too, and bf16 compute comes from autocast in train_step, the
    # same way at every layout (at dp = 1 there is no FSDP2 at all).
    model = apply_fsdp2(model, topology)

    lr = cfg.training.learning_rate
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=cfg.training.weight_decay,
        betas=(0.9, 0.95),
    )

    # ----------------------------------------------------------------
    # Telemetry + MFU.
    # ----------------------------------------------------------------
    wandb_kwargs = {}
    if args.wandb_project:
        wandb_kwargs["project"] = args.wandb_project
    logger = StructuredLogger(
        json_path=cfg.telemetry.json_path,
        tensorboard_dir=cfg.telemetry.tensorboard_dir,
        rank=topology.rank,
        prometheus_port=args.prometheus_port,
        wandb_enabled=not args.no_wandb,
        wandb_init_kwargs=wandb_kwargs if wandb_kwargs else None,
    )
    logger.log_config(cfg.to_dict())

    mfu_acct = MFUAccountant(
        peak_tflops=cfg.telemetry.hardware_peak_tflops,
        mfu_target=cfg.telemetry.mfu_target,
        smoothing_window=50,
    )
    mfu_acct.configure(
        flops_per_token=compute_moe_flops(
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            ffn_dim=cfg.model.ffn_dim,
            num_experts=cfg.model.num_experts,
            top_k=cfg.model.top_k,
            seq_length=cfg.model.sequence_length,
            batch_tokens=1,
            vocab_size=cfg.model.vocab_size,
        )
    )

    # ----------------------------------------------------------------
    # Elastic harness.
    # ----------------------------------------------------------------
    el_cfg = _ElasticRuntimeConfig(
        local_ckpt_dir=cfg.checkpoint.local_dir,
        remote_uri=cfg.checkpoint.remote_uri,
        s3_endpoint=os.environ.get("S3_ENDPOINT_URL"),
        retention=cfg.checkpoint.retention,
        async_workers=cfg.checkpoint.async_workers,
        min_nodes=cfg.elastic.min_nodes,
    )
    harness = ElasticTrainerHarness(el_cfg, topology)
    harness.install_signal_handlers()

    latest = harness.async_ckpt.latest_step()
    start_step = 0
    if latest is not None:
        harness.async_ckpt.load(model, optimizer, latest, rank=topology.rank)
        start_step = latest + 1
        logging.info("Resumed at step %d", start_step)

    # ----------------------------------------------------------------
    # Training loop. It does not look for dead ranks: when a worker dies,
    # torchrun restarts every rank (if --max-restarts allows it), and the lines
    # above load the newest complete checkpoint.
    # ----------------------------------------------------------------
    max_steps = args.max_steps if args.max_steps is not None else cfg.training.max_steps
    warmup_steps = cfg.training.warmup_steps
    grad_accum = cfg.training.gradient_accumulation_steps

    B = cfg.training.micro_batch_size
    S = cfg.model.sequence_length
    V = cfg.model.vocab_size

    corpus = (
        load_corpus(cfg.training.data_path, V, S) if cfg.training.data_path is not None else None
    )

    profile_records: list = []

    for step in range(start_step, max_steps):
        step_lr = _get_lr(step, warmup_steps, max_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = step_lr

        mfu_acct.start_step()
        batches = [
            micro_batch(cfg.training.seed, step, a, topology, B, S, V, corpus)
            for a in range(grad_accum)
        ]
        total_loss = train_step(model, optimizer, topology, batches, cfg)

        mfu_res = mfu_acct.end_step(tokens=B * S * grad_accum)

        # -- Telemetry envelope --
        rec = StepRecord(
            step=step,
            loss=total_loss,
            mfu=mfu_res.mfu,
            tokens_per_sec=mfu_res.tokens_per_sec,
            wall_clock_ms=mfu_res.step_ms,
            kernel={},
            collective={},
            memory={},
            infra={
                "async_ckpt_commit_ms": harness.async_ckpt.last_commit_ms,
                "active_nodes": topology.world_size,
                "ep_world_size": topology.ep_size,
                "lr": step_lr,
                "grad_accum": grad_accum,
            },
            routing={},
        )

        # Pull router + MoE telemetry from first block.
        try:
            first_router = model.blocks[0].moe.router
            first_moe = model.blocks[0].moe
            if first_router.last_profile is not None:
                p_info = first_router.last_profile
                rec.kernel = {
                    "sram_bytes_per_block": p_info.sram_bytes_per_block,
                    "achieved_bw_gbps": p_info.achieved_bandwidth_gbps,
                    "tokens_per_expert_mean": p_info.tokens_per_expert_mean,
                    "tokens_per_expert_std": p_info.tokens_per_expert_std,
                    "used_triton": p_info.used_triton,
                }
                # Compute v0.3.2 MoE-specific telemetry fields
                E = cfg.model.num_experts
                K = cfg.model.top_k
                dispatch_cnt = getattr(p_info, "dispatch_counts", None)
                dead_expert_count = 0
                active_experts = E
                routing_efficiency = 1.0
                if dispatch_cnt is not None:
                    import torch as _torch

                    dc = (
                        _torch.tensor(dispatch_cnt)
                        if not hasattr(dispatch_cnt, "shape")
                        else dispatch_cnt
                    )
                    dead_expert_count = int((dc == 0).sum().item())
                    active_experts = int((dc > 0).sum().item())
                    capacity = model.blocks[0].moe.capacity_factor * (B * S * K / E)
                    total_capacity = capacity * E
                    actual_tokens = float(dc.sum().item())
                    routing_efficiency = actual_tokens / max(total_capacity, 1.0)

                rec.routing = {
                    "expert_load_imbalance": p_info.expert_load_imbalance,
                    "router_z_loss": p_info.router_z_loss,
                    # v0.3.2 fields
                    "sparse_mfu": mfu_res.mfu * (K / max(E, 1)),
                    "dead_expert_count": dead_expert_count,
                    "routing_efficiency": routing_efficiency,
                    "active_experts": active_experts,
                    "dropped_token_fraction": getattr(
                        first_moe, "last_dropped_token_fraction", 0.0
                    ),
                }
                # Mirror into StepRecord typed fields for Prometheus / WandB
                rec.sparse_mfu = mfu_res.mfu * (K / max(E, 1))
                rec.dead_expert_count = dead_expert_count
                rec.routing_efficiency = routing_efficiency
                rec.active_experts = active_experts
                rec.dropped_token_fraction = getattr(first_moe, "last_dropped_token_fraction", 0.0)
            rec.collective = {
                "all_to_all_dispatch_ms": first_moe.last_dispatch_ms,
                "all_to_all_combine_ms": first_moe.last_combine_ms,
                "expert_compute_ms": first_moe.last_expert_compute_ms,
                "comm_compute_overlap_ratio": first_moe.last_overlap_ratio,
            }
        except (AttributeError, IndexError):
            pass

        if step % cfg.training.log_interval == 0:
            logger.emit(rec)
            if topology.rank == 0:
                logging.info(
                    "step=%d loss=%.4f %s",
                    step,
                    total_loss,
                    mfu_acct.summary_str(),
                )

        if step > 0 and step % cfg.training.ckpt_interval == 0:
            harness.checkpoint(model, optimizer, step)

        if args.profile:
            profile_records.append(
                {
                    "step": step,
                    "step_ms": mfu_res.step_ms,
                    "mfu": mfu_res.mfu,
                    "tokens_per_sec": mfu_res.tokens_per_sec,
                    "loss": total_loss,
                    "dispatch_ms": rec.collective.get("all_to_all_dispatch_ms", 0.0),
                    "combine_ms": rec.collective.get("all_to_all_combine_ms", 0.0),
                    "load_imbalance": rec.routing.get("expert_load_imbalance", 1.0),
                }
            )

    # ----------------------------------------------------------------
    # Shutdown.
    # ----------------------------------------------------------------
    harness.checkpoint(model, optimizer, max_steps)
    harness.shutdown()
    logger.close()

    if args.profile and topology.rank == 0 and profile_records:
        bench_dir = Path("benchmarks")
        bench_dir.mkdir(exist_ok=True)
        ts = int(time.time())
        bench_path = bench_dir / f"run_{ts}_rank0.json"
        step_ms_all = [r["step_ms"] for r in profile_records]
        mfu_all = [r["mfu"] for r in profile_records]
        tps_all = [r["tokens_per_sec"] for r in profile_records]
        n = len(step_ms_all)
        summary = {
            "config": {
                "hidden_dim": cfg.model.hidden_dim,
                "num_experts": cfg.model.num_experts,
                "top_k": cfg.model.top_k,
                "num_layers": cfg.model.num_layers,
                "dtype": cfg.model.dtype,
                "world_size": world_size,
                "dp": dp,
                "ep": ep,
                "tp": tp,
                "pp": pp,
            },
            "steps": n,
            "mfu_mean": sum(mfu_all) / n,
            "mfu_p50": sorted(mfu_all)[n // 2],
            "step_ms_mean": sum(step_ms_all) / n,
            "tokens_per_sec_mean": sum(tps_all) / n,
            "per_step": profile_records,
        }
        bench_path.write_text(json.dumps(summary, indent=2))
        logging.info("Benchmark written to %s", bench_path)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
