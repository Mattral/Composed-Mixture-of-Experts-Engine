"""Planted bugs for the silent-bug corpus (``docs/evidence/silent_bug_corpus_prereg.md``).

Each mutant puts back one bug by replacing an engine function at import time;
no engine source file changes. ``install(name)`` registers an import hook that
patches the target modules right after they load, so ``from module import
name`` in tests, ``train.py`` and the harnesses gets the patched function.

Reach record (Amendment 1, A2): each patch writes, per process, one line when
its code first runs and one when it first changes a result compared with the
unpatched code on the same input, to ``$MOE_MUTANT_REACH_DIR/reach-<pid>.jsonl``.
A run whose files have no ``changed`` line for the mutant is "not reached".
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys
import time

_SEEN: set = set()


def _record(mutant: str, where: str, event: str) -> None:
    key = (mutant, where, event)
    if key in _SEEN:
        return
    _SEEN.add(key)
    d = os.environ.get("MOE_MUTANT_REACH_DIR")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    line = {"mutant": mutant, "where": where, "event": event, "pid": os.getpid(), "t": time.time()}
    with open(os.path.join(d, f"reach-{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")


# ---------------------------------------------------------------------------
# M1 (F1): EP dispatch and combine without autograd.
# ---------------------------------------------------------------------------
def _m1(mod) -> None:
    orig_dispatch, orig_combine = mod.all_to_all_dispatch, mod.all_to_all_combine

    def dispatch(*a, **k):
        out = orig_dispatch(*a, **k)
        _record("M1", "dispatch", "ran")
        if out[0].requires_grad:
            _record("M1", "dispatch", "changed")
        return (out[0].detach(),) + tuple(out[1:])

    def combine(*a, **k):
        out = orig_combine(*a, **k)
        _record("M1", "combine", "ran")
        if out[0].requires_grad:
            _record("M1", "combine", "changed")
        return (out[0].detach(),) + tuple(out[1:])

    mod.all_to_all_dispatch, mod.all_to_all_combine = dispatch, combine


# ---------------------------------------------------------------------------
# M4 (F14): clip by each rank's local gradient norm.
# ---------------------------------------------------------------------------
def _m4(mod) -> None:
    import torch

    orig = mod.clip_grad_norm_

    def clip_grad_norm_(model, max_norm, topology, eps: float = 1e-6):
        _record("M4", "clip_grad_norm_", "ran")
        # The correct global norm, without clipping (same collectives on every rank).
        global_total = float(orig(model, float("inf"), topology, eps))
        grads = [mod._local(p.grad) for p in model.parameters() if p.grad is not None]
        local_total = float(sum(g.detach().double().pow(2).sum() for g in grads)) ** 0.5
        coef_local = min(1.0, max_norm / (local_total + eps))
        coef_global = min(1.0, max_norm / (global_total + eps))
        if coef_local != coef_global:
            _record("M4", "clip_grad_norm_", "changed")
        if coef_local < 1.0:
            with torch.no_grad():
                for g in grads:
                    g.mul_(coef_local)
        return torch.tensor(local_total)

    mod.clip_grad_norm_ = clip_grad_norm_


# ---------------------------------------------------------------------------
# M7 (F21, EP part): replicated-parameter gradients not summed over EP.
# ---------------------------------------------------------------------------
def _m7(mod) -> None:
    import torch
    import torch.distributed as dist

    def sync_replicated_grads(model, topology):
        if not dist.is_initialized():
            return
        _record("M7", "sync_replicated_grads", "ran")
        ep_group = mod._ep_group(topology)
        tp_group = mod.tp_process_group(topology) if topology.tp_size > 1 else None
        if ep_group is None and tp_group is None:
            return
        experts = mod._expert_param_ids(model)
        for p in model.parameters():
            over_ep = ep_group is not None and id(p) not in experts
            over_tp = tp_group is not None and getattr(p, mod.SEQUENCE_PARALLEL_ATTR, False)
            if not (over_ep or over_tp):
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            grad = mod._local(p.grad)
            if over_ep:
                # The sum the engine would have taken, to record whether skipping it changes anything.
                summed = grad.detach().clone()
                dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=ep_group)
                if not torch.equal(summed, grad):
                    _record("M7", "sync_replicated_grads", "changed")
            if over_tp:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=tp_group)

    mod.sync_replicated_grads = sync_replicated_grads


# ---------------------------------------------------------------------------
# M8 (F22): the pre-F22 objective in train.train_step. Each micro-batch
# backpropagates its own mean, micro-batches are averaged, replicated
# gradients are summed over EP/SP and averaged over DP.
# ---------------------------------------------------------------------------
def _m8(mod) -> None:
    import torch

    from pkg.distributed import grad_sync as gs

    def train_step(model, optimizer, topology, batches, cfg) -> float:
        _record("M8", "train_step", "ran")
        vocab = cfg.model.vocab_size
        z_w, lb_w = cfg.training.z_loss_weight, cfg.training.load_balance_weight
        optimizer.zero_grad(set_to_none=True)
        total_loss, local_tokens, counts = 0.0, 0, []
        G = len(batches)
        for ids, targets in batches:
            logits = model(ids)
            ce_sum = torch.nn.functional.cross_entropy(
                logits.view(-1, vocab).float(), targets.view(-1), reduction="sum"
            )
            n = int((targets != -100).sum())
            counts.append(n)
            local_tokens += n
            loss = ce_sum
            if z_w > 0.0 or lb_w > 0.0:
                z_sum, lb_sum = mod.collect_aux_losses(model)
                loss = loss + z_w * z_sum + lb_w * lb_sum
            (loss / max(n, 1) / G).backward()
            total_loss += float(ce_sum.detach().item())
        # Record whether this differs from the global mean: every token of
        # micro-batch m here weighs 1 / (G * n_m * dp) in place of 1 / N.
        N = gs.global_token_count(local_tokens, topology)
        dp = max(topology.dp_size, 1)
        if any(abs(1.0 / (G * max(n, 1) * dp) - 1.0 / max(N, 1)) > 0 for n in counts if n > 0):
            _record("M8", "train_step", "changed")
        gs.sync_replicated_grads(model, topology)
        if dp > 1:  # FSDP2 now sums over DP; the old convention averaged
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        gs._local(p.grad).div_(dp)
        gs.clip_grad_norm_(model, cfg.training.grad_clip, topology)
        optimizer.step()
        return total_loss / max(local_tokens, 1)

    mod.train_step = train_step


# ---------------------------------------------------------------------------
# M10: load-balance expert fractions from this rank's tokens only.
# ---------------------------------------------------------------------------
def _m10(mod) -> None:
    import torch

    cls = mod.DistributedMoELayer

    def _aux_loss_sums(self, logits, idx):
        _record("M10", "_aux_loss_sums", "ran")
        z_sum = (torch.logsumexp(logits, dim=-1) ** 2).sum()
        stats = torch.zeros(self.num_experts + 1, dtype=torch.float64, device=logits.device)
        stats[: self.num_experts] = torch.bincount(idx.reshape(-1), minlength=self.num_experts)
        stats[self.num_experts] = logits.shape[0]
        glob = mod.sum_over_data_ranks(stats.clone(), self.topology)

        def frac(s):
            return s[: self.num_experts] / (s[self.num_experts] * self.top_k).clamp_min(1.0)

        f = frac(stats)
        if not torch.equal(f, frac(glob)):
            _record("M10", "_aux_loss_sums", "changed")
        probs_sum = torch.softmax(logits, dim=-1).sum(dim=0)
        lb_sum = self.num_experts * (f.to(probs_sum.dtype) * probs_sum).sum()
        return z_sum, lb_sum

    cls._aux_loss_sums = _aux_loss_sums


# module name -> patch, per mutant
MUTANTS = {
    "M1": {"pkg.distributed.moe_layer": _m1},
    "M4": {"pkg.distributed.grad_sync": _m4},
    "M7": {"pkg.distributed.grad_sync": _m7},
    "M8": {"train": _m8},
    "M10": {"pkg.distributed.moe_layer": _m10},
}


class _PatchAfterLoad(importlib.abc.MetaPathFinder):
    def __init__(self, targets: dict):
        self.targets = targets

    def find_spec(self, name, path, target=None):
        if name not in self.targets:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(name, path, target) if hasattr(finder, "find_spec") else None
            if spec is not None and spec.loader is not None:
                break
        else:
            return None
        loader, patch = spec.loader, self.targets[name]
        original_exec = loader.exec_module

        def exec_module(module):
            original_exec(module)
            patch(module)

        loader.exec_module = exec_module
        return spec


def install(name: str) -> None:
    if name not in MUTANTS:
        raise SystemExit(f"MOE_MUTANT={name!r}: unknown; known: {sorted(MUTANTS)}")
    targets = MUTANTS[name]
    for mod_name, patch in targets.items():
        if mod_name in sys.modules:  # already imported: patch in place
            patch(sys.modules[mod_name])
    sys.meta_path.insert(0, _PatchAfterLoad(targets))
