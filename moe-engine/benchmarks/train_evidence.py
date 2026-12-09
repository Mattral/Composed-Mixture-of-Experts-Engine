"""Multi-GPU training evidence: loss parity and convergence.

Pre-registration (rules, config, outcomes): docs/evidence/train_evidence_prereg.md.

Modes
-----
dist     Launched by torchrun with WORLD_SIZE = dp * ep from the config. Builds
         the model with a fixed per-rank init seed, gathers the full (dense)
         step-0 weights to rank 0 (``--init-out``), wraps it as train.py does
         (broadcast_replicated_params, apply_fsdp2, AdamW), and trains
         ``--steps`` steps with train.py's ``micro_batch`` and ``train_step``.
         ``--expert-scale`` multiplies every expert's output (broken control).
ref      Launched by torchrun with one process. A single-device model loads
         ``--init`` and trains on the same global batch: the data ranks'
         micro-batches as gradient-accumulation micro-batches, in data-rank
         order (``--order fwd``) or reversed (``--order rev``, the rounding
         control). ``--fp64`` runs the model in float64 (informational).
verdict  Offline. Applies the pre-registered rules to the JSON files.

Every training mode writes one JSON: per-step global mean cross-entropy, the
held-out cross-entropy after the last step, the SHA-256 of the dense init, the
per-step router top-k choices of the first MoE layer (for counting flips), and
the environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pkg.distributed import apply_fsdp2, build_topology  # noqa: E402
from pkg.distributed.grad_sync import broadcast_replicated_params  # noqa: E402
from pkg.models.moe import ToyMoEModel  # noqa: E402
from pkg.utils.config import MoEConfig  # noqa: E402
from train import _get_lr, load_corpus, micro_batch, train_step  # noqa: E402

# ---- Pre-registered thresholds (docs/evidence/train_evidence_prereg.md) ----
P1_STEPS = 10  # steps 0..9
P1_MAX_ABS = 1e-4
P2_MEDIAN_FLOOR = 1e-4
P2_MAX_FLOOR = 1e-3
P2_CONTROL_FACTOR = 4.0
CONTROL_CLEAR_FACTOR = 10.0  # broken control counts as clearly failing at >= 10 x P1
C1_LAST = 20  # mean of the last 20 steps


def _dense_init(model: ToyMoEModel, topo) -> dict:
    """Full single-device state dict (CPU) from this rank's shard; experts
    renamed to their global index. Gathered on every rank, merged on rank 0."""
    ids = model.blocks[0].moe.local_expert_ids
    mine = {}
    for n, t in model.state_dict().items():
        if ".moe.experts." in n:
            head, rest = n.split(".moe.experts.", 1)
            i, tail = rest.split(".", 1)
            mine[f"{head}.moe.experts.{ids[int(i)]}.{tail}"] = t.detach().cpu().clone()
        else:
            mine[n] = t.detach().cpu().clone()
    allp = [None] * topo.world_size
    dist.all_gather_object(allp, (topo.dp_rank, mine))
    full = {}
    for dp_rank, part in allp:  # DP replicas are identical after the broadcast
        if dp_rank == 0:
            for n, t in part.items():
                full.setdefault(n, t)
    return full


def _sha(state: dict) -> str:
    h = hashlib.sha256()
    for n in sorted(state):
        h.update(n.encode())
        h.update(state[n].contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def _route_recorder(model):
    """Collect the first MoE layer's top-k expert ids for each forward."""
    rec: list = []

    def hook(_m, _inp, out):
        rec.append(out[0].detach().sort(dim=-1).values.to(torch.uint8).cpu())

    model.blocks[0].moe.router.register_forward_hook(hook)
    return rec


def _heldout_windows(held, seq: int) -> torch.Tensor:
    n = (held.numel() - 1) // seq
    return torch.stack([held[i * seq : i * seq + seq + 1] for i in range(n)]).long()


@torch.no_grad()
def _heldout_ce(
    model, rows: torch.Tensor, device, vocab: int, batch: int, share: int, nshare: int, ntrim: int
):
    """Mean CE over ``rows``, first trimmed to a multiple of ``ntrim * batch``
    (``ntrim`` = number of data ranks, so the 4-rank run and the reference
    score the same windows). Rows are then split round-robin over ``nshare``
    ranks (this one is ``share``); sum and token count are all-reduced."""
    rows = rows[: (rows.shape[0] // (ntrim * batch)) * ntrim * batch]
    mine = rows[share::nshare]
    per = mine.shape[0]
    tot = torch.zeros(2, dtype=torch.float64, device=device)
    for i in range(0, per, batch):
        r = mine[i : i + batch].to(device)
        logits = model(r[:, :-1])
        tot[0] += F.cross_entropy(
            logits.reshape(-1, vocab).float(), r[:, 1:].reshape(-1), reduction="sum"
        )
        tot[1] += r[:, 1:].numel()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tot)
    return float(tot[0] / tot[1]), int(tot[1])


def _env() -> dict:
    gpus = []
    if torch.cuda.is_available():
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version()))
        if torch.cuda.is_available()
        else None,
        "gpus": gpus,
        "python": platform.python_version(),
        "backend": dist.get_backend() if dist.is_initialized() else None,
    }


def _load_cfg(path: str, single: bool) -> MoEConfig:
    cfg = MoEConfig.from_yaml(path)
    if single:
        d = cfg.to_dict()
        for k in ("data_parallel", "expert_parallel", "tensor_parallel", "pipeline_parallel"):
            d["parallelism"][k] = 1
        cfg = MoEConfig.from_dict(d)
    return cfg


def _init_pg():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))


def _optimizer(model, cfg):
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        betas=(0.9, 0.95),
    )


def run_dist(a) -> None:
    _init_pg()
    cfg = _load_cfg(a.config, single=False)
    p = cfg.parallelism
    topo = build_topology(
        dp_size=p.data_parallel,
        ep_size=p.expert_parallel,
        tp_size=1,
        pp_size=1,
        device_type="cuda" if torch.cuda.is_available() else "cpu",
    )
    if topo.world_size != p.data_parallel * p.expert_parallel:
        raise SystemExit("WORLD_SIZE must equal dp * ep from the config")
    torch.manual_seed(cfg.training.seed * 100 + topo.rank)
    model = ToyMoEModel(cfg, topo).to(topo.device)
    broadcast_replicated_params(model, topo)
    init = _dense_init(model, topo)
    if a.expert_scale != 1.0:
        for blk in model.blocks:
            for ex in blk.moe.experts:
                ex.register_forward_hook(lambda _m, _i, out, s=a.expert_scale: out * s)
    model = apply_fsdp2(model, topo, mixed_precision_dtype=None)
    opt = _optimizer(model, cfg)
    routes = _route_recorder(model)
    m = cfg.model
    corpus = load_corpus(Path(a.corpus) / "train.bin", m.vocab_size, m.sequence_length)
    held = load_corpus(Path(a.corpus) / "heldout.bin", m.vocab_size, m.sequence_length)
    B, S, V = cfg.training.micro_batch_size, m.sequence_length, m.vocab_size
    losses, per_rank, t0 = [], [], time.time()
    for step in range(a.steps):
        lr = _get_lr(step, cfg.training.warmup_steps, a.steps, cfg.training.learning_rate)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = [micro_batch(cfg.training.seed, step, 0, topo, B, S, V, corpus)]
        local = train_step(model, opt, topo, batch, cfg)
        t = torch.tensor([local], dtype=torch.float64, device=topo.device)
        allr = [torch.zeros_like(t) for _ in range(topo.world_size)]
        dist.all_gather(allr, t)
        vals = [float(x) for x in allr]
        losses.append(sum(vals) / len(vals))  # equal token counts on every data rank
        per_rank.append(vals)
    data_rank = topo.dp_rank * topo.ep_size + topo.ep_rank
    ho, ho_tokens = _heldout_ce(
        model,
        _heldout_windows(held, S),
        topo.device,
        V,
        B,
        data_rank,
        topo.world_size,
        topo.world_size,
    )
    gathered = [None] * topo.world_size
    dist.all_gather_object(gathered, (data_rank, routes))
    if topo.rank == 0:
        out = {
            "mode": "dist",
            "layout": {"dp": topo.dp_size, "ep": topo.ep_size},
            "steps": a.steps,
            "expert_scale": a.expert_scale,
            "init_sha256": _sha(init),
            "loss": losses,
            "loss_per_rank": per_rank,
            "heldout_ce": ho,
            "heldout_tokens": ho_tokens,
            "seconds": time.time() - t0,
            "env": _env(),
            "corpus_manifest": json.loads((Path(a.corpus) / "manifest.json").read_text()),
        }
        Path(a.out).write_text(json.dumps(out) + "\n")
        if a.init_out:
            torch.save(init, a.init_out)
        torch.save({r: rt for r, rt in gathered}, a.out + ".routes.pt")
    dist.barrier()
    dist.destroy_process_group()


def _tensors(obj, prefix: str = "") -> dict:
    """Flatten nested dicts/lists of (D)Tensors to {path: local CPU tensor}."""
    out: dict = {}
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            out.update(_tensors(obj[k], f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_tensors(v, f"{prefix}{i}."))
    elif torch.is_tensor(obj):
        t = obj.to_local() if hasattr(obj, "to_local") else obj
        out[prefix[:-1]] = t.detach().cpu().clone()
    return out


def _compare(a: dict, b: dict) -> dict:
    keys = sorted(set(a) | set(b))
    missing = [k for k in keys if k not in a or k not in b]
    diffs = [
        (a[k].double() - b[k].double()).abs().max().item() if a[k].numel() else 0.0
        for k in keys
        if k in a and k in b
    ]
    not_equal = sum(1 for k in keys if k in a and k in b and not torch.equal(a[k], b[k]))
    return {
        "tensors": len(keys),
        "missing": missing[:10],
        "not_bit_equal": not_equal,
        "max_abs_diff": max(diffs) if diffs else None,
    }


def run_checks(a) -> None:
    """Per-rank infrastructure checks, each reported as raw numbers:
    backend and device on every rank; all-reduce of a known sum; save/load
    round trip through the engine's AsyncCheckpointer, comparing every model
    and optimiser tensor (after 3 training steps) with what was saved."""
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        get_optimizer_state_dict,
    )

    from pkg.elastic.fault_monitor import AsyncCheckpointer, LocalNVMeAdapter

    _init_pg()
    cfg = _load_cfg(a.config, single=False)
    p = cfg.parallelism
    topo = build_topology(
        dp_size=p.data_parallel,
        ep_size=p.expert_parallel,
        tp_size=1,
        pp_size=1,
        device_type="cuda" if torch.cuda.is_available() else "cpu",
    )
    W, r = topo.world_size, topo.rank
    rec: dict = {
        "rank": r,
        "backend": dist.get_backend(),
        "device": str(topo.device),
        "device_name": torch.cuda.get_device_name(topo.device)
        if torch.cuda.is_available()
        else "cpu",
    }
    # All-reduce: rank r contributes r + 1; the known sum is W(W+1)/2.
    s = torch.tensor([float(r + 1)], dtype=torch.float64, device=topo.device)
    dist.all_reduce(s)
    v = torch.full((1 << 20,), float(r + 1), dtype=torch.float32, device=topo.device)
    dist.all_reduce(v)
    want = W * (W + 1) / 2
    rec["allreduce_expected"] = want
    rec["allreduce_scalar_fp64"] = float(s.item())
    rec["allreduce_vec_fp32_max_abs_err"] = float((v.double() - want).abs().max().item())
    rec["allreduce_vec_elements"] = v.numel()
    # Save/load round trip.
    m = cfg.model
    corpus = load_corpus(Path(a.corpus) / "train.bin", m.vocab_size, m.sequence_length)
    B, S, V = cfg.training.micro_batch_size, m.sequence_length, m.vocab_size

    def build(seed: int):
        torch.manual_seed(seed * 100 + r)
        mod = ToyMoEModel(cfg, topo).to(topo.device)
        broadcast_replicated_params(mod, topo)
        mod = apply_fsdp2(mod, topo, mixed_precision_dtype=None)
        return mod, _optimizer(mod, cfg)

    model, opt = build(cfg.training.seed)
    for step in range(3):
        train_step(
            model, opt, topo, [micro_batch(cfg.training.seed, step, 0, topo, B, S, V, corpus)], cfg
        )
    saved_m = _tensors(get_model_state_dict(model))
    saved_o = _tensors(get_optimizer_state_dict(model, opt))
    ck = AsyncCheckpointer(LocalNVMeAdapter(a.ckpt_dir), None, retention=2, workers=1)
    ck.save(model, opt, 3, rank=r)
    ck.shutdown(drain=True)
    dist.barrier()
    fresh, fopt = build(cfg.training.seed + 1)  # different weights, empty optimiser state
    before = _compare(saved_m, _tensors(get_model_state_dict(fresh)))
    ck2 = AsyncCheckpointer(LocalNVMeAdapter(a.ckpt_dir), None, retention=2, workers=1)
    ck2.load(fresh, fopt, 3, rank=r)
    ck2.shutdown(drain=False)
    rec["roundtrip_model"] = _compare(saved_m, _tensors(get_model_state_dict(fresh)))
    rec["roundtrip_optim"] = _compare(saved_o, _tensors(get_optimizer_state_dict(fresh, fopt)))
    rec["control_model_before_load_max_abs_diff"] = before["max_abs_diff"]
    allr = [None] * W
    dist.all_gather_object(allr, rec)
    if r == 0:
        Path(a.out).write_text(json.dumps({"mode": "checks", "per_rank": allr}, indent=1) + "\n")
        for x in allr:
            print(
                f"rank {x['rank']}: backend={x['backend']} device={x['device']} "
                f"({x['device_name']}) allreduce={x['allreduce_scalar_fp64']} "
                f"(expected {x['allreduce_expected']}), vec max err "
                f"{x['allreduce_vec_fp32_max_abs_err']}; roundtrip model "
                f"{x['roundtrip_model']['tensors']} tensors, {x['roundtrip_model']['not_bit_equal']} "
                f"differ, max {x['roundtrip_model']['max_abs_diff']}; optim "
                f"{x['roundtrip_optim']['tensors']} tensors, {x['roundtrip_optim']['not_bit_equal']} "
                f"differ, max {x['roundtrip_optim']['max_abs_diff']}; control before load "
                f"{x['control_model_before_load_max_abs_diff']}",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()


def run_ref(a) -> None:
    _init_pg()
    cfg = _load_cfg(a.config, single=True)
    dist_cfg = _load_cfg(a.config, single=False).parallelism
    dp, ep = dist_cfg.data_parallel, dist_cfg.expert_parallel
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    topo = build_topology(dp_size=1, ep_size=1, tp_size=1, pp_size=1, device_type=device_type)
    model = ToyMoEModel(cfg, topo)
    init = torch.load(a.init, map_location="cpu")
    model.load_state_dict(init, strict=True)
    model = model.to(topo.device)
    if a.fp64:
        model = model.double()
    model = apply_fsdp2(model, topo, mixed_precision_dtype=None)
    opt = _optimizer(model, cfg)
    routes = _route_recorder(model)
    m = cfg.model
    corpus = load_corpus(Path(a.corpus) / "train.bin", m.vocab_size, m.sequence_length)
    held = load_corpus(Path(a.corpus) / "heldout.bin", m.vocab_size, m.sequence_length)
    B, S, V = cfg.training.micro_batch_size, m.sequence_length, m.vocab_size
    order = list(range(dp * ep))
    if a.order == "rev":
        order.reverse()
    fakes = {
        r: SimpleNamespace(dp_rank=r // ep, ep_rank=r % ep, ep_size=ep, device=topo.device)
        for r in order
    }
    losses, t0 = [], time.time()
    for step in range(a.steps):
        lr = _get_lr(step, cfg.training.warmup_steps, a.steps, cfg.training.learning_rate)
        for g in opt.param_groups:
            g["lr"] = lr
        # One micro-batch holding every data rank's rows (in ``order``): the
        # load-balancing fraction f_e is counted over the global micro-batch
        # (DistributedMoELayer._aux_loss_sums), so the reference must see all
        # 2,048 tokens in one forward, not 4 accumulation micro-batches.
        parts = [micro_batch(cfg.training.seed, step, 0, fakes[r], B, S, V, corpus) for r in order]
        batches = [(torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts]))]
        losses.append(train_step(model, opt, topo, batches, cfg))
    ho, ho_tokens = _heldout_ce(model, _heldout_windows(held, S), topo.device, V, B, 0, 1, dp * ep)
    # Router choices per data rank: micro-batch k of each step is data rank order[k].
    per_rank = {r: [] for r in order}
    for rt in routes[: a.steps]:
        for k, chunk in enumerate(rt.chunk(len(order))):
            per_rank[order[k]].append(chunk)
    held_rows = _heldout_windows(held, S).shape[0]
    out = {
        "mode": "ref",
        "order": a.order,
        "fp64": a.fp64,
        "steps": a.steps,
        "init_sha256": _sha(init),
        "loss": losses,
        "heldout_ce": ho,
        "heldout_tokens": ho_tokens,
        "heldout_note": f"all {held_rows} windows trimmed to a multiple of the batch",
        "seconds": time.time() - t0,
        "env": _env(),
    }
    Path(a.out).write_text(json.dumps(out) + "\n")
    torch.save(per_rank, a.out + ".routes.pt")
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
def _absdiff(x: list, y: list) -> list:
    return [abs(p - q) for p, q in zip(x, y, strict=True)]


def _flips(a_path: str, r_path: str) -> list:
    """Per step: tokens (over all data ranks) whose first-layer top-k set differs."""
    ra, rr = torch.load(a_path + ".routes.pt"), torch.load(r_path + ".routes.pt")
    steps = min(len(v) for v in rr.values())
    out = []
    for s in range(steps):
        n = 0
        for r in rr:
            n += int((ra[r][s] != rr[r][s]).any(dim=-1).sum())
        out.append(n)
    return out


def verdict(a) -> dict:
    A, R, R2, C = (json.loads(Path(p).read_text()) for p in (a.dist, a.ref, a.ref_rev, a.control))
    man = A["corpus_manifest"]
    res = {"inputs": {"dist": a.dist, "ref": a.ref, "ref_rev": a.ref_rev, "control": a.control}}
    same_init = len({A["init_sha256"], R["init_sha256"], R2["init_sha256"], C["init_sha256"]}) == 1
    d = _absdiff(A["loss"], R["loss"])
    dc = _absdiff(R["loss"], R2["loss"])
    dk = _absdiff(C["loss"], R["loss"])
    p1 = max(d[:P1_STEPS])
    med_bound = max(P2_MEDIAN_FLOOR, P2_CONTROL_FACTOR * statistics.median(dc))
    max_bound = max(P2_MAX_FLOOR, P2_CONTROL_FACTOR * max(dc))
    res["parity"] = {
        "same_init": same_init,
        "P1_max_abs_steps_0_9": p1,
        "P1_bound": P1_MAX_ABS,
        "P1_pass": p1 <= P1_MAX_ABS,
        "P2_median_abs": statistics.median(d),
        "P2_median_bound": med_bound,
        "P2_max_abs": max(d),
        "P2_max_bound": max_bound,
        "control_median_abs": statistics.median(dc),
        "control_max_abs": max(dc),
        "P2_pass": statistics.median(d) <= med_bound and max(d) <= max_bound,
        "route_flips_per_step": _flips(a.dist, a.ref),
    }
    pk = max(dk[:P1_STEPS])
    res["broken_control"] = {
        "expert_scale": C["expert_scale"],
        "max_abs_steps_0_9": pk,
        "fails_P1": pk > P1_MAX_ABS,
        "fails_P1_clearly": pk >= CONTROL_CLEAR_FACTOR * P1_MAX_ABS,
        "median_abs_all": statistics.median(dk),
        "max_abs_all": max(dk),
        # Control-sizing ladder (prereg): >= 10 x P1, and >= 10 x each P2 bound.
        "clears_P2_bounds_10x": statistics.median(dk) >= CONTROL_CLEAR_FACTOR * med_bound
        and max(dk) >= CONTROL_CLEAR_FACTOR * max_bound,
    }
    res["broken_control"]["qualifies_for_ladder"] = (
        res["broken_control"]["fails_P1_clearly"] and res["broken_control"]["clears_P2_bounds_10x"]
    )
    c1 = statistics.mean(A["loss"][-C1_LAST:])
    res["convergence"] = {
        "loss_step0": A["loss"][0],
        "C1_mean_last_20": c1,
        "C1_bound": man["train_unigram_entropy_nats"],
        "C1_pass": c1 < man["train_unigram_entropy_nats"],
        "C2_heldout_ce": A["heldout_ce"],
        "C2_bound": man["heldout_unigram_ce_nats"],
        "C2_pass": A["heldout_ce"] < man["heldout_unigram_ce_nats"],
        "ref_heldout_ce": R["heldout_ce"],
    }
    if a.ref64:
        R64 = json.loads(Path(a.ref64).read_text())
        d64 = _absdiff(A["loss"], R64["loss"])
        res["informational_fp64"] = {"median_abs": statistics.median(d64), "max_abs": max(d64)}
    valid = same_init and res["broken_control"]["fails_P1"]
    p = res["parity"]
    if not valid:
        reading = "invalid: " + (
            "inits differ" if not same_init else "broken control did not fail P1"
        )
    elif p["P1_pass"] and p["P2_pass"]:
        reading = "parity within the pre-registered tolerances"
    elif p["P1_pass"]:
        reading = "divergence observed, cause not identified"
    else:
        reading = "parity failure"
    res["reading"] = reading
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("dist", "ref"):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        s.add_argument("--corpus", required=True, help="directory from build_corpus.py")
        s.add_argument("--steps", type=int, required=True)
        s.add_argument("--out", required=True)
    sub.choices["dist"].add_argument("--init-out", default=None)
    sub.choices["dist"].add_argument("--expert-scale", type=float, default=1.0)
    sub.choices["ref"].add_argument("--init", required=True)
    sub.choices["ref"].add_argument("--order", choices=("fwd", "rev"), default="fwd")
    sub.choices["ref"].add_argument("--fp64", action="store_true")
    c = sub.add_parser("checks")
    c.add_argument("--config", required=True)
    c.add_argument("--corpus", required=True)
    c.add_argument("--ckpt-dir", required=True)
    c.add_argument("--out", required=True)
    v = sub.add_parser("verdict")
    for k in ("--dist", "--ref", "--ref-rev", "--control", "--out"):
        v.add_argument(k, required=True)
    v.add_argument("--ref64", default=None)
    a = ap.parse_args()
    if a.mode == "dist":
        run_dist(a)
    elif a.mode == "ref":
        run_ref(a)
    elif a.mode == "checks":
        run_checks(a)
    else:
        res = verdict(a)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
        print(
            json.dumps(
                {k: v for k, v in res.items() if k != "parity"}
                | {
                    "parity": {
                        k: v for k, v in res["parity"].items() if k != "route_flips_per_step"
                    }
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
