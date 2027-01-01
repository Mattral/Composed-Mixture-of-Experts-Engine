"""Training precision: float32, or bf16 compute on float32 master weights.

With ``model.dtype: bfloat16`` the parameters, their gradients and the AdamW
state stay float32; ``train_step`` runs the forward pass under
``torch.autocast(dtype=torch.bfloat16)``, and routing runs in float32.
``float16`` is refused (it would need loss scaling). Single process, CPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pkg.distributed.mesh import build_topology  # noqa: E402
from pkg.models.moe import build_model, compute_dtype  # noqa: E402
from pkg.utils.config import MoEConfig  # noqa: E402
from train import micro_batch, train_step, unsupported_dtype_reason  # noqa: E402

pytestmark = pytest.mark.cpu

CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def _tiny(dtype: str) -> MoEConfig:
    return MoEConfig.from_dict(
        {
            "model": {
                "hidden_dim": 16,
                "num_layers": 2,
                "num_experts": 4,
                "top_k": 2,
                "ffn_dim": 32,
                "vocab_size": 32,
                "sequence_length": 8,
                "dtype": dtype,
            },
            "parallelism": {
                "data_parallel": 1,
                "expert_parallel": 1,
                "tensor_parallel": 1,
                "pipeline_parallel": 1,
            },
        }
    )


def _topo():
    return build_topology(dp_size=1, ep_size=1, tp_size=1, device_type="cpu")


# ---------------------------------------------------------------------------
# What train.py accepts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_float32_and_bfloat16_are_accepted(dtype):
    assert unsupported_dtype_reason(dtype) is None


def test_float16_is_refused_with_reason():
    reason = unsupported_dtype_reason("float16")
    assert reason is not None
    assert "loss scaling" in reason
    assert "model.dtype: bfloat16 or float32" in reason


def test_compute_dtype():
    assert compute_dtype(_tiny("float32")) is None
    assert compute_dtype(_tiny("bfloat16")) is torch.bfloat16
    with pytest.raises(ValueError):
        compute_dtype(_tiny("float16"))


def test_default_dtype_is_trainable():
    assert unsupported_dtype_reason(MoEConfig().model.dtype) is None


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_every_shipped_config_is_trainable(path):
    assert unsupported_dtype_reason(MoEConfig.from_yaml(path).model.dtype) is None


def test_there_are_shipped_configs():
    assert len(CONFIGS) >= 4


# ---------------------------------------------------------------------------
# bf16: float32 master weights, bf16 compute
# ---------------------------------------------------------------------------


def _one_step(dtype: str):
    """One train_step with AdamW; returns the model, the optimizer and the
    dtypes seen at an expert's and the LM head's outputs in the forward."""
    cfg = _tiny(dtype)
    topo = _topo()
    torch.manual_seed(0)
    model = build_model(cfg, topo)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    seen = {}
    hooks = [
        model.blocks[0]
        .moe.experts[0]
        .w_up.register_forward_hook(lambda m, i, o: seen.__setitem__("expert", o.dtype)),
        model.lm_head.register_forward_hook(lambda m, i, o: seen.__setitem__("lm_head", o.dtype)),
    ]
    m = cfg.model
    batches = [micro_batch(3, 0, a, topo, 4, m.sequence_length, m.vocab_size) for a in range(2)]
    loss = train_step(model, opt, topo, batches, cfg)
    for h in hooks:
        h.remove()
    return model, opt, seen, loss


def test_bf16_config_keeps_float32_master_weights():
    model, opt, _, loss = _one_step("bfloat16")
    assert math.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.dtype == torch.float32, name
        assert p.grad is not None and p.grad.dtype == torch.float32, name
        state = opt.state[p]
        assert state["exp_avg"].dtype == torch.float32, name
        assert state["exp_avg_sq"].dtype == torch.float32, name


def test_bf16_config_computes_in_bf16():
    _, _, seen, _ = _one_step("bfloat16")
    assert seen == {"expert": torch.bfloat16, "lm_head": torch.bfloat16}


def test_float32_config_computes_in_float32():
    _, _, seen, _ = _one_step("float32")
    assert seen == {"expert": torch.float32, "lm_head": torch.float32}


def _grads_after_one_step(dtype: str):
    """One train_step (aux losses at their default weights, clipping on) from
    the same initial weights and batches; returns the loss and the gradients."""
    cfg = _tiny(dtype)
    topo = _topo()
    torch.manual_seed(0)
    model = build_model(cfg, topo)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    m = cfg.model
    batches = [micro_batch(3, 0, a, topo, 4, m.sequence_length, m.vocab_size) for a in range(2)]
    loss = train_step(model, opt, topo, batches, cfg)
    return loss, {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def test_bf16_step_matches_float32_step():
    """The real model and train_step: bf16 gradients within 3e-2 relative L2
    error of the float32 gradients, and the losses within 1e-2 (bf16 unit
    roundoff 2**-8 ~ 3.9e-3; a wrong scaling would give errors near 1)."""
    loss32, g32 = _grads_after_one_step("float32")
    loss16, g16 = _grads_after_one_step("bfloat16")
    assert abs(loss16 - loss32) <= 1e-2 * abs(loss32), (loss16, loss32)
    rel = {n: float((g16[n] - g32[n]).norm() / g32[n].norm()) for n in g32 if g32[n].norm() > 0}
    assert rel, "no gradients compared"
    worst = max(rel, key=rel.get)
    assert rel[worst] <= 3e-2, (worst, rel[worst])
    assert max(rel.values()) > 0.0  # bf16 really changed the numbers


def test_small_update_survives_in_float32_but_not_in_bf16():
    """Why master weights matter: near 1.0, bf16 numbers are about 0.008
    apart, so adding 1e-4 gives back the same bf16 number. The float32
    master weight keeps the update."""
    w32 = torch.ones(4)
    w16 = torch.ones(4, dtype=torch.bfloat16)
    w32 += 1e-4
    w16 += 1e-4
    assert torch.all(w32 > 1.0)
    assert torch.all(w16 == 1.0)
