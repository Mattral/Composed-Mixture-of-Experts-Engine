"""``train.py`` refuses the precisions it cannot train correctly yet.

With ``model.dtype`` set to ``bfloat16`` or ``float16``, the model is built in
that dtype, so weights, gradients and AdamW state are all stored in it (no
float32 master weights). With data parallelism above 1, FSDP2 also stops at
the first forward pass. Until float32 master weights exist, ``train.py``
stops before it builds the process group and says why, and every shipped
config uses float32.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pkg.utils.config import MoEConfig  # noqa: E402
from train import unsupported_dtype_reason  # noqa: E402

pytestmark = pytest.mark.cpu

CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def test_float32_is_accepted():
    assert unsupported_dtype_reason("float32") is None


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_half_precision_is_refused_with_reason(dtype):
    reason = unsupported_dtype_reason(dtype)
    assert reason is not None
    assert dtype in reason
    assert "model.dtype: float32" in reason


def test_default_dtype_is_trainable():
    assert unsupported_dtype_reason(MoEConfig().model.dtype) is None


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_every_shipped_config_is_trainable(path):
    assert unsupported_dtype_reason(MoEConfig.from_yaml(path).model.dtype) is None


def test_there_are_shipped_configs():
    assert len(CONFIGS) >= 4


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Known limit: with model.dtype=bfloat16 the model is built in bf16, so "
        "the weights the optimizer updates are bf16, not float32 master "
        "weights. The fix must turn this test into a pass."
    ),
)
def test_bf16_config_keeps_float32_master_weights():
    from pkg.distributed.mesh import build_topology
    from pkg.models.moe import build_model

    cfg = MoEConfig.from_dict(
        {
            "model": {
                "hidden_dim": 16,
                "num_layers": 1,
                "num_experts": 2,
                "top_k": 1,
                "ffn_dim": 32,
                "vocab_size": 32,
                "sequence_length": 4,
                "dtype": "bfloat16",
            },
            "parallelism": {
                "data_parallel": 1,
                "expert_parallel": 1,
                "tensor_parallel": 1,
                "pipeline_parallel": 1,
            },
        }
    )
    topo = build_topology(dp_size=1, ep_size=1, tp_size=1, device_type="cpu")
    model = build_model(cfg, topo)
    stored = {name: p.dtype for name, p in model.named_parameters()}
    assert all(d == torch.float32 for d in stored.values()), stored
