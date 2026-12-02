"""Router backend selection: eager by default on CUDA, Triton opt-in, strict
mode, and the recorded path. CPU-runnable; CUDA tensors are stood in for by
objects with ``is_cuda`` and ``shape``, since the selection reads only those."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pkg.kernels.moe_router as mr  # noqa: E402

pytestmark = pytest.mark.cpu


def _fake_cuda(n, h, e):
    return SimpleNamespace(is_cuda=True, shape=(n, h)), SimpleNamespace(is_cuda=True, shape=(h, e))


def test_default_backend_is_eager():
    assert mr.ROUTER_BACKEND == "eager"


def test_cpu_tensors_always_use_the_reference_path():
    t, g = torch.randn(32, 32), torch.randn(32, 32)
    for backend in mr.ROUTER_BACKENDS:
        assert mr.router_path(t, g, backend=backend) == "reference"


def test_cuda_path_selection():
    t, g = _fake_cuda(64, 64, 32)
    assert mr.router_path(t, g, backend="eager") == "eager"
    assert mr.router_path(t, g, force_reference=True, backend="eager") == "reference"
    expected = "triton" if mr.TRITON_AVAILABLE else "reference"
    assert mr.router_path(t, g, backend="triton", strict=False) == expected


def test_strict_raises_when_triton_cannot_run():
    t, g = _fake_cuda(4, 4, 4)  # below MIN_TRITON_DIM
    assert mr.router_path(t, g, backend="triton", strict=False) == "reference"
    with pytest.raises(RuntimeError, match="strict mode"):
        mr.router_path(t, g, backend="triton", strict=True)


def test_unknown_backend_rejected():
    t, g = torch.randn(4, 4), torch.randn(4, 4)
    with pytest.raises(ValueError):
        mr.router_path(t, g, backend="cuda")


@pytest.mark.parametrize("k", [1, 2, 4])
def test_eager_route_matches_reference_forward_and_backward(k):
    torch.manual_seed(k)
    n, h, e = 48, 32, 16
    x = torch.randn(n, h, dtype=torch.float32)
    g = torch.randn(h, e, dtype=torch.float32) / h**0.5
    cot = torch.randn(n, k)

    xe, ge = x.clone().requires_grad_(), g.clone().requires_grad_()
    idx_e, w_e = mr._eager_route(xe, ge, k)
    (w_e * cot).sum().backward()

    xr, gr = x.clone().requires_grad_(), g.clone().requires_grad_()
    idx_r, w_r = mr.moe_topk_route(xr, gr, k, force_reference=True)
    (w_r * cot).sum().backward()

    assert torch.equal(idx_e, idx_r)
    torch.testing.assert_close(w_e, w_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xe.grad, xr.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ge.grad, gr.grad, atol=1e-5, rtol=1e-4)


def test_kernel_exception_raises_in_strict_mode_and_falls_back_otherwise(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("simulated kernel failure")

    monkeypatch.setattr(mr, "_should_use_triton", lambda *a, **k: True)
    monkeypatch.setattr(mr, "_triton_forward", boom, raising=False)
    x, g = torch.randn(32, 32), torch.randn(32, 16)

    monkeypatch.setattr(mr, "ROUTER_STRICT", True)
    with pytest.raises(RuntimeError, match="simulated kernel failure"):
        mr.MoERouterFunction.apply(x, g, 2, False)

    monkeypatch.setattr(mr, "ROUTER_STRICT", False)
    report = {}
    mr.MoERouterFunction.apply(x, g, 2, False, report)
    assert report["used_triton"] is False


def test_router_profile_records_the_path():
    router = mr.MoERouter(32, 16, top_k=2)
    router(torch.randn(8, 32))
    assert router.last_profile.router_path == "reference"
