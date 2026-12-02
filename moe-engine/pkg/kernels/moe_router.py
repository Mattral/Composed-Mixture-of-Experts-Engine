"""
pkg/kernels/moe_router.py
=========================

Hardware-aware Top-K Mixture-of-Experts router.

This module implements the sparse gating/dispatching kernel at the heart of
every modern MoE block (Switch-Transformer, GShard, Mixtral, DeepSeek-MoE).
It is written in two interlocking layers:

1.  **Triton JIT kernel** (`_router_fwd_kernel`, `_router_bwd_kernel`) —
    executed when a CUDA-capable GPU and a working Triton install are
    available. The kernel fuses:

        gemm( tokens [N, H], gate_w [H, E] )  ->  logits [N, E]
        softmax_along_E( logits )             ->  probs  [N, E]
        top_k( probs, k=K )                   ->  idx    [N, K], w [N, K]
        renormalize( w )                      ->  combine weights

    in a *single* pass over the gating dimension. SRAM occupancy is bounded
    by `BLOCK_E * BLOCK_N` floats; we choose `(BLOCK_N=64, BLOCK_E=64)` to
    keep working-set under 32 KiB, fitting comfortably in Ampere/Hopper L1.
    Global loads of `tokens` and `gate_w` are coalesced on the contiguous (H)
    dimension. Top-K is implemented as in-SRAM selection-sort over K elements
    (K is small, typically 1–4), eliminating shared-memory bank pressure that
    a full sort would create.

2.  **PyTorch double-precision reference** (`_reference_route_fp64`) — used
    by the autograd backward and by the test-suite as the numerical ground
    truth (`atol = rtol = 1e-5`).

Both paths are wrapped behind a `torch.autograd.Function`
(`MoERouterAutograd`) so the entire router is a drop-in differentiable
module respecting PyTorch's autograd graph and AMP semantics.

Token Conservation Invariant
----------------------------
    sum(dispatch_cnt) == N * K        (asserted every forward pass)
    idx values in [0, E)              (no -1 / NaN entries)

v0.3.2 fix
----------
Both Triton kernels previously declared ``K`` as a plain runtime int32
argument while using it as the loop bound in ``tl.static_range(0, K)``.
``static_range`` requires a compile-time constant; passing a runtime value
raised ``AssertionError('int32[] used as tl.static_range end value is not
a constexpr')`` on every GPU invocation. This was never caught by CI because
every test runs on the CPU fp64 reference path — ``_triton_forward`` is only
reachable when ``TRITON_AVAILABLE and tokens.is_cuda``, which is false on
CI runners. ``K`` is now declared ``K: tl.constexpr`` in both kernel
signatures, and all three call sites pass it as the keyword ``K=k``
(consistent with ``BLOCK_N``/``BLOCK_H``/``BLOCK_E``). A practical
consequence: Triton recompiles a specialised kernel per distinct ``k``
value, the same way it already does per ``BLOCK_E``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# --------------------------------------------------------------------------
# Optional Triton import.  The repo MUST work in CPU-only environments so
# tests can run anywhere; the JIT kernel is only loaded when CUDA + Triton
# are both available.
# --------------------------------------------------------------------------
try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - import-time guard
    triton = None  # type: ignore
    tl = None  # type: ignore
    TRITON_AVAILABLE = False


# ==========================================================================
# Telemetry record returned from each router invocation.
# ==========================================================================
@dataclass
class RouterProfile:
    sram_bytes_per_block: int
    achieved_bandwidth_gbps: float
    kernel_ms: float
    used_triton: bool
    tokens_per_expert_mean: float
    tokens_per_expert_std: float
    # v0.2 additions — routing quality metrics
    expert_load_imbalance: float  # max_load / mean_load; 1.0 = perfect
    router_z_loss: float  # auxiliary z-loss magnitude (log-sum-exp)
    # Path that computed this forward: "triton", "eager" or "reference".
    router_path: str = "reference"


# ==========================================================================
# Triton kernel – forward pass.
# ==========================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _router_fwd_kernel(
        tokens_ptr,
        gate_w_ptr,
        topk_idx_ptr,
        topk_w_ptr,
        logits_ptr,
        stride_tn,
        stride_th,
        stride_gh,
        stride_ge,
        stride_in,
        stride_ik,
        stride_wn,
        stride_wk,
        stride_ln,
        stride_le,
        N,
        H,
        E,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Fused router: tokens @ gate_w -> softmax -> top_k -> renorm weights."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E

        acc = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
        for h_start in range(0, H, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H
            tok_tile = tl.load(
                tokens_ptr + offs_n[:, None] * stride_tn + offs_h[None, :] * stride_th,
                mask=mask_n[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            gate_tile = tl.load(
                gate_w_ptr + offs_h[:, None] * stride_gh + offs_e[None, :] * stride_ge,
                mask=mask_h[:, None] & mask_e[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(tok_tile, gate_tile, allow_tf32=False)

        logits = tl.where(mask_e[None, :], acc, float("-inf"))
        tl.store(
            logits_ptr + offs_n[:, None] * stride_ln + offs_e[None, :] * stride_le,
            logits,
            mask=mask_n[:, None] & mask_e[None, :],
        )

        row_max = tl.max(logits, axis=1)
        shifted = logits - row_max[:, None]
        exp_l = tl.exp(shifted)
        denom = tl.sum(exp_l, axis=1)
        probs = exp_l / denom[:, None]

        topk_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in tl.static_range(0, K):
            kth_idx = tl.argmax(probs, axis=1).to(tl.int32)
            kth_val = tl.max(probs, axis=1)
            tl.store(topk_idx_ptr + offs_n * stride_in + k * stride_ik, kth_idx, mask=mask_n)
            tl.store(topk_w_ptr + offs_n * stride_wn + k * stride_wk, kth_val, mask=mask_n)
            topk_sum += kth_val
            kth_mask = tl.arange(0, BLOCK_E)[None, :] == kth_idx[:, None]
            probs = tl.where(kth_mask, 0.0, probs)

        inv = 1.0 / tl.where(topk_sum > 0.0, topk_sum, 1.0)
        for k in tl.static_range(0, K):
            w = tl.load(topk_w_ptr + offs_n * stride_wn + k * stride_wk, mask=mask_n, other=0.0)
            tl.store(topk_w_ptr + offs_n * stride_wn + k * stride_wk, w * inv, mask=mask_n)

    @triton.jit
    def _router_bwd_kernel(
        grad_w_ptr,
        topk_idx_ptr,
        logits_ptr,
        grad_logits_ptr,
        stride_gn,
        stride_gk,
        stride_in,
        stride_ik,
        stride_ln,
        stride_le,
        stride_dn,
        stride_de,
        N,
        E,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Backward through softmax -> top_k -> renorm.

        Propagates grad_w -> grad_v -> grad_p -> grad_l via the analytical
        softmax Jacobian:  grad_l_i = p_i * (grad_p_i - dot(grad_p, p))
        """
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E

        logits = tl.load(
            logits_ptr + offs_n[:, None] * stride_ln + offs_e[None, :] * stride_le,
            mask=mask_n[:, None] & mask_e[None, :],
            other=float("-inf"),
        )
        row_max = tl.max(logits, axis=1)
        exp_l = tl.exp(logits - row_max[:, None])
        denom = tl.sum(exp_l, axis=1)
        probs = exp_l / denom[:, None]
        probs = tl.where(mask_e[None, :], probs, 0.0)

        S = tl.zeros((BLOCK_N,), dtype=tl.float32)
        gwv = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in tl.static_range(0, K):
            idx_k = tl.load(
                topk_idx_ptr + offs_n * stride_in + k * stride_ik, mask=mask_n, other=0
            ).to(tl.int32)
            gw_k = tl.load(grad_w_ptr + offs_n * stride_gn + k * stride_gk, mask=mask_n, other=0.0)
            onehot = (tl.arange(0, BLOCK_E)[None, :] == idx_k[:, None]).to(tl.float32)
            v_k = tl.sum(probs * onehot, axis=1)
            S += v_k
            gwv += gw_k * v_k

        inv_S = 1.0 / tl.where(S > 0.0, S, 1.0)
        inv_S2 = inv_S * inv_S

        grad_p = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
        for k in tl.static_range(0, K):
            idx_k = tl.load(
                topk_idx_ptr + offs_n * stride_in + k * stride_ik, mask=mask_n, other=0
            ).to(tl.int32)
            gw_k = tl.load(grad_w_ptr + offs_n * stride_gn + k * stride_gk, mask=mask_n, other=0.0)
            grad_v_k = gw_k * inv_S - gwv * inv_S2
            onehot = (tl.arange(0, BLOCK_E)[None, :] == idx_k[:, None]).to(tl.float32)
            grad_p += onehot * grad_v_k[:, None]

        dot = tl.sum(grad_p * probs, axis=1)
        grad_l = probs * (grad_p - dot[:, None])
        tl.store(
            grad_logits_ptr + offs_n[:, None] * stride_dn + offs_e[None, :] * stride_de,
            grad_l,
            mask=mask_n[:, None] & mask_e[None, :],
        )


# ==========================================================================
# Reference (double-precision) implementation
# ==========================================================================
def _reference_route_fp64(
    tokens: torch.Tensor,
    gate_w: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch fp64 reference.  Returns (topk_idx, topk_w, logits).

    ADR-005 Fix 2 / ADR-006: explicitly coerce ``gate_w`` onto ``tokens``'s
    device before computing logits. This path is unreachable-by-construction
    on CPU-only runs (everything is already on the same device), but becomes
    live on CUDA whenever the reference path is taken instead of Triton --
    which, after the ``MIN_TRITON_DIM`` guard (Fix 1), now includes every
    undersized-config forward pass on every GPU generation, not just
    ``force_reference=True`` calls. Without this coercion, a caller whose
    ``tokens`` and ``gate_w`` happen to live on different devices hits a
    device-mismatch ``RuntimeError`` here rather than a silent fallback.
    """
    orig_dtype = tokens.dtype
    t64 = tokens.to(torch.float64)
    g64 = gate_w.to(device=tokens.device, dtype=torch.float64)
    logits = t64 @ g64
    probs = torch.softmax(logits, dim=-1)
    topk_vals, topk_idx = torch.topk(probs, k=k, dim=-1, largest=True)
    denom = topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    topk_w = topk_vals / denom
    return topk_idx.to(torch.long), topk_w.to(orig_dtype), logits.to(orig_dtype)


def _reference_backward_fp64(
    logits: torch.Tensor,
    topk_idx: torch.Tensor,
    grad_w: torch.Tensor,
    k: int,
    E: int,
) -> torch.Tensor:
    """Analytical backward — used both for CPU path and as test oracle."""
    l64 = logits.to(torch.float64)
    probs = torch.softmax(l64, dim=-1)
    v = probs.gather(1, topk_idx)
    S = v.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    gw = grad_w.to(torch.float64)
    gwv = (gw * v).sum(dim=-1, keepdim=True)
    grad_v = gw / S - gwv / (S * S)
    grad_p = torch.zeros_like(probs).scatter_add_(1, topk_idx, grad_v)
    dot = (grad_p * probs).sum(dim=-1, keepdim=True)
    return probs * (grad_p - dot)


# ==========================================================================
# Triton forward helper
# ==========================================================================
def _triton_forward(
    tokens: torch.Tensor,
    gate_w: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, float]:  # pragma: no cover
    N, H = tokens.shape
    E = gate_w.shape[1]
    BLOCK_N = 64
    BLOCK_H = 64
    BLOCK_E = _next_pow2(E)

    topk_idx = torch.empty((N, k), dtype=torch.int32, device=tokens.device)
    topk_w = torch.empty((N, k), dtype=torch.float32, device=tokens.device)
    logits = torch.empty((N, E), dtype=torch.float32, device=tokens.device)
    grid = ((N + BLOCK_N - 1) // BLOCK_N,)

    if tokens.is_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _router_fwd_kernel[grid](
            tokens.contiguous(),
            gate_w.contiguous(),
            topk_idx,
            topk_w,
            logits,
            tokens.stride(0),
            tokens.stride(1),
            gate_w.stride(0),
            gate_w.stride(1),
            topk_idx.stride(0),
            topk_idx.stride(1),
            topk_w.stride(0),
            topk_w.stride(1),
            logits.stride(0),
            logits.stride(1),
            N,
            H,
            E,
            K=k,
            BLOCK_N=BLOCK_N,
            BLOCK_H=BLOCK_H,
            BLOCK_E=BLOCK_E,
        )
        end.record()
        end.synchronize()
        kernel_ms = max(end.elapsed_time(start), 0.0)
    else:
        _router_fwd_kernel[grid](
            tokens.contiguous(),
            gate_w.contiguous(),
            topk_idx,
            topk_w,
            logits,
            tokens.stride(0),
            tokens.stride(1),
            gate_w.stride(0),
            gate_w.stride(1),
            topk_idx.stride(0),
            topk_idx.stride(1),
            topk_w.stride(0),
            topk_w.stride(1),
            logits.stride(0),
            logits.stride(1),
            N,
            H,
            E,
            K=k,
            BLOCK_N=BLOCK_N,
            BLOCK_H=BLOCK_H,
            BLOCK_E=BLOCK_E,
        )
        kernel_ms = 0.0

    dtype_size = tokens.element_size()
    bytes_moved = (
        tokens.numel() * dtype_size
        + gate_w.numel() * dtype_size
        + logits.numel() * 4
        + topk_idx.numel() * 4
        + topk_w.numel() * 4
    )
    achieved_bw = (bytes_moved / 1e9) / max(kernel_ms / 1e3, 1e-9)
    sram_bytes = BLOCK_N * BLOCK_E * dtype_size * 3
    return (
        topk_idx.to(torch.long),
        topk_w.to(tokens.dtype),
        logits.to(tokens.dtype),
        kernel_ms,
        sram_bytes,
        achieved_bw,
    )


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


# Minimum tensor-core tile dimension for the Triton path. Below this, the
# fp64 reference path is used instead of Triton, regardless of GPU
# generation. This is an intentional, documented part of the kernel's
# contract (see ADR-005) -- not an accidental crash-avoidance patch. It was
# first needed on real GPU hardware (small `E` in configs/smoke.yaml, e.g.
# E=4, is well under this threshold): on Ampere (A100, sm_80) `tl.dot`'s
# tensor-core `mma` path enforces this minimum strictly, where on Turing
# (T4, sm_75) undersized configs happened not to be exercised in earlier
# validation. Toy/smoke configs below this threshold now deterministically
# and silently use the reference path -- "silently" in the sense of no
# crash, NOT in the sense of misreported telemetry: see
# ``_should_use_triton`` below, which is the single source of truth both
# the autograd Function and the profiling code read from, specifically so
# ``RouterProfile.used_triton`` can never drift out of sync with what
# actually ran.
MIN_TRITON_DIM = 16

# --------------------------------------------------------------------------
# Router backend on CUDA. "eager" (default): plain fp32 PyTorch ops,
# differentiated by autograd; measured faster than the Triton kernel on T4,
# A100 and H100 (RESULTS.md). "triton": this module's kernel, opt-in. CPU
# tensors always use the fp64 reference path, whatever the backend.
# Strict mode: when Triton is requested but cannot run (not importable,
# dimensions below MIN_TRITON_DIM, or the kernel raises), raise instead of
# falling back to the reference path.
# --------------------------------------------------------------------------
ROUTER_BACKENDS = ("eager", "triton")
ROUTER_BACKEND = os.environ.get("MOE_ROUTER_BACKEND", "eager")
ROUTER_STRICT = os.environ.get("MOE_ROUTER_STRICT", "0") == "1"


def router_path(
    tokens: torch.Tensor,
    gate_w: torch.Tensor,
    force_reference: bool = False,
    backend: Optional[str] = None,
    strict: Optional[bool] = None,
) -> str:
    """Which path a forward takes: ``"reference"``, ``"eager"`` or ``"triton"``."""
    backend = backend or ROUTER_BACKEND
    if backend not in ROUTER_BACKENDS:
        raise ValueError(f"router backend must be one of {ROUTER_BACKENDS}, got {backend!r}")
    strict = ROUTER_STRICT if strict is None else strict
    if force_reference or not tokens.is_cuda:
        return "reference"
    if backend == "eager":
        return "eager"
    if _should_use_triton(tokens, gate_w, False):
        return "triton"
    if strict:
        raise RuntimeError(
            "router backend 'triton' requested in strict mode but the kernel cannot run "
            f"(Triton importable: {TRITON_AVAILABLE}, tokens {tuple(tokens.shape)}, "
            f"gate_w {tuple(gate_w.shape)}, minimum dimension {MIN_TRITON_DIM})"
        )
    return "reference"


def _eager_route(
    tokens: torch.Tensor, gate_w: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp32 PyTorch routing (matmul, softmax, top-k, renormalise); autograd
    gives the backward. Weights are returned in ``tokens``'s dtype."""
    probs = torch.softmax(tokens.float() @ gate_w.float(), dim=-1)
    vals, idx = torch.topk(probs, k=k, dim=-1)
    w = vals / vals.sum(dim=-1, keepdim=True)
    return idx.to(torch.long), w.to(tokens.dtype)


def _should_use_triton(
    tokens: torch.Tensor,
    gate_w: torch.Tensor,
    force_reference: bool,
) -> bool:
    """Single source of truth for "will the Triton kernel path run".

    Used by both ``MoERouterFunction.forward`` (to decide which path to
    execute) and ``MoERouter.forward`` (to report ``used_triton`` in
    ``RouterProfile`` telemetry). Keeping this in one place is deliberate:
    a previous version of this file computed an equivalent-looking but
    incomplete condition separately in each location, and the profiling
    copy did not account for ``force_reference`` or the ``MIN_TRITON_DIM``
    guard. That meant ``used_triton=True`` could be reported even when the
    fp64 reference path had actually run -- silently incorrect telemetry,
    not a crash, and therefore easy to miss. See ``docs/adr/`` for the full
    writeup of why a status flag that can silently misreport ground truth
    is treated as a correctness bug in this codebase, not a cosmetic one.

    Returns
    -------
    bool
        True only if the Triton kernel is expected to be dispatched:
        Triton is importable, both tensors are on CUDA, the caller has not
        forced the reference path, and every routing dimension meets the
        tensor-core minimum tile size.
    """
    N, H = tokens.shape
    _, E = gate_w.shape
    return (
        (not force_reference)
        and TRITON_AVAILABLE
        and tokens.is_cuda
        and gate_w.is_cuda
        and N >= MIN_TRITON_DIM
        and H >= MIN_TRITON_DIM
        and E >= MIN_TRITON_DIM
    )


# ==========================================================================
# Autograd Function
# ==========================================================================
class MoERouterFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, gate_w, k, force_reference=False, report=None):
        assert tokens.dim() == 2
        assert gate_w.dim() == 2

        N, H = tokens.shape
        H2, E = gate_w.shape
        assert H == H2
        assert 1 <= k <= E

        use_triton = _should_use_triton(tokens, gate_w, force_reference)

        if use_triton:
            try:
                topk_idx, topk_w, logits, kernel_ms, sram_bytes, achieved_bw = _triton_forward(
                    tokens, gate_w, k
                )
            except Exception as e:
                if ROUTER_STRICT:
                    raise
                print(f"Triton failed: {e}")
                print("Falling back to reference router.")
                use_triton = False

        if not use_triton:
            topk_idx, topk_w, logits = _reference_route_fp64(tokens, gate_w, k)
            kernel_ms = 0.0
            sram_bytes = 0
            achieved_bw = 0.0

        ctx.save_for_backward(tokens, gate_w, logits, topk_idx, topk_w)
        ctx.k = k
        ctx.use_triton = use_triton

        # Non-differentiable side channel: lets MoERouter.forward's profiling
        # code report the *actual* outcome (including a try/except fallback
        # from an exception mid-compilation), not just the pre-flight
        # eligibility check, and reuse the real profiling numbers from this
        # single Triton launch instead of launching the kernel a second time
        # purely to re-derive them. `report` is a plain dict, not a tensor,
        # so it does not participate in autograd and is safe to mutate here.
        if report is not None:
            report["used_triton"] = use_triton
            report["kernel_ms"] = kernel_ms
            report["sram_bytes"] = sram_bytes
            report["achieved_bw"] = achieved_bw

        return topk_idx, topk_w

    @staticmethod
    def backward(ctx, grad_idx, grad_w):
        tokens, gate_w, logits, topk_idx, topk_w = ctx.saved_tensors
        k = ctx.k
        N, H = tokens.shape
        E = gate_w.shape[1]

        if ctx.use_triton:  # pragma: no cover
            grad_logits = torch.empty_like(logits, dtype=torch.float32)
            BLOCK_N = 64
            BLOCK_E = _next_pow2(E)
            grid = ((N + BLOCK_N - 1) // BLOCK_N,)
            _router_bwd_kernel[grid](
                grad_w.contiguous().to(torch.float32),
                topk_idx.contiguous().to(torch.int32),
                logits.contiguous().to(torch.float32),
                grad_logits,
                grad_w.stride(0),
                grad_w.stride(1),
                topk_idx.stride(0),
                topk_idx.stride(1),
                logits.stride(0),
                logits.stride(1),
                grad_logits.stride(0),
                grad_logits.stride(1),
                N,
                E,
                K=k,
                BLOCK_N=BLOCK_N,
                BLOCK_E=BLOCK_E,
            )
            grad_logits = grad_logits.to(tokens.dtype)
        else:
            grad_logits = _reference_backward_fp64(
                logits.detach(),
                topk_idx,
                grad_w,
                k,
                E,
            ).to(tokens.dtype)

        grad_tokens = grad_logits @ gate_w.t()
        grad_gate_w = tokens.t() @ grad_logits
        # 5 gradient slots for 5 forward() inputs (tokens, gate_w, k,
        # force_reference, report). k, force_reference, and report are all
        # non-differentiable -> None. (Previously 4 slots for a 4-input
        # forward(); adding the `report` side-channel parameter requires a
        # matching 5th None here, or autograd raises "incorrect number of
        # gradients" -- PyTorch checks this count strictly.)
        return grad_tokens, grad_gate_w, None, None, None


MoERouterAutograd = MoERouterFunction


# ==========================================================================
# Public functional entry point
# ==========================================================================
def moe_topk_route(
    tokens: torch.Tensor,
    gate_w: torch.Tensor,
    k: int,
    force_reference: bool = False,
    backend: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable top-K routing. ``backend`` overrides ``ROUTER_BACKEND``
    for CUDA tensors (see ``router_path``).

    Parameters
    ----------
    tokens : [B, S, H] or [N, H]
    gate_w : [H, E]
    k      : top-k

    Returns
    -------
    topk_idx : LongTensor [N, K]
    topk_w   : Tensor     [N, K]  (same dtype as tokens; renormalized)
    """
    if tokens.dim() == 3:
        B, S, H = tokens.shape
        flat = tokens.reshape(B * S, H)
    elif tokens.dim() == 2:
        flat = tokens
    else:
        raise ValueError(f"tokens must be rank 2 or 3, got {tokens.dim()}")
    path = router_path(flat, gate_w, force_reference, backend)
    if path == "eager":
        return _eager_route(flat, gate_w, k)
    return MoERouterFunction.apply(flat, gate_w, k, path != "triton")


# ==========================================================================
# Routing quality metrics (v0.2)
# ==========================================================================
def _compute_load_imbalance(dispatch_cnt: torch.Tensor) -> float:
    """max_load / mean_load.  1.0 = perfect balance; >1.0 = imbalance."""
    cnt = dispatch_cnt.float()
    mean = cnt.mean().item()
    if mean < 1e-9:
        return 1.0
    return float(cnt.max().item()) / mean


def _compute_router_z_loss(logits: torch.Tensor) -> float:
    """Switch-Transformer auxiliary z-loss to encourage small logit magnitudes.

    z_loss = mean_over_tokens( log( sum_over_experts exp(logit_e) )^2 )

    Typically used as an auxiliary loss term (weight ~1e-3).
    """
    # logits: [N, E]
    log_sum_exp = torch.logsumexp(logits.float(), dim=-1)  # [N]
    return float((log_sum_exp**2).mean().item())


# ==========================================================================
# nn.Module wrapper
# ==========================================================================
class MoERouter(torch.nn.Module):
    """Top-K router as a `nn.Module`.

    The gate matrix (`gate_w`: [H, E]) is a learnable parameter. On CUDA
    with Triton installed the forward pass runs the fused Triton kernel;
    everywhere else it falls back to the fp64 PyTorch reference.

    Attributes
    ----------
    hidden_dim   : H
    num_experts  : E
    top_k        : K
    last_profile : RouterProfile — populated after each forward pass
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        top_k: int = 2,
        bias: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate_w = torch.nn.Parameter(torch.empty(hidden_dim, num_experts, dtype=dtype))
        torch.nn.init.normal_(self.gate_w, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
        self.bias = torch.nn.Parameter(torch.zeros(num_experts, dtype=dtype)) if bias else None
        self.last_profile: Optional[RouterProfile] = None

        # Saved for z-loss / load-imbalance computation
        self._last_logits: Optional[torch.Tensor] = None
        # When keep_logits is set (DistributedMoELayer does so for its
        # auxiliary losses, F5), forward also returns the *differentiable*
        # fp32 logits (x @ gate_w + bias) as a 4th output. They must be built
        # inside the router's forward and returned from it: FSDP2 unshards
        # the router's parameters only for its own forward, and re-unshards
        # them for backward only when a gradient reaches one of its outputs.
        self.keep_logits: bool = False

    def forward(
        self,
        tokens: torch.Tensor,
        force_reference: bool = False,
        backend: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (topk_idx [N, K], topk_w [N, K], dispatch_cnt [E]), plus the
        differentiable fp32 logits [N, E] as a 4th element when
        ``keep_logits`` is set."""
        if tokens.dim() == 3:
            B, S, H = tokens.shape
            flat = tokens.reshape(B * S, H)
        else:
            flat = tokens
        N = flat.shape[0]
        H = flat.shape[1]
        assert H == self.hidden_dim

        gate_w = self.gate_w

        _router_report: dict = {}
        if self.bias is not None:
            # MoERouterFunction (and the Triton kernel) route on x @ gate_w
            # only. With a bias, route in differentiable fp64 PyTorch instead.
            # (This used to recompute idx/w under no_grad after the Function
            # call, so the combine weights carried no gradient at all: F23.)
            logits64 = flat.to(torch.float64) @ gate_w.to(torch.float64) + self.bias.to(
                torch.float64
            )
            topk_vals, idx = torch.topk(torch.softmax(logits64, dim=-1), k=self.top_k, dim=-1)
            w = (topk_vals / topk_vals.sum(-1, keepdim=True)).to(tokens.dtype)
        else:
            path = router_path(flat, gate_w, force_reference, backend)
            if path == "eager":
                idx, w = _eager_route(flat, gate_w, self.top_k)
                _router_report["used_triton"] = False
            else:
                idx, w = MoERouterAutograd.apply(
                    flat, gate_w, self.top_k, path != "triton", _router_report
                )
            _router_report["router_path"] = (
                "triton"
                if _router_report.get("used_triton")
                else path
                if path == "eager"
                else "reference"
            )

        logits = None
        if self.keep_logits:
            logits = flat.float() @ gate_w.float()
            if self.bias is not None:
                logits = logits + self.bias.float()

        # Dispatch count + invariant check
        dispatch_cnt = torch.bincount(idx.reshape(-1), minlength=self.num_experts).to(torch.long)
        total_dispatched = int(dispatch_cnt.sum().item())
        expected_total = N * self.top_k
        assert total_dispatched == expected_total, (
            f"Token conservation violation: dispatched={total_dispatched} "
            f"expected={expected_total} (N={N}, K={self.top_k})"
        )
        assert not torch.isnan(idx.float()).any(), "NaN in expert indices"
        assert (idx >= 0).all() and (idx < self.num_experts).all(), (
            f"Out-of-range expert indices: min={idx.min()}, max={idx.max()}"
        )

        # ---- Profiling metadata ----
        # kernel_ms/sram_bytes/achieved_bw default to conservative theoretical
        # estimates (useful even on the reference path, e.g. for capacity
        # planning telemetry). When Triton actually ran, we overwrite them
        # with the real measured numbers already captured in _router_report
        # by the single forward call above -- no second kernel launch needed.
        # (Previously this block called _triton_forward(...) a second time,
        # purely to re-derive these three numbers, silently discarding
        # failures with `except Exception: pass`. That duplicate launch and
        # its own silent-fallback have both been removed.)
        BLOCK_E = _next_pow2(self.num_experts)
        dtype_size = flat.element_size()
        sram_bytes_out = 64 * max(BLOCK_E, 64) * dtype_size * 3
        bytes_moved = (flat.numel() + gate_w.numel()) * dtype_size
        kernel_ms = 0.0
        achieved_bw = (bytes_moved / (1024**3)) / 1e-3  # conservative 1ms estimate

        if _router_report.get("used_triton", False):
            kernel_ms = _router_report.get("kernel_ms", kernel_ms)
            sram_bytes_out = _router_report.get("sram_bytes", sram_bytes_out)
            achieved_bw = _router_report.get("achieved_bw", achieved_bw)

        # Compute routing quality metrics (no_grad, detached)
        with torch.no_grad():
            # Ensure gate weights are on the same device as the tokens
            gate_w_fp32 = gate_w.to(device=flat.device, dtype=torch.float32)
            flat_fp32 = flat.to(dtype=torch.float32)

            logits_fp32 = flat_fp32 @ gate_w_fp32

            self._last_logits = logits_fp32.detach()
            z_loss = _compute_router_z_loss(logits_fp32)
            load_imbalance = _compute_load_imbalance(dispatch_cnt)

        self.last_profile = RouterProfile(
            sram_bytes_per_block=int(sram_bytes_out),
            achieved_bandwidth_gbps=float(achieved_bw),
            kernel_ms=float(kernel_ms),
            used_triton=_router_report.get("used_triton", False),
            tokens_per_expert_mean=float(dispatch_cnt.float().mean().item()),
            tokens_per_expert_std=float(dispatch_cnt.float().std().item()),
            expert_load_imbalance=float(load_imbalance),
            router_z_loss=float(z_loss),
            router_path=_router_report.get("router_path", "reference"),
        )
        if logits is not None:
            return idx, w, dispatch_cnt, logits
        return idx, w, dispatch_cnt
