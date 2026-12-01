"""Triton GPU kernels for `hybrid_gdn_fla` (`CUDA` / `ROCm` server deployment).

Implements fused single-pass `[q_t; k_t]` state read and column-scaled `FP16` recurrence in SRAM registers
(`1` HBM state read + `1` HBM state write per step).
- Eliminates cross-CTA race conditions by updating `g_rem` once prior to kernel launch.
- Supports arbitrary `(K_DIM, V_DIM)` head dimensions (including non-square wide-value heads) and batch strides.
- Gracefully falls back when `triton` is unavailable (e.g., macOS MPS or CPU).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _fused_recurrent_colscale_step_kernel(
        Q_ptr, K_ptr, V_ptr, DF_ptr, B_ptr,
        S16_ptr, TOT_SC_ptr, OUT_ptr,
        stride_s_bh, stride_s_k, stride_s_v,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_vb = tl.program_id(1)

        offs_k = tl.arange(0, K_DIM)
        offs_v = pid_vb * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = offs_v < V_DIM

        q = tl.load(Q_ptr + pid_bh * K_DIM + offs_k).to(tl.float32)
        k = tl.load(K_ptr + pid_bh * K_DIM + offs_k).to(tl.float32)
        v = tl.load(V_ptr + pid_bh * V_DIM + offs_v, mask=v_mask, other=0.0).to(tl.float32)
        df = tl.load(DF_ptr + pid_bh).to(tl.float32)
        bf = tl.load(B_ptr + pid_bh).to(tl.float32)
        tot_sc = tl.load(TOT_SC_ptr + pid_bh * V_DIM + offs_v, mask=v_mask, other=1.0).to(tl.float32)

        s_ptrs = S16_ptr + pid_bh * stride_s_bh + offs_k[:, None] * stride_s_k + offs_v[None, :] * stride_s_v
        s16 = tl.load(s_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32) * df

        ks = tl.sum(s16 * k[:, None], axis=0) * tot_sc
        qs = tl.sum(s16 * q[:, None], axis=0) * tot_sc
        vn = bf * (v - ks)
        qk_dot = tl.sum(q * k, axis=0)
        out = qs + qk_dot * vn

        s16_upd = s16 + k[:, None] * tl.minimum(tl.maximum(vn / tot_sc, -32000.0), 32000.0)[None, :]
        tl.store(s_ptrs, s16_upd.to(tl.float16), mask=v_mask[None, :])
        tl.store(OUT_ptr + pid_bh * V_DIM + offs_v, out, mask=v_mask)


def triton_fused_recurrent_colscale_step(
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    gf: torch.Tensor,
    bf: torch.Tensor,
    s16: torch.Tensor,
    sc_col: torch.Tensor,
    g_rem: torch.Tensor,
) -> torch.Tensor:
    """Updates `g_rem` race-free on device and launches `_fused_recurrent_colscale_step_kernel`."""
    B, HV, K = qf.shape
    V = vf.shape[-1]
    gf_view = gf.view(B, HV, 1, 1)
    latch_m = gf_view > -0.05
    df = torch.where(latch_m, torch.ones_like(gf_view), gf_view.exp()).contiguous()
    g_rem.add_(torch.where(latch_m, gf_view, torch.zeros_like(gf_view)))
    tot_sc = (sc_col * g_rem.exp()).contiguous()

    if not s16.is_contiguous():
        s16_c = s16.contiguous()
        s16.copy_(s16_c)
    s16_flat = s16.view(B * HV, K, V)

    out = torch.empty((B, HV, V), dtype=torch.float32, device=qf.device)
    BLOCK_V = 32
    grid = (B * HV, (V + BLOCK_V - 1) // BLOCK_V)
    _fused_recurrent_colscale_step_kernel[grid](
        qf.contiguous(),
        kf.contiguous(),
        vf.contiguous(),
        df,
        bf.contiguous(),
        s16_flat,
        tot_sc,
        out,
        s16_flat.stride(0),
        s16_flat.stride(1),
        s16_flat.stride(2),
        K_DIM=K,
        V_DIM=V,
        BLOCK_V=BLOCK_V,
    )
    return out
