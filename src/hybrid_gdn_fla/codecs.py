"""Online Recurrent State Codecs & Weak-Channel Biopsy Utilities (`Section 4` & `Section 5`).

Implements exact, self-contained roundtrip codecs for `Qwen3.5` 24-layer GDN states (`48.0 MiB` dense `FP32`):
  1. `ruiz_int8_roundtrip`           : Our Pure Uniform `8-bit` Bilateral Ruiz (`12.38 MiB`, `8.252 bits/elem`,
                                       zero SVD, zero calibration, zero static head DP, zero LS, zero `FP16` pivots)
  2. `event_ruiz_roundtrip`          : Our Event-Driven `6-bit` Bilateral Ruiz (`~9.2 MiB`, using only live on-chip
                                       chunk retention `alpha_c = exp(sum g_t)` & state norm; zero calibration,
                                       zero static head table, zero LS, zero `FP16` pivots)
  3. `row_int8_roundtrip`            : Naive 1D Row-wise Symmetric `INT8` (`12.38 MiB`)
  4. `col_int8_roundtrip`            : Naive 1D Column-wise Symmetric `INT8` (`12.38 MiB`)
  5. `sinkstate_svd_roundtrip`       : `SinkState` Low-Rank `FP16` SVD (`R=18`, `13.50 MiB`; Jiang et al., 2026)
  6. `seed_sink_svd_roundtrip`       : `SEED` Mean-Sink `a_t v_bar^T` + Rank-16 `FP16` SVD (`12.38 MiB`; Ma et al., 2026)
  7. `stepquant_dual_axis_roundtrip` : `STEPQuant` Key-Row-Aware Dual-Axis Fitting + Calibrated Lifetime DP & `FP16` Pivots
                                       (`9.55 MiB` at nominal 6-bit / `12.55 MiB` at iso-budget 8-bit; Yao et al., 2026)

Note on SVD Numerical Stability (`Appendix D.2`):
  Because GDN states combine extreme rank-1 `(k_bar, v_bar)` sinks with near-zero tails, `torch.linalg.svd` in `FP32`
  can trigger `LAPACK gesdd` non-convergence. Both SVD baselines below include automatic zero-norm masking and `FP64`
  fallback so evaluations complete deterministically on CUDA, MPS, and CPU.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def _normalized_bilateral_ruiz(
    sf: torch.Tensor, steps: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Normalizes per-head peak `s_max = ||S||_inf` (`FP32`, `0.002 bits/elem`) and runs `l_inf` bilateral Ruiz.

    Factoring out `s_max` guarantees `S / s_max in [-1, 1]` and `r, c in (0, 1]`, eliminating both `FP16` overflow
    (`> 65504`) on persistent heads and `FP16` subnormal underflow on weak channels under `256x` prescaling.
    """
    s_max = sf.abs().amax(dim=(-2, -1), keepdim=True)
    if s_max.max().item() < 1e-20:
        return None
    s_safe = s_max.clamp_min(1e-20)
    x = sf / s_safe

    r = torch.ones((*sf.shape[:-1], 1), dtype=torch.float32, device=sf.device)
    c = torch.ones((*sf.shape[:-2], 1, sf.shape[-1]), dtype=torch.float32, device=sf.device)
    for _ in range(steps):
        dc = x.abs().amax(dim=-2, keepdim=True).sqrt().clamp_min(1e-12)
        x = x / dc
        c = c * dc
        dr = x.abs().amax(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        x = x / dr
        r = r * dr

    r_16 = ((r * 256.0).clamp(0.0, 65504.0).to(torch.float16).float() * (1.0 / 256.0)).clamp_min(1e-12)
    x_r = (sf / s_safe) / r_16
    c_16 = (
        (x_r.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12) * 256.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .float()
        * (1.0 / 256.0)
    ).clamp_min(1e-12)
    return s_safe, r_16, c_16


@torch.no_grad()
def ruiz_int8_roundtrip(
    state: torch.Tensor,
    steps: int = 4,
    bits: int = 8,
) -> torch.Tensor:
    """Pure uniform `8-bit` bilateral Ruiz roundtrip (`12.38 MiB` across 24 layers, `8.252 bits/elem`).

    Implements Theorem 1 (`S_tilde = s_max * D_r * Q_8(S_hat) * D_c`) directly without row sub-grouping,
    calibration corpus, static head tables, least-squares fitting, or `FP16` pivot heads.
    """
    sf = state.float()
    factors = _normalized_bilateral_ruiz(sf, steps=steps)
    if factors is None:
        return sf.clone()
    s_safe, r_16, c_16 = factors
    qmax = float((1 << (bits - 1)) - 1)
    u = ((sf / s_safe) / r_16) / c_16
    q = ((torch.round(u * qmax) / qmax).clamp(-1.0, 1.0)) * qmax
    return (q / qmax) * (s_safe * r_16) * c_16


@torch.no_grad()
def event_ruiz_roundtrip(
    state: torch.Tensor,
    chunk_retention: torch.Tensor | None = None,
    wo_norm: torch.Tensor | None = None,
    steps: int = 4,
    mode: str = "po2_dual_slab",
    n_int8_heads: int | None = None,
    thr_low: float = 0.12,
    thr_high: float = 0.55,
    fallback_bits: int = 6,
    return_avg_bits: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """Event-Driven sub-`10 MiB` Bilateral Ruiz Codec (`Appendix C.2` & `Appendix D.1`).

    Supports two calibration-free, pivot-free, LS-free online operating modes driven solely by live on-chip
    chunk retention `alpha_{b,h,c} = exp(sum_{t=1}^W g_{b,h,c,t})` and state norm:
      - `mode="po2_dual_slab"` (default hardware-aligned mode, `9.38 MiB = 6.252 bits/elem`, `5.12x` compression):
        Eliminates non-power-of-two `6-bit` packing by partitioning each 32-head layer into two static-shape,
        byte-aligned slabs (`n_int8_heads = 16` active carrier heads in `INT8` [`16 KiB`/head] + `16` transient/reset
        heads in packed `INT4` [`8 KiB`/head], ranked by `alpha * sqrt(||S||_F * ||W_o||_F)`).
      - `mode="event_468"` (`9.15-9.19 MiB`, `5.24x` compression):
        Matches `STEPQuant`'s `{4, 6, 8}` integer candidate set dynamically via instantaneous event score
        `psi = alpha * sqrt(||S||_F / median_h ||S||_F)` (`< thr_low -> 4b`, `< thr_high -> 6b`, `>= thr_high -> 8b`).
    """
    sf = state.float()
    factors = _normalized_bilateral_ruiz(sf, steps=steps)
    if factors is None:
        return (sf.clone(), float(fallback_bits)) if return_avg_bits else sf.clone()
    s_safe, r_16, c_16 = factors

    if chunk_retention is None:
        qmax = float((1 << (fallback_bits - 1)) - 1)
        avg_code_bits = float(fallback_bits)
    elif mode == "event_468" or sf.ndim < 3 or sf.shape[-3] < 2:
        cdec = chunk_retention.to(device=sf.device, dtype=torch.float32)
        while cdec.ndim < sf.ndim:
            cdec = cdec.unsqueeze(-1)
        s_frob = sf.norm(dim=(-2, -1), keepdim=True)
        head_dim = sf.ndim - 3 if sf.ndim >= 3 else 0
        s_med = s_frob.median(dim=head_dim, keepdim=True).values.clamp_min(1e-6)
        score = cdec * (s_frob / s_med).sqrt()
        qmax = torch.where(score < thr_low, 7.0, torch.where(score < thr_high, 31.0, 127.0))
        b_live = torch.where(score < thr_low, 4.0, torch.where(score < thr_high, 6.0, 8.0))
        avg_code_bits = float(b_live.mean().item())
    else:
        H = sf.shape[-3]
        k8 = min(max(1, H // 2 if n_int8_heads is None else n_int8_heads), H)
        cdec = chunk_retention.to(device=sf.device, dtype=torch.float32)
        while cdec.ndim < sf.ndim:
            cdec = cdec.unsqueeze(-1)
        eff_e = sf.norm(dim=(-2, -1), keepdim=True)
        if wo_norm is not None:
            wn = wo_norm.to(device=sf.device, dtype=torch.float32)
            while wn.ndim < sf.ndim:
                wn = wn.unsqueeze(0)
            eff_e = eff_e * wn
        sal = (cdec * eff_e.sqrt()).squeeze(-1).squeeze(-1)  # [..., H]
        thr = torch.topk(sal, k=k8, dim=-1, largest=True).values[..., -1:].unsqueeze(-1).unsqueeze(-1)
        is_int8 = (sal.unsqueeze(-1).unsqueeze(-1) >= thr)
        qmax = torch.where(is_int8, 127.0, 7.0)
        avg_code_bits = (8.0 * k8 + 4.0 * (H - k8)) / float(H)

    u = ((sf / s_safe) / r_16) / c_16
    q = ((torch.round(u * qmax) / qmax).clamp(-1.0, 1.0)) * qmax
    rec = (q / qmax) * (s_safe * r_16) * c_16
    if return_avg_bits:
        return rec, avg_code_bits + 0.2521
    return rec


@torch.no_grad()
def ruiz_6bit_roundtrip(
    state: torch.Tensor,
    chunk_retention: torch.Tensor | None = None,
    steps: int = 4,
    bits: int = 6,
) -> torch.Tensor:
    """Convenience wrapper for `event_ruiz_roundtrip` (`~9.2 MiB` live online / `9.38 MiB` static uniform `6-bit`)."""
    out = event_ruiz_roundtrip(
        state, chunk_retention=chunk_retention, steps=steps, fallback_bits=bits, return_avg_bits=False
    )
    assert isinstance(out, torch.Tensor)
    return out


@torch.no_grad()
def row_int8_roundtrip(state: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """1D per-row (`key`-channel) symmetric `INT8` quantization."""
    qmax = float((1 << (bits - 1)) - 1)
    sf = state.float()
    sc = (sf.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.round(sf / sc).clamp(-qmax, qmax)
    return q * sc


@torch.no_grad()
def col_int8_roundtrip(state: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """1D per-column (`value`-channel) symmetric `INT8` quantization."""
    qmax = float((1 << (bits - 1)) - 1)
    sf = state.float()
    sc = (sf.abs().amax(dim=-2, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.round(sf / sc).clamp(-qmax, qmax)
    return q * sc


@torch.no_grad()
def _safe_truncated_svd_fp16(mat: torch.Tensor, rank: int) -> torch.Tensor:
    """Computes rank-`R` SVD reconstruction stored in `FP16` factors, with `FP64` CPU fallback on `gesdd` failure."""
    orig_dev = mat.device
    orig_shape = mat.shape
    dk, dv = orig_shape[-2], orig_shape[-1]
    r_eff = min(rank, dk, dv)
    flat = mat.float().reshape(-1, dk, dv)
    out = torch.zeros_like(flat)

    norms = flat.norm(dim=(-2, -1))
    valid_idx = torch.nonzero(norms > 1e-20, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return out.reshape(orig_shape)

    sub = flat.index_select(0, valid_idx)
    sub_cpu = torch.nan_to_num(sub.cpu() if orig_dev.type == "mps" else sub, nan=0.0, posinf=1e12, neginf=-1e12)
    slice_max = sub_cpu.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-20)
    sub_norm = sub_cpu / slice_max
    try:
        u, s, vh = torch.linalg.svd(sub_norm, full_matrices=False)
    except RuntimeError:
        u_l, s_l, vh_l = [], [], []
        for i in range(sub_norm.shape[0]):
            ui, si, vhi = torch.linalg.svd(sub_norm[i].double(), full_matrices=False)
            u_l.append(ui.float())
            s_l.append(si.float())
            vh_l.append(vhi.float())
        u, s, vh = torch.stack(u_l), torch.stack(s_l), torch.stack(vh_l)

    s_true = s[:, :r_eff].clamp_min(0.0) * slice_max.squeeze(-1)
    sr = s_true.sqrt()
    u16 = (u[:, :, :r_eff] * sr.unsqueeze(1)).clamp(-65504.0, 65504.0).to(torch.float16)
    v16 = (sr.unsqueeze(2) * vh[:, :r_eff, :]).clamp(-65504.0, 65504.0).to(torch.float16)
    rec = (u16.float() @ v16.float()).to(orig_dev)
    out.index_copy_(0, valid_idx, rec)
    return out.reshape(orig_shape)


@torch.no_grad()
def sinkstate_svd_roundtrip(state: torch.Tensor, rank: int = 18) -> torch.Tensor:
    """`SinkState` low-rank `FP16` SVD state compression (`R=18` matches ~13.5 MiB budget across 24 layers)."""
    return _safe_truncated_svd_fp16(state, rank=rank)


@torch.no_grad()
def seed_sink_svd_roundtrip(state: torch.Tensor, rank: int = 16) -> torch.Tensor:
    """`SEED` rank-1 value-sink projection (`a_t v_bar^T`) + rank-`16` `FP16` SVD residual codec."""
    sf = state.float()
    v_bar = sf.mean(dim=-2, keepdim=True)  # [..., 1, dv]
    denom = (v_bar * v_bar).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    a_t = (sf * v_bar).sum(dim=-1, keepdim=True) / denom  # [..., dk, 1]
    a16 = a_t.clamp(-65504.0, 65504.0).to(torch.float16).float()
    v16 = v_bar.clamp(-65504.0, 65504.0).to(torch.float16).float()
    sink_16 = a16 @ v16
    resid = sf - sink_16
    return sink_16 + _safe_truncated_svd_fp16(resid, rank=rank)


@torch.no_grad()
def compute_stepquant_row_weights(omega_row: torch.Tensor, gamma: float = 0.25) -> torch.Tensor:
    """Box-Cox normalized key-row impact weights `w_i = omega_i^{gamma/2} / GM_k(omega_k^{gamma/2})` (`STEPQuant` Eq. 13/22)."""
    om = omega_row.float().clamp_min(1e-20)
    p = om.pow(gamma * 0.5)
    log_gm = p.log().mean(dim=-2, keepdim=True)
    return (p / log_gm.exp().clamp_min(1e-20)).clamp_min(1e-6)


@torch.no_grad()
def stepquant_dual_axis_roundtrip(
    state: torch.Tensor,
    bits: int | torch.Tensor = 6,
    w_row: torch.Tensor | None = None,
    pivot_mask: torch.Tensor | None = None,
    ls_iters: int = 2,
) -> torch.Tensor:
    """Authentic `STEPQuant` (`arXiv:2609.38169`, Yao et al., 2026) Key-Row-Aware Dual-Axis Fitting + `FP16` Pivots."""
    sf = state.float()
    if sf.abs().max().item() < 1e-20:
        return sf.clone()

    if isinstance(bits, int):
        qmax = torch.full(sf.shape[:-2] + (1, 1), float((1 << (bits - 1)) - 1), dtype=torch.float32, device=sf.device)
    else:
        b_t = bits.to(device=sf.device, dtype=torch.long)
        while b_t.ndim < sf.ndim - 2:
            b_t = b_t.unsqueeze(0)
        qmax = ((1 << (b_t - 1)) - 1).float().unsqueeze(-1).unsqueeze(-1)

    w = torch.ones_like(sf[..., :1]) if w_row is None else w_row.to(device=sf.device, dtype=torch.float32)
    w2 = w * w

    m_i = sf.abs().mean(dim=-1, keepdim=True)
    r_raw = m_i.clamp_min(1e-20).sqrt() * w.clamp_min(1e-12).rsqrt()
    r_16 = r_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()
    r_safe = r_16.clamp_min(1e-8)

    c_init = (sf.abs() / r_safe).amax(dim=-2, keepdim=True) / qmax
    c_16 = c_init.clamp(-65504.0, 65504.0).to(torch.float16).float()

    for _ in range(ls_iters):
        denom_scale = (r_safe * c_16.clamp_min(1e-8)).clamp_min(1e-16)
        z = ((torch.round(sf / denom_scale) / qmax).clamp(-1.0, 1.0)) * qmax
        v_ij = r_16 * z
        num = (w2 * v_ij * sf).sum(dim=-2, keepdim=True)
        den = (w2 * v_ij * v_ij).sum(dim=-2, keepdim=True)
        c_upd = torch.where(den > 1e-20, num / den.clamp_min(1e-20), c_16)
        c_16 = c_upd.clamp(0.0, 65504.0).to(torch.float16).float()

    denom_final = (r_safe * c_16.clamp_min(1e-8)).clamp_min(1e-16)
    z_final = ((torch.round(sf / denom_final) / qmax).clamp(-1.0, 1.0)) * qmax
    rec = r_16 * c_16 * z_final

    if pivot_mask is not None:
        pm = pivot_mask.to(device=sf.device, dtype=torch.bool)
        while pm.ndim < sf.ndim - 2:
            pm = pm.unsqueeze(0)
        pm = pm.unsqueeze(-1).unsqueeze(-1)
        fp16_piv = sf.clamp(-65504.0, 65504.0).to(torch.float16).float()
        rec = torch.where(pm, fp16_piv, rec)
    return rec


def solve_stepquant_lifetime_allocation(
    lifetime_weights: np.ndarray,
    dist_by_bit: dict[int, np.ndarray],
    dist_fp16: np.ndarray,
    nominal_bits: int = 6,
    pivot_fraction: float = 32.0 / 2304.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solves `STEPQuant` Lifetime-Aware Bit Allocation + `FP16` Pivot Selection (`Eq. 7-8`, `Table C2`, `Eq. 23`)."""
    U = int(lifetime_weights.shape[0])
    n_piv = max(1, int(round(U * pivot_fraction))) if pivot_fraction > 0 else 0
    risk_piv = lifetime_weights * np.maximum(dist_by_bit[8] - dist_fp16, 0.0)
    piv_idx = np.argsort(-risk_piv)[:n_piv]
    pivot_mask = np.zeros(U, dtype=bool)
    pivot_mask[piv_idx] = True

    if nominal_bits >= 8:
        bits_out = np.full(U, 8, dtype=np.int64)
        return bits_out, pivot_mask

    non_piv = np.where(~pivot_mask)[0]
    m_non = len(non_piv)
    total_int_budget = nominal_bits * U - 8 * n_piv
    max_k = max(0, (total_int_budget - 4 * m_non) // 2)
    cands = (4, 6, 8)

    dp = np.full((m_non + 1, max_k + 1), np.inf, dtype=np.float64)
    choice = np.zeros((m_non + 1, max_k + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for idx_i, u in enumerate(non_piv, start=1):
        costs = [float(lifetime_weights[u] * dist_by_bit[b][u]) for b in cands]
        for k_used in range(max_k + 1):
            best_val = np.inf
            best_c = 0
            for c_idx in (0, 1, 2):
                prev_k = k_used - c_idx
                if prev_k >= 0 and dp[idx_i - 1, prev_k] + costs[c_idx] < best_val:
                    best_val = dp[idx_i - 1, prev_k] + costs[c_idx]
                    best_c = c_idx
            dp[idx_i, k_used] = best_val
            choice[idx_i, k_used] = best_c

    best_final_k = int(np.argmin(dp[m_non]))
    bits_out = np.full(U, 8, dtype=np.int64)
    cur_k = best_final_k
    for idx_i in range(m_non, 0, -1):
        c_idx = int(choice[idx_i, cur_k])
        bits_out[non_piv[idx_i - 1]] = cands[c_idx]
        cur_k -= c_idx
    return bits_out, pivot_mask


@torch.no_grad()
def evaluate_weak_channel_error(
    clean_state: torch.Tensor,
    recon_state: torch.Tensor,
    low: float = 1e-5,
    high: float = 1e-3,
) -> dict[str, float]:
    """Computes Frobenius retention and median relative error on weak off-sink entries `|S_{ij}| in [low, high]`."""
    s_ref = clean_state.float()
    s_hat = recon_state.float()
    diff = (s_hat - s_ref).abs()
    abs_ref = s_ref.abs()
    mask = (abs_ref >= low) & (abs_ref <= high)
    if mask.any():
        rel_weak = (diff[mask] / abs_ref[mask]).median().item() * 100.0
    else:
        rel_weak = 0.0
    frob_err = (s_hat - s_ref).norm().item() / max(s_ref.norm().item(), 1e-12)
    frob_kept = max(0.0, (1.0 - frob_err ** 2) * 100.0)
    return {
        "weak_median_rel_err_pct": float(rel_weak),
        "frob_rel_err_pct": float(frob_err * 100.0),
        "frob_energy_kept_pct": float(frob_kept),
    }


@torch.no_grad()
def kivi_kv_chunks_roundtrip(
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    bits: int = 4,
    chunk_size: int = 64,
    v_group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official `KIVI` (`Liu et al., ICML 2024`) `G = 64` asymmetric per-channel `K` + per-token `V` KV quantizer."""
    orig_dt = k_bhld.dtype
    B, H, L, D = k_bhld.shape
    nc = L // chunk_size
    kc = k_bhld.float().view(B, H, nc, chunk_size, D)
    vc = v_bhld.float().view(B, H, nc, chunk_size, D)
    q_bins = float((1 << bits) - 1)

    k_min = kc.amin(dim=3, keepdim=True)
    k_max = kc.amax(dim=3, keepdim=True)
    k_sc = ((k_max - k_min) / q_bins).clamp_min(1e-8)
    kq = torch.round((kc - k_min) / k_sc).clamp(0.0, q_bins) * k_sc + k_min

    vc_g = vc.view(B, H, nc, chunk_size, D // v_group_size, v_group_size)
    v_min = vc_g.amin(dim=-1, keepdim=True)
    v_max = vc_g.amax(dim=-1, keepdim=True)
    v_sc = ((v_max - v_min) / q_bins).clamp_min(1e-8)
    vq = (torch.round((vc_g - v_min) / v_sc).clamp(0.0, q_bins) * v_sc + v_min).view(B, H, nc, chunk_size, D)
    return kq.reshape(B, H, L, D).to(orig_dt), vq.reshape(B, H, L, D).to(orig_dt)


@torch.no_grad()
def ruiz_kv_chunks_roundtrip(
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    bits: int = 4,
    chunk_size: int = 64,
    steps: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-hyperparameter causal DC-centered bilateral `l_inf` Ruiz KV codec (`Section 5.4`, `Table 3` & `Appendix C.4`)."""
    orig_dt = k_bhld.dtype
    B, H, L, D = k_bhld.shape
    nc = L // chunk_size
    kc = k_bhld.float().view(B, H, nc, chunk_size, D)
    vc = v_bhld.float().view(B, H, nc, chunk_size, D)
    q_bins = float((1 << bits) - 1)

    def _quant(x: torch.Tensor) -> torch.Tensor:
        c_means = x.mean(dim=3, keepdim=True)
        idx_c = torch.arange(1, nc + 1, dtype=torch.float32, device=x.device).view(1, 1, nc, 1, 1)
        mu_causal = (c_means.cumsum(dim=2) / idx_c).to(torch.float16).float()
        xr = x - mu_causal

        s_max = xr.abs().amax(dim=(3, 4), keepdim=True).clamp_min(1e-8)
        u = xr / s_max
        dr = torch.ones((B, H, nc, chunk_size, 1), dtype=torch.float32, device=x.device)
        dc = torch.ones((B, H, nc, 1, D), dtype=torch.float32, device=x.device)
        for _ in range(steps):
            c_n = u.abs().amax(dim=3, keepdim=True).sqrt().clamp_min(1e-6)
            dc = dc * c_n
            u = u / c_n
            r_n = u.abs().amax(dim=4, keepdim=True).sqrt().clamp_min(1e-6)
            dr = dr * r_n
            u = u / r_n

        dr_16 = (dr * 256.0).clamp(0.0, 65504.0).to(torch.float16).float() / 256.0
        u_col = u * (dc * s_max)
        c_min = u_col.amin(dim=3, keepdim=True).to(torch.float16).float()
        c_max = u_col.amax(dim=3, keepdim=True).to(torch.float16).float()
        c_sc = ((c_max - c_min) / q_bins).clamp_min(1e-8)
        u_q = torch.round((u_col - c_min) / c_sc).clamp(0.0, q_bins) * c_sc + c_min
        return u_q * dr_16 + mu_causal

    return _quant(kc).reshape(B, H, L, D).to(orig_dt), _quant(vc).reshape(B, H, L, D).to(orig_dt)
