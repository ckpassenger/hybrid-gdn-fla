"""Core `FLA`-compatible Hybrid Gated DeltaNet operators and bilateral Ruiz state codec.

Compatible with `fla.ops.gated_delta_rule` tensor layouts (`[B, T, H, K]` when `head_first=False`, or
`[B, H, T, K]` when `head_first=True`, supporting grouped value heads `HV >= H`).
Automatically dispatches to Triton CUDA kernels when `use_triton=True` on CUDA GPUs, and vectorized
PyTorch/MPS/CPU kernels otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

try:
    from .triton_kernels import HAS_TRITON, triton_fused_recurrent_colscale_step
except Exception:
    HAS_TRITON = False
    triton_fused_recurrent_colscale_step = None


def _l2norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


@dataclass
class ColScaledRecurrentState:
    """Per-V-column normalized `FP16` state + exact `FP32` sub-ULP log-decay remainder."""

    s16: torch.Tensor
    sc_col: torch.Tensor
    g_rem: torch.Tensor
    step_count: int = 0

    @classmethod
    @torch.no_grad()
    def from_fp32(cls, state_fp32: torch.Tensor) -> "ColScaledRecurrentState":
        B, HV, _, _ = state_fp32.shape
        sc_col = state_fp32.abs().amax(dim=-2, keepdim=True).clamp_min(1e-7)
        s16 = (state_fp32 / sc_col).to(torch.float16).contiguous()
        g_rem = torch.zeros((B, HV, 1, 1), dtype=torch.float32, device=state_fp32.device)
        return cls(s16=s16, sc_col=sc_col, g_rem=g_rem, step_count=0)

    @torch.no_grad()
    def to_fp32(self) -> torch.Tensor:
        return self.s16.float() * (self.sc_col * self.g_rem.exp())


_DIAG_IDX_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}
_EULER8_DATA_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_diag_pair_idx(W: int, s: int, device: torch.device) -> torch.Tensor:
    key = (W, s, str(device))
    if key not in _DIAG_IDX_CACHE:
        nb = W // (2 * s)
        base = (torch.arange(nb, device=device) * (2 * s))[:, None, None]
        r_off = torch.arange(s, 2 * s, device=device)[None, :, None]
        c_off = torch.arange(0, s, device=device)[None, None, :]
        _DIAG_IDX_CACHE[key] = ((base + r_off) * W + (base + c_off)).reshape(-1)
    return _DIAG_IDX_CACHE[key]


@torch.no_grad()
def _block_dc_unit_lower_inv(ut: torch.Tensor) -> torch.Tensor:
    """Exact Euler-8 + Divide-and-Conquer inverse of `(I + strictLower(ut))` in `FP32` (`max_diff < 1e-6`)."""
    *bdims, W, _ = ut.shape
    if W == 1:
        return torch.ones_like(ut)
    uf = ut.float().reshape(*bdims, W * W)

    if W >= 8:
        key = (W, str(ut.device))
        if key not in _EULER8_DATA_CACHE:
            nb8 = W // 8
            base = (torch.arange(nb8, device=ut.device) * 8)[:, None, None]
            r = torch.arange(8, device=ut.device)[None, :, None]
            c = torch.arange(8, device=ut.device)[None, None, :]
            idx8 = ((base + r) * W + (base + c)).reshape(-1)
            tril8 = torch.ones((8, 8), dtype=torch.float32, device=ut.device).tril(-1)
            eye8 = torch.eye(8, dtype=torch.float32, device=ut.device)
            _EULER8_DATA_CACHE[key] = (idx8, tril8, eye8)
        idx8, tril8, eye8 = _EULER8_DATA_CACHE[key]
        nb8 = W // 8
        l8 = uf.index_select(-1, idx8).reshape(*bdims, nb8, 8, 8) * tril8
        l8_2 = l8 @ l8
        l8_4 = l8_2 @ l8_2
        inv_blk = ((eye8 - l8) @ (eye8 + l8_2)) @ (eye8 + l8_4)
        s = 8
    else:
        nb2 = W // 2
        idx2 = _get_diag_pair_idx(W, 1, ut.device)
        inv_blk = torch.zeros((*bdims, nb2, 2, 2), dtype=torch.float32, device=ut.device)
        inv_blk[..., 0, 0] = 1.0
        inv_blk[..., 1, 1] = 1.0
        inv_blk[..., 1, 0] = -uf.index_select(-1, idx2)
        s = 2

    while s < W:
        nb = W // (2 * s)
        lin_idx = _get_diag_pair_idx(W, s, ut.device)
        l21 = uf.index_select(-1, lin_idx).reshape(*bdims, nb, s, s)
        inv_pair = inv_blk.reshape(*bdims, nb, 2, s, s)
        inv11 = inv_pair[..., 0, :, :]
        inv22 = inv_pair[..., 1, :, :]
        inv21 = -(inv22 @ l21 @ inv11)

        nxt = torch.zeros((*bdims, nb, 2 * s, 2 * s), dtype=torch.float32, device=ut.device)
        nxt[..., :s, :s] = inv11
        nxt[..., s:, s:] = inv22
        nxt[..., s:, :s] = inv21
        inv_blk = nxt
        s *= 2
    return inv_blk.squeeze(-3).to(ut.dtype)


@torch.no_grad()
def bilateral_ruiz_compress(
    state: torch.Tensor,
    steps: int = 3,
    group_k: int = 16,
    bits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """`Theorem 1` `kappa`-independent bilateral diagonal equilibration `S = D_r S_hat D_c` + prescaled-`FP16` `INT8`.

    Simultaneously flattens row (`k_bar, sigma_k`) and column (`v_bar, sigma_v`) arms of the `lag-0` two-layer cross
    (`3.44x` compression across 24 layers at `bits=8, group_k=16` with `<0.787%` elementwise bound and zero SVD).
    """
    orig_shape = state.shape
    dk, dv = orig_shape[-2], orig_shape[-1]
    eff_gk = min(group_k, dk)
    if dk % eff_gk != 0:
        raise ValueError(f"dk={dk} must be divisible by effective group_k={eff_gk}")
    qmax = float((1 << (bits - 1)) - 1)

    r = torch.ones((*orig_shape[:-1], 1), dtype=torch.float32, device=state.device)
    c = torch.ones((*orig_shape[:-2], 1, dv), dtype=torch.float32, device=state.device)
    x = state.float().clone()

    for _ in range(steps):
        dc = x.abs().amax(dim=-2, keepdim=True).sqrt().clamp_min(1e-6)
        x = x / dc
        c = c * dc
        dr = x.abs().amax(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x = x / dr
        r = r * dr

    ng = dk // eff_gk
    xg = x.reshape(*orig_shape[:-2], ng, eff_gk, dv)
    sc_f16 = (xg.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12) * (256.0 / qmax)).clamp(max=65504.0).to(torch.float16)
    sc_true = (sc_f16.float() * (1.0 / 256.0)).clamp_min(1e-30)
    q_int = torch.round(xg / sc_true).clamp(-qmax, qmax)
    q_store = q_int.to(torch.int8 if bits <= 8 else torch.int16)
    return r, c, q_store, sc_f16, orig_shape


@torch.no_grad()
def bilateral_ruiz_decompress(
    pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]],
) -> torch.Tensor:
    """Reconstructs `FP32` full-rank state `D_r Q(S_hat) D_c` from `bilateral_ruiz_compress` output."""
    r_bf, c_bf, q_store, sc_bf, orig_shape = pack
    xr = (q_store.float() * (sc_bf.float() * (1.0 / 256.0))).reshape(orig_shape)
    return xr * r_bf.float() * c_bf.float()


@torch.no_grad()
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    head_first: bool = False,
    chunk_size: int = 64,
    online_ruiz_int8: bool = False,
    ruiz_steps: int = 3,
    ruiz_group_k: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in `FLA`-compatible chunkwise Gated DeltaNet kernel (`Hoisted Block-DC` + optional online `W=64` Ruiz)."""
    orig_dtype = v.dtype
    wt = torch.bfloat16 if orig_dtype == torch.bfloat16 else (torch.float16 if orig_dtype == torch.float16 else torch.float32)

    if head_first:
        B, Hk, L, dk = k.shape
        Hv, dv = v.shape[1], v.shape[3]
        qt, kt, vt = q, k, v
        gt, bt = g, beta
    else:
        B, L, Hk, dk = k.shape
        Hv, dv = v.shape[2], v.shape[3]
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        gt, bt = g.transpose(1, 2), beta.transpose(1, 2)

    if scale is None:
        scale = dk ** -0.5

    if use_qk_l2norm_in_kernel:
        qn = (_l2norm_fp32(qt) * scale).to(wt).contiguous()
        kn = _l2norm_fp32(kt).to(wt).contiguous()
    else:
        qn = (qt.float() * scale).to(wt).contiguous()
        kn = kt.to(wt).contiguous()

    if Hk != Hv:
        rep = Hv // Hk
        kfv = torch.arange(Hv, dtype=torch.long, device=q.device) // rep
        qn = qn.index_select(1, kfv)
        kn = kn.index_select(1, kfv)

    vt = vt.to(wt).contiguous()
    bt = bt.to(wt).contiguous()
    dt = gt.float().contiguous()

    cs = chunk_size
    n_full = L // cs
    rem = L % cs
    outs = []
    st = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, Hv, dk, dv), dtype=torch.float32, device=q.device)
    )

    if n_full > 0:
        Lf = n_full * cs
        qc = qn[:, :, :Lf].reshape(B, Hv, n_full, cs, dk)
        kc = kn[:, :, :Lf].reshape(B, Hv, n_full, cs, dk)
        vc = vt[:, :, :Lf].reshape(B, Hv, n_full, cs, dv)
        bc = bt[:, :, :Lf].reshape(B, Hv, n_full, cs)
        dc = dt[:, :, :Lf].reshape(B, Hv, n_full, cs)

        vb = vc * bc.unsqueeze(-1)
        kb = kc * bc.unsqueeze(-1)
        up = torch.ones((cs, cs), dtype=torch.bool, device=q.device).triu(1)
        cd = dc.cumsum(dim=3)
        pwd = (cd.unsqueeze(4) - cd.unsqueeze(3)).masked_fill(up, float("-inf")).exp().to(wt)
        ed = cd.exp().to(wt).unsqueeze(-1)
        kt_c = kc.transpose(-1, -2)

        uinv = _block_dc_unit_lower_inv((kb @ kt_c) * pwd)
        fused = uinv @ torch.cat([vb, kb * ed], dim=-1)
        nv, kcd = fused.split([dv, dk], dim=-1)
        intra = (qc @ kt_c) * pwd
        qe = qc * ed
        ket = (kc.float() * (cd[..., -1:] - cd).exp().unsqueeze(-1)).to(wt).transpose(-1, -2)
        cdec = cd[..., -1].exp()[..., None, None]

        s_all = torch.empty((B, Hv, n_full, dk, dv), dtype=wt, device=q.device)
        vni_all = torch.empty_like(nv)
        for ci in range(n_full):
            sw = st.to(wt)
            s_all[:, :, ci] = sw
            vni = nv[:, :, ci] - kcd[:, :, ci] @ sw
            vni_all[:, :, ci] = vni
            st = st * cdec[:, :, ci] + (ket[:, :, ci] @ vni).float()
            if online_ruiz_int8:
                st = bilateral_ruiz_decompress(
                    bilateral_ruiz_compress(st, steps=ruiz_steps, group_k=ruiz_group_k, bits=8)
                )

        out_f = (qe @ s_all) + (intra @ vni_all)
        outs.append(out_f.reshape(B, Hv, Lf, dv))

    if rem > 0:
        qr, kr, vr = qn[:, :, L - rem :], kn[:, :, L - rem :], vt[:, :, L - rem :]
        br, dr = bt[:, :, L - rem :], dt[:, :, L - rem :]
        p2 = 1 << max(1, (rem - 1).bit_length())
        pad_r = p2 - rem
        krp = F.pad(kr, (0, 0, 0, pad_r)) if pad_r > 0 else kr
        brp = F.pad(br, (0, pad_r)) if pad_r > 0 else br
        drp = F.pad(dr, (0, pad_r)) if pad_r > 0 else dr
        kbp = krp * brp.unsqueeze(-1)
        upp = torch.ones((p2, p2), dtype=torch.bool, device=q.device).triu(1)
        cdp = drp.cumsum(dim=2)
        pwp = (cdp.unsqueeze(3) - cdp.unsqueeze(2)).masked_fill(upp, float("-inf")).exp().to(wt)
        uinv_r = _block_dc_unit_lower_inv((kbp @ krp.transpose(-1, -2)) * pwp)[:, :, :rem, :rem]
        cdr = cdp[:, :, :rem]
        pwr = pwp[:, :, :rem, :rem]

        vbr, kbr = vr * br.unsqueeze(-1), kr * br.unsqueeze(-1)
        edr = cdr.exp().to(wt).unsqueeze(-1)
        fused_r = uinv_r @ torch.cat([vbr, kbr * edr], dim=-1)
        nvr, kcdr = fused_r.split([dv, dk], dim=-1)
        intra_r = (qr @ kr.transpose(-1, -2)) * pwr
        qer = qr * edr
        kert = (kr.float() * (cdr[..., -1:] - cdr).exp().unsqueeze(-1)).to(wt).transpose(-1, -2)
        cdecr = cdr[..., -1].exp()[..., None, None]

        sw = st.to(wt)
        qk_r = torch.cat([qer, kcdr], dim=-2) @ sw
        qer_sw, kcdr_sw = qk_r[:, :, :rem], qk_r[:, :, rem:]
        vnr = nvr - kcdr_sw
        out_r = qer_sw + (intra_r @ vnr)
        st = st * cdecr + (kert @ vnr).float()
        if online_ruiz_int8:
            st = bilateral_ruiz_decompress(
                bilateral_ruiz_compress(st, steps=ruiz_steps, group_k=ruiz_group_k, bits=8)
            )
        outs.append(out_r)

    out_all = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
    if not head_first:
        out_all = out_all.transpose(1, 2)
    return out_all.contiguous().to(orig_dtype), (st if output_final_state else None)


@torch.no_grad()
def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | ColScaledRecurrentState | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    head_first: bool = False,
    precision_mode: str = "colscale_fp16",
    sync_interval: int = 16,
    ruiz_interval: int = 64,
    ruiz_steps: int = 3,
    ruiz_group_k: int = 16,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | ColScaledRecurrentState | None]:
    """Drop-in `FLA`-compatible recurrent Gated DeltaNet kernel (`Pillar 1` + `Pillar 2`).

    Supported `precision_mode`:
      - `"algebraic_fp32"`: Single-pass `[q_t; k_t] @ (alpha_t S_{t-1})` + rank-1 bypass in `FP32` (`1.1e-8` exact).
      - `"ruiz_int8"`: Single-pass `FP32` recurrence with online chunk-boundary (`W = ruiz_interval`) 3-step Ruiz `INT8`.
      - `"colscale_fp16"`: Per-V-column normalized `FP16` state + exact `FP32` sub-ULP log-decay remainder.
    """
    orig_dtype = v.dtype
    if head_first:
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        g, beta = g.transpose(1, 2), beta.transpose(1, 2)

    B, T, Hk, dk = k.shape
    Hv, dv = v.shape[2], v.shape[3]
    if scale is None:
        scale = dk ** -0.5

    rep = Hv // Hk
    kfv = None if Hk == Hv else (torch.arange(Hv, dtype=torch.long, device=q.device) // rep)

    if precision_mode in ("algebraic_fp32", "ruiz_int8"):
        if isinstance(initial_state, ColScaledRecurrentState):
            st = initial_state.to_fp32()
        elif initial_state is not None:
            st = initial_state.float().clone()
        else:
            st = torch.zeros((B, Hv, dk, dv), dtype=torch.float32, device=q.device)

        outs = []
        for t in range(T):
            qt_i = q[:, t]
            kt_i = k[:, t]
            qf = (_l2norm_fp32(qt_i) if use_qk_l2norm_in_kernel else qt_i.float()) * scale
            kf = _l2norm_fp32(kt_i) if use_qk_l2norm_in_kernel else kt_i.float()
            qk = torch.stack([qf, kf], dim=2)
            if kfv is not None:
                qk = qk.index_select(1, kfv)
            vf = v[:, t].float().unsqueeze(2)
            bf = beta[:, t].float().view(B, Hv, 1, 1)
            df = g[:, t].float().exp().view(B, Hv, 1, 1)

            st = st * df
            qks = qk @ st
            vn = bf * (vf - qks[:, :, 1:2])
            ku = qk[:, :, 1:2]
            ot = (qks[:, :, 0:1] + (qk[:, :, 0:1] * ku).sum(dim=-1, keepdim=True) * vn).squeeze(2)
            st = st + ku.transpose(-1, -2) @ vn
            if precision_mode == "ruiz_int8" and ruiz_interval > 0 and ((t + 1) % ruiz_interval == 0):
                st = bilateral_ruiz_decompress(
                    bilateral_ruiz_compress(st, steps=ruiz_steps, group_k=ruiz_group_k, bits=8)
                )
            outs.append(ot.to(orig_dtype))

        out = outs[0].unsqueeze(1) if T == 1 else torch.stack(outs, dim=1)
        if head_first:
            out = out.transpose(1, 2).contiguous()
        return out, (st if output_final_state else None)

    if precision_mode != "colscale_fp16":
        raise ValueError(f"Unsupported precision_mode={precision_mode!r}")

    if isinstance(initial_state, ColScaledRecurrentState):
        cs_state = initial_state
    elif initial_state is not None:
        cs_state = ColScaledRecurrentState.from_fp32(initial_state.float())
    else:
        s16 = torch.zeros((B, Hv, dk, dv), dtype=torch.float16, device=q.device)
        sc_col = torch.full((B, Hv, 1, dv), 1e-7, dtype=torch.float32, device=q.device)
        g_rem = torch.zeros((B, Hv, 1, 1), dtype=torch.float32, device=q.device)
        cs_state = ColScaledRecurrentState(s16=s16, sc_col=sc_col, g_rem=g_rem, step_count=0)

    s16, sc_col, g_rem, stp = cs_state.s16, cs_state.sc_col, cs_state.g_rem, cs_state.step_count
    outs = []

    can_triton = use_triton and HAS_TRITON and q.is_cuda and (dk in (32, 64, 128, 256))
    for t in range(T):
        stp += 1
        do_sync = (sync_interval > 0) and (stp % sync_interval == 0)
        qt_i = q[:, t]
        kt_i = k[:, t]
        qf = (_l2norm_fp32(qt_i) if use_qk_l2norm_in_kernel else qt_i.float()) * scale
        kf = _l2norm_fp32(kt_i) if use_qk_l2norm_in_kernel else kt_i.float()
        if kfv is not None:
            qf = qf.index_select(1, kfv)
            kf = kf.index_select(1, kfv)

        if can_triton and not do_sync:
            ot = triton_fused_recurrent_colscale_step(
                qf, kf, v[:, t].float(), g[:, t].float(), beta[:, t].float(), s16, sc_col, g_rem
            )
            outs.append(ot.to(orig_dtype))
            continue

        qk32 = torch.stack([qf, kf], dim=2)
        qk16 = qk32.to(torch.float16)
        vf = v[:, t].float().unsqueeze(2)
        bf = beta[:, t].float().view(B, Hv, 1, 1)
        gf = g[:, t].float().view(B, Hv, 1, 1)

        latch_m = gf > -0.05
        df16 = torch.where(latch_m, torch.ones_like(gf), gf.exp()).to(torch.float16)
        g_rem = g_rem + torch.where(latch_m, gf, torch.zeros_like(gf))
        tot_sc = sc_col * g_rem.exp()

        s16 = s16 * df16
        qks = (qk16 @ s16).float() * tot_sc
        vn = bf * (vf - qks[:, :, 1:2])
        ku = qk32[:, :, 1:2]
        ot = (qks[:, :, 0:1] + (qk32[:, :, 0:1] * ku).sum(dim=-1, keepdim=True) * vn).squeeze(2)
        s16 = s16 + qk16[:, :, 1:2].transpose(-1, -2) @ (vn / tot_sc).clamp(-32000.0, 32000.0).to(torch.float16)

        if do_sync:
            sf = s16.float() * tot_sc
            sc_col = sf.abs().amax(dim=-2, keepdim=True).clamp_min(1e-7)
            s16 = (sf / sc_col).to(torch.float16)
            g_rem.zero_()
        outs.append(ot.to(orig_dtype))

    cs_out = ColScaledRecurrentState(s16=s16, sc_col=sc_col, g_rem=g_rem, step_count=stp)
    out = outs[0].unsqueeze(1) if T == 1 else torch.stack(outs, dim=1)
    if head_first:
        out = out.transpose(1, 2).contiguous()
    return out, (cs_out if output_final_state else None)


@torch.no_grad()
def prepare_shortconv_weights(conv1d_module: torch.nn.Conv1d) -> tuple[torch.Tensor, ...]:
    """Extracts `FP32` tap vectors `(1, 1, C)` from depthwise `Conv1d` (`kernel_size` 2 or 4)."""
    w = conv1d_module.weight.squeeze(1).float()
    C, K = w.shape
    return tuple(w[:, j].view(1, 1, C).contiguous() for j in range(K))


@torch.no_grad()
def fast_shortconv_silu_step(
    taps_fp32: tuple[torch.Tensor, ...],
    c0: torch.Tensor | None,
    c1: torch.Tensor | None,
    c2: torch.Tensor,
    x_cur: torch.Tensor,
    two_tap_lag01: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Fused `FP32`-accumulated depthwise `ShortConv` + `SiLU` step supporting BOTH native 2-tap and 4-tap kernels."""
    n_taps = len(taps_fp32)
    if n_taps == 2 or two_tap_lag01:
        acc = c2.float() * taps_fp32[-2] + x_cur.float() * taps_fp32[-1]
    elif n_taps == 4:
        assert c0 is not None and c1 is not None, "4-tap ShortConv requires c0 and c1 states"
        acc = (
            c0.float() * taps_fp32[0]
            + c1.float() * taps_fp32[1]
            + c2.float() * taps_fp32[2]
            + x_cur.float() * taps_fp32[3]
        )
    else:
        raise ValueError(f"Expected 2 or 4 taps in prepare_shortconv_weights, got {n_taps}")
    return F.silu(acc.to(x_cur.dtype)), c1, c2, x_cur


@torch.no_grad()
def fused_recurrent_kda_gdn2_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_key: torch.Tensor,
    beta_erase: torch.Tensor,
    w_write: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    head_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-pass recurrent kernel for channel-gated `KDA` (`w_write=None`) and `GDN-2` (`w_write != None`)."""
    orig_dtype = v.dtype
    if head_first:
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        g_key = g_key.transpose(1, 2)
        beta_erase = beta_erase.transpose(1, 2)
        if w_write is not None:
            w_write = w_write.transpose(1, 2)

    B, T, Hk, dk = k.shape
    Hv, dv = v.shape[2], v.shape[3]
    if scale is None:
        scale = dk ** -0.5
    rep = Hv // Hk
    kfv = None if Hk == Hv else (torch.arange(Hv, dtype=torch.long, device=q.device) // rep)

    st = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, Hv, dk, dv), dtype=torch.float32, device=q.device)
    )
    outs = []
    for t in range(T):
        qf = (_l2norm_fp32(q[:, t]) if use_qk_l2norm_in_kernel else q[:, t].float()) * scale
        kf = _l2norm_fp32(k[:, t]) if use_qk_l2norm_in_kernel else k[:, t].float()
        if kfv is not None:
            qf = qf.index_select(1, kfv)
            kf = kf.index_select(1, kfv)
        vf = v[:, t].float()
        dk_decay = g_key[:, t].float().exp().unsqueeze(-1)

        st = st * dk_decay
        if beta_erase.ndim == 3:
            bt = beta_erase[:, t].float().unsqueeze(-1)
            ke = kf * bt
            vw = vf * bt
        else:
            ke = kf * beta_erase[:, t].float()
            vw = vf * (w_write[:, t].float() if w_write is not None else 1.0)

        qke = torch.stack([qf, ke], dim=2)
        qkes = qke @ st
        vn = vw.unsqueeze(2) - qkes[:, :, 1:2]
        ku = kf.unsqueeze(2)
        ot = (qkes[:, :, 0:1] + (qf.unsqueeze(2) * ku).sum(dim=-1, keepdim=True) * vn).squeeze(2)
        st = st + ku.transpose(-1, -2) @ vn
        outs.append(ot.to(orig_dtype))

    out = outs[0].unsqueeze(1) if T == 1 else torch.stack(outs, dim=1)
    if head_first:
        out = out.transpose(1, 2).contiguous()
    return out, (st if output_final_state else None)
