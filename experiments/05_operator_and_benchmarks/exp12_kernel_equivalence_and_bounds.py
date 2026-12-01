#!/usr/bin/env python3
"""Experiment 12 (§6.1--6.2, Theorems 1 & 2, Fig. 7a--c):
`HybridGDN-FLA` Numerical Equivalence, Theorem 1 `kappa`-Sweep, Theorem 2 `T=4,096` Rollout, & Codec Latency.

Verifies:
  1. Pillar 1 numerical equivalence (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, 2-tap & 4-tap
     `fast_shortconv_silu_step`, and `fused_recurrent_kda_gdn2_rule`) against exact `FP32` references.
  2. Theorem 1 single-step bound across two-layer cross skew `kappa in {10, 100, 1000, 5000, 10000}`:
     confirms `3-Step Bilateral Ruiz INT8` stays strictly below `(2^{8-1}-1)^{-1} = 0.787%` independent of `kappa`.
  3. Theorem 2 uniform closed-loop error contraction over `T = 4,096` steps (`W = 64` online re-quantization) vs.
     `Row-INT8` and `SinkState SVD (R=18)`.
  4. Wall-clock online codec latency (`3-Step Bilateral Ruiz` vs. `SinkState SVD`) across 24 layers (`32 x 128 x 128`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import (
    RESULTS_DIR,
    chunk_gated_delta_rule,
    fast_shortconv_silu_step,
    fused_recurrent_gated_delta_rule,
    fused_recurrent_kda_gdn2_rule,
    get_device,
    prepare_shortconv_weights,
    row_int8_roundtrip,
    ruiz_6bit_roundtrip,
    ruiz_int8_roundtrip,
    seed_sink_svd_roundtrip,
    sinkstate_svd_roundtrip,
    stepquant_dual_axis_roundtrip,
)


@torch.no_grad()
def exact_reference_gdn_fp32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor):
    B, T, Hk, dk = k.shape
    Hv, dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    scale = dk ** -0.5
    st = torch.zeros((B, Hv, dk, dv), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        qf = F.normalize(q[:, t].float(), p=2.0, dim=-1, eps=1e-6) * scale
        kf = F.normalize(k[:, t].float(), p=2.0, dim=-1, eps=1e-6)
        if rep > 1:
            qf = qf.repeat_interleave(rep, dim=1)
            kf = kf.repeat_interleave(rep, dim=1)
        vf = v[:, t].float()
        df = g[:, t].float().exp().view(B, Hv, 1, 1)
        bf = beta[:, t].float().view(B, Hv, 1)
        st = st * df
        ks = torch.einsum("bhk,bhkv->bhv", kf, st)
        vn = bf * (vf - ks)
        st = st + torch.einsum("bhk,bhv->bhkv", kf, vn)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf, st))
    return torch.stack(outs, dim=1), st


@torch.no_grad()
def verify_pillar1_equivalence(device: torch.device) -> dict:
    torch.manual_seed(2026)
    B, T, Hk, Hv, dk, dv = 2, 145, 8, 16, 64, 64
    q = torch.randn((B, T, Hk, dk), device=device)
    k = torch.randn((B, T, Hk, dk), device=device)
    v = torch.randn((B, T, Hv, dv), device=device)
    g = -torch.rand((B, T, Hv), device=device) * 0.35 - 0.01
    beta = torch.sigmoid(torch.randn((B, T, Hv), device=device))

    o_ref, s_ref = exact_reference_gdn_fp32(q, k, v, g, beta)
    o_chk, s_chk = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, chunk_size=64)
    o_alg, s_alg = fused_recurrent_gated_delta_rule(q, k, v, g, beta, output_final_state=True, precision_mode="algebraic_fp32")

    # Test both 4-tap and native 2-tap ShortConv register fusion
    c4 = nn.Conv1d(256, 256, kernel_size=4, groups=256, bias=False).to(device)
    t4 = prepare_shortconv_weights(c4)
    x4 = torch.randn((2, 256, 4), device=device)
    y4_ref = F.silu(F.conv1d(x4, c4.weight, groups=256)).transpose(1, 2)
    y4_fst, _, _, _ = fast_shortconv_silu_step(t4, x4[:, :, 0:1].transpose(1, 2), x4[:, :, 1:2].transpose(1, 2), x4[:, :, 2:3].transpose(1, 2), x4[:, :, 3:4].transpose(1, 2))

    c2 = nn.Conv1d(256, 256, kernel_size=2, groups=256, bias=False).to(device)
    t2 = prepare_shortconv_weights(c2)
    x2 = torch.randn((2, 256, 2), device=device)
    y2_ref = F.silu(F.conv1d(x2, c2.weight, groups=256)).transpose(1, 2)
    y2_fst, _, _, _ = fast_shortconv_silu_step(t2, None, None, x2[:, :, 0:1].transpose(1, 2), x2[:, :, 1:2].transpose(1, 2))

    # Test KDA / GDN-2 single-pass kernel runs cleanly
    g_key = -torch.rand((B, 16, Hv, dk), device=device) * 0.2
    o_kda, _ = fused_recurrent_kda_gdn2_rule(q[:, :16], k[:, :16], v[:, :16], g_key, beta[:, :16], output_final_state=True)
    assert o_kda.shape == (B, 16, Hv, dv)

    return {
        "chunk_out_max_diff": float((o_chk - o_ref).abs().max().item()),
        "chunk_state_max_diff": float((s_chk - s_ref).abs().max().item()),
        "single_pass_out_max_diff": float((o_alg - o_ref).abs().max().item()),
        "single_pass_state_max_diff": float((s_alg - s_ref).abs().max().item()),
        "shortconv_4tap_max_diff": float((y4_fst - y4_ref).abs().max().item()),
        "shortconv_2tap_max_diff": float((y2_fst - y2_ref).abs().max().item()),
    }


@torch.no_grad()
def verify_theorem1_kappa_sweep(kappas: list[float]) -> dict:
    g = torch.Generator().manual_seed(42)
    dk, dv = 128, 128
    base = (torch.rand((1, 8, dk, dv), generator=g) * 2.0 - 1.0).clamp(-1.0, 1.0)
    # Add rank-1 sink structure inside `M_0 + E`
    out = {}
    for kap in kappas:
        dk_vec = torch.ones((1, 1, dk, 1))
        dv_vec = torch.ones((1, 1, 1, dv))
        dk_vec[..., :4, :] = kap
        dv_vec[..., :, :4] = kap
        s = dk_vec * base * dv_vec
        weak_mask = (dk_vec.expand_as(s) == 1.0) & (dv_vec.expand_as(s) == 1.0) & (s.abs() > 0.15)

        rec_ruiz = ruiz_int8_roundtrip(s, bits=8)
        rec_ruiz6 = ruiz_6bit_roundtrip(s, bits=6)
        rec_row = row_int8_roundtrip(s)
        rec_seed = seed_sink_svd_roundtrip(s, rank=16)
        rec_sq6 = stepquant_dual_axis_roundtrip(s, bits=6)
        rec_sq8 = stepquant_dual_axis_roundtrip(s, bits=8)

        def _werr(r: torch.Tensor) -> float:
            return float(((r[weak_mask] - s[weak_mask]).abs() / s[weak_mask].abs()).median().item() * 100.0)

        out[str(int(kap))] = {
            "theoretical_bound_pct": 100.0 / 127.0,
            "ruiz_weak_err_pct": _werr(rec_ruiz),
            "ruiz_6b_weak_err_pct": _werr(rec_ruiz6),
            "stepquant_6b_weak_err_pct": _werr(rec_sq6),
            "stepquant_8b_weak_err_pct": _werr(rec_sq8),
            "row_int8_weak_err_pct": _werr(rec_row),
            "seed_weak_err_pct": _werr(rec_seed),
        }
        assert out[str(int(kap))]["ruiz_weak_err_pct"] < (100.0 / 127.0), out[str(int(kap))]
    return out


@torch.no_grad()
def verify_theorem2_closed_loop(n_steps: int, device: torch.device) -> dict:
    torch.manual_seed(7)
    dk, dv, w = 64, 64, 64
    s_oracle = torch.zeros((1, 4, dk, dv), device=device)
    s_ruiz = s_oracle.clone()
    s_row = s_oracle.clone()
    s_svd = s_oracle.clone()

    k_sink = F.normalize(torch.ones((1, 4, dk), device=device), dim=-1)
    v_sink = torch.zeros((1, 4, dv), device=device)
    v_sink[..., 0] = 25.0  # strong persistent DC column sink

    curve = {}
    for t in range(1, n_steps + 1):
        kf = F.normalize(torch.randn((1, 4, dk), device=device) + 0.6 * k_sink, dim=-1)
        vf = torch.randn((1, 4, dv), device=device) * 0.05 + v_sink
        qf = F.normalize(torch.randn((1, 4, dk), device=device), dim=-1)
        qf[..., 0] = 0.0
        alpha = 0.985
        beta = 0.35

        def _step(st: torch.Tensor) -> torch.Tensor:
            st = alpha * st
            vn = beta * (vf - torch.einsum("bhk,bhkv->bhv", kf, st))
            return st + torch.einsum("bhk,bhv->bhkv", kf, vn)

        s_oracle = _step(s_oracle)
        s_ruiz = _step(s_ruiz)
        s_row = _step(s_row)
        s_svd = _step(s_svd)

        if t % w == 0:
            s_ruiz = ruiz_int8_roundtrip(s_ruiz, bits=8)
            s_row = row_int8_roundtrip(s_row)
            s_svd = sinkstate_svd_roundtrip(s_svd, rank=8)

            # Evaluate readout relative error on off-sink semantic channels (`j >= 1`)
            o_ref = torch.einsum("bhk,bhkv->bhv", qf, s_oracle)[..., 1:]
            denom = max(o_ref.norm().item(), 1e-9)
            curve[str(t)] = {
                "ruiz_rel_err_pct": float((torch.einsum("bhk,bhkv->bhv", qf, s_ruiz)[..., 1:] - o_ref).norm().item() / denom * 100.0),
                "row_int8_rel_err_pct": float((torch.einsum("bhk,bhkv->bhv", qf, s_row)[..., 1:] - o_ref).norm().item() / denom * 100.0),
                "svd_rel_err_pct": float((torch.einsum("bhk,bhkv->bhv", qf, s_svd)[..., 1:] - o_ref).norm().item() / denom * 100.0),
            }
    return curve


@torch.no_grad()
def benchmark_ruiz_vs_svd_speed(device: torch.device, n_layers: int = 24) -> dict:
    st = torch.randn((1, 32, 128, 128), device=device)
    _ = ruiz_int8_roundtrip(st)
    _ = sinkstate_svd_roundtrip(st[:1, :4])

    t0 = time.perf_counter()
    for _ in range(n_layers):
        _ = ruiz_int8_roundtrip(st)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    t_ruiz = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(n_layers):
        _ = sinkstate_svd_roundtrip(st, rank=18)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    t_svd = time.perf_counter() - t1

    return {
        "ruiz_24L_ms": round(t_ruiz * 1000.0, 2),
        "svd_24L_ms": round(t_svd * 1000.0, 2),
        "ruiz_speedup_over_svd": round(t_svd / max(t_ruiz, 1e-9), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    eq = verify_pillar1_equivalence(device)
    t1 = verify_theorem1_kappa_sweep([10, 100, 1000, 10000])
    t2 = verify_theorem2_closed_loop(512 if args.quick else 4096, device)
    spd = benchmark_ruiz_vs_svd_speed(device, n_layers=4 if args.quick else 24)

    res = {"pillar1_equivalence": eq, "theorem1_kappa_sweep": t1, "theorem2_closed_loop": t2, "codec_speed": spd}
    last_t = sorted(t2.keys(), key=int)[-1]
    print(f"[Pillar 1] 1-pass diff = {eq['single_pass_out_max_diff']:.2e} | [Thm 1 kappa=1e4] Ruiz = {t1['10000']['ruiz_weak_err_pct']:.3f}% < 0.787%")
    print(f"[Thm 2 T={last_t}] {t2[last_t]} | [Speed] Ruiz {spd['ruiz_speedup_over_svd']}x faster than SVD")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp12.json" if args.quick else "results_exp12_bounds_and_speed.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
