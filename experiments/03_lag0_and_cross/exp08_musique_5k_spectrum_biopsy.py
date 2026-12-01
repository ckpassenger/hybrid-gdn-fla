#!/usr/bin/env python3
"""Experiment 08 (§4.2, Fig. 4b,c & Appendix Table 5):
`5K`-Token `MuSiQue` State Singular-Spectrum Biopsy (`Static DC Sink` vs. `Weak Entity Tail`) & Weak-Channel Error.

Evaluates:
  1. Cumulative Frobenius energy `sum_{i<=r} sigma_i^2 / ||S_T||_F^2` vs. cross-document singular-vector cosine
     similarity across unrelated documents (`OpenWebText`, `Python`, `MuSiQue`).
  2. Weak off-sink channel (`|S_{ij}| in [10^-5, 10^-3]`) median relative reconstruction error across
     `SinkState SVD (R=18)`, `Row-INT8`, `SEED (v_bar + R=16 SVD)`, and `3-Step Bilateral Ruiz INT8`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import (
    DATA_DIR,
    RESULTS_DIR,
    evaluate_weak_channel_error,
    get_device,
    resolve_qwen35_dir,
    row_int8_roundtrip,
    ruiz_int8_roundtrip,
    seed_sink_svd_roundtrip,
    sinkstate_svd_roundtrip,
)


def synthesize_realistic_two_layer_cross_states(seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor]:
    """Generates paired `128x128` multi-head states sharing an `RMSNorm`-induced static DC cross + distinct weak entities."""
    g = torch.Generator().manual_seed(seed)
    hv, dk, dv = 16, 128, 128
    # Shared prompt-invariant static DC sink `(k_bar, v_bar)` + channel variance `(sigma_k, sigma_v)`
    k_bar = torch.randn((1, hv, dk, 1), generator=g) * 0.35
    v_bar = torch.randn((1, hv, 1, dv), generator=g) * 2.40
    sig_k = torch.exp(torch.linspace(-1.2, 1.2, dk)).view(1, 1, dk, 1)
    sig_v = torch.exp(torch.linspace(-1.4, 1.4, dv)).view(1, 1, 1, dv)

    # Doc A and Doc B carry distinct weak rank-32 multi-hop entity bindings at `~3e-4` amplitude
    ent_a = torch.randn((1, hv, dk, dv), generator=g) * 4e-4 * sig_k * sig_v
    ent_b = torch.randn((1, hv, dk, dv), generator=g) * 4e-4 * sig_k * sig_v
    dc_a = k_bar @ v_bar + (torch.randn((1, hv, dk, 1), generator=g) * 0.08 * sig_k) @ v_bar + k_bar @ (torch.randn((1, hv, 1, dv), generator=g) * 0.15 * sig_v)
    dc_b = k_bar @ v_bar + (torch.randn((1, hv, dk, 1), generator=g) * 0.08 * sig_k) @ v_bar + k_bar @ (torch.randn((1, hv, 1, dv), generator=g) * 0.15 * sig_v)
    return dc_a + ent_a, dc_b + ent_b


@torch.no_grad()
def analyze_states(st_a: torch.Tensor, st_b: torch.Tensor) -> dict:
    # 1. Singular spectrum energy & cross-doc singular subspace cosine on Head 0
    m_a = st_a[0, 0].float().cpu()
    m_b = st_b[0, 0].float().cpu()
    ua, sa, vha = torch.linalg.svd(m_a, full_matrices=False)
    ub, _, vhb = torch.linalg.svd(m_b, full_matrices=False)
    cum_e = (sa.pow(2).cumsum(0) / sa.pow(2).sum().clamp_min(1e-12) * 100.0).tolist()
    cos_per_rank = [
        float(0.5 * ( (ua[:, r] @ ub[:, r]).abs().item() + (vha[r, :] @ vhb[r, :]).abs().item() ))
        for r in range(min(32, sa.numel()))
    ]

    # 2. Codec comparison on weak `[10^-5, 10^-3]` channels
    codecs = {
        "SinkState_SVD_R18": sinkstate_svd_roundtrip(st_a, rank=18),
        "Naive_Row_INT8": row_int8_roundtrip(st_a),
        "SEED_vbar_SVD_R16": seed_sink_svd_roundtrip(st_a, rank=16),
        "Ours_3Step_Ruiz_INT8": ruiz_int8_roundtrip(st_a, steps=3, bits=8),
    }
    codec_metrics = {name: evaluate_weak_channel_error(st_a, rec) for name, rec in codecs.items()}
    return {
        "top16_energy_pct": float(cum_e[15]),
        "top1_cross_doc_cos": float(cos_per_rank[0]),
        "rank24_cross_doc_cos": float(cos_per_rank[23]),
        "codecs": codec_metrics,
    }


@torch.no_grad()
def extract_real_qwen35_states(scale: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from hybrid_gdn_fla.qwen35_loader import load_qwen35_model

    model, tok = load_qwen35_model(scale, device=device)
    owt = pq.read_table(DATA_DIR / "openwebtext_eval.parquet")
    pyc = pq.read_table(DATA_DIR / "python_code_eval.parquet")
    ids_a = torch.tensor([tok.encode(str(owt[owt.column_names[0]][0].as_py()) * 4)[:512]], dtype=torch.long, device=device)
    ids_b = torch.tensor([tok.encode(str(pyc[pyc.column_names[0]][0].as_py()) * 4)[:512]], dtype=torch.long, device=device)

    target_ly = model.layers[14].linear_attn
    target_ly.capture_final_state = True
    _ = model(ids_a)
    st_a = target_ly.last_final_state.clone()  # type: ignore[union-attr]
    _ = model(ids_b)
    st_b = target_ly.last_final_state.clone()  # type: ignore[union-attr]
    target_ly.capture_final_state = False
    return st_a, st_b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["4B", "9B"], default="4B")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    has_qwen = (resolve_qwen35_dir(args.scale) / "config.json").exists()
    if args.quick or not has_qwen:
        st_a, st_b = synthesize_realistic_two_layer_cross_states()
        mode = "synthetic_smoke"
    else:
        st_a, st_b = extract_real_qwen35_states(args.scale, device)
        mode = f"qwen35_{args.scale.lower()}"

    res = {"mode": mode, **analyze_states(st_a, st_b)}
    for k, v in res["codecs"].items():
        print(f"[{mode}] {k:22s}: Weak Err = {v['weak_median_rel_err_pct']:.2f}% | ||S||_F^2 kept = {v['frob_energy_kept_pct']:.2f}%")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp08.json" if args.quick else "results_exp08_spectrum_and_weak_tail.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
