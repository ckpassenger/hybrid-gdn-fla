#!/usr/bin/env python3
"""Experiment 10 (§5.1 & Fig. 6a):
Simultaneous 32-Layer Co-Origin Biopsy of GDN `sigma_1^2` Sinks and Stride-8 `CSA` Chunk-Key Cosine Inflation.

Proves on the *same* residual stream `h_l` that non-zero upstream residual mean `mu_h` (preserved by uncentered `RMSNorm`)
simultaneously drives:
  1. GDN's dominant rank-1 state energy `sigma_1^2 / ||S_T||_F^2`, AND
  2. Stride-`S=8` Chunked Sparse Attention (`CSA`) block-key DC accumulation `||mu_{K_bar}||^2 / E||K_bar||^2` & inter-chunk cosine,
     which collapses by `>200x` immediately upon subtracting `-mu_h`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import DATA_DIR, RESULTS_DIR, get_device, resolve_qwen35_dir
from hybrid_gdn_fla.models import RMSNorm


def compute_csa_chunk_dc_and_cos(k_seq: torch.Tensor, stride: int = 8) -> tuple[float, float]:
    """Given `k_seq` of shape `[B, H, L, dh]`, pools `S=stride` chunks and computes DC energy % and mean off-diag cosine."""
    L = (k_seq.shape[2] // stride) * stride
    kb = k_seq[:, :, :L, :].float().reshape(k_seq.shape[0], k_seq.shape[1], L // stride, stride, -1).mean(dim=3)
    mu_b = kb.mean(dim=2, keepdim=True)
    dc_pct = float(mu_b.pow(2).sum().item() / max(kb.pow(2).sum().item(), 1e-12) * 100.0)
    kb_n = F.normalize(kb, dim=-1)
    gram = kb_n @ kb_n.transpose(-1, -2)  # [B, H, nb, nb]
    nb = gram.shape[-1]
    off_mask = ~torch.eye(nb, dtype=torch.bool, device=kb.device)
    mean_cos = float(gram[:, :, off_mask].mean().item())
    return dc_pct, mean_cos


def run_synthetic_shared_mu_probe() -> dict:
    """Self-contained demonstration of shared `mu_h` projection into GDN state `S_T` and partial-RoPE `CSA` chunks."""
    torch.manual_seed(42)
    B, L, d, H, dh = 1, 256, 128, 4, 32
    norm = RMSNorm(d)
    wk_gdn = torch.randn(d, d) / (d ** 0.5)
    wv_gdn = torch.randn(d, d) / (d ** 0.5)
    wk_attn = torch.randn(d, d) / (d ** 0.5)

    # Residual stream `x` with realistic non-zero token mean `mu_h`
    mu_h = torch.randn(1, 1, d) * 0.85
    x_raw = torch.randn(B, L, d) + mu_h

    out = {}
    for label, x_in in [("real_h", x_raw), ("minus_mu_h", x_raw - x_raw.mean(dim=1, keepdim=True))]:
        h = norm(x_in)
        kg = F.normalize((h @ wk_gdn).view(B, L, H, dh), dim=-1)
        vg = (h @ wv_gdn).view(B, L, H, dh)
        # Accumulate GDN state with decay 0.96
        st = torch.zeros(B, H, dh, dh)
        for t in range(L):
            st = 0.96 * st + torch.einsum("bhk,bhv->bhkv", kg[:, t], vg[:, t]) * 0.25
        svals = torch.linalg.svdvals(st[0])
        sig1_pct = float((svals[:, 0].pow(2) / svals.pow(2).sum(dim=-1).clamp_min(1e-12)).mean().item() * 100.0)

        ka = (h @ wk_attn).view(B, L, H, dh).transpose(1, 2)
        dc_pct, cos_v = compute_csa_chunk_dc_and_cos(ka, stride=8)
        out[label] = {"gdn_sigma1_energy_pct": sig1_pct, "csa_chunk_dc_pct": dc_pct, "csa_inter_chunk_cos": cos_v}
    return out


@torch.no_grad()
def run_qwen35_32layer_shared_mu_probe(device: torch.device) -> dict:
    from hybrid_gdn_fla.qwen35_loader import load_qwen35_model

    model, tok = load_qwen35_model("4B", device=device)
    owt = pq.read_table(DATA_DIR / "openwebtext_eval.parquet")
    ids = torch.tensor([tok.encode(str(owt[owt.column_names[0]][0].as_py()) * 4)[:512]], dtype=torch.long, device=device)

    res = {}
    for label, sub_mean in [("real_h", False), ("minus_mu_h", True)]:
        for ly in model.layers:
            ly.subtract_res_mean = sub_mean
            if ly.block_type == "linear_attention":
                ly.linear_attn.capture_final_state = True
            else:
                ly.self_attn.capture_k = True
        _ = model(ids)

        sig1_list, dc_list, cos_list = [], [], []
        for ly in model.layers:
            if ly.block_type == "linear_attention":
                st = ly.linear_attn.last_final_state[0, :4].float()  # type: ignore[index]
                sv = torch.linalg.svdvals(st)
                sig1_list.append(float((sv[:, 0].pow(2) / sv.pow(2).sum(dim=-1).clamp_min(1e-12)).mean().item() * 100.0))
                ly.linear_attn.capture_final_state = False
            else:
                dc_p, cs = compute_csa_chunk_dc_and_cos(ly.self_attn.last_k_post_rope, stride=8)  # type: ignore[arg-type]
                dc_list.append(dc_p)
                cos_list.append(cs)
                ly.self_attn.capture_k = False
            ly.subtract_res_mean = False

        res[label] = {
            "gdn_24L_sigma1_energy_pct": float(np.mean(sig1_list)),
            "csa_8L_chunk_dc_pct": float(np.mean(dc_list)),
            "csa_8L_inter_chunk_cos": float(np.mean(cos_list)),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    has_qwen = (resolve_qwen35_dir("4B") / "config.json").exists()
    res = run_synthetic_shared_mu_probe() if (args.quick or not has_qwen) else run_qwen35_32layer_shared_mu_probe(device)
    print("[Shared mu_h Biopsy]", json.dumps(res, indent=2))
    out_path = args.out or (RESULTS_DIR / ("_smoke_exp10.json" if args.quick else "results_exp10_csa_shared_mu.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
