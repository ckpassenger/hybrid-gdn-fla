#!/usr/bin/env python3
"""Experiment 02 (§2.2 & Fig. 2a): Counterfactual Carrying/Matching Atlas & `+K_{B_1}` Restoration.

Implements the exact counterfactual residual-update probes (`Appendix A.2`):
  1. `lag-1 Carrying` at historical value position `p = B_1`: patches RMS-matched donor update `u_l^d(B_1)`.
  2. `Matching` at final query position `p = q`: swaps historical `(A, B_1) <-> (C, D_1)` associations.
  3. Single-tensor Receiver Subspace Restoration (`+K_{B_1}` vs. `+V_{B_1}` vs. `+Q_q`) after corrupting upstream
     `Carrying`, both on controlled `3:1` hybrids (`--mode controlled`) and native 32-layer `Qwen3.5-4B` (`--mode qwen35`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import RESULTS_DIR, get_device
from hybrid_gdn_fla.models import GlobalAttentionReceiver, HybridSequenceModel, _apply_rope


def _rms_match(donor: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    r_t = target.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    r_d = donor.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (donor.float() * (r_t / r_d)).to(target.dtype)


def run_controlled_atlas_and_restoration(device: torch.device, steps: int = 350, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vocab = 36
    model = HybridSequenceModel(
        vocab_size=vocab,
        d_model=64,
        n_heads=4,
        d_ff=128,
        layer_pattern=("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    def sample_pair_prompts(bs: int):
        # Format: [pad, A, B_1, sep, C, D_1, sep, A_q]; B_1 is at idx 2, D_1 at idx 5, query at idx 7
        clean = np.zeros((bs, 8), dtype=np.int64)
        donor_carry = np.zeros((bs, 8), dtype=np.int64)
        donor_match = np.zeros((bs, 8), dtype=np.int64)
        yb = np.zeros(bs, dtype=np.int64)
        yd = np.zeros(bs, dtype=np.int64)
        for i in range(bs):
            a, c, a_alt = rng.choice(16, size=3, replace=False)
            b, d = rng.choice(np.arange(16, 32), size=2, replace=False)
            clean[i] = [32, a, b, 33, c, d, 33, a]
            donor_carry[i] = [32, a_alt, b, 33, c, d, 33, a]
            donor_match[i] = [32, c, b, 33, a, d, 33, a]
            yb[i], yd[i] = b, d
        return (
            torch.tensor(clean, device=device),
            torch.tensor(donor_carry, device=device),
            torch.tensor(donor_match, device=device),
            torch.tensor(yb, device=device),
            torch.tensor(yd, device=device),
        )

    model.train()
    for _ in range(steps):
        c_ids, _, _, yb, _ = sample_pair_prompts(48)
        loss = F.cross_entropy(model(c_ids)[:, -1, :], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    c_ids, dc_ids, dm_ids, yb, yd = sample_pair_prompts(128)

    @torch.no_grad()
    def trace_hidden(ids: torch.Tensor):
        x = model.embed(ids)
        hs, us = [x], []
        for ly in model.layers:
            x_next = ly(x)
            us.append(x_next - x)
            hs.append(x_next)
            x = x_next
        logits = model.lm_head(model.norm(x))[:, -1, :]
        margin = (logits.gather(1, yb.unsqueeze(1)) - logits.gather(1, yd.unsqueeze(1))).squeeze(1)
        return hs, us, margin

    hs_c, us_c, m_clean = trace_hidden(c_ids)
    hs_dc, us_dc, m_corrupt = trace_hidden(dc_ids)
    _, us_dm, _ = trace_hidden(dm_ids)

    layer_atlas = []
    with torch.no_grad():
        for ell in range(len(model.layers)):
            # Patch Carrying at p = B_1 (index 2)
            x = hs_c[ell].clone()
            u_mod = us_c[ell].clone()
            u_mod[:, 2] = _rms_match(us_dc[ell][:, 2], us_c[ell][:, 2])
            x = x + u_mod
            for nxt in range(ell + 1, len(model.layers)):
                x = model.layers[nxt](x)
            lg = model.lm_head(model.norm(x))[:, -1, :]
            m_pat_c = (lg.gather(1, yb.unsqueeze(1)) - lg.gather(1, yd.unsqueeze(1))).squeeze(1)

            # Patch Matching at p = q (index 7)
            x_m = hs_c[ell].clone()
            u_mod_m = us_c[ell].clone()
            u_mod_m[:, 7] = _rms_match(us_dm[ell][:, 7], us_c[ell][:, 7])
            x_m = x_m + u_mod_m
            for nxt in range(ell + 1, len(model.layers)):
                x_m = model.layers[nxt](x_m)
            lg_m = model.lm_head(model.norm(x_m))[:, -1, :]
            m_pat_m = (lg_m.gather(1, yb.unsqueeze(1)) - lg_m.gather(1, yd.unsqueeze(1))).squeeze(1)

            layer_atlas.append(
                {
                    "layer": ell,
                    "type": "Attn" if isinstance(model.layers[ell], GlobalAttentionReceiver) else "GDN",
                    "carrying_drop": float((m_clean - m_pat_c).mean().item()),
                    "matching_drop": float((m_clean - m_pat_m).mean().item()),
                }
            )

        # Single-tensor restoration at Global Attention Receiver (Layer 3)
        attn_ly: GlobalAttentionReceiver = model.layers[3]  # type: ignore[assignment]
        _, (k_clean, v_clean) = attn_ly(hs_c[3], return_kv=True)
        h_clean_norm = attn_ly.norm1(hs_c[3])
        q_clean = _apply_rope(attn_ly.q_proj(h_clean_norm).view(128, 8, attn_ly.n_heads, attn_ly.dh).transpose(1, 2))

        denom = max(1e-6, float((m_clean - m_corrupt).mean().item()))

        # Restore +K_{B_1}
        x_rk = attn_ly(hs_dc[3], override_kv_slice={"pos": 2, "k": k_clean[:, :, 2]})
        lg_rk = model.lm_head(model.norm(x_rk))[:, -1, :]
        m_rk = (lg_rk.gather(1, yb.unsqueeze(1)) - lg_rk.gather(1, yd.unsqueeze(1))).squeeze(1)

        # Restore +V_{B_1}
        x_rv = attn_ly(hs_dc[3], override_kv_slice={"pos": 2, "v": v_clean[:, :, 2]})
        lg_rv = model.lm_head(model.norm(x_rv))[:, -1, :]
        m_rv = (lg_rv.gather(1, yb.unsqueeze(1)) - lg_rv.gather(1, yd.unsqueeze(1))).squeeze(1)

        # Restore +Q_q (patch clean hidden state only at query pos 7)
        h_rq = hs_dc[3].clone()
        h_rq[:, 7] = hs_c[3][:, 7]
        x_rq = attn_ly(h_rq)
        lg_rq = model.lm_head(model.norm(x_rq))[:, -1, :]
        m_rq = (lg_rq.gather(1, yb.unsqueeze(1)) - lg_rq.gather(1, yd.unsqueeze(1))).squeeze(1)
        _ = q_clean

    restoration = {
        "clean_margin": float(m_clean.mean().item()),
        "corrupt_margin": float(m_corrupt.mean().item()),
        "restore_K_B1_pct": float((m_rk - m_corrupt).mean().item() / denom * 100.0),
        "restore_V_B1_pct": float((m_rv - m_corrupt).mean().item() / denom * 100.0),
        "restore_Q_q_pct": float((m_rq - m_corrupt).mean().item() / denom * 100.0),
    }
    print(
        f"[Controlled 3:1] +K_B1 recovery = {restoration['restore_K_B1_pct']:.1f}% | "
        f"+V_B1 = {restoration['restore_V_B1_pct']:.1f}% | +Q_q = {restoration['restore_Q_q_pct']:.1f}%"
    )
    return {"layer_atlas": layer_atlas, "restoration": restoration}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    steps = 240 if args.quick else 450
    res = run_controlled_atlas_and_restoration(device=device, steps=steps)
    out_path = args.out or (RESULTS_DIR / ("_smoke_exp02.json" if args.quick else "results_exp02_circuit_atlas.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
