#!/usr/bin/env python3
"""Experiment 11 (§5.2, Fig. 6b,c & Appendix Table 6):
Eliminating Stride-8 `CSA` Boundary Blind Spots (`phi_K = 7`), Post-Binding `1x` Shared KV, & `16x` Global NoPE.

Runs three receiver co-design experiments:
  1. Stride-8 (`S = 8`) `CSA` phase sensitivity across `phi_K = t_K mod 8 in {0..7}`:
     - `Standalone CSA` (suffers severe boundary blind spot at `phi_K = 7`, where `A` ends Chunk `b` and `B_1` starts `b+1`)
     - `Hybrid GDN + mu_h-centered CSA` (continuous upstream GDN bridges chunk boundaries via `lag-1` for flat recall)
  2. Cross-layer `1x` KV cache sharing: `Post-Binding` (after GDN triplet) vs. `Pre-Binding` (Layer 0) vs. `2x Independent`.
  3. `Global NoPE` (`use_rope=False` in global attention, relying on upstream GDN) zero-shot length extrapolation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import RESULTS_DIR, get_device
from hybrid_gdn_fla.models import HybridSequenceModel


def sample_phase_controlled_batch(
    bs: int, seq_len: int, target_phase: int | None, rng: np.random.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Places cue `A` at offset `t_A` (`t_A mod 8 == target_phase`) and `B_1` at `t_A + 1`, followed by query `A` at `seq_len - 1`."""
    seqs = rng.integers(40, 56, size=(bs, seq_len), dtype=np.int64)
    y = np.zeros(bs, dtype=np.int64)
    for i in range(bs):
        cues = rng.choice(20, size=3, replace=False)
        vals = rng.choice(np.arange(20, 40), size=3, replace=False)
        ph = int(rng.integers(0, 8)) if target_phase is None else target_phase
        base_blk = int(rng.integers(1, max(2, (seq_len - 16) // 8)))
        t_a = base_blk * 8 + ph
        seqs[i, t_a] = cues[0]
        seqs[i, t_a + 1] = vals[0]
        # Distractor pair in a distinct chunk
        t_d = ((base_blk + 2) % max(3, (seq_len - 12) // 8)) * 8 + 2
        if abs(t_d - t_a) >= 3 and t_d + 1 < seq_len - 2:
            seqs[i, t_d] = cues[1]
            seqs[i, t_d + 1] = vals[1]
        seqs[i, -1] = cues[0]
        y[i] = vals[0]
    return torch.tensor(seqs, device=device), torch.tensor(y, device=device)


def run_csa_phase_suite(seed: int, steps: int, device: torch.device) -> dict:
    configs = {
        "Standalone_CSA_NoCenter": dict(
            layer_pattern=("SWA", "Attn"), swa_window=1, csa_block_size=8, csa_top_k_blocks=2, center_csa=False
        ),
        "Hybrid_GDN_Centered_CSA": dict(
            layer_pattern=("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
            csa_block_size=8,
            csa_top_k_blocks=2,
            center_csa=True,
        ),
    }
    out = {}
    for name, kw in configs.items():
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = HybridSequenceModel(vocab_size=60, d_model=64, n_heads=4, d_ff=128, **kw).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        model.train()
        for _ in range(steps):
            xb, yb = sample_phase_controlled_batch(48, 64, None, rng, device)
            loss = F.cross_entropy(model(xb)[:, -1, :], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        phase_accs = []
        with torch.no_grad():
            for ph in range(8):
                xb, yb = sample_phase_controlled_batch(96, 64, ph, rng, device)
                phase_accs.append(float((model(xb)[:, -1, :].argmax(-1) == yb).float().mean().item()))
        out[name] = {"phase_accs": phase_accs, "mean_acc": float(np.mean(phase_accs)), "phi7_boundary_acc": phase_accs[7]}
    return out


def run_kv_sharing_and_nope(seed: int, steps: int, device: torch.device) -> dict:
    pat8 = ("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn") * 2
    kv_res = {}
    for mode in ("none", "pre_binding", "post_binding"):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = HybridSequenceModel(vocab_size=60, d_model=64, n_heads=4, d_ff=128, layer_pattern=pat8, share_kv_mode=mode).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        m.train()
        for _ in range(steps):
            xb, yb = sample_phase_controlled_batch(48, 48, None, rng, device)
            loss = F.cross_entropy(m(xb)[:, -1, :], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            xb, yb = sample_phase_controlled_batch(128, 48, None, rng, device)
            kv_res[mode] = float((m(xb)[:, -1, :].argmax(-1) == yb).float().mean().item())

    # Global NoPE vs Standard RoPE trained at L=32, evaluated zero-shot at 4x/8x length
    nope_res = {}
    for label, use_rope in [("Hybrid_RoPE", True), ("Hybrid_Global_NoPE", False)]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = HybridSequenceModel(
            vocab_size=60,
            d_model=64,
            n_heads=4,
            d_ff=128,
            layer_pattern=("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
            use_rope=use_rope,
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        m.train()
        for _ in range(steps):
            xb, yb = sample_phase_controlled_batch(48, 32, None, rng, device)
            loss = F.cross_entropy(m(xb)[:, -1, :], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            clean_len_scores = {}
            for L_eval in (32, 128, 256):
                xb, yb = sample_phase_controlled_batch(96, L_eval, None, np.random.default_rng(seed + L_eval), device)
                clean_len_scores[f"L{L_eval}"] = float((m(xb)[:, -1, :].argmax(-1) == yb).float().mean().item())
            nope_res[label] = clean_len_scores

    return {"kv_sharing": kv_res, "global_nope_extrapolation": nope_res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    steps = 90 if args.quick else args.steps
    csa = run_csa_phase_suite(args.seed, steps, device)
    kvn = run_kv_sharing_and_nope(args.seed, steps, device)
    res = {"csa_phase_sensitivity": csa, **kvn}
    print("[CSA & Receiver Co-Design]", json.dumps(res, indent=2))
    out_path = args.out or (RESULTS_DIR / ("_smoke_exp11.json" if args.quick else "results_exp11_csa_kv_nope.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
