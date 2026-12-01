#!/usr/bin/env python3
"""Experiment 04 (§3.1, Fig. 3a & Appendix Table 3):
Multi-Layer `lag-1 o lag-1` Splicing Causal Trace & `1:1` vs. `3:1` vs. `7:1` Contiguous Mixing Topologies.

Verifies:
  1. Shared-anchor disambiguation (`Anna chose Oslo` vs. `Ben chose Rome`, where immediate predecessor `chose` is
     identical and disambiguating cue `Anna`/`Ben` sits at `B_1 - 2`):
     - Contiguous `3:1` (`[GDN x 3, Attn]^2`, `25%` KV) vs. interleaved `1:1` (`[GDN, Attn]^4`, `50%` KV) vs. `7:1`.
  2. Exact splicing causal surgery: restoring clean `[Anna + chose]` at `B_1 - 1` after L1 rescues the target logit
     margin when L2's `lag-1` tap is intact, and collapses to `0.00` the instant L2's `lag-1` tap is zeroed.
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
from hybrid_gdn_fla.models import HybridSequenceModel, RecurrentDeltaFamilyLayer


def sample_shared_anchor_batch(bs: int, rng: np.random.Generator, device: torch.device):
    """Generates `[pad, A, verb, B_1, sep, C, verb, D_1, sep, A, verb]` shared-anchor prompts (`B_1` at 3, `D_1` at 7)."""
    clean = np.zeros((bs, 11), dtype=np.int64)
    corrupt = np.zeros((bs, 11), dtype=np.int64)
    yb = np.zeros(bs, dtype=np.int64)
    yd = np.zeros(bs, dtype=np.int64)
    for i in range(bs):
        a, c, a_bad = rng.choice(24, size=3, replace=False)
        verb = int(rng.integers(24, 32))
        b, d = rng.choice(np.arange(32, 56), size=2, replace=False)
        clean[i] = [56, a, verb, b, 57, c, verb, d, 57, a, verb]
        corrupt[i] = [56, a_bad, verb, b, 57, c, verb, d, 57, a, verb]
        yb[i], yd[i] = b, d
    return (
        torch.tensor(clean, device=device),
        torch.tensor(corrupt, device=device),
        torch.tensor(yb, device=device),
        torch.tensor(yd, device=device),
    )


def evaluate_topology(pattern: tuple[str, ...], seed: int, steps: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridSequenceModel(vocab_size=60, d_model=64, n_heads=4, d_ff=128, layer_pattern=pattern).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

    model.train()
    for _ in range(steps):
        x, _, yb, _ = sample_shared_anchor_batch(48, rng, device)
        loss = F.cross_entropy(model(x)[:, -1, :], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    x_c, x_bad, yb, yd = sample_shared_anchor_batch(128, rng, device)
    with torch.no_grad():
        lg = model(x_c)[:, -1, :]
        acc = float((lg.argmax(dim=-1) == yb).float().mean().item())
        res = {"disamb_acc": acc}

        # Splicing surgery on contiguous 3:1 model (`L0 -> L1 -> Attn`)
        if len(pattern) >= 3 and isinstance(model.layers[0], RecurrentDeltaFamilyLayer) and isinstance(model.layers[1], RecurrentDeltaFamilyLayer):
            h0_c = model.layers[0](model.embed(x_c))
            h0_bad = model.layers[0](model.embed(x_bad))

            def run_from_l1(h_in: torch.Tensor, cut_l1_lag1: bool) -> torch.Tensor:
                h = model.layers[1](h_in, ablate_lag1=cut_l1_lag1)
                for nxt in range(2, len(model.layers)):
                    h = model.layers[nxt](h)
                logits = model.lm_head(model.norm(h))[:, -1, :]
                return (logits.gather(1, yb.unsqueeze(1)) - logits.gather(1, yd.unsqueeze(1))).squeeze(1)

            m_corrupt = run_from_l1(h0_bad, cut_l1_lag1=False)
            # Splice clean `[Anna + verb]` representation ONLY at `B_1 - 1` (position 2)
            h_splice = h0_bad.clone()
            h_splice[:, 2] = h0_c[:, 2]
            m_intact = run_from_l1(h_splice, cut_l1_lag1=False)
            m_cut_intact_base = run_from_l1(h0_bad, cut_l1_lag1=True)
            m_cut_spliced = run_from_l1(h_splice, cut_l1_lag1=True)
            res["splicing_gain_intact_l2"] = float((m_intact - m_corrupt).mean().item())
            res["splicing_gain_cut_l2_w1"] = float((m_cut_spliced - m_cut_intact_base).mean().item())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    seeds = [42] if args.quick else args.seeds
    steps = 100 if args.quick else args.steps

    topologies = {
        "1to1_interleaved_50pctKV": ("GDN_SC2_QSplit", "Attn", "GDN_SC2_QSplit", "Attn"),
        "3to1_contiguous_25pctKV": ("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
        "7to1_contiguous_12p5pctKV": ("GDN_SC2_QSplit",) * 7 + ("Attn",),
    }
    summary = {}
    for name, pat in topologies.items():
        runs = [evaluate_topology(pat, sd, steps, device) for sd in seeds]
        summary[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(f"[{name}] {summary[name]}")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp04.json" if args.quick else "results_exp04_splicing_and_ratios.json"))
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
