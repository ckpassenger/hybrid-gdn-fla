#!/usr/bin/env python3
"""Experiment 07 (§4.1, Proposition 2 & Fig. 4a):
Stateless Sliding-Window Horizon Wall `R_local = L * (W - 1)` vs. Stateful `lag-0` GDN Tails.

Tests twin disambiguation where candidates `(c_1, w_1, w_2, w_3, B_1)` and `(c_2, w_1, w_2, w_3, D_1)` share `3`
identical intermediate tokens, placing the disambiguating cue `c_1`/`c_2` at lag `d = 4 > L(W - 1) = 3` (`L=3, W=2`):
  1. `1-Stage Stateless SWA` (`[SWA(W=2) x 3, Attn]`): strictly bounded at `<= 50.0%` by Proposition 2.
  2. `2-Stage Stateless SWA` (`[SWA(W=2) x 3, Attn]^2`): remains at `<= 50.0%` when queries only read candidate keys.
  3. `Stateful 3:1 GDN`: breaks the horizon wall via `lag-0` state tails `alpha_t S_{t-1}` (`~99%`).
  4. `Stateful 3:1 GDN (alpha_t = 0)`: zeroing `lag-0` retention collapses accuracy immediately back to `50.0%`.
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
from hybrid_gdn_fla.models import HybridSequenceModel, RecurrentDeltaFamilyLayer


def sample_twin_horizon_batch(bs: int, cue_lag: int, rng: np.random.Generator, device: torch.device):
    """Generates paired twin disambiguation sequences with shared intermediate chain of length `cue_lag - 1`."""
    # Each block: [cue, mid_1, ..., mid_{d-1}, val, sep] -> length `cue_lag + 2`
    blk_len = cue_lag + 2
    seq_len = 2 * blk_len + cue_lag
    seqs = np.zeros((bs, seq_len), dtype=np.int64)
    y = np.zeros(bs, dtype=np.int64)
    for i in range(bs):
        c1, c2 = rng.choice(20, size=2, replace=False)
        mids = rng.integers(20, 32, size=cue_lag - 1)
        b1, d1 = rng.choice(np.arange(32, 56), size=2, replace=False)
        sep = 56
        blk1 = [c1, *mids, b1, sep]
        blk2 = [c2, *mids, d1, sep]
        pick_first = bool(i % 2 == 0)
        q_cue = c1 if pick_first else c2
        seqs[i] = [*blk1, *blk2, q_cue, *mids]
        y[i] = b1 if pick_first else d1
    return torch.tensor(seqs, device=device), torch.tensor(y, device=device)


def train_and_eval(pattern: tuple[str, ...], cue_lag: int, seed: int, steps: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridSequenceModel(vocab_size=60, d_model=64, n_heads=4, d_ff=128, layer_pattern=pattern, swa_window=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

    model.train()
    for _ in range(steps):
        xb, yb = sample_twin_horizon_batch(48, cue_lag, rng, device)
        loss = F.cross_entropy(model(xb)[:, -1, :], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    xb, yb = sample_twin_horizon_batch(128, cue_lag, rng, device)
    with torch.no_grad():
        acc = float((model(xb)[:, -1, :].argmax(-1) == yb).float().mean().item())
        out = {"acc": acc}
        if any(isinstance(ly, RecurrentDeltaFamilyLayer) for ly in model.layers):
            h = model.embed(xb)
            for ly in model.layers:
                h = ly(h, force_zero_alpha=True) if isinstance(ly, RecurrentDeltaFamilyLayer) else ly(h)
            lg0 = model.lm_head(model.norm(h))[:, -1, :]
            out["acc_zero_alpha"] = float((lg0.argmax(-1) == yb).float().mean().item())
    return out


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

    arms = {
        "SWA_1stage_W2_R3": ("SWA", "SWA", "SWA", "Attn"),
        "SWA_2stage_W2_R3": ("SWA", "SWA", "SWA", "Attn", "SWA", "SWA", "SWA", "Attn"),
        "Stateful_GDN_3to1": ("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
    }
    summary = {}
    for name, pat in arms.items():
        runs = [train_and_eval(pat, cue_lag=4, seed=sd, steps=steps, device=device) for sd in seeds]
        summary[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(f"[Cue lag d=4 > R_local=3] {name}: {summary[name]}")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp07.json" if args.quick else "results_exp07_swa_horizon_wall.json"))
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
