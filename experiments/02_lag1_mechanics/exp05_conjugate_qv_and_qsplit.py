#!/usr/bin/env python3
"""Experiment 05 (§3.2, Eq. 4 & Fig. 3b):
Conjugate Query vs. Value Shift Routing Across Head-Width Ratios (`1:1` Equal-Width vs. `2:1` Wide-Value).

Tests `Eq. (4)`'s two conjugate rank-one predecessor-shift routes inside GDN:
  - `1:1` equal-width heads (`d_v = d_k`): scarce value channels preserve `lag-0` token identity while `Q` carries `lag-1`.
  - `2:1` wide-value heads (`d_v = 2 * d_k`, as in `Qwen3.5`): abundant value channels split between `lag-0` and `lag-1`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import RESULTS_DIR, get_device
from hybrid_gdn_fla.models import GlobalAttentionReceiver, RMSNorm, RecurrentDeltaFamilyLayer


class WidthRatioHybrid(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, value_expansion: int = 1, variant: str = "GDN_SC2"):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gdn = nn.ModuleList(
            [RecurrentDeltaFamilyLayer(d_model, n_heads, 2 * d_model, variant=variant, value_expansion=value_expansion) for _ in range(3)]
        )
        self.attn = GlobalAttentionReceiver(d_model, n_heads, 2 * d_model)
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, ids: torch.Tensor, keep_route: str = "both") -> torch.Tensor:
        x = self.embed(ids) * math.sqrt(self.d_model)
        saved = []
        if keep_route in ("only_q", "only_v"):
            for ly in self.gdn:
                saved.append((ly.q_conv.weight.data.clone(), ly.k_conv.weight.data.clone(), ly.v_conv.weight.data.clone()))
                ly.k_conv.weight.data[:, 0, :-1] = 0.0
                if keep_route == "only_q":
                    ly.v_conv.weight.data[:, 0, :-1] = 0.0
                else:
                    ly.q_conv.weight.data[:, 0, :-1] = 0.0
        for ly in self.gdn:
            x = ly(x)
        if saved:
            for ly, (wq, wk, wv) in zip(self.gdn, saved):
                ly.q_conv.weight.data.copy_(wq)
                ly.k_conv.weight.data.copy_(wk)
                ly.v_conv.weight.data.copy_(wv)
        x = self.attn(x)
        return self.lm_head(self.norm(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    seeds = [42] if args.quick else args.seeds
    steps = 90 if args.quick else args.steps

    results = {}
    for label, v_exp in [("equal_1to1", 1), ("wide_v_2to1", 2)]:
        route_scores = {"both": [], "only_q": [], "only_v": []}
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            model = WidthRatioHybrid(vocab_size=56, value_expansion=v_exp).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

            def sample_batch(bs: int):
                seqs = np.zeros((bs, 10), dtype=np.int64)
                y = np.zeros(bs, dtype=np.int64)
                for i in range(bs):
                    cues = rng.choice(24, size=3, replace=False)
                    vals = rng.choice(np.arange(24, 48), size=3, replace=False)
                    seqs[i] = [cues[0], vals[0], 48, cues[1], vals[1], 48, cues[2], vals[2], 48, cues[0]]
                    y[i] = vals[0]
                return torch.tensor(seqs, device=device), torch.tensor(y, device=device)

            model.train()
            for _ in range(steps):
                xb, yb = sample_batch(48)
                loss = F.cross_entropy(model(xb)[:, -1, :], yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

            model.eval()
            xb, yb = sample_batch(128)
            with torch.no_grad():
                for rmode in ("both", "only_q", "only_v"):
                    acc = float((model(xb, keep_route=rmode)[:, -1, :].argmax(-1) == yb).float().mean().item())
                    route_scores[rmode].append(acc)
        results[label] = {k: float(np.mean(v)) for k, v in route_scores.items()}
        print(f"[{label}] {results[label]}")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp05.json" if args.quick else "results_exp05_conjugate_routing.json"))
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
