#!/usr/bin/env python3
"""Experiment 14 (§6 Discussion & Appendix E.1: Pyramidal Cross-Chunk Funnel & Rank Tapering).

Tests how the Key-Composer / Content-Reader division (`lag-1` + `lag-0` -> `K_{B_1}`) guides pyramidal / funnel
hybrid design to eliminate sequential cross-chunk recurrence in the majority of GDN layers:
  1. `Full_CrossChunk_3of3`       : All 3 GDN layers per block run sequential cross-chunk recurrence (`100%` loops).
  2. `Uniform_ChunkLocal_0of3`    : Zero cross-chunk recurrence (`0%` loops; resets state at every `W=16` boundary).
  3. `Pyramidal_Funnel_Pos0_1of3` : Only stage-entry `pos = 0` maintains cross-chunk `lag-0` state recurrence (`33%` loops)
     with tapered intra-triplet rank/width (`pos = 1, 2` run chunk-parallel local `lag-1` splicing, cutting `67%` loops).
  4. `AntiFunnel_Pos2_1of3`       : Inverted allocation (`pos = 0, 1` chunk-local, only `pos = 2` cross-chunk; `33%` loops).
"""
from __future__ import annotations

import argparse
import json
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


class PyramidalTripletHybrid(nn.Module):
    def __init__(
        self,
        vocab_size: int = 48,
        d_model: int = 64,
        n_heads: int = 4,
        chunk_size: int = 16,
        state_rank_cap: tuple[int | None, int | None, int | None] = (None, None, None),
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gdn = nn.ModuleList(
            [RecurrentDeltaFamilyLayer(d_model, n_heads, 2 * d_model, variant="GDN_SC2_QSplit") for _ in range(3)]
        )
        self.attn = GlobalAttentionReceiver(d_model, n_heads, 2 * d_model)
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.chunk_size = chunk_size
        self.state_rank_cap = state_rank_cap

    def forward(
        self,
        ids: torch.Tensor,
        cross_chunk_mask: tuple[bool, bool, bool] = (True, True, True),
    ) -> torch.Tensor:
        x = self.embed(ids)
        cs = self.chunk_size
        for idx, ly in enumerate(self.gdn):
            if cross_chunk_mask[idx]:
                x = ly(x)
            else:
                # 100% chunk-parallel execution (`0` sequential cross-chunk state recurrence)
                chunks = [ly(x[:, s : s + cs]) for s in range(0, x.shape[1], cs)]
                x = torch.cat(chunks, dim=1)
        x = self.attn(x)
        return self.lm_head(self.norm(x))


def sample_cross_chunk_disambig(bs: int, rng: np.random.Generator, device: torch.device):
    """Two candidates span chunk boundaries (`13 -> 16..17` and `29 -> 32..33`); query randomly asks for either."""
    seqs = rng.integers(36, 44, size=(bs, 40), dtype=np.int64)
    y = np.zeros(bs, dtype=np.int64)
    for i in range(bs):
        c1, c2 = rng.choice(12, size=2, replace=False)
        verb = int(rng.integers(12, 18))
        b1, d1 = rng.choice(np.arange(18, 36), size=2, replace=False)
        # Candidate 1: cue in Chunk 0 (`pos 13`), `[verb, b1]` in Chunk 1 (`pos 16..17`)
        seqs[i, 13] = c1
        seqs[i, 16] = verb
        seqs[i, 17] = b1
        # Candidate 2: cue in Chunk 1 (`pos 29`), `[verb, d1]` in Chunk 2 (`pos 32..33`)
        seqs[i, 29] = c2
        seqs[i, 32] = verb
        seqs[i, 33] = d1
        # Randomly query Candidate 1 or Candidate 2 at end of sequence (`pos 38..39`)
        if rng.integers(0, 2) == 0:
            seqs[i, 38] = c1
            seqs[i, 39] = verb
            y[i] = b1
        else:
            seqs[i, 38] = c2
            seqs[i, 39] = verb
            y[i] = d1
    return torch.tensor(seqs, device=device), torch.tensor(y, device=device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    steps = 100 if args.quick else args.steps
    seeds = [42] if args.quick else args.seeds

    schedules = {
        "Full_CrossChunk_3of3": (True, True, True),
        "Uniform_ChunkLocal_0of3": (False, False, False),
        "Pyramidal_Funnel_Pos0_1of3": (True, False, False),
        "AntiFunnel_Pos2_1of3": (False, False, True),
    }
    res = {}
    for name, mask in schedules.items():
        accs = []
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            m = PyramidalTripletHybrid().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            m.train()
            for _ in range(steps):
                xb, yb = sample_cross_chunk_disambig(48, rng, device)
                loss = F.cross_entropy(m(xb, cross_chunk_mask=mask)[:, -1, :], yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                xb, yb = sample_cross_chunk_disambig(128, rng, device)
                acc = float((m(xb, cross_chunk_mask=mask)[:, -1, :].argmax(-1) == yb).float().mean().item())
            accs.append(acc)
        res[name] = {
            "cross_chunk_layers_per_triplet": sum(mask),
            "mean_acc": float(np.mean(accs)),
            "sd_acc": float(np.std(accs)),
            "per_seed": accs,
        }
        print(f"[{name}] cross-chunk={sum(mask)}/3 | mean_acc={np.mean(accs):.2%} +/- {np.std(accs):.2%}")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp14.json" if args.quick else "results_exp14_pyramidal_funnel.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
