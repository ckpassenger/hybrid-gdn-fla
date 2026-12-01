#!/usr/bin/env python3
"""Experiment 01 (§1 Eq. 1 & Fig. 1b): Multi-Pair Associative Recall Ceiling Across Paradigms.

Compares across stored key-value pair count `M in {1, 2, 4, 8, 12, 16, 24, 32}` (`d_k = 8`, `H = 4` heads):
  1. Analytical Standalone Linear RNN Superposition Ceiling (`Eq. 1` Gaussian cross-talk integral)
  2. Empirical Standalone Linear RNN (`4` recurrent layers, `0` global attention)
  3. Uniform 2-Hop Induction-Head Transformer (`4` global attention layers, `100%` KV cache)
  4. `3:1` Hybrid (`3` GDN layers + `1` global attention receiver, `25%` KV cache)
  5. `3:1` Hybrid without `lag-1` predecessor shift (`conv_k = 1`, pure `lag-0` state shortcut)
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
from hybrid_gdn_fla.models import HybridSequenceModel


def analytical_rnn_ceiling(m_pairs: int, d_k: int, vocab_size: int) -> float:
    """Computes `Eq. (1)`: `E_{z ~ N(0,1)}[ Phi(sqrt(d_k / (M - 1)) + z)^{V - 1} ]` via Gauss-Hermite quadrature."""
    if m_pairs <= 1:
        return 1.0
    snr = math.sqrt(float(d_k) / float(m_pairs - 1))
    xs, ws = np.polynomial.hermite.hermgauss(64)
    zs = xs * math.sqrt(2.0)
    probs = 0.5 * (1.0 + np.vectorize(math.erf)((snr + zs) / math.sqrt(2.0)))
    return float(np.sum((ws / math.sqrt(math.pi)) * (probs ** (vocab_size - 1))))


def sample_multipair_batch(
    batch_size: int, m_pairs: int, vocab_cues: int, vocab_vals: int, rng: np.random.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generates `[c_1, v_1, sep, ..., c_M, v_M, sep, c_q]` associative recall sequences."""
    sep_tok = vocab_cues + vocab_vals
    seqs = np.zeros((batch_size, m_pairs * 3 + 1), dtype=np.int64)
    targets = np.zeros(batch_size, dtype=np.int64)
    for b in range(batch_size):
        cues = rng.choice(vocab_cues, size=m_pairs, replace=False)
        vals = rng.integers(vocab_cues, vocab_cues + vocab_vals, size=m_pairs)
        for i in range(m_pairs):
            seqs[b, 3 * i] = cues[i]
            seqs[b, 3 * i + 1] = vals[i]
            seqs[b, 3 * i + 2] = sep_tok
        q_idx = int(rng.integers(0, m_pairs))
        seqs[b, -1] = cues[q_idx]
        targets[b] = vals[q_idx]
    return torch.tensor(seqs, device=device), torch.tensor(targets, device=device)


def run_arm(
    pattern: tuple[str, ...],
    seed: int,
    m_eval: list[int],
    steps: int,
    device: torch.device,
    d_model: int = 32,
    n_heads: int = 4,
) -> dict[str, dict[str, float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vocab_cues, vocab_vals = 16, 16
    vocab_total = vocab_cues + vocab_vals + 2
    model = HybridSequenceModel(
        vocab_size=vocab_total, d_model=d_model, n_heads=n_heads, d_ff=2 * d_model, layer_pattern=pattern
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    model.train()
    for step in range(steps):
        m_tr = int(rng.choice([2, 4, 6, 8]))
        x, y = sample_multipair_batch(32, m_tr, vocab_cues, vocab_vals, rng, device)
        logits = model(x)[:, -1, :]
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    out = {}
    with torch.no_grad():
        for m in m_eval:
            x, y = sample_multipair_batch(128, m, vocab_cues, vocab_vals, rng, device)
            logits = model(x)[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            acc = float((logits.argmax(dim=-1) == y).float().mean().item())
            p_true = float(probs.gather(1, y.unsqueeze(1)).mean().item())
            out[str(m)] = {"acc": acc, "prob": p_true}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--quick", action="store_true", help="Fast 1-seed verification smoke run")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    seeds = [42] if args.quick else args.seeds
    steps = 220 if args.quick else args.steps
    m_eval = [1, 2, 4, 8, 12, 16] if args.quick else [1, 2, 4, 8, 12, 16]

    arms = {
        "1_Standalone_RNN_Direct": ("GDN_k4", "GDN_k4", "GDN_k4", "GDN_k4"),
        "2_Transformer_2Hop_IH": ("Attn", "Attn", "Attn", "Attn"),
        "3_Hybrid_3to1_Bind_Match": ("GDN_SC2_QSplit", "GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"),
        "4_Hybrid_StateShortcut_NoLag1": ("GDN_NoLag1", "GDN_NoLag1", "GDN_NoLag1", "Attn"),
    }

    theory = {str(m): analytical_rnn_ceiling(m, d_k=8, vocab_size=40) for m in m_eval}
    per_seed = []
    for sd in seeds:
        sd_res = {name: run_arm(pat, sd, m_eval, steps, device) for name, pat in arms.items()}
        per_seed.append({"seed": sd, "arms": sd_res})
        print(f"[Seed {sd}] M={m_eval[-1]} Acc: " + ", ".join(f"{k}={v[str(m_eval[-1])]['acc']:.2%}" for k, v in sd_res.items()))

    summary = {}
    for name in arms:
        summary[name] = {}
        for m in m_eval:
            accs = [ps["arms"][name][str(m)]["acc"] for ps in per_seed]
            probs = [ps["arms"][name][str(m)]["prob"] for ps in per_seed]
            summary[name][str(m)] = {
                "acc_mean": float(np.mean(accs)),
                "acc_sd": float(np.std(accs)),
                "prob_mean": float(np.mean(probs)),
                "prob_sd": float(np.std(probs)),
            }

    payload = {"m_eval": m_eval, "analytical_eq1_ceiling": theory, "summary": summary, "per_seed": per_seed}
    out_path = args.out or (RESULTS_DIR / ("_smoke_exp01.json" if args.quick else "results_exp01_recall_ceiling.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
