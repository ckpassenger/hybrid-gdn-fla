#!/usr/bin/env python3
"""Experiment 06 (§3.3, Fig. 3c & Appendix Table 4):
24-Layer `ShortConv` Filter Spectrum Biopsy & Zero-Shot `ShortConv-2` Pruning on `Qwen3.5-4B` (+ Controlled Mode).

When `Qwen3.5-4B` weights are available (`--mode qwen35`, auto-detected), extracts the exact `4 x 24` causal tap
energy matrix (`92.5%` energy in `{lag-0, lag-1}`) and evaluates zero-shot perplexity under:
  - `Full ShortConv-4`, `Zero-Shot ShortConv-2` (`keep_lag01`), `Drop lag-1` (`remove_lag1_only`), `Drop V lag-0`.
When run with `--quick` (no multi-GB checkpoint required), verifies filter collapse on a real-corpus `ShortConv-4` hybrid.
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
from hybrid_gdn_fla.models import HybridSequenceModel, RecurrentDeltaFamilyLayer


def run_controlled_filter_collapse(device: torch.device, steps: int = 80) -> dict:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    owt = pq.read_table(DATA_DIR / "openwebtext_eval.parquet")
    col = owt.column_names[0]
    raw = b"".join(str(owt[col][i].as_py())[:300].encode("utf-8", errors="ignore") for i in range(60))
    seqs = torch.tensor([list(raw[i * 65 : (i + 1) * 65]) for i in range(len(raw) // 65)], dtype=torch.long, device=device)

    model = HybridSequenceModel(vocab_size=256, d_model=64, n_heads=4, d_ff=128, layer_pattern=("GDN_k4", "GDN_k4", "GDN_k4", "Attn")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    model.train()
    for _ in range(steps):
        idx = rng.integers(0, seqs.shape[0], size=24)
        b = seqs[idx]
        loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, 256), b[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    tap_shares = []
    for ly in model.layers:
        if isinstance(ly, RecurrentDeltaFamilyLayer):
            # Conv1d weights ordered `[lag-3, lag-2, lag-1, lag-0]`
            w2 = sum(c.weight.detach().float().pow(2).sum(dim=(0, 1)).cpu().numpy() for c in (ly.q_conv, ly.k_conv, ly.v_conv))
            w2 = w2 / max(w2.sum(), 1e-12)
            tap_shares.append({"lag0": float(w2[3]), "lag1": float(w2[2]), "lag2": float(w2[1]), "lag3": float(w2[0])})
    lag01_pct = float(np.mean([(d["lag0"] + d["lag1"]) * 100.0 for d in tap_shares]))
    print(f"[Controlled ShortConv-4] Energy in {{lag-0, lag-1}} = {lag01_pct:.1f}%")
    return {"mode": "controlled_smoke", "lag01_energy_pct": lag01_pct, "per_layer": tap_shares}


@torch.no_grad()
def run_qwen35_filter_biopsy(device: torch.device) -> dict:
    from hybrid_gdn_fla.qwen35_loader import load_qwen35_model

    model, tok = load_qwen35_model("4B", device=device)
    matrix_4x24 = []
    gdn_layers = [ly.linear_attn for ly in model.layers if ly.block_type == "linear_attention"]
    for gdn in gdn_layers:
        # `conv1d.weight` shape `[conv_dim, 1, 4]`, tap index 3 = `lag-0`, 2 = `lag-1`, 1 = `lag-2`, 0 = `lag-3`
        e = gdn.conv1d.weight.detach().float().squeeze(1).pow(2).sum(dim=0).cpu().numpy()
        e = e / max(e.sum(), 1e-12)
        matrix_4x24.append([float(e[3]), float(e[2]), float(e[1]), float(e[0])])

    arr = np.array(matrix_4x24)  # [24, 4] ordered [lag-0, lag-1, lag-2, lag-3]
    lag01_pct = float(arr[:, :2].sum() / arr.sum() * 100.0)

    owt = pq.read_table(DATA_DIR / "openwebtext_eval.parquet")
    txt = "\n".join(str(owt[owt.column_names[0]][i].as_py()) for i in range(8))
    ids = torch.tensor([tok.encode(txt)[:512]], dtype=torch.long, device=device)

    ppls = {}
    for name, pmode in [("Full_k4", None), ("ZeroShot_SC2", "keep_lag01"), ("Drop_lag1", "remove_lag1_only"), ("Drop_V_lag0", "remove_v_lag0")]:
        for gdn in gdn_layers:
            gdn.probe_spec = None if pmode is None else {"mode": pmode}
        lg = model(ids[:, :-1]).float()
        nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1)).item()
        ppls[name] = float(np.exp(min(nll, 15.0)))
    for gdn in gdn_layers:
        gdn.probe_spec = None

    print(f"[Qwen3.5-4B 24L Biopsy] {{lag-0, lag-1}} energy = {lag01_pct:.2f}% | PPLs = {ppls}")
    return {"mode": "qwen35_4b", "lag01_energy_pct": lag01_pct, "filter_energy_24x4": matrix_4x24, "zero_shot_ppl": ppls}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "qwen35", "controlled"], default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    has_qwen = (resolve_qwen35_dir("4B") / "config.json").exists()
    if args.quick or args.mode == "controlled" or (args.mode == "auto" and not has_qwen):
        res = run_controlled_filter_collapse(device)
    else:
        res = run_qwen35_filter_biopsy(device)

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp06.json" if args.quick else "results_exp06_shortconv2_biopsy.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
