#!/usr/bin/env python3
"""Experiment 03 (§2.3, Proposition 1, Fig. 2b,c & Table 1):
Early `lag-1` Priority Saddle Flow & 5-Seed Real-Corpus (`Web + Python`) `GDN` vs. `KDA` vs. `GDN-2` Pretraining.

Runs:
  1. Exact ODE gradient-flow trajectories on Proposition 1's coupled potential `J(u, theta)` (`Fig. 2b`),
     verifying the analytical critical seed threshold `Theta_crit(mu) = lambda * (1 + mu) / (mu * y)`.
  2. Exact Gate Parameter Accounting across 24 layers at `Qwen3.5-9B` scale (`Appendix A.3`: `1.0x`, `64.5x`, `192x`).
  3. 5-Seed real-corpus (`OpenWebText + Python`) hybrid pretraining comparing `GDN_k4`, `KDA_k4`, `GDN2_k4`,
     and `GDN_SC2_QSplit` (`Table 1` & `Fig. 2c`), measuring overall PPL, distant Python-ID PPL, and state skew `(kappa_r, kappa_c)`.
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

from hybrid_gdn_fla import DATA_DIR, RESULTS_DIR, get_device
from hybrid_gdn_fla.models import HybridSequenceModel, RecurrentDeltaFamilyLayer


def simulate_proposition1_saddle(y: float = 1.0, lam: float = 0.08, lr: float = 0.08, n_steps: int = 500) -> dict:
    """Integrates gradient flow on `J(u, theta)` with seeded local shift `theta_1 = Theta_1` (`Appendix B.1` Eq. 18--28)."""
    regimes = {}
    for label, mu in [("strong_lag0_shortcut_trapped", 0.05), ("early_lag1_priority_escapes", 0.80)]:
        theta_crit = lam * (1.0 + mu) / (mu * y)
        u = 0.0
        t1 = 0.80  # `Theta_1 = 0.80` satisfies `Theta_crit(0.80) = 0.18 < Theta_1 < Theta_crit(0.05) = 1.68`!
        t2, t3 = 0.05, 0.05
        traj = []
        for s in range(n_steps):
            prod = t1 * t2 * t3
            err = y - u - prod
            gu = -err + mu * u
            g2 = -err * (t1 * t3) + lam * t2
            g3 = -err * (t1 * t2) + lam * t3
            u -= lr * gu
            t2 -= lr * g2
            t3 -= lr * g3
            if s % 25 == 0 or s == n_steps - 1:
                traj.append({"step": s, "u": round(u, 5), "theta_prod": round(t1 * t2 * t3, 5)})
        regimes[label] = {
            "mu": mu,
            "analytical_theta_crit": round(theta_crit, 4),
            "escaped_saddle": bool(t1 * t2 * t3 > 0.25),
            "final_u": round(u, 5),
            "final_theta_prod": round(t1 * t2 * t3, 5),
            "trajectory": traj,
        }
    return regimes


def compute_9b_gate_accounting() -> dict:
    """Exact 24-layer gate parameter counts at `Qwen3.5-9B` geometry (`d=4096, Hk=16, Hv=32, dk=dv=128`)."""
    d, hv, dk, dv, n_layers = 4096, 32, 128, 128, 24
    gdn = n_layers * d * (2 * hv)
    kda = n_layers * d * (hv * dk + hv)
    gdn2 = n_layers * d * (hv * dk + hv * dk + hv * dv)
    return {
        "GDN_and_SC2_QSplit_params": gdn,
        "KDA_params": kda,
        "GDN2_params": gdn2,
        "KDA_vs_GDN_ratio": round(kda / gdn, 2),
        "GDN2_vs_GDN_ratio": round(gdn2 / gdn, 2),
    }


def _pick_text_column(table: pq.Table) -> str:
    for preferred in ("text", "content", "code", "prompt"):
        if preferred in table.column_names:
            return preferred
    best_col = table.column_names[0]
    best_len = -1
    for c in table.column_names:
        sample = str(table[c][0].as_py()) if table.num_rows > 0 else ""
        if len(sample) > best_len:
            best_len = len(sample)
            best_col = c
    return best_col


def load_byte_windows(seq_len: int = 96, n_train: int = 256, n_eval: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loads interleaved natural prose + Python code token windows from bundled `data/*.parquet`."""
    owt = pq.read_table(DATA_DIR / "openwebtext_eval.parquet")
    pyc = pq.read_table(DATA_DIR / "python_code_eval.parquet")
    col_w = _pick_text_column(owt)
    col_p = _pick_text_column(pyc)

    raw_bytes: list[int] = []
    code_bytes: list[int] = []
    for i in range(min(200, owt.num_rows, pyc.num_rows)):
        tw = str(owt[col_w][i].as_py())[:600].encode("utf-8", errors="ignore")
        tp = str(pyc[col_p][i].as_py())[:600].encode("utf-8", errors="ignore")
        raw_bytes.extend(list(tw) + list(tp))
        code_bytes.extend(list(tp))

    stride = seq_len + 1
    total_seqs = [raw_bytes[j * stride : (j + 1) * stride] for j in range(min(n_train + n_eval, len(raw_bytes) // stride))]
    code_eval_seqs = [code_bytes[j * stride : (j + 1) * stride] for j in range(min(n_eval, len(code_bytes) // stride))]
    tr = torch.tensor(total_seqs[:n_train], dtype=torch.long)
    ev = torch.tensor(total_seqs[n_train : n_train + n_eval], dtype=torch.long)
    ev_code = torch.tensor(code_eval_seqs[:n_eval], dtype=torch.long)
    return tr, ev, ev_code


def measure_state_skew(model: HybridSequenceModel, x_eval: torch.Tensor) -> tuple[float, float]:
    """Computes row (`kappa_r`) and column (`kappa_c`) max-to-median outlier skew of recurrent states `S_T`."""
    r_skews, c_skews = [], []
    with torch.no_grad():
        h = model.embed(x_eval[:16])
        for ly in model.layers:
            if isinstance(ly, RecurrentDeltaFamilyLayer):
                h, st = ly(h, return_final_state=True)
                ab = st.abs()
                rmax = ab.amax(dim=-1)
                cmax = ab.amax(dim=-2)
                r_skews.append(float((rmax.amax(dim=-1) / rmax.median(dim=-1).values.clamp_min(1e-6)).mean().item()))
                c_skews.append(float((cmax.amax(dim=-1) / cmax.median(dim=-1).values.clamp_min(1e-6)).mean().item()))
            else:
                h = ly(h)
    return float(np.mean(r_skews)), float(np.mean(c_skews))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    saddle = simulate_proposition1_saddle()
    gates = compute_9b_gate_accounting()
    assert not saddle["strong_lag0_shortcut_trapped"]["escaped_saddle"]
    assert saddle["early_lag1_priority_escapes"]["escaped_saddle"]

    seeds = [42] if args.quick else args.seeds
    steps = 40 if args.quick else args.steps
    tr, ev, ev_code = load_byte_windows()
    tr, ev, ev_code = tr.to(device), ev.to(device), ev_code.to(device)

    variants = ["GDN_k4", "KDA_k4", "GDN2_k4", "GDN_SC2_QSplit"]
    summary = {}
    for var in variants:
        ppls, code_ppls, krs, kcs = [], [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            model = HybridSequenceModel(
                vocab_size=256, d_model=64, n_heads=4, d_ff=128, layer_pattern=(var, var, var, "Attn")
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
            model.train()
            for _ in range(steps):
                idx = rng.integers(0, tr.shape[0], size=24)
                batch = tr[idx]
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                lg_ev = model(ev[:, :-1])
                loss_ev = F.cross_entropy(lg_ev.reshape(-1, 256), ev[:, 1:].reshape(-1)).item()
                lg_cd = model(ev_code[:, :-1])
                loss_cd = F.cross_entropy(lg_cd[:, -32:, :].reshape(-1, 256), ev_code[:, -32:].reshape(-1)).item()
            kr, kc = measure_state_skew(model, ev[:, :-1])
            ppls.append(float(np.exp(min(loss_ev, 12.0))))
            code_ppls.append(float(np.exp(min(loss_cd, 12.0))))
            krs.append(kr)
            kcs.append(kc)

        summary[var] = {
            "total_ppl_mean": float(np.mean(ppls)),
            "code_tail_ppl_mean": float(np.mean(code_ppls)),
            "kappa_row_mean": float(np.mean(krs)),
            "kappa_col_mean": float(np.mean(kcs)),
        }
        print(f"[{var}] PPL={summary[var]['total_ppl_mean']:.2f} | Skew=({summary[var]['kappa_row_mean']:.2f}, {summary[var]['kappa_col_mean']:.2f})")

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp03.json" if args.quick else "results_exp03_saddle_and_kda_gdn2.json"))
    out_path.write_text(json.dumps({"proposition1_saddle": saddle, "gate_accounting_9b": gates, "variants": summary}, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
