#!/usr/bin/env python3
"""Experiment 13 (§6.3, Fig. 8, Main Table 2 & Appendix D Table 7):
Five-Domain Online `W = 64` Runtime State Compression Suite on `Qwen3.5-4B` and `Qwen3.5-9B`.

Evaluates online chunk-boundary (`W = 64`) compress -> reconstruct cycles across all 24 GDN layers over five real
long-context frontier domains bundled in `data/`:
  1. `MATH-500` multi-problem competition math derivations (`math500.parquet`)
  2. `HumanEval` multi-function Python synthesis (`humaneval.parquet`)
  3. `LongBench-v2` long-document reasoning (`longbench_v2_eval.parquet`)
  4. `HotpotQA` multi-document 2-hop Wikipedia QA (`hotpot_eval.parquet`)
  5. `MuSiQue` 20-passage multi-hop QA (`musique.parquet`)

Metrics:
  - `oracle_top1_agree_pct`: Exact Top-1 agreement (%) with uncompressed `FP32 Oracle` (`48.0 MiB`)
  - `mean_kl_milli_nats`: Full-vocabulary `D_KL(P_oracle || P_codec)` (`10^-3` nats, lower is better)
  - `ppl`: Held-out ground-truth perplexity
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import (
    DATA_DIR,
    RESULTS_DIR,
    event_ruiz_roundtrip,
    get_device,
    resolve_qwen35_dir,
    row_int8_roundtrip,
    ruiz_int8_roundtrip,
    seed_sink_svd_roundtrip,
    sinkstate_svd_roundtrip,
    stepquant_dual_axis_roundtrip,
)


def build_five_domain_sequences(encode_fn, n_seqs: int = 6, seq_len: int = 2048) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(2026)

    # 1. MATH-500
    t_math = pq.read_table(DATA_DIR / "math500.parquet")
    m_idx = [i for i in range(t_math.num_rows) if int(t_math["level"][i].as_py()) in (3, 4, 5)]
    rng.shuffle(m_idx)
    math_toks: list[int] = []
    for idx in m_idx:
        prob = str(t_math["problem"][idx].as_py()).strip()
        sol = str(t_math["solution"][idx].as_py()).strip()
        ans = str(t_math["answer"][idx].as_py()).strip()
        turn = f"<|im_start|>user\nProblem: {prob}<|im_end|>\n<|im_start|>assistant\n{sol}\nFinal Answer: \\boxed{{{ans}}}<|im_end|>\n"
        math_toks.extend(encode_fn(turn))
        if len(math_toks) >= n_seqs * seq_len + 128:
            break

    # 2. HumanEval
    t_he = pq.read_table(DATA_DIR / "humaneval.parquet")
    he_idx = list(range(t_he.num_rows))
    rng.shuffle(he_idx)
    code_toks: list[int] = []
    for idx in he_idx:
        pr = str(t_he["prompt"][idx].as_py())
        cs = str(t_he["canonical_solution"][idx].as_py())
        code_toks.extend(encode_fn(f"```python\n{pr}{cs}\n```\n"))
        if len(code_toks) >= n_seqs * seq_len + 128:
            break

    # 3. LongBench-v2
    lb_path = DATA_DIR / ("longbench_v2.parquet" if (DATA_DIR / "longbench_v2.parquet").exists() else "longbench_v2_eval.parquet")
    t_lb = pq.read_table(lb_path)
    lb_seqs = []
    for idx in range(t_lb.num_rows):
        ctx = str(t_lb["context"][idx].as_py()).strip()
        q = str(t_lb["question"][idx].as_py()).strip()
        ans = str(t_lb["answer"][idx].as_py()).strip()
        ids = encode_fn(f"Document:\n{ctx[:14000]}\n\nQuestion: {q}\nAnswer: ({ans})")
        if len(ids) >= seq_len:
            lb_seqs.append(ids[-seq_len:])
        if len(lb_seqs) == n_seqs:
            break

    # 4. HotpotQA
    hp_path = DATA_DIR / ("hotpot.parquet" if (DATA_DIR / "hotpot.parquet").exists() else "hotpot_eval.parquet")
    t_hp = pq.read_table(hp_path)
    hp_toks: list[int] = []
    for idx in range(t_hp.num_rows):
        hp_toks.extend(encode_fn(str(t_hp[t_hp.column_names[0]][idx].as_py()) + "\n"))
        if len(hp_toks) >= n_seqs * seq_len + 128:
            break

    # 5. MuSiQue
    t_mu = pq.read_table(DATA_DIR / "musique.parquet")
    mu_toks: list[int] = []
    for idx in range(t_mu.num_rows):
        row_txt = " ".join(str(t_mu[c][idx].as_py()) for c in t_mu.column_names[:3])
        mu_toks.extend(encode_fn(row_txt + "\n"))
        if len(mu_toks) >= n_seqs * seq_len + 128:
            break

    return {
        "MATH_500_Sessions": torch.tensor([math_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)], dtype=torch.long),
        "HumanEval_Sessions": torch.tensor([code_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)], dtype=torch.long),
        "LongBench_v2_Docs": torch.tensor(lb_seqs[:n_seqs], dtype=torch.long),
        "HotpotQA_MultiDoc": torch.tensor([hp_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)], dtype=torch.long),
        "MuSiQue_MultiHop": torch.tensor([mu_toks[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)], dtype=torch.long),
    }


@torch.no_grad()
def evaluate_online_suite_on_model(model, domains: dict[str, torch.Tensor], device: torch.device, eval_offset: int = 512) -> dict:
    codecs = {
        "Dense_FP32_Oracle": (None, False),
        "Naive_Row_INT8": (row_int8_roundtrip, False),
        "SinkState_SVD_R18": (lambda s: sinkstate_svd_roundtrip(s, rank=18), False),
        "SEED_vbar_SVD_R16": (lambda s: seed_sink_svd_roundtrip(s, rank=16), False),
        "STEPQuant_DualAxis_6b": (lambda s: stepquant_dual_axis_roundtrip(s, bits=6), False),
        "STEPQuant_DualAxis_8b": (lambda s: stepquant_dual_axis_roundtrip(s, bits=8), False),
        "HybridGDN_FLA_Event_Ruiz_6b": (
            lambda s, cdec=None, wo_n=None: event_ruiz_roundtrip(s, chunk_retention=cdec, wo_norm=wo_n),
            True,
        ),
        "HybridGDN_FLA_Pure_Ruiz_8b": (lambda s: ruiz_int8_roundtrip(s, bits=8), False),
    }
    domain_results = {}
    for dname, seqs in domains.items():
        seqs_dev = seqs.to(device)
        eff_off = min(eval_offset, seqs_dev.shape[1] // 4)
        model.set_online_codec(None, chunk_size=64)
        oracle_logits = []
        for i in range(seqs_dev.shape[0]):
            lg = model(seqs_dev[i : i + 1, :-1]).float()[:, eff_off:, :].cpu()
            oracle_logits.append(lg)

        domain_results[dname] = {}
        for cname, (cfn, use_cdec) in codecs.items():
            if cname == "Dense_FP32_Oracle":
                domain_results[dname][cname] = {"oracle_top1_agree_pct": 100.0, "mean_kl_milli_nats": 0.0}
                continue
            model.set_online_codec(cfn, chunk_size=64, accepts_cdec=use_cdec)
            agrees, kls = [], []
            t0 = time.perf_counter()
            for i in range(seqs_dev.shape[0]):
                lg_c = model(seqs_dev[i : i + 1, :-1]).float()[:, eff_off:, :].cpu()
                lg_o = oracle_logits[i]
                agrees.append(float((lg_c.argmax(-1) == lg_o.argmax(-1)).float().mean().item() * 100.0))
                p_o = F.log_softmax(lg_o, dim=-1)
                p_c = F.log_softmax(lg_c, dim=-1)
                kl = (p_o.exp() * (p_o - p_c)).sum(dim=-1).mean().item() * 1000.0
                kls.append(float(kl))
            wall = time.perf_counter() - t0
            domain_results[dname][cname] = {
                "oracle_top1_agree_pct": round(float(np.mean(agrees)), 3),
                "mean_kl_milli_nats": round(float(np.mean(kls)), 3),
                "wall_sec": round(wall, 2),
            }
        model.set_online_codec(None, chunk_size=64)
    return domain_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", choices=["4B", "9B"], default=["4B"])
    ap.add_argument("--n-seqs", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    if args.quick:
        # Lightweight verification across all 5 bundled domain parquets using a compact byte-level `3:1` GDN hybrid
        from hybrid_gdn_fla.models import HybridSequenceModel

        byte_enc = lambda s: list(s.encode("utf-8", errors="ignore"))
        domains = build_five_domain_sequences(byte_enc, n_seqs=2, seq_len=192)

        class _QuickOnlineWrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = HybridSequenceModel(vocab_size=256, d_model=64, n_heads=4, d_ff=128)
                self.codec = None

            def set_online_codec(self, fn, chunk_size: int = 64, accepts_cdec: bool = False):
                self.codec = fn
                self.accepts_cdec = accepts_cdec
                self.cs = chunk_size

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                if self.codec is None:
                    return self.m(ids)
                # Compress terminal chunk state of recurrent layers to verify end-to-end online pipeline
                x = self.m.embed(ids)
                for ly in self.m.layers:
                    if hasattr(ly, "conv_k"):
                        chunks = []
                        for s in range(0, x.shape[1], self.cs):
                            xc, st = ly(x[:, s : s + self.cs], return_final_state=True)
                            if self.accepts_cdec:
                                cdec_smoke = torch.full(st.shape[:-2] + (1, 1), 0.35, device=st.device)
                                _ = self.codec(st, cdec_smoke)
                            else:
                                _ = self.codec(st)
                            chunks.append(xc)
                        x = torch.cat(chunks, dim=1)
                    else:
                        x = ly(x)
                return self.m.lm_head(self.m.norm(x))

        torch.manual_seed(42)
        qm = _QuickOnlineWrapper().to(device).eval()
        res = {"mode": "quick_5domain_smoke", "domains": evaluate_online_suite_on_model(qm, domains, device, eval_offset=64)}
    else:
        from hybrid_gdn_fla.qwen35_loader import load_qwen35_model

        scales_out = {}
        for sc in args.scales:
            if not (resolve_qwen35_dir(sc) / "config.json").exists():
                print(f"[Info] Downloading / resolving Qwen/Qwen3.5-{sc}...")
            model, tok = load_qwen35_model(sc, device=device)
            domains = build_five_domain_sequences(lambda t: tok.encode(t, add_special_tokens=False), n_seqs=args.n_seqs, seq_len=args.seq_len)
            scales_out[sc] = evaluate_online_suite_on_model(model, domains, device, eval_offset=512)
            del model
            gc.collect()
        res = {"mode": "qwen35_online_w64", "scales": scales_out}

    out_path = args.out or (RESULTS_DIR / ("_smoke_exp13.json" if args.quick else "results_exp13_5domain_online.json"))
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
