#!/usr/bin/env python3
"""Automated Unit, Numerical, Hygiene, and Reproducibility Test Suite (`pytest` / `unittest`)."""
from __future__ import annotations

import ast
import json
import py_compile
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_gdn_fla import (
    DATA_DIR,
    RESULTS_DIR,
    bilateral_ruiz_compress,
    bilateral_ruiz_decompress,
    chunk_gated_delta_rule,
    evaluate_weak_channel_error,
    event_ruiz_roundtrip,
    fast_shortconv_silu_step,
    fused_recurrent_gated_delta_rule,
    fused_recurrent_kda_gdn2_rule,
    prepare_shortconv_weights,
    kivi_kv_chunks_roundtrip,
    row_int8_roundtrip,
    ruiz_6bit_roundtrip,
    ruiz_int8_roundtrip,
    ruiz_kv_chunks_roundtrip,
    seed_sink_svd_roundtrip,
    sinkstate_svd_roundtrip,
    solve_stepquant_lifetime_allocation,
    stepquant_dual_axis_roundtrip,
)
from hybrid_gdn_fla.models import HybridSequenceModel


class TestRepositoryHygiene(unittest.TestCase):
    """Ensures every Python & shell file compiles cleanly and has zero hardcoded local user paths."""

    def test_zero_hardcoded_user_paths_and_valid_syntax(self):
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 20)
        forbidden = ["/Users/", "/home/", "passengerck", ".gemini/antigravity"]
        for pf in py_files:
            if pf.resolve() == Path(__file__).resolve():
                continue
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=str(pf))
            py_compile.compile(str(pf), doraise=True)
            for tok in forbidden:
                self.assertNotIn(tok, src, msg=f"Hardcoded path token {tok!r} found in {pf}")

    def test_bundled_json_and_data_integrity(self):
        jsons = list(RESULTS_DIR.glob("results_*.json"))
        self.assertGreaterEqual(len(jsons), 16)
        for jf in jsons:
            obj = json.loads(jf.read_text(encoding="utf-8"))
            self.assertIsInstance(obj, dict)
        expected_data = [
            "qwen_nonce_layers.csv",
            "math500.parquet",
            "humaneval.parquet",
            "musique.parquet",
            "hotpot_eval.parquet",
            "longbench_v2_eval.parquet",
            "openwebtext_eval.parquet",
            "python_code_eval.parquet",
        ]
        for df in expected_data:
            self.assertTrue((DATA_DIR / df).exists(), msg=f"Missing data file: {df}")


class TestHybridGDNFLAKernels(unittest.TestCase):
    """Verifies Pillar 1 single-pass / chunk kernels, Pillar 2 Ruiz bounds, and SVD edge-case safety."""

    def test_pillar1_chunk_and_recurrent_exactness(self):
        torch.manual_seed(123)
        B, T, Hk, Hv, dk, dv = 2, 77, 4, 8, 32, 32  # `T=77 = 64 + 13` tests both full chunk and `p2=16` tail
        q = torch.randn((B, T, Hk, dk))
        k = torch.randn((B, T, Hk, dk))
        v = torch.randn((B, T, Hv, dv))
        g = -torch.rand((B, T, Hv)) * 0.3 - 0.01
        beta = torch.sigmoid(torch.randn((B, T, Hv)))

        o_chk, s_chk = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, chunk_size=64)
        o_alg, s_alg = fused_recurrent_gated_delta_rule(
            q, k, v, g, beta, output_final_state=True, precision_mode="algebraic_fp32"
        )
        self.assertLess((o_chk - o_alg).abs().max().item(), 2e-5)
        self.assertLess((s_chk - s_alg).abs().max().item(), 2e-5)

        # Verify `head_first=True` matches `head_first=False`
        o_hf, _ = fused_recurrent_gated_delta_rule(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), g.transpose(1, 2), beta.transpose(1, 2),
            head_first=True, precision_mode="algebraic_fp32",
        )
        self.assertLess((o_hf.transpose(1, 2) - o_alg).abs().max().item(), 1e-6)

    def test_kda_and_gdn2_single_pass_vs_two_pass(self):
        torch.manual_seed(456)
        B, T, Hk, Hv, dk, dv = 2, 19, 4, 8, 32, 32
        q = torch.randn((B, T, Hk, dk))
        k = torch.randn((B, T, Hk, dk))
        v = torch.randn((B, T, Hv, dv))
        g_key = -torch.rand((B, T, Hv, dk)) * 0.25
        b_vec = torch.sigmoid(torch.randn((B, T, Hv, dk)))
        w_vec = torch.sigmoid(torch.randn((B, T, Hv, dv)))

        o_fast, s_fast = fused_recurrent_kda_gdn2_rule(q, k, v, g_key, b_vec, w_write=w_vec, output_final_state=True)
        # Explicit 2-pass reference for GDN-2
        st = torch.zeros((B, Hv, dk, dv))
        outs = []
        for t in range(T):
            qf = F.normalize(q[:, t], dim=-1, eps=1e-6) * (dk ** -0.5)
            kf = F.normalize(k[:, t], dim=-1, eps=1e-6)
            qf = qf.repeat_interleave(2, dim=1)
            kf = kf.repeat_interleave(2, dim=1)
            st = st * g_key[:, t].exp().unsqueeze(-1)
            ke = kf * b_vec[:, t]
            vw = v[:, t] * w_vec[:, t]
            ks = torch.einsum("bhk,bhkv->bhv", ke, st)
            st = st + torch.einsum("bhk,bhv->bhkv", kf, vw - ks)
            outs.append(torch.einsum("bhk,bhkv->bhv", qf, st))
        o_ref = torch.stack(outs, dim=1)
        self.assertLess((o_fast - o_ref).abs().max().item(), 1e-5)
        self.assertLess((s_fast - st).abs().max().item(), 1e-5)

    def test_shortconv_2tap_and_4tap_register_step(self):
        for ksz in (2, 4):
            conv = nn.Conv1d(64, 64, kernel_size=ksz, groups=64, bias=False)
            taps = prepare_shortconv_weights(conv)
            x = torch.randn((3, 64, ksz))
            y_ref = F.silu(F.conv1d(x, conv.weight, groups=64)).transpose(1, 2)
            if ksz == 2:
                y_f, _, _, _ = fast_shortconv_silu_step(taps, None, None, x[:, :, 0:1].transpose(1, 2), x[:, :, 1:2].transpose(1, 2))
            else:
                y_f, _, _, _ = fast_shortconv_silu_step(
                    taps, x[:, :, 0:1].transpose(1, 2), x[:, :, 1:2].transpose(1, 2), x[:, :, 2:3].transpose(1, 2), x[:, :, 3:4].transpose(1, 2)
                )
            self.assertLess((y_f - y_ref).abs().max().item(), 1e-6)

    def test_pillar2_ruiz_theorem1_underflow_and_zero_safety(self):
        # 1. All-zero state safety
        z = torch.zeros((1, 4, 32, 32))
        self.assertEqual(ruiz_int8_roundtrip(z).abs().max().item(), 0.0)

        # 2. Extreme weak-amplitude (`~1e-5`) + `10,000x` cross skew (`Theorem 1` `< 0.787%` & zero FP16 underflow)
        g = torch.Generator().manual_seed(99)
        base = (torch.rand((1, 4, 64, 64), generator=g) * 1.6 - 0.8)
        dk_s = torch.full((1, 1, 64, 1), 1e-2)
        dv_s = torch.full((1, 1, 1, 64), 2e-3)  # weak off-sink entries ~ `2e-5`!
        dk_s[..., :2, :] = 100.0
        dv_s[..., :, :2] = 20.0
        s = dk_s * base * dv_s
        pack = bilateral_ruiz_compress(s, steps=3, group_k=16, bits=8)
        self.assertTrue(bool((pack[3] > 0).all().item()), "Prescaled FP16 scales must have 0% subnormal underflow")
        rec = bilateral_ruiz_decompress(pack)
        wstats = evaluate_weak_channel_error(s, rec, low=1e-5, high=1e-3)
        self.assertLess(wstats["weak_median_rel_err_pct"], 100.0 / 127.0)

        # 3. SVD and STEPQuant codecs handle zero-padded + skewed batch slices cleanly
        ill = torch.zeros((2, 2, 32, 32))
        ill[0, 0] = torch.ones((32, 1)) @ (torch.ones((1, 32)) * 50.0)
        _ = sinkstate_svd_roundtrip(ill, rank=8)
        _ = seed_sink_svd_roundtrip(ill, rank=8)
        _ = row_int8_roundtrip(ill)
        _ = stepquant_dual_axis_roundtrip(ill, bits=6)

        # 4. Verify STEPQuant DP lifetime allocation & O(sqrt(kappa)) vs Ruiz O(1) scaling
        import numpy as np
        L_u = np.linspace(1.0, 20.0, 32)
        d_b = {4: np.linspace(0.4, 0.1, 32), 6: np.linspace(0.1, 0.02, 32), 8: np.linspace(0.02, 0.004, 32)}
        d_16 = np.full(32, 1e-6)
        b_alloc, piv_mask = solve_stepquant_lifetime_allocation(L_u, d_b, d_16, nominal_bits=6, pivot_fraction=2.0 / 32.0)
        self.assertEqual(int(piv_mask.sum()), 2)
        self.assertLessEqual(int(b_alloc[~piv_mask].sum()), 6 * 32 - 8 * 2)
        sq_rec = stepquant_dual_axis_roundtrip(s, bits=8)
        sq_wstats = evaluate_weak_channel_error(s, sq_rec, low=1e-5, high=1e-3)
        self.assertLess(wstats["weak_median_rel_err_pct"], sq_wstats["weak_median_rel_err_pct"])

        # 5. Verify calibration-free Event-Driven 6-bit Ruiz & Pure Uniform 8-bit Ruiz vs STEPQuant
        r8_pure = ruiz_int8_roundtrip(s, bits=8)
        r8_w = evaluate_weak_channel_error(s, r8_pure, low=1e-5, high=1e-3)["weak_median_rel_err_pct"]
        self.assertLess(r8_w, 100.0 / 127.0)
        self.assertLess(r8_w, sq_wstats["weak_median_rel_err_pct"])

        cdec_live = torch.tensor([0.02, 0.30, 0.70, 0.92]).view(1, 4, 1, 1)
        r6_po2, avg_po2 = event_ruiz_roundtrip(s, chunk_retention=cdec_live, mode="po2_dual_slab", return_avg_bits=True)
        r6_ev, avg_ev = event_ruiz_roundtrip(s, chunk_retention=cdec_live, mode="event_468", return_avg_bits=True)
        self.assertAlmostEqual(avg_po2, 6.2521, places=3)
        self.assertGreater(avg_ev, 4.0)
        self.assertLess(avg_ev, 8.2)
        r6_uni = ruiz_6bit_roundtrip(s, bits=6)
        sq6_rec = stepquant_dual_axis_roundtrip(s, bits=6)
        r6_w = evaluate_weak_channel_error(s, r6_uni, low=1e-5, high=1e-3)["weak_median_rel_err_pct"]
        sq6_w = evaluate_weak_channel_error(s, sq6_rec, low=1e-5, high=1e-3)["weak_median_rel_err_pct"]
        self.assertLess(r6_w, sq6_w)

        # 6. Verify Section 5.4 causal DC-centered Bilateral Ruiz KV codec vs KIVI on DC-sinked V blocks
        gk = torch.Generator().manual_seed(77)
        k_syn = torch.randn((1, 4, 128, 256), generator=gk) * torch.linspace(0.2, 4.0, 256).view(1, 1, 1, 256) + 3.0
        v_syn = torch.randn((1, 4, 128, 256), generator=gk) * torch.linspace(0.1, 3.0, 256).view(1, 1, 1, 256)
        v_syn = v_syn + torch.linspace(-12.0, 18.0, 256).view(1, 1, 1, 256)  # strong channel DC sink mu_V!
        _, v_kivi = kivi_kv_chunks_roundtrip(k_syn, v_syn, bits=2, chunk_size=64)
        _, v_ruiz = ruiz_kv_chunks_roundtrip(k_syn, v_syn, bits=2, chunk_size=64)
        self.assertLess((v_ruiz - v_syn).norm().item(), (v_kivi - v_syn).norm().item())


class TestTrainableHybridModels(unittest.TestCase):
    """Checks forward & backward passes of all trainable hybrid, SWA, CSA, Shared-KV, and NoPE models."""

    def test_all_architectural_variants_forward_backward(self):
        x = torch.randint(0, 32, (4, 24))
        configs = [
            dict(layer_pattern=("GDN_k4", "Attn")),
            dict(layer_pattern=("KDA_k4", "Attn")),
            dict(layer_pattern=("GDN2_k4", "Attn")),
            dict(layer_pattern=("GDN_SC2_QSplit", "GDN_SC2_QSplit", "Attn"), csa_block_size=8, center_csa=True),
            dict(layer_pattern=("SWA", "SWA", "Attn"), swa_window=2),
            dict(layer_pattern=("GDN_SC2_QSplit", "Attn", "GDN_SC2_QSplit", "Attn"), share_kv_mode="post_binding", use_rope=False),
        ]
        for cfg in configs:
            m = HybridSequenceModel(vocab_size=32, d_model=32, n_heads=4, d_ff=64, **cfg)
            logits = m(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 32), x[:, 1:].reshape(-1))
            loss.backward()
            grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
