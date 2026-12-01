"""`hybrid_gdn_fla`: Mechanistic Hybrid Gated DeltaNet (`GDN` / `KDA` / `GDN-2`) & Bilateral Ruiz State Codec.

Provides `fla.ops.gated_delta_rule`-compatible entry points, online runtime state codecs (`Pure Bilateral Ruiz`,
`Event-Driven Bilateral Ruiz`, `Row-INT8`, `SinkState`, `SEED`, `STEPQuant`), trainable hybrid sequence architectures
(`ShortConv-2 + Q-Split`, `SWA`, `Global NoPE`, `1x Post-Binding Shared KV`, `mu_h`-centered `CSA`), and pure-PyTorch
`Qwen3.5-4B`/`9B` loaders.
"""
from __future__ import annotations

from .codecs import (
    col_int8_roundtrip,
    compute_stepquant_row_weights,
    evaluate_weak_channel_error,
    event_ruiz_roundtrip,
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
from .ops import (
    ColScaledRecurrentState,
    bilateral_ruiz_compress,
    bilateral_ruiz_decompress,
    chunk_gated_delta_rule,
    fast_shortconv_silu_step,
    fused_recurrent_gated_delta_rule,
    fused_recurrent_kda_gdn2_rule,
    prepare_shortconv_weights,
)
from .paths import DATA_DIR, REPO_ROOT, RESULTS_DIR, get_device, resolve_qwen35_dir

__all__ = [
    "ColScaledRecurrentState",
    "DATA_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "bilateral_ruiz_compress",
    "bilateral_ruiz_decompress",
    "chunk_gated_delta_rule",
    "col_int8_roundtrip",
    "compute_stepquant_row_weights",
    "evaluate_weak_channel_error",
    "event_ruiz_roundtrip",
    "fast_shortconv_silu_step",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_kda_gdn2_rule",
    "get_device",
    "kivi_kv_chunks_roundtrip",
    "prepare_shortconv_weights",
    "resolve_qwen35_dir",
    "row_int8_roundtrip",
    "ruiz_6bit_roundtrip",
    "ruiz_int8_roundtrip",
    "ruiz_kv_chunks_roundtrip",
    "seed_sink_svd_roundtrip",
    "sinkstate_svd_roundtrip",
    "solve_stepquant_lifetime_allocation",
    "stepquant_dual_axis_roundtrip",
]
