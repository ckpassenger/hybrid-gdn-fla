"""Self-Contained Pure-PyTorch + `safetensors` Loader & Online Codec Hook Engine for `Qwen/Qwen3.5-4B` and `9B`.

Features:
  - Zero `transformers` model-modeling dependency (requires only `torch`, `safetensors`, `tokenizers`).
  - Portable checkpoint resolution (`HYBRID_QWEN35_4B_DIR` / `HYBRID_QWEN35_9B_DIR` -> `data/models` -> HF cache -> resumable download).
  - Built-in mechanistic probe hooks (`probe_spec` for `ShortConv` tap surgery, `subtract_res_mean` for `-mu_h` biopsy,
    and `online_codec_fn` for online `W = 64` chunk-boundary state compression across all 24 GDN layers).
"""
from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from .ops import chunk_gated_delta_rule
from .paths import get_device, resolve_qwen35_dir

MODEL_REPOS = {
    "4B": "Qwen/Qwen3.5-4B",
    "9B": "Qwen/Qwen3.5-9B",
}


class SimpleFastTokenizer:
    """Lightweight wrapper around `tokenizers.Tokenizer` matching `.encode(..., add_special_tokens=False)` & `.decode`."""

    def __init__(self, tokenizer_json_path: Path):
        self._tok = Tokenizer.from_file(str(tokenizer_json_path))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)


def _fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = resp.read()
                if len(data) != (end - start + 1):
                    raise IOError(f"Short read {len(data)} != {end - start + 1}")
                return data
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError("Unreachable")


def download_repo_file_parallel(repo: str, filename: str, dest: Path, n_workers: int = 12, chunk_mb: int = 16) -> None:
    base_url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req = urllib.request.Request(base_url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total_size = int(cr.split("/")[-1])
        else:
            dest.write_bytes(urllib.request.urlopen(base_url, timeout=40).read())
            return

    if dest.exists() and dest.stat().st_size == total_size:
        return

    part_path = dest.with_suffix(dest.suffix + ".part")
    done_path = dest.with_suffix(dest.suffix + ".done.json")
    chunk_size = chunk_mb * 1024 * 1024
    n_chunks = (total_size + chunk_size - 1) // chunk_size

    completed: set[int] = set()
    if part_path.exists() and part_path.stat().st_size == total_size and done_path.exists():
        completed = set(json.loads(done_path.read_text()))
    else:
        with open(part_path, "wb") as f:
            f.truncate(total_size)
        done_path.write_text("[]")

    todo = [i for i in range(n_chunks) if i not in completed]
    t0 = time.time()
    bytes_fetched = 0

    def _job(idx: int) -> tuple[int, bytes]:
        s = idx * chunk_size
        e = min(total_size - 1, (idx + 1) * chunk_size - 1)
        return idx, _fetch_range(base_url, s, e)

    with open(part_path, "r+b") as f_out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_job, i): i for i in todo}
            for count, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                idx, buf = fut.result()
                f_out.seek(idx * chunk_size)
                f_out.write(buf)
                completed.add(idx)
                bytes_fetched += len(buf)
                if count % 32 == 0 or count == len(todo):
                    f_out.flush()
                    done_path.write_text(json.dumps(sorted(completed)))
                    dt = max(1e-3, time.time() - t0)
                    print(
                        f"  [{filename}] {len(completed)}/{n_chunks} ({len(completed)*100.0/n_chunks:.1f}%) "
                        f"| {bytes_fetched/1e6/dt:.1f} MB/s",
                        flush=True,
                    )

    part_path.rename(dest)
    if done_path.exists():
        done_path.unlink()


def ensure_qwen35_downloaded(scale: str = "4B") -> Path:
    scale_u = scale.upper()
    repo = MODEL_REPOS[scale_u]
    cdir = resolve_qwen35_dir(scale_u)
    cdir.mkdir(parents=True, exist_ok=True)
    meta_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    )
    for sf in meta_files:
        p = cdir / sf
        if not p.exists():
            url = f"https://huggingface.co/{repo}/resolve/main/{sf}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=25).read())

    idx_map = json.loads((cdir / "model.safetensors.index.json").read_text())["weight_map"]
    needed_shards = sorted(
        {shard for k, shard in idx_map.items() if k.startswith("model.language_model.") or k == "lm_head.weight"}
    )
    for shard in needed_shards:
        if not (cdir / shard).exists():
            download_repo_file_parallel(repo, shard, cdir / shard, n_workers=12, chunk_mb=16)
    return cdir


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        hs = hidden_states.float()
        hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + self.eps)
        hs = self.weight.float() * hs * F.silu(gate.float())
        return hs.to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    return (
        torch.cat([(q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass], dim=-1),
        torch.cat([(k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass], dim=-1),
    )


class Qwen3_5TextRotaryEmbedding(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        base = float(cfg.rope_parameters["rope_theta"])
        prf = float(cfg.rope_parameters.get("partial_rotary_factor", 0.25))
        dim = int(cfg.head_dim * prf)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32).unsqueeze(0)
        freqs = pos.unsqueeze(-1) * self.inv_freq.to(x.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class Qwen3_5GatedDeltaNet(nn.Module):
    """Exact `Qwen3.5` GDN layer supporting tap-surgery `probe_spec` and online `W=64` state codec hooks."""

    def __init__(self, cfg: SimpleNamespace, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.probe_spec: dict | None = None
        self.online_codec_fn: Callable[..., torch.Tensor] | None = None
        self.online_codec_accepts_cdec: bool = False
        self.online_chunk_size: int = 64
        self.capture_final_state: bool = False
        self.last_final_state: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).view(B, L, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        w = self.conv1d.weight
        if self.probe_spec is None:
            mixed_out = F.silu(
                F.conv1d(mixed_qkv, w, bias=None, padding=self.conv_kernel_size - 1, groups=self.conv_dim)[:, :, :L]
            )
        else:
            mode = self.probe_spec["mode"]
            pos_mask = self.probe_spec.get("pos_mask", None)
            w_mod = w.clone()
            kd = self.key_dim
            if mode == "remove_all_hist":
                w_mod[:, 0, :-1] = 0.0
            elif mode == "keep_lag01":
                w_mod[:, 0, :-2] = 0.0
            elif mode == "remove_lag1_only":
                w_mod[:, 0, -2] = 0.0
            elif mode == "remove_q_hist":
                w_mod[:kd, 0, :-1] = 0.0
            elif mode == "remove_k_hist":
                w_mod[kd : 2 * kd, 0, :-1] = 0.0
            elif mode == "remove_v_hist":
                w_mod[2 * kd :, 0, :-1] = 0.0
            elif mode == "remove_v_lag0":
                w_mod[2 * kd :, 0, -1] = 0.0
            conv_alt = F.silu(
                F.conv1d(mixed_qkv, w_mod, bias=None, padding=self.conv_kernel_size - 1, groups=self.conv_dim)[:, :, :L]
            )
            if pos_mask is None:
                mixed_out = conv_alt
            else:
                conv_clean = F.silu(
                    F.conv1d(mixed_qkv, w, bias=None, padding=self.conv_kernel_size - 1, groups=self.conv_dim)[:, :, :L]
                )
                mixed_out = torch.where(pos_mask.unsqueeze(1), conv_alt, conv_clean)

        mixed_out = mixed_out.transpose(1, 2)
        q, k, v = torch.split(mixed_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(B, L, self.num_k_heads, self.head_k_dim)
        k = k.view(B, L, self.num_k_heads, self.head_k_dim)
        v = v.view(B, L, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        if self.online_codec_fn is None:
            core_out, final_st = chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, chunk_size=self.online_chunk_size, output_final_state=self.capture_final_state
            )
        else:
            cs = self.online_chunk_size
            st: torch.Tensor | None = None
            chunks_out = []
            for start in range(0, L, cs):
                end = min(L, start + cs)
                c_out, st = chunk_gated_delta_rule(
                    q[:, start:end],
                    k[:, start:end],
                    v[:, start:end],
                    g=g[:, start:end],
                    beta=beta[:, start:end],
                    initial_state=st,
                    output_final_state=True,
                    chunk_size=cs,
                )
                if end - start == cs and end < L:
                    if self.online_codec_accepts_cdec:
                        cdec = g[:, start:end].float().sum(dim=1).exp().unsqueeze(-1).unsqueeze(-1)
                        wo_n = (
                            self.out_proj.weight.float()
                            .view(-1, self.num_v_heads, self.head_v_dim)
                            .norm(dim=(0, 2))
                            .view(1, self.num_v_heads, 1, 1)
                        )
                        st = self.online_codec_fn(st, cdec, wo_n)
                    else:
                        st = self.online_codec_fn(st)
                chunks_out.append(c_out)
            core_out = torch.cat(chunks_out, dim=1)
            final_st = st

        if self.capture_final_state and final_st is not None:
            self.last_final_state = final_st.detach().cpu()

        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).view(
            B, L, self.value_dim
        )
        return self.out_proj(core_out)


class Qwen3_5Attention(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.capture_k: bool = False
        self.last_k_post_rope: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor, pos_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        q_raw, gate = torch.chunk(self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, L, self.num_heads * self.head_dim)
        q = self.q_norm(q_raw).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, L, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = pos_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.capture_k:
            self.last_k_post_rope = k.detach().float().cpu()
        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling
        causal = torch.triu(torch.ones(L, L, device=hidden_states.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
        return self.o_proj(out * torch.sigmoid(gate))


class Qwen3_5MLP(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_idx: int):
        super().__init__()
        self.block_type = cfg.layer_types[layer_idx]
        self.input_layernorm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(cfg, layer_idx)
        self.post_attention_layernorm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3_5MLP(cfg)
        self.subtract_res_mean: bool = False

    def forward(self, x: torch.Tensor, pos_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x_in = (x - x.mean(dim=1, keepdim=True)) if self.subtract_res_mean else x
        h = self.input_layernorm(x_in)
        x = x + (self.linear_attn(h) if self.block_type == "linear_attention" else self.self_attn(h, pos_emb))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3_5UnifiedCausalLM(nn.Module):
    def __init__(self, cfg: SimpleNamespace, tie_word_embeddings: bool = True):
        super().__init__()
        self.cfg = cfg
        self.tie_word_embeddings = tie_word_embeddings
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
        if not tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.tie_word_embeddings else self.lm_head.weight

    def set_online_codec(
        self,
        codec_fn: Callable[..., torch.Tensor] | None,
        chunk_size: int = 64,
        accepts_cdec: bool = False,
    ) -> None:
        for ly in self.layers:
            if ly.block_type == "linear_attention":
                ly.linear_attn.online_codec_fn = codec_fn
                ly.linear_attn.online_codec_accepts_cdec = accepts_cdec
                ly.linear_attn.online_chunk_size = chunk_size

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        pos_emb = self.rotary_emb(x, input_ids.shape[1])
        for ly in self.layers:
            x = ly(x, pos_emb)
        return F.linear(self.norm(x), self.lm_head_weight)


def load_qwen35_model(
    scale: str = "4B", device: torch.device | str | None = None
) -> tuple[Qwen3_5UnifiedCausalLM, SimpleFastTokenizer]:
    """Loads `Qwen/Qwen3.5-4B` or `Qwen/Qwen3.5-9B` in pure PyTorch (`bfloat16` weights + `FP32` `A_log`)."""
    dev = get_device(str(device) if device is not None else None)
    cdir = ensure_qwen35_downloaded(scale)
    full_cfg = json.loads((cdir / "config.json").read_text())
    raw_cfg = full_cfg.get("text_config", full_cfg)
    tie_emb = bool(
        raw_cfg.get("tie_word_embeddings")
        if raw_cfg.get("tie_word_embeddings") is not None
        else full_cfg.get("tie_word_embeddings", True)
    )
    cfg = SimpleNamespace(**raw_cfg)
    with torch.device("meta"):
        model = Qwen3_5UnifiedCausalLM(cfg, tie_word_embeddings=tie_emb)

    idx_map = json.loads((cdir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({s for k, s in idx_map.items() if k.startswith("model.language_model.") or k == "lm_head.weight"})
    state_dict = {}
    target_dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32
    for shard in shards:
        with safe_open(str(cdir / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    short_k = k[len("model.language_model.") :]
                    t = f.get_tensor(k)
                    state_dict[short_k] = t.float() if short_k.endswith("A_log") else t.to(target_dtype)
                elif (not tie_emb) and k == "lm_head.weight":
                    state_dict["lm_head.weight"] = f.get_tensor(k).to(target_dtype)

    model.load_state_dict(state_dict, assign=True, strict=False)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    model = model.to(dev).eval()
    tok = SimpleFastTokenizer(cdir / "tokenizer.json")
    return model, tok
