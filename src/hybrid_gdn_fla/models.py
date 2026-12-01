"""Autograd-Trainable Hybrid Language Model Components (`Sections 1--5`).

Implements all controlled and real-corpus pretraining building blocks studied in the paper:
  1. `RecurrentDeltaFamilyLayer`: Supports `GDN_k4`, `KDA_k4`, `GDN2_k4`, `GDN_SC2_QSplit`, and `Standalone_RNN`.
  2. `StatelessSlidingWindowLayer`: Causal sliding-window attention (`SWA`) of configurable receptive width `W` (`Prop. 2`).
  3. `GlobalAttentionReceiver`: Supports standard RoPE, `Global NoPE`, post-binding `1x Shared KV`, and stride-`S`
     `Chunked Sparse Attention (CSA)` with optional training-time `mu_h` residual-mean centering (`Section 5`).
  4. `HybridSequenceModel`: Flexible multi-layer hybrid wrapper supporting `3:1`, `1:1`, `7:1`, uniform Transformer,
     and standalone recurrent stacks.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Standard uncentered Root-Mean-Square Layer Normalization (`Section 4.3` & `Section 5.1`)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class RecurrentDeltaFamilyLayer(nn.Module):
    """Trainable recurrent mixer supporting `GDN_k4`, `KDA_k4`, `GDN2_k4`, `GDN_SC2_QSplit`, and `GDN_NoLag1`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        variant: str = "GDN_k4",
        value_expansion: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dk = d_model // n_heads
        self.dv = (d_model // n_heads) * value_expansion
        self.d_val_total = n_heads * self.dv
        self.variant = variant

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_val_total, bias=False)
        self.z_proj = nn.Linear(d_model, self.d_val_total, bias=False)

        if variant in ("GDN_SC2_QSplit", "GDN_SC2"):
            conv_k = 2
        elif variant == "GDN_NoLag1":
            conv_k = 1
        else:
            conv_k = 4
        self.conv_k = conv_k

        self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model, bias=False)
        self.v_conv = nn.Conv1d(
            self.d_val_total, self.d_val_total, kernel_size=conv_k, padding=conv_k - 1, groups=self.d_val_total, bias=False
        )

        if variant in ("GDN_k4", "GDN_SC2", "GDN_SC2_QSplit", "GDN_NoLag1"):
            self.a_proj = nn.Linear(d_model, n_heads, bias=True)
            self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        elif variant == "KDA_k4":
            self.a_proj = nn.Linear(d_model, n_heads * self.dk, bias=True)
            self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        elif variant == "GDN2_k4":
            self.a_proj = nn.Linear(d_model, n_heads * self.dk, bias=True)
            self.b_proj = nn.Linear(d_model, n_heads * self.dk, bias=True)
            self.w_proj = nn.Linear(d_model, self.d_val_total, bias=True)
        else:
            raise ValueError(f"Unknown RecurrentDeltaFamilyLayer variant={variant!r}")

        with torch.no_grad():
            nn.init.constant_(self.a_proj.bias, 2.0)
            nn.init.constant_(self.b_proj.bias, 0.2)
            if variant == "GDN2_k4":
                nn.init.constant_(self.w_proj.bias, 0.2)
            if variant == "GDN_SC2_QSplit":
                half_d = d_model // 2
                # First half of heads: pure `lag-0` state heads; second half: `Q` carries `lag-1` shift, `K,V` stay `lag-0`.
                self.q_conv.weight[:half_d, 0, 0].zero_()
                self.k_conv.weight[:, 0, 0].zero_()
                self.v_conv.weight[:, 0, 0].zero_()
                self.q_conv.weight[half_d:, 0, 0].fill_(1.0)
                self.v_conv.weight[:, 0, 1].fill_(1.0)

        self.out_norm = RMSNorm(self.dv)
        self.out_proj = nn.Linear(self.d_val_total, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff_up = nn.Linear(d_model, d_ff)
        self.ff_down = nn.Linear(d_ff, d_model)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d, zero_hist: bool = False) -> torch.Tensor:
        L = x.shape[1]
        w = conv.weight
        if zero_hist and self.conv_k > 1:
            w = w.clone()
            w[:, 0, :-1] = 0.0
        y = F.conv1d(x.transpose(1, 2), w, bias=None, padding=self.conv_k - 1, groups=x.shape[-1])[..., :L]
        return F.silu(y.transpose(1, 2))

    def forward(
        self,
        x: torch.Tensor,
        return_final_state: bool = False,
        force_zero_alpha: bool = False,
        ablate_lag1: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        h = self.norm1(x)
        q_split = self.variant == "GDN_SC2_QSplit"
        q = self._causal_conv(self.q_proj(h), self.q_conv, zero_hist=ablate_lag1)
        k = self._causal_conv(self.k_proj(h), self.k_conv, zero_hist=(ablate_lag1 or q_split))
        v = self._causal_conv(self.v_proj(h), self.v_conv, zero_hist=(ablate_lag1 or q_split))
        z = F.silu(self.z_proj(h)).view(B, L, self.n_heads, self.dv)

        qf = F.normalize(q.view(B, L, self.n_heads, self.dk).float(), dim=-1) * (self.dk ** -0.5)
        kf = F.normalize(k.view(B, L, self.n_heads, self.dk).float(), dim=-1)
        vf = v.view(B, L, self.n_heads, self.dv).float()

        st = torch.zeros((B, self.n_heads, self.dk, self.dv), dtype=torch.float32, device=x.device)
        outs = []

        if self.variant in ("GDN_k4", "GDN_SC2", "GDN_SC2_QSplit", "GDN_NoLag1"):
            alpha_all = torch.zeros((B, L, self.n_heads), device=x.device) if force_zero_alpha else torch.sigmoid(self.a_proj(h)).float()
            beta_all = torch.sigmoid(self.b_proj(h)).float()
            for t in range(L):
                at = alpha_all[:, t].view(B, self.n_heads, 1, 1)
                bt = beta_all[:, t].view(B, self.n_heads, 1)
                st = st * at
                ks = torch.einsum("bhk,bhkv->bhv", kf[:, t], st)
                vn = bt * (vf[:, t] - ks)
                st = st + torch.einsum("bhk,bhv->bhkv", kf[:, t], vn)
                outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], st))
        elif self.variant == "KDA_k4":
            alpha_all = torch.sigmoid(self.a_proj(h)).float().view(B, L, self.n_heads, self.dk)
            beta_all = torch.sigmoid(self.b_proj(h)).float()
            for t in range(L):
                st = st * alpha_all[:, t].unsqueeze(-1)
                bt = beta_all[:, t].unsqueeze(-1)
                ks = torch.einsum("bhk,bhkv->bhv", kf[:, t], st)
                vn = bt * (vf[:, t] - ks)
                st = st + torch.einsum("bhk,bhv->bhkv", kf[:, t], vn)
                outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], st))
        else:  # GDN2_k4
            alpha_all = torch.sigmoid(self.a_proj(h)).float().view(B, L, self.n_heads, self.dk)
            beta_all = torch.sigmoid(self.b_proj(h)).float().view(B, L, self.n_heads, self.dk)
            write_all = torch.sigmoid(self.w_proj(h)).float().view(B, L, self.n_heads, self.dv)
            for t in range(L):
                st = st * alpha_all[:, t].unsqueeze(-1)
                ke = kf[:, t] * beta_all[:, t]
                vw = vf[:, t] * write_all[:, t]
                ks = torch.einsum("bhk,bhkv->bhv", ke, st)
                vn = vw - ks
                st = st + torch.einsum("bhk,bhv->bhkv", kf[:, t], vn)
                outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], st))

        y = torch.stack(outs, dim=1).to(x.dtype)
        y = (self.out_norm(y) * z).reshape(B, L, self.d_val_total)
        x = x + self.out_proj(y)
        x = x + self.ff_down(F.gelu(self.ff_up(self.norm2(x))))
        return (x, st) if return_final_state else x


class StatelessSlidingWindowLayer(nn.Module):
    """Causal stateless Sliding-Window Attention (`SWA`) of receptive window `W` (`Proposition 2`)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, window_size: int = 2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.window_size = window_size

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, window_size))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff_up = nn.Linear(d_model, d_ff)
        self.ff_down = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.dh).transpose(1, 2)

        scores = (q @ k.transpose(-1, -2)) * (self.dh ** -0.5)
        idx = torch.arange(L, device=x.device)
        diff = idx[:, None] - idx[None, :]
        valid = (diff >= 0) & (diff < self.window_size)
        lag_clamped = diff.clamp(0, self.window_size - 1)
        scores = scores + self.rel_bias[:, lag_clamped].unsqueeze(0)
        scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.out_proj(y)
        return x + self.ff_down(F.gelu(self.ff_up(self.norm2(x))))


def _apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    B, H, L, dh = x.shape
    half = dh // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    pos = torch.arange(L, dtype=torch.float32, device=x.device)
    ang = torch.outer(pos, inv_freq)[None, None, :, :]
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    c, s = ang.cos(), ang.sin()
    out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.to(x.dtype)


class GlobalAttentionReceiver(nn.Module):
    """Global Attention Receiver supporting RoPE, `Global NoPE`, `1x Shared KV`, and `mu_h`-centered `CSA` (`Section 5`)."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        use_rope: bool = True,
        csa_block_size: int = 0,
        csa_top_k_blocks: int = 2,
        center_residual_mean: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.use_rope = use_rope
        self.csa_block_size = csa_block_size
        self.csa_top_k_blocks = csa_top_k_blocks
        self.center_residual_mean = center_residual_mean

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        if csa_block_size > 0:
            self.csa_phase_logits = nn.Parameter(torch.zeros(n_heads, csa_block_size))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff_up = nn.Linear(d_model, d_ff)
        self.ff_down = nn.Linear(d_ff, d_model)

    def forward(
        self,
        x: torch.Tensor,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        override_kv_slice: dict | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        h_in = x - x.mean(dim=1, keepdim=True) if self.center_residual_mean else x
        h = self.norm1(h_in)
        q = self.q_proj(h).view(B, L, self.n_heads, self.dh).transpose(1, 2)
        if external_kv is not None:
            k, v = external_kv
        else:
            k = self.k_proj(h).view(B, L, self.n_heads, self.dh).transpose(1, 2)
            v = self.v_proj(h).view(B, L, self.n_heads, self.dh).transpose(1, 2)
            if self.use_rope:
                k = _apply_rope(k)

        if self.use_rope:
            q = _apply_rope(q)

        if override_kv_slice is not None:
            pos = override_kv_slice["pos"]
            if "k" in override_kv_slice:
                k = k.clone()
                k[:, :, pos] = override_kv_slice["k"]
            if "v" in override_kv_slice:
                v = v.clone()
                v[:, :, pos] = override_kv_slice["v"]

        scores = (q @ k.transpose(-1, -2)) * (self.dh ** -0.5)
        causal = torch.ones((L, L), dtype=torch.bool, device=x.device).tril(0)

        if self.csa_block_size > 0 and L >= self.csa_block_size:
            S = self.csa_block_size
            pad = (S - (L % S)) % S
            k_pad = F.pad(k, (0, 0, 0, pad)) if pad > 0 else k
            nb = k_pad.shape[2] // S
            alpha_gate = torch.softmax(self.csa_phase_logits, dim=-1)[None, :, None, :, None]
            k_blk = (k_pad.view(B, self.n_heads, nb, S, self.dh) * alpha_gate).sum(dim=3)  # [B, H, nb, dh]
            blk_scores = (q @ k_blk.transpose(-1, -2)) * (self.dh ** -0.5)  # [B, H, L, nb]
            q_blk_idx = torch.arange(L, device=x.device) // S
            b_idx = torch.arange(nb, device=x.device)
            blk_causal = b_idx[None, :] <= q_blk_idx[:, None]
            blk_scores = blk_scores.masked_fill(~blk_causal[None, None, :, :], float("-inf"))
            k_top = min(self.csa_top_k_blocks, nb)
            top_idx = blk_scores.topk(k_top, dim=-1).indices  # [B, H, L, k_top]
            blk_keep = torch.zeros((B, self.n_heads, L, nb), dtype=torch.bool, device=x.device)
            blk_keep.scatter_(-1, top_idx, True)
            # Always keep local current block so queries can attend within their own chunk
            blk_keep.scatter_(-1, q_blk_idx[None, None, :, None].expand(B, self.n_heads, L, 1), True)
            tok_keep = blk_keep.repeat_interleave(S, dim=-1)[..., :L] & causal[None, None, :, :]
            scores = scores.masked_fill(~tok_keep, float("-inf"))
        else:
            scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.out_proj(y)
        x = x + self.ff_down(F.gelu(self.ff_up(self.norm2(x))))
        return (x, (k, v)) if return_kv else x


class HybridSequenceModel(nn.Module):
    """Configurable Multi-Layer Hybrid Language Model (`3:1`, `1:1`, `7:1`, `SWA`, `CSA`, `SharedKV`, `NoPE`)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        layer_pattern: tuple[str, ...] = ("GDN_k4", "GDN_k4", "GDN_k4", "Attn"),
        swa_window: int = 2,
        use_rope: bool = True,
        csa_block_size: int = 0,
        csa_top_k_blocks: int = 2,
        center_csa: bool = False,
        share_kv_mode: str = "none",
        tie_embeddings: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.layer_pattern = layer_pattern
        self.share_kv_mode = share_kv_mode  # "none" | "post_binding" | "pre_binding"

        self.embed = nn.Embedding(vocab_size, d_model)
        if share_kv_mode == "pre_binding":
            self.pre_kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
            self.n_heads = n_heads
            self.dh = d_model // n_heads
            self.use_rope = use_rope

        layers = []
        for spec in layer_pattern:
            if spec == "Attn":
                layers.append(
                    GlobalAttentionReceiver(
                        d_model=d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        use_rope=use_rope,
                        csa_block_size=csa_block_size,
                        csa_top_k_blocks=csa_top_k_blocks,
                        center_residual_mean=center_csa,
                    )
                )
            elif spec == "SWA":
                layers.append(
                    StatelessSlidingWindowLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, window_size=swa_window)
                )
            else:
                layers.append(RecurrentDeltaFamilyLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, variant=spec))
        self.layers = nn.ModuleList(layers)
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        x = self.embed(input_ids)
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.share_kv_mode == "pre_binding":
            kv = self.pre_kv_proj(self.norm(x))
            k0, v0 = kv.chunk(2, dim=-1)
            k0 = k0.view(B, L, self.n_heads, self.dh).transpose(1, 2)
            v0 = v0.view(B, L, self.n_heads, self.dh).transpose(1, 2)
            if self.use_rope:
                k0 = _apply_rope(k0)
            shared_kv = (k0, v0)

        for layer in self.layers:
            if isinstance(layer, GlobalAttentionReceiver):
                if self.share_kv_mode == "post_binding":
                    if shared_kv is None:
                        x, shared_kv = layer(x, return_kv=True)
                    else:
                        x = layer(x, external_kv=shared_kv)
                elif self.share_kv_mode == "pre_binding":
                    x = layer(x, external_kv=shared_kv)
                else:
                    x = layer(x)
            else:
                x = layer(x)
        return self.lm_head(self.norm(x))
