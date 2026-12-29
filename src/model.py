"""Decoder-only transformer written from scratch.

Components: token embeddings, RoPE or learned absolute positions, RMSNorm
(pre-norm), multi-head causal attention via F.scaled_dot_product_attention,
SwiGLU or GELU MLP, and weight tying between the embedding and LM head.

KV cache format (also the ONNX I/O format): a single tensor of shape
``[n_layer, 2, batch, n_head, past_len, head_dim]``. ``forward`` accepts
``past_kv`` (possibly with past_len == 0) and returns the updated cache.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight.type_as(x)


def build_rope_cache(seq_len: int, head_dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [S, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, D]
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [T, D] (already gathered at the right positions)."""
    cos = cos[None, None].to(x.dtype)
    sin = sin[None, None].to(x.dtype)
    return x * cos + _rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        self.use_rope = cfg.pos_emb == "rope"

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        past: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = x.shape[0], x.shape[1]
        C = self.d_model  # python constant (keeps the ONNX trace free of dynamic split sizes)
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        present = None
        if past is not None:
            # past: [2, B, H, P, D]
            k = torch.cat([past[0].to(k.dtype), k], dim=2)
            v = torch.cat([past[1].to(v.dtype), v], dim=2)
            present = torch.stack([k, v], dim=0)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), present


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GELUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.gelu(self.w_up(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else GELUMLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, past=None, attn_mask=None):
        a, present = self.attn(self.norm1(x), cos, sin, past, attn_mask)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        if cfg.pos_emb == "rope":
            cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self.apply(self._init_weights)
        # GPT-2 style scaled init of residual output projections.
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    # ------------------------------------------------------------------ utils
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights counted once
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def flops_per_token(self, seq_len: int) -> float:
        """Training FLOPs/token (fwd+bwd): 6*N_matmul + attention (PaLM appendix B)."""
        c = self.cfg
        n_matmul = self.num_params(non_embedding=True) + c.vocab_size * c.d_model  # + LM head
        return 6.0 * n_matmul + 12.0 * c.n_layer * c.d_model * seq_len

    def empty_cache(self, batch_size: int, device=None, dtype=torch.float32) -> torch.Tensor:
        c = self.cfg
        return torch.zeros(c.n_layer, 2, batch_size, c.n_head, 0, c.head_dim, device=device, dtype=dtype)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kv: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        idx: [B, T] token ids.
        targets: [B, T] next-token ids (-1 = ignore) -> returns loss.
        past_kv: [L, 2, B, H, P, D] or None. When given (even with P == 0) the
            model runs in cache mode and returns ``present_kv`` with P + T entries.
        """
        B, T = idx.shape
        P = 0 if past_kv is None else past_kv.shape[4]
        device = idx.device

        positions = torch.arange(T, device=device) + P
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(positions)[None]
        x = self.drop(x)

        cos = sin = None
        if self.rope_cos is not None:
            cos = self.rope_cos.index_select(0, positions)
            sin = self.rope_sin.index_select(0, positions)

        attn_mask = None
        if past_kv is not None:
            # query i (absolute pos P+i) may attend to keys j <= P+i
            key_pos = torch.arange(P + T, device=device)[None, :]
            attn_mask = key_pos <= positions[:, None]  # [T, P+T] bool

        presents = []
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            x, present = block(x, cos, sin, layer_past, attn_mask)
            if present is not None:
                presents.append(present)
        x = self.norm_f(x)

        out: Dict[str, Optional[torch.Tensor]] = {"logits": None, "loss": None, "present_kv": None}
        if targets is not None:
            logits = self.lm_head(x)
            out["loss"] = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
            out["logits"] = logits
        else:
            out["logits"] = self.lm_head(x)
        if past_kv is not None:
            out["present_kv"] = torch.stack(presents, dim=0)
        return out

    # ----------------------------------------------------------- optimizer
    def configure_optimizer(self, weight_decay: float, lr: float, betas, eps: float, device_type: str):
        decay, no_decay = [], []
        seen = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            # matrices (linear weights, embeddings) decay; norms/biases/vectors don't
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        kwargs = dict(lr=lr, betas=betas, eps=eps)
        if device_type == "cuda":
            kwargs["fused"] = True
        try:
            return torch.optim.AdamW(groups, **kwargs)
        except (TypeError, RuntimeError):
            kwargs.pop("fused", None)
            return torch.optim.AdamW(groups, **kwargs)


class OnnxWrapper(nn.Module):
    """Fixed-signature wrapper used for ONNX export: (ids, past) -> (logits, present)."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, past_kv: torch.Tensor):
        out = self.model(input_ids, past_kv=past_kv)
        return out["logits"], out["present_kv"]
