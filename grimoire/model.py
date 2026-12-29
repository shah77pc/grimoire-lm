"""Baselines for step 1-2 of ADR-001.

- dense:  N unique transformer blocks.
- ssm:    N unique blocks with a pure-PyTorch diagonal SSM mixer (Mamba-like
          gating, sequential scan; no CUDA kernels so it runs on Windows/CPU).
- looped: one shared block of either mixer applied `loops` times, with a
          learned per-iteration embedding so the block knows its depth.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 256
    ctx: int = 256
    dim: int = 256
    heads: int = 4
    layers: int = 4  # unique blocks (dense/ssm) or loop count (looped)
    mixer: str = "attn"  # "attn" | "ssm"
    looped: bool = False
    state: int = 16  # SSM state size per channel
    dropout: float = 0.0


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).unbind(2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class DiagSSM(nn.Module):
    """Selective diagonal SSM: h_t = exp(dt*A) h_{t-1} + dt*B_t x_t, y_t = C_t h_t."""

    def __init__(self, c: Config):
        super().__init__()
        self.inp = nn.Linear(c.dim, 2 * c.dim, bias=False)  # x and gate
        self.proj = nn.Linear(c.dim, 1 + 2 * c.state, bias=False)  # dt, B, C
        self.A_log = nn.Parameter(torch.log(torch.arange(1, c.state + 1).float()).repeat(c.dim, 1))
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.state = c.state

    def forward(self, x):
        B, T, D = x.shape
        u, gate = self.inp(x).chunk(2, -1)
        dt, Bm, Cm = self.proj(u).split([1, self.state, self.state], -1)
        dt = F.softplus(dt)  # (B,T,1)
        A = -torch.exp(self.A_log)  # (D,N)
        h = x.new_zeros(B, D, self.state)
        ys = []
        for t in range(T):  # sequential scan: slow but simple and correct
            decay = torch.exp(dt[:, t, :, None] * A)  # (B,D,N)
            h = decay * h + dt[:, t, :, None] * u[:, t, :, None] * Bm[:, t, None, :]
            ys.append((h * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1)
        return self.out(y * F.silu(gate))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1 = nn.LayerNorm(c.dim)
        self.mix = Attention(c) if c.mixer == "attn" else DiagSSM(c)
        self.n2 = nn.LayerNorm(c.dim)
        self.mlp = nn.Sequential(nn.Linear(c.dim, 4 * c.dim), nn.GELU(), nn.Linear(4 * c.dim, c.dim))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        x = x + self.drop(self.mix(self.n1(x)))
        return x + self.drop(self.mlp(self.n2(x)))


class LM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.dim)
        self.pos = nn.Embedding(c.ctx, c.dim) if c.mixer == "attn" else None
        n_unique = 1 if c.looped else c.layers
        self.blocks = nn.ModuleList(Block(c) for _ in range(n_unique))
        self.depth = nn.Embedding(c.layers, c.dim) if c.looped else None
        self.norm = nn.LayerNorm(c.dim)
        self.head = nn.Linear(c.dim, c.vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Default nn.Embedding init (std=1) gives huge tied logits; use GPT-2 scale.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for i in range(self.c.layers):
            if self.c.looped:
                x = self.blocks[0](x + self.depth.weight[i])
            else:
                x = self.blocks[i](x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n: int, temperature: float = 0.8, top_k: int = 40):
        for _ in range(n):
            logits, _ = self(idx[:, -self.c.ctx :])
            logits = logits[:, -1].float() / temperature
            kth = torch.topk(logits, top_k).values[:, -1:]
            probs = F.softmax(logits.masked_fill(logits < kth, float("-inf")), -1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], 1)
        return idx
