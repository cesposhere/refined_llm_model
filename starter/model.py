"""
An optimized small GPT in plain PyTorch.
Complies with the strict 2,000,000 parameter constraint.
"""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 1024
    block_size: int = 256
    n_layer: int = 5
    n_head: int = 5
    n_embd: int = 160
    dropout: float = 0.05
    tie_weights: bool = True
    # Upgrade 2 flags (defaults match existing ckpt.pt)
    use_sdpa: bool = True
    norm_type: str = "layernorm"  # "layernorm" or "rmsnorm"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: Config) -> nn.Module:
    if cfg.norm_type == "rmsnorm":
        return RMSNorm(cfg.n_embd)
    if cfg.norm_type == "layernorm":
        return nn.LayerNorm(cfg.n_embd)
    raise ValueError(f"Unsupported norm_type: {cfg.norm_type}")


class SelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.use_sdpa = cfg.use_sdpa
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, past_kv=None, use_cache: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        if self.use_sdpa:
            is_causal = (past_kv is None) and (T > 1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if past_kv is None and T > 1:
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            y = attn @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y)), present_kv


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = SelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, past_kv=None, use_cache: bool = False):
        attn_out, present_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, present_kv


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Enforce weight tying
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            # GPT-style initialization
            std = 0.02
            # Scaled initialization for residual projection layers
            if hasattr(m, 'weight') and m.weight.shape == (self.cfg.n_embd, self.cfg.n_embd):
                std *= 1 / math.sqrt(2 * self.cfg.n_layer)

            nn.init.normal_(m.weight, mean=0.0, std=std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, past_kvs=None, use_cache: bool = False):
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert past_len + T <= self.cfg.block_size, f"Sequence {past_len + T} exceeds block_size {self.cfg.block_size}"

        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])

        present_kvs = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = blk(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                present_kvs.append(present_kv)

        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss  # Preserves exact (logits, loss) signature for evaluate.py & train.py

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, use_cache: bool = True):
        self.eval()
        if max_new_tokens <= 0:
            return idx
        if not use_cache:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.block_size:]
                logits, _ = self(idx_cond, use_cache=False)
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_tok], dim=-1)
            return idx

        logits, _, past_kvs = self(idx, use_cache=True)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_tok], dim=-1)
        for _ in range(max_new_tokens - 1):
            logits, _, past_kvs = self(next_tok, past_kvs=past_kvs, use_cache=True)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_tok], dim=-1)
        return idx

    def n_params(self):
        # Dynamically calculates total parameters to monitor the hard cap
        return sum(p.numel() for p in self.parameters())



class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Enforce weight tying
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            # GPT-style initialization
            std = 0.02
            # Scaled initialization for residual projection layers
            if hasattr(m, 'weight') and m.weight.shape == (self.cfg.n_embd, self.cfg.n_embd):
                std *= 1 / math.sqrt(2 * self.cfg.n_layer)

            nn.init.normal_(m.weight, mean=0.0, std=std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, past_kvs=None, use_cache: bool = False):
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert past_len + T <= self.cfg.block_size, f"Sequence {past_len + T} exceeds block_size {self.cfg.block_size}"

        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])

        present_kvs = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = blk(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                present_kvs.append(present_kv)

        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss  # Preserves exact (logits, loss) signature for evaluate.py & train.py

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, use_cache: bool = True):
        self.eval()
        if max_new_tokens <= 0:
            return idx
        if not use_cache:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.block_size:]
                logits, _ = self(idx_cond, use_cache=False)
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_tok], dim=-1)
            return idx

        logits, _, past_kvs = self(idx, use_cache=True)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_tok], dim=-1)
        for _ in range(max_new_tokens - 1):
            logits, _, past_kvs = self(next_tok, past_kvs=past_kvs, use_cache=True)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_tok], dim=-1)
        return idx

    def n_params(self):
        # Dynamically calculates total parameters to monitor the hard cap
        return sum(p.numel() for p in self.parameters())