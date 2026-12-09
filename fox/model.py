"""
A tiny GPT whose attention type can be switched:

    nope  : causal softmax attention, no positional information at all
    rope  : causal softmax attention with rotary position embeddings on q and k
    alibi : causal softmax attention + fixed linear distance bias  -m_h * (i - j)
    fox   : Forgetting Attention, softmax(QK^T/sqrt(d) + D) V with a learned, data-dependent gate

Everything else (embeddings, MLP, norms, sizes) is identical across the four variants.
Architecture: token embedding -> N x [pre-LN block: x + Attn(LN(x)); x + MLP(LN(x))] -> LN -> LM head.
There is no learned absolute position embedding, so any model can be run at any length.
"""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from fox.attention import alibi_bias, fox_attention

ATTN_TYPES = ("nope", "rope", "alibi", "fox")


@dataclass
class GPTConfig:
    vocab_size: int
    attn: str = "fox"
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    rope_base: float = 10000.0
    # FoX gate bias initialisation:
    #   "zero"   : b_f = 0, every gate starts at f = 0.5 (the paper's default for the data-dependent gate)
    #   "spread" : per-head time scales T_h from gate_T_min to gate_T_max (geometric), f = exp(-1/T_h)
    gate_bias_init: str = "zero"
    gate_T_min: float = 2.0
    gate_T_max: float = 128.0

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Rotary position embedding (used only by the "rope" variant)
# ---------------------------------------------------------------------------

def apply_rope(x, base=10000.0):
    """
    Rotate each pair of channels (x_{2m}, x_{2m+1}) by the angle pos * base^(-2m/d).
    Then q_i^T k_j depends only on the relative distance i - j.
    x : (B, H, L, d) with d even  ->  (B, H, L, d)
    """
    B, H, L, d = x.shape
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)   # (d/2,)
    pos = torch.arange(L, device=x.device, dtype=torch.float32)                              # (L,)
    angles = pos[:, None] * inv_freq[None, :]                                                # (L, d/2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)                            # (L, d/2)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]                                               # (B, H, L, d/2)
    rotated = torch.stack([x_even * cos - x_odd * sin,
                           x_even * sin + x_odd * cos], dim=-1)                              # (B, H, L, d/2, 2)
    return rotated.flatten(-2)                                                               # (B, H, L, d)


# ---------------------------------------------------------------------------
# Forget-gate bias initialisation
# ---------------------------------------------------------------------------

def spread_gate_bias(n_heads, T_min, T_max):
    """
    Bias b_h such that the gate starts at f_h = sigmoid(b_h) = exp(-1/T_h), i.e. memory decays by a factor e
    every T_h tokens, with T_h geometrically spaced between T_min and T_max (paper, Appendix D):
        T_h = exp(log T_min + (log T_max - log T_min) * h / (H - 1)),   h = 0..H-1
        b_h = logit(exp(-1/T_h)) = -log(exp(1/T_h) - 1)
    """
    h = torch.arange(n_heads, dtype=torch.float64)
    T = torch.exp(math.log(T_min) + (math.log(T_max) - math.log(T_min)) * h / max(1, n_heads - 1))   # (H,)
    return (-torch.log(torch.expm1(1.0 / T))).float()                                               # (H,)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.attn in ATTN_TYPES, cfg.attn
        assert cfg.d_model % cfg.n_heads == 0
        self.attn_type = cfg.attn
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.rope_base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if self.attn_type == "fox":
            # The forget gate: f_t^(h) = sigmoid(w_f^(h)T x_t + b_f^(h)), one scalar per token and head.
            # Its only parameters: n_heads * (d_model + 1).
            self.gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.last_log_f = None   # (B, H, L), kept after each forward for gate analysis (FoX only)

    def forward(self, x):
        B, L, C = x.shape                                                        # x: (B, L, d_model)
        q, k, v = self.qkv(x).split(C, dim=-1)                                   # 3 x (B, L, d_model)
        q, k, v = (t.view(B, L, self.n_heads, self.d_head).transpose(1, 2)       # 3 x (B, H, L, d)
                   for t in (q, k, v))

        if self.attn_type == "fox":
            log_f = F.logsigmoid(self.gate(x)).transpose(1, 2)                   # (B, L, H) -> (B, H, L)
            self.last_log_f = log_f.detach()
            y = fox_attention(q, k, v, log_f)                                    # (B, H, L, d)
        elif self.attn_type == "alibi":
            bias = alibi_bias(self.n_heads, L, device=x.device, dtype=q.dtype)   # (H, L, L), includes causal mask
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            if self.attn_type == "rope":
                q, k = apply_rope(q, self.rope_base), apply_rope(k, self.rope_base)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # (B, H, L, d)

        y = y.transpose(1, 2).reshape(B, L, C)                                   # (B, L, d_model)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.out = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):                                                        # (B, L, d_model)
        return self.out(F.gelu(self.fc(x)))


class Block(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)   # not tied to tok_emb, as in the paper
        self.apply(self._init_weights)                                   # gate bias = 0 here ("zero" init)
        assert cfg.gate_bias_init in ("zero", "spread"), cfg.gate_bias_init
        if cfg.attn == "fox" and cfg.gate_bias_init == "spread":
            bias = spread_gate_bias(cfg.n_heads, cfg.gate_T_min, cfg.gate_T_max)   # (H,), same for every layer
            for block in self.blocks:
                block.attn.gate.bias.data.copy_(bias)

    @staticmethod
    def _init_weights(module):
        # N(0, 0.02^2) for all weight matrices; biases (only the forget gate has them) start at 0,
        # so every gate starts at f = sigmoid(0) = 0.5, as in the paper.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        """
        idx: (B, L) token ids.  Returns logits (B, L, V) and, if targets are given,
        the per-token loss (B, L) (cross-entropy, not averaged).
        """
        x = self.tok_emb(idx)                                            # (B, L, d_model)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))                                 # (B, L, V)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")   # (B, L)
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def num_gate_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if ".gate." in n)
