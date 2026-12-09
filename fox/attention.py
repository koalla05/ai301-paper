"""
Attention variants used in this project.

Paper: "Forgetting Transformer: Softmax Attention with a Forget Gate" (Lin et al., ICLR 2025).

Shape convention used everywhere in this file:
    B = batch size, H = number of heads, L = sequence length, d = head dimension
    q, k, v : (B, H, L, d)
    log_f   : (B, H, L)    log of the forget gate value f_t for every token and head
    masks / biases : (B, H, L, L) or (H, L, L) or (L, L), added to the attention logits

All functions are pure tensor functions (no parameters). The forget-gate layer itself
(f_t = sigmoid(w_f^T x_t + b_f)) lives in model.py; here we only receive log f_t.
"""

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Plain causal softmax attention (reference)
# ---------------------------------------------------------------------------

def causal_mask(L, device=None, dtype=torch.float32):
    """Additive causal mask: 0 where j <= i (allowed), -inf where j > i (future).  (L, L)"""
    future = torch.ones(L, L, dtype=torch.bool, device=device).triu(diagonal=1)  # True above diagonal
    mask = torch.zeros(L, L, dtype=dtype, device=device)
    return mask.masked_fill(future, float("-inf"))


def causal_softmax_attention(q, k, v):
    """Standard causal attention, written out explicitly: O = softmax(Q K^T / sqrt(d) + M) V."""
    d = q.shape[-1]
    L = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)                    # (B, H, L, L)
    scores = scores + causal_mask(L, q.device, q.dtype)                # mask out the future
    weights = torch.softmax(scores, dim=-1)                            # (B, H, L, L), rows sum to 1
    return weights @ v                                                 # (B, H, L, d)


# ---------------------------------------------------------------------------
# Forgetting Attention
# ---------------------------------------------------------------------------

def fox_attention_naive(q, k, v, f):
    """
    Forgetting Attention computed literally from the paper's Eq. 11 (slow, for testing only):

        o_i = sum_{j<=i} F_ij * exp(q_i^T k_j / sqrt(d)) * v_j
              ------------------------------------------------
              sum_{j<=i} F_ij * exp(q_i^T k_j / sqrt(d))

        with F_ij = prod_{l=j+1}^{i} f_l   (Eq. 10; empty product = 1 when i = j)

    f : (B, H, L) forget gate values in (0, 1]   (NOT log values: this version uses the products directly)
    """
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outputs = []
    for i in range(L):                                                 # query position
        weights = []
        for j in range(i + 1):                                         # key positions j <= i (causal)
            decay = torch.prod(f[..., j + 1:i + 1], dim=-1)            # (B, H)  F_ij = f_{j+1} * ... * f_i
            score = (q[..., i, :] * k[..., j, :]).sum(-1) * scale      # (B, H)  q_i^T k_j / sqrt(d)
            weights.append(decay * torch.exp(score))                   # (B, H)  unnormalised weight
        w = torch.stack(weights, dim=-1)                               # (B, H, i+1)
        o_i = (w.unsqueeze(-1) * v[..., :i + 1, :]).sum(-2)            # (B, H, d)  numerator
        o_i = o_i / w.sum(-1, keepdim=True)                            # (B, H, d)  divide by denominator
        outputs.append(o_i)
    return torch.stack(outputs, dim=-2)                                # (B, H, L, d)


def decay_bias(log_f):
    """
    The decay bias matrix D = log F (paper Eq. 12-13), computed with a cumulative sum.

        c_i  = sum_{l<=i} log f_l                    (cumulative log-gate)
        D_ij = c_i - c_j = sum_{l=j+1}^{i} log f_l   for j <= i
        D_ij = -inf                                  for j >  i   (log 0: causal mask)

    Since log f <= 0, D_ij <= 0: older keys can only be pushed down, never up. D_ii = 0.

    log_f : (B, H, L)  ->  D : (B, H, L, L)
    """
    L = log_f.shape[-1]
    c = torch.cumsum(log_f, dim=-1)                                    # (B, H, L)     c_i
    D = c.unsqueeze(-1) - c.unsqueeze(-2)                              # (B, H, L, L)  D[i, j] = c_i - c_j
    future = torch.ones(L, L, dtype=torch.bool, device=log_f.device).triu(diagonal=1)
    return D.masked_fill(future, float("-inf"))                        # j > i -> -inf


def fox_attention(q, k, v, log_f):
    """
    Forgetting Attention, the version used in the model (paper Eq. 13):

        O = softmax(Q K^T / sqrt(d) + D) V

    D already contains the causal mask (-inf above the diagonal), so we pass it as a float
    `attn_mask` and do NOT set is_causal. scaled_dot_product_attention applies 1/sqrt(d) itself.
    """
    D = decay_bias(log_f).to(q.dtype)                                  # (B, H, L, L)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=D)        # (B, H, L, d)


# ---------------------------------------------------------------------------
# ALiBi: the special case of a fixed, data-independent forget gate
# ---------------------------------------------------------------------------

def alibi_slopes(n_heads):
    """Standard ALiBi slopes m_h = 2^(-8h/H), h = 1..H (geometric sequence).  (H,)"""
    return torch.tensor([2.0 ** (-8.0 * h / n_heads) for h in range(1, n_heads + 1)])


def alibi_bias(n_heads, L, device=None, dtype=torch.float32):
    """
    ALiBi bias b_ij = -m_h * (i - j) for j <= i, and -inf for j > i.  (H, L, L)

    This equals D with a constant gate f^(h) = exp(-m_h):
        sum_{l=j+1}^{i} log f = (i - j) * (-m_h).
    """
    m = alibi_slopes(n_heads).to(device=device, dtype=dtype)           # (H,)
    pos = torch.arange(L, device=device, dtype=dtype)                  # (L,)
    distance = pos.view(L, 1) - pos.view(1, L)                         # (L, L)  i - j
    bias = -m.view(-1, 1, 1) * distance                                # (H, L, L)
    return bias + causal_mask(L, device, dtype)                        # mask out the future


# ---------------------------------------------------------------------------
# Gated linear attention (linear attention with a scalar forget gate), for verification
# ---------------------------------------------------------------------------

def feature_map(x):
    """phi(x) = elu(x) + 1, a positive feature map for linear attention."""
    return F.elu(x) + 1.0


def gated_linear_attention_recurrent(q, k, v, f):
    """
    Recurrent (RNN) form of linear attention with a forget gate (paper Eq. 7-9):

        S_t = f_t * S_{t-1} + v_t phi(k_t)^T          state matrix   (d_v, d_k)
        z_t = f_t * z_{t-1} + phi(k_t)                normaliser     (d_k,)
        o_t = S_t phi(q_t) / (z_t^T phi(q_t))

    f : (B, H, L) gate values.
    """
    B, H, L, d = q.shape
    phi_q, phi_k = feature_map(q), feature_map(k)                      # (B, H, L, d)
    S = q.new_zeros(B, H, v.shape[-1], d)                              # (B, H, d_v, d_k)
    z = q.new_zeros(B, H, d)                                           # (B, H, d_k)
    outputs = []
    for t in range(L):
        f_t = f[..., t]                                                # (B, H)
        outer = v[..., t, :].unsqueeze(-1) * phi_k[..., t, :].unsqueeze(-2)  # (B, H, d_v, d_k)  v_t phi(k_t)^T
        S = f_t[..., None, None] * S + outer                           # decay old memory, write new
        z = f_t[..., None] * z + phi_k[..., t, :]                      # (B, H, d_k)
        num = (S @ phi_q[..., t, :].unsqueeze(-1)).squeeze(-1)         # (B, H, d_v)  S_t phi(q_t)
        den = (z * phi_q[..., t, :]).sum(-1, keepdim=True)             # (B, H, 1)    z_t^T phi(q_t)
        outputs.append(num / den)
    return torch.stack(outputs, dim=-2)                                # (B, H, L, d_v)


def gated_linear_attention_parallel(q, k, v, f):
    """
    Parallel form of the same thing (paper Eq. 10): unrolling the recurrence gives

        o_i = sum_{j<=i} F_ij phi(q_i)^T phi(k_j) v_j  /  sum_{j<=i} F_ij phi(q_i)^T phi(k_j)

    i.e. O = (A * F) V / rowsum(A * F) with A = phi(Q) phi(K)^T.
    Forgetting Attention is exactly this with phi(q)^T phi(k) replaced by exp(q^T k).
    We reuse decay_bias: F = exp(D), and exp(-inf) = 0 gives the causal mask for free.
    """
    F_mat = torch.exp(decay_bias(torch.log(f)))                        # (B, H, L, L)  F_ij, 0 above diagonal
    A = feature_map(q) @ feature_map(k).transpose(-2, -1)              # (B, H, L, L)  phi(q_i)^T phi(k_j)
    W = A * F_mat                                                      # (B, H, L, L)  gated, causal weights
    return (W @ v) / W.sum(-1, keepdim=True)                           # (B, H, L, d_v)
