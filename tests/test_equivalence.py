"""
Numerical checks that the different ways of writing Forgetting Attention agree.

Run with:  pytest -v
All tests use float64 and small sizes, so the comparisons can use tight tolerances.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from fox.attention import (
    alibi_bias,
    alibi_slopes,
    causal_softmax_attention,
    decay_bias,
    fox_attention,
    fox_attention_naive,
    gated_linear_attention_parallel,
    gated_linear_attention_recurrent,
)

B, H, L, D_HEAD = 2, 3, 12, 8
DTYPE = torch.float64


@pytest.fixture
def qkv():
    torch.manual_seed(0)
    q = torch.randn(B, H, L, D_HEAD, dtype=DTYPE)
    k = torch.randn(B, H, L, D_HEAD, dtype=DTYPE)
    v = torch.randn(B, H, L, D_HEAD, dtype=DTYPE)
    return q, k, v


@pytest.fixture
def gate_logits():
    """Pre-sigmoid gate values w_f^T x_t + b_f, random.  (B, H, L)"""
    torch.manual_seed(1)
    return torch.randn(B, H, L, dtype=DTYPE) * 2.0


def test_decay_bias_structure(gate_logits):
    """D has zeros on the diagonal, -inf above it, and is <= 0 below it."""
    D = decay_bias(F.logsigmoid(gate_logits))                          # (B, H, L, L)
    i, j = torch.tril_indices(L, L)
    assert torch.all(torch.diagonal(D, dim1=-2, dim2=-1) == 0)
    assert torch.all(torch.isneginf(D[..., torch.triu(torch.ones(L, L, dtype=torch.bool), 1)]))
    assert torch.all(D[..., i, j] <= 0)


def test_naive_equals_cumsum_fox(qkv, gate_logits):
    """Explicit products of gates (Eq. 11) == softmax(QK^T/sqrt(d) + D) V with D from cumsum (Eq. 13)."""
    q, k, v = qkv
    f = torch.sigmoid(gate_logits)                                     # gate values
    log_f = F.logsigmoid(gate_logits)                                  # stable log of the same values
    out_naive = fox_attention_naive(q, k, v, f)
    out_fast = fox_attention(q, k, v, log_f)
    torch.testing.assert_close(out_naive, out_fast, rtol=1e-10, atol=1e-10)


def test_gla_recurrent_equals_parallel(qkv, gate_logits):
    """Gated linear attention: RNN form (Eq. 7-9) == parallel form with F_ij (Eq. 10)."""
    q, k, v = qkv
    f = torch.sigmoid(gate_logits)
    out_rec = gated_linear_attention_recurrent(q, k, v, f)
    out_par = gated_linear_attention_parallel(q, k, v, f)
    torch.testing.assert_close(out_rec, out_par, rtol=1e-10, atol=1e-10)


def test_all_gates_one_equals_causal_softmax(qkv):
    """With f_t = 1 (log f_t = 0) nothing is forgotten: FoX reduces to plain causal attention."""
    q, k, v = qkv
    log_f = torch.zeros(B, H, L, dtype=DTYPE)
    torch.testing.assert_close(fox_attention(q, k, v, log_f), causal_softmax_attention(q, k, v),
                               rtol=1e-10, atol=1e-10)


def test_constant_gate_reproduces_alibi(qkv):
    """A constant, data-independent gate f^(h) = exp(-m_h) gives exactly the ALiBi bias."""
    q, k, v = qkv
    m = alibi_slopes(H).to(DTYPE)                                      # (H,)
    log_f = (-m).view(1, H, 1).expand(B, H, L)                         # (B, H, L)  log f = -m_h everywhere

    # 1) the bias matrices agree (including the -inf above the diagonal)
    D = decay_bias(log_f)                                              # (B, H, L, L)
    bias = alibi_bias(H, L, dtype=DTYPE)                               # (H, L, L)
    torch.testing.assert_close(D, bias.expand(B, H, L, L), rtol=1e-12, atol=1e-12)

    # 2) the attention outputs agree
    out_alibi = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    torch.testing.assert_close(fox_attention(q, k, v, log_f), out_alibi, rtol=1e-10, atol=1e-10)

    # 3) the gate parametrisation can express this: a bias b with sigmoid(b) = exp(-m), weights = 0
    b = -torch.log(torch.expm1(m))                                     # logit(exp(-m)) = -log(e^m - 1)
    torch.testing.assert_close(F.logsigmoid(b), -m, rtol=1e-12, atol=1e-12)


def test_gradients_flow_to_gate_parameters(qkv):
    """The gate layer nn.Linear(d_model, H) receives finite, non-zero gradients through FoX."""
    q, k, v = qkv
    d_model = 16
    torch.manual_seed(2)
    x = torch.randn(B, L, d_model, dtype=DTYPE)                        # token representations
    gate = torch.nn.Linear(d_model, H).to(DTYPE)                       # w_f, b_f for every head

    log_f = F.logsigmoid(gate(x)).transpose(1, 2)                      # (B, L, H) -> (B, H, L)
    out = fox_attention(q, k, v, log_f)
    loss = (out * torch.randn_like(out)).sum()                         # random linear "loss"
    loss.backward()

    for p in (gate.weight, gate.bias):
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_naive_and_cumsum_have_same_gradients(qkv, gate_logits):
    """Not only the outputs: gradients w.r.t. the gate logits also match between the two forms."""
    q, k, v = qkv
    target = torch.randn(B, H, L, D_HEAD, dtype=DTYPE)

    g1 = gate_logits.clone().requires_grad_(True)
    (fox_attention_naive(q, k, v, torch.sigmoid(g1)) * target).sum().backward()

    g2 = gate_logits.clone().requires_grad_(True)
    (fox_attention(q, k, v, F.logsigmoid(g2)) * target).sum().backward()

    torch.testing.assert_close(g1.grad, g2.grad, rtol=1e-8, atol=1e-10)
