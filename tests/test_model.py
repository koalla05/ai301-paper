"""Checks on the model: parameter overhead of the forget gate and the gate-bias initialisation."""

import math

import torch

from fox.model import GPT, GPTConfig


def test_fox_adds_only_gate_parameters():
    """FoX = baseline + one nn.Linear(d_model, n_heads) per layer: n_layers * n_heads * (d_model + 1)."""
    cfg = dict(vocab_size=65, n_layers=4, d_model=128, n_heads=4)
    extra = GPT(GPTConfig(attn="fox", **cfg)).num_params() - GPT(GPTConfig(attn="nope", **cfg)).num_params()
    assert extra == 4 * 4 * (128 + 1)


def test_spread_gate_init_gives_requested_time_scales():
    """With weights ~0, the gate starts at f_h = exp(-1/T_h), T_h = 2, 8, 32, 128 for 4 heads."""
    model = GPT(GPTConfig(vocab_size=65, attn="fox", gate_bias_init="spread"))
    f = torch.sigmoid(model.blocks[0].attn.gate.bias.detach().double())
    T = -1.0 / torch.log(f)
    torch.testing.assert_close(T, torch.tensor([2.0, 8.0, 32.0, 128.0], dtype=torch.float64), rtol=1e-5, atol=0)


def test_zero_gate_init_starts_at_one_half():
    model = GPT(GPTConfig(vocab_size=65, attn="fox"))
    assert torch.all(model.blocks[0].attn.gate.bias == 0)
    assert math.isclose(torch.sigmoid(torch.tensor(0.0)).item(), 0.5)
