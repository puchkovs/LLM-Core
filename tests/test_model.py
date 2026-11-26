import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from llm_core.cli import main
from llm_core.config import ModelConfig
from llm_core.data import BatchSampler, PreparationConfig, TokenWindows, prepare_data
from llm_core.model import CausalSelfAttention, LLMCore, TransformerBlock

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return ModelConfig(
        vocab_size=257, context_length=8, embedding_dim=16, num_layers=2, num_heads=4, batch_size=2
    )


@pytest.mark.parametrize("name,count", [("micro", 136960), ("tiny", 875264), ("small", 5066752)])
def test_actual_preset_counts_and_cpu_forward_backward(name, count):
    torch.manual_seed(12)
    config = ModelConfig.load(ROOT / f"configs/{name}.json")
    model = LLMCore(config)
    assert model.count_parameters() == config.expected_parameters == count
    assert sum(p.numel() for p in model.parameters()) == count
    tokens = torch.randint(config.vocab_size, (2, 7))
    targets = torch.randint(config.vocab_size, (2, 7))
    logits, loss = model(tokens, targets)
    assert logits.shape == (2, 7, config.vocab_size)
    assert logits.device.type == "cpu" and logits.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(torch.count_nonzero(p.grad) for p in model.parameters())


def test_weight_tying_and_initialization(config):
    torch.manual_seed(9)
    model = LLMCore(config)
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.lm_head.bias is None
    for module in model.modules():
        if isinstance(module, nn.Linear) and module.bias is not None:
            assert torch.count_nonzero(module.bias) == 0
        if isinstance(module, nn.LayerNorm):
            assert torch.equal(module.weight, torch.ones_like(module.weight))
            assert torch.count_nonzero(module.bias) == 0
    weight = model.token_embedding.weight.detach()
    assert 0.018 < weight.std().item() < 0.022
    logits, loss = model(torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]]))
    loss.backward()
    assert model.lm_head.weight.grad is model.token_embedding.weight.grad
    assert torch.isfinite(logits).all()


def test_seeded_initialization_and_fp32_independent_of_global_default(config):
    torch.manual_seed(8)
    a = LLMCore(config)
    torch.manual_seed(8)
    b = LLMCore(config)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = LLMCore(config)
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert model.token_embedding.weight is model.lm_head.weight
    finally:
        torch.set_default_dtype(previous)


def test_causal_invariance_for_all_prefixes(config):
    torch.manual_seed(4)
    model = LLMCore(config).eval()
    original = torch.randint(config.vocab_size, (2, config.context_length))
    with torch.inference_mode():
        expected, _ = model(original)
        for cutoff in range(1, config.context_length):
            changed = original.clone()
            changed[:, cutoff:] = (changed[:, cutoff:] + 11) % config.vocab_size
            actual, _ = model(changed)
            torch.testing.assert_close(actual[:, :cutoff], expected[:, :cutoff], rtol=0, atol=1e-7)
            prefix, _ = model(original[:, :cutoff])
            torch.testing.assert_close(prefix, expected[:, :cutoff], rtol=0, atol=1e-7)


def mathematical_attention(module, hidden):
    """Independent explicit masked-softmax reference including all projections."""
    batch, length, width = hidden.shape
    projected = []
    for layer in (module.query, module.key, module.value):
        projected.append(
            F.linear(hidden, layer.weight, layer.bias)
            .reshape(batch, length, module.num_heads, module.head_dim)
            .permute(0, 2, 1, 3)
        )
    q, k, v = projected
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(module.head_dim)
    future = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
    weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
    mixed = (weights @ v).permute(0, 2, 1, 3).reshape(batch, length, width)
    return F.linear(mixed, module.projection.weight, module.projection.bias)


@pytest.mark.parametrize("heads,length", [(1, 1), (2, 5), (4, 7)])
def test_attention_output_and_gradient_equivalence_to_mathematical_reference(config, heads, length):
    torch.manual_seed(100)
    actual = CausalSelfAttention(replace(config, num_heads=heads)).double().eval()
    reference = copy.deepcopy(actual)
    x = torch.randn(2, length, config.embedding_dim, dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = actual(x)
    expected = mathematical_attention(reference, x_ref)
    torch.testing.assert_close(out, expected, rtol=1e-10, atol=1e-11)
    upstream = torch.randn_like(out)
    (out * upstream).sum().backward()
    (expected * upstream).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-9, atol=1e-10)
    for (name, parameter), (ref_name, ref_parameter) in zip(
        actual.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == ref_name
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-9, atol=1e-10)


def test_attention_future_gradient_is_zero(config):
    attention = CausalSelfAttention(config).double()
    hidden = torch.randn(1, 6, config.embedding_dim, dtype=torch.float64, requires_grad=True)
    attention(hidden)[:, :3].square().sum().backward()
    assert torch.count_nonzero(hidden.grad[:, 3:]) == 0
    assert torch.count_nonzero(hidden.grad[:, :3]) > 0


def test_pre_layernorm_residual_order(config):
    block = TransformerBlock(config).eval()
    hidden = torch.randn(2, 4, config.embedding_dim)
    after_attention = hidden + block.attention(block.attention_norm(hidden))
    expected = after_attention + block.mlp(block.mlp_norm(after_attention))
    torch.testing.assert_close(block(hidden), expected)


def test_dropout_is_disabled_during_evaluation(config):
    model = LLMCore(replace(config, dropout=0.5)).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    first, _ = model(tokens)
    second, _ = model(tokens)
    assert torch.equal(first, second)
    model.train()
    third, _ = model(tokens)
    assert not torch.equal(first, third)


@pytest.mark.parametrize(
    "tokens",
    [
        [[1, 2]],
        torch.ones(2, 2),
        torch.ones(2, 2, dtype=torch.int32),
        torch.tensor([1, 2]),
        torch.ones(1, 1, 1, dtype=torch.long),
        torch.empty(0, 2, dtype=torch.long),
        torch.empty(2, 0, dtype=torch.long),
        torch.ones(1, 9, dtype=torch.long),
        torch.tensor([[-1]]),
        torch.tensor([[257]]),
        torch.ones(1, 1, dtype=torch.long, device="meta"),
    ],
)
def test_invalid_model_inputs(config, tokens):
    with pytest.raises(ValueError):
        LLMCore(config)(tokens)


@pytest.mark.parametrize(
    "targets",
    [
        torch.ones(1, 2),
        torch.ones(1, 1, dtype=torch.long),
        torch.tensor([[0, -1]]),
        torch.tensor([[0, 257]]),
    ],
)
def test_invalid_targets(config, targets):
    with pytest.raises(ValueError):
        LLMCore(config)(torch.tensor([[1, 2]]), targets)


def test_loss_is_mean_over_already_shifted_targets_and_context_limit(config):
    model = LLMCore(config)
    sequence = torch.arange(config.context_length + 1).unsqueeze(0)
    logits, loss = model(sequence[:, :-1], sequence[:, 1:])
    expected = F.cross_entropy(logits.reshape(-1, config.vocab_size), sequence[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, expected)
    assert model(sequence[:, :-1])[1] is None
    with pytest.raises(ValueError, match="context_length"):
        model(sequence)
    with pytest.raises(ValueError):
        LLMCore({})


def test_raw_text_to_cpu_model_backward_without_training(tmp_path, config):
    text = tmp_path / "source.txt"
    text.write_text("The quiet robot reads a map beside a river. " * 60)
    prepared = prepare_data(
        [text], tmp_path / "prepared", PreparationConfig(vocab_size=257, context_length=8)
    )
    prepared.validate_model(config)
    sampler = BatchSampler(TokenWindows(prepared.splits["train"], 8), 2, 17)
    inputs, targets = sampler.next_batch()
    model = LLMCore(config)
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 8, 257)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_model_info_actual_counts_and_weight_estimate(capsys):
    assert main(["model-info", "--config", str(ROOT / "configs/micro.json")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["parameter_count"] == 136960
    assert result["estimated_fp32_weight_bytes"] == 136960 * 4
    assert result["context_length"] == 64
    assert result["vocab_size"] == 512
