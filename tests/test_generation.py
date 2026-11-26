import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from llm_core.cli import main
from llm_core.config import ModelConfig
from llm_core.generate import GenerationConfig, filtered_logits, generate, select_token
from llm_core.model import LLMCore
from llm_core.tokenizer import ByteBPETokenizer
from llm_core.train import create_trainer


class ControlledModel(nn.Module):
    def __init__(self, next_ids, context=4):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=257, context_length=context)
        self.next_ids = next_ids
        self.inputs = []

    def forward(self, tokens):
        assert not self.training and torch.is_inference_mode_enabled()
        self.inputs.append(tokens.clone())
        scores = torch.full((1, tokens.shape[1], 257), -100.0)
        scores[:, :, self.next_ids[min(len(self.inputs) - 1, len(self.next_ids) - 1)]] = 100
        return scores, None


def test_greedy_argmax_and_top_k_exact_support():
    logits = torch.tensor([0.0, 4.0, 2.0, 3.0])
    assert select_token(logits, GenerationConfig(greedy=True)) == 1
    scores = filtered_logits(logits, GenerationConfig(top_k=2))
    assert torch.isfinite(scores).tolist() == [False, True, False, True]
    assert select_token(logits, GenerationConfig(top_k=1)) == 1
    ties = filtered_logits(torch.zeros(5), GenerationConfig(top_k=2))
    assert torch.isfinite(ties).tolist() == [True, True, False, False, False]
    assert torch.isfinite(filtered_logits(logits, GenerationConfig(top_k=4))).all()


@pytest.mark.parametrize("p,retained", [(0.01, 1), (0.49, 1), (0.6, 2), (0.9, 3), (1.0, 4)])
def test_top_p_includes_crossing_token(p, retained):
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=torch.float64).log()
    scores = filtered_logits(logits, GenerationConfig(top_p=p))
    assert torch.isfinite(scores).sum().item() == retained
    assert torch.isfinite(scores[:retained]).all()


def test_top_k_then_top_p_and_temperature():
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    scores = filtered_logits(logits, GenerationConfig(temperature=2, top_k=2, top_p=0.7))
    assert torch.isfinite(scores).sum() == 2
    expected = torch.tensor([-1.5, -1, -0.5, 0], dtype=torch.float64)
    torch.testing.assert_close(filtered_logits(logits, GenerationConfig(temperature=2)), expected)


@pytest.mark.parametrize(
    "logits",
    [torch.tensor([3e38, -3e38, 0.0]), torch.tensor([1e308, -1e308, 0], dtype=torch.float64)],
)
def test_extreme_finite_logits_and_tiny_temperature_are_stable(logits):
    config = GenerationConfig(temperature=1e-30, top_p=0.95)
    scores = filtered_logits(logits, config)
    assert torch.isfinite(torch.softmax(scores, dim=-1)).all()
    assert select_token(logits, config) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"max_new_tokens": -1},
        {"max_new_tokens": True},
        {"temperature": 0},
        {"temperature": -1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"top_k": 0},
        {"top_k": True},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"top_p": True},
        {"seed": -1},
        {"seed": True},
        {"seed": 2**63},
        {"greedy": 1},
        {"greedy": True, "top_k": 1},
        {"greedy": True, "top_p": 1},
        {"greedy": True, "temperature": 0.5},
        {"utf8_errors": "bad"},
    ],
)
def test_invalid_generation_config(change):
    with pytest.raises(ValueError):
        GenerationConfig(**change)


@pytest.mark.parametrize(
    "logits",
    [
        torch.tensor([]),
        torch.ones(1, 2),
        torch.tensor([1]),
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([-torch.inf]),
    ],
)
def test_invalid_logits(logits):
    with pytest.raises(ValueError, match="logit"):
        filtered_logits(logits, GenerationConfig())


def test_context_truncation_and_mode_restoration():
    model = ControlledModel([97], context=3)
    result = generate(
        model, ByteBPETokenizer(), "abcdef", GenerationConfig(max_new_tokens=3, greedy=True)
    )
    assert [x.tolist() for x in model.inputs] == [
        [[100, 101, 102]],
        [[101, 102, 97]],
        [[102, 97, 97]],
    ]
    assert result.text == "abcdefaaa" and result.generated_ids == [97, 97, 97]
    assert model.training


def test_empty_prompt_eod_stopping_and_zero_budget():
    tokenizer = ByteBPETokenizer()
    model = ControlledModel([97, 256, 98])
    result = generate(model, tokenizer, "", GenerationConfig(max_new_tokens=10, greedy=True))
    assert model.inputs[0].tolist() == [[256]]
    assert result.generated_ids == [97, 256] and result.stopped_on_eod
    assert result.text == "a" and len(model.inputs) == 2
    empty_model = ControlledModel([97])
    result = generate(empty_model, tokenizer, "", GenerationConfig(max_new_tokens=0))
    assert result.text == "" and result.generated_ids == [] and empty_model.inputs == []


def test_special_literal_is_ordinary_prompt_text():
    result = generate(
        ControlledModel([256]), ByteBPETokenizer(), "<|endoftext|>", GenerationConfig(greedy=True)
    )
    assert 256 not in result.prompt_ids and result.generated_ids == [256]
    assert result.text == "<|endoftext|>"


def test_utf8_complete_and_partial_output():
    tokenizer = ByteBPETokenizer()
    config = GenerationConfig(max_new_tokens=4, greedy=True)
    result = generate(ControlledModel([240, 159, 152, 128]), tokenizer, "Привет ", config)
    assert result.text == "Привет 😀" and result.completion_text == "😀"
    result = generate(ControlledModel([240, 159]), tokenizer, "", replace(config, max_new_tokens=2))
    assert result.text == "�" and tokenizer.decode_bytes(result.generated_ids) == b"\xf0\x9f"
    model = ControlledModel([240])
    with pytest.raises(UnicodeDecodeError):
        generate(model, tokenizer, "", replace(config, max_new_tokens=1, utf8_errors="strict"))
    assert model.training


def test_seeded_generation_does_not_modify_global_torch_rng():
    torch.manual_seed(99)
    model = LLMCore(
        ModelConfig(
            vocab_size=257,
            context_length=8,
            embedding_dim=16,
            num_layers=1,
            num_heads=2,
            dropout=0.2,
        )
    )
    before = torch.get_rng_state().clone()
    config = GenerationConfig(max_new_tokens=8, seed=11, top_k=20, top_p=0.9, temperature=0.7)
    a = generate(model, ByteBPETokenizer(), "hi", config)
    b = generate(model, ByteBPETokenizer(), "hi", config)
    assert a == b and torch.equal(torch.get_rng_state(), before)
    g1, g2 = torch.Generator().manual_seed(8), torch.Generator().manual_seed(8)
    config = replace(config, seed=None)
    a = generate(model, ByteBPETokenizer(), "", config, generator=g1)
    b = generate(model, ByteBPETokenizer(), "", config, generator=g2)
    assert a == b and torch.equal(g1.get_state(), g2.get_state())


def test_incompatible_sampling_and_model_inputs():
    model, tokenizer = ControlledModel([97]), ByteBPETokenizer()
    with pytest.raises(ValueError):
        generate(model, tokenizer, None)
    with pytest.raises(ValueError, match="top_k"):
        generate(model, tokenizer, "a", GenerationConfig(top_k=258))
    with pytest.raises(ValueError, match="either"):
        generate(model, tokenizer, "a", GenerationConfig(), generator=torch.Generator())
    model.config.vocab_size = 512
    with pytest.raises(ValueError, match="vocabulary"):
        generate(model, tokenizer, "a")


def test_cli_generates_from_actual_trained_checkpoint(training_setup, capsys):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    trainer.run(until_step=2)
    path = Path(config.output_dir) / "latest.pt"
    assert (
        main(
            [
                "generate",
                "--checkpoint",
                str(path),
                "--prompt",
                "The ",
                "--max-tokens",
                "5",
                "--greedy",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["text"].startswith("The ")
    assert 1 <= len(result["generated_ids"]) <= 5
    assert main(["generate", "--checkpoint", str(path), "--greedy", "--top-k", "1"]) == 2
    assert "greedy" in capsys.readouterr().err
