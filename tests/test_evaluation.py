import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from llm_core.cli import main
from llm_core.data import PreparationConfig, TokenSplit, TokenWindows, prepare_data
from llm_core.evaluate import BigramBaseline, EvaluationConfig, evaluate_checkpoint, evaluate_model
from llm_core.train import create_trainer


def split(tmp_path, tokens, name="train", spans=None, identity="a" * 64):
    path = tmp_path / f"{name}.bin"
    np.asarray(tokens, dtype="<u2").tofile(path)
    array = np.memmap(path, mode="r", dtype="<u2")
    return TokenSplit(name, array, spans or ((0, len(tokens)),), identity)


def test_add_alpha_probabilities_unseen_rows_and_document_boundaries(tmp_path):
    train = split(tmp_path, [0, 1, 0, 1, 2], spans=((0, 3), (3, 5)))
    baseline = BigramBaseline(3, 1.0).fit(train)
    assert math.exp(baseline.log_probability(0, 1)) == pytest.approx(2 / 4)
    assert math.exp(baseline.log_probability(0, 2)) == pytest.approx(1 / 4)
    assert math.exp(baseline.log_probability(1, 2)) == pytest.approx(2 / 5)
    assert math.exp(baseline.log_probability(2, 0)) == pytest.approx(1 / 3)
    for a in range(3):
        assert sum(math.exp(baseline.log_probability(a, b)) for b in range(3)) == pytest.approx(1)
    assert sum(baseline.counts.values()) == 3  # no transition from doc 1 to doc 2
    baseline.fit(train)
    assert sum(baseline.counts.values()) == 3  # refit resets rather than double-counting


def test_bigram_target_counts_and_loss_independent_of_window_length(tmp_path):
    baseline = BigramBaseline(3).fit(split(tmp_path, [0, 1, 0, 1, 2], spans=((0, 3), (3, 5))))
    validation = split(tmp_path, [0, 1, 2, 1, 2], "validation", ((0, 3), (3, 5)))
    first = baseline.evaluate(TokenWindows(validation, 1))
    second = baseline.evaluate(TokenWindows(validation, 2))
    assert first["evaluated_tokens"] == second["evaluated_tokens"] == 3
    expected = -(math.log(0.5) + 2 * math.log(0.4)) / 3
    assert first["loss"] == pytest.approx(expected)
    assert first["perplexity"] == pytest.approx(math.exp(expected))
    assert second["loss"] == pytest.approx(expected)
    assert baseline.evaluate(TokenWindows(validation, 1), 1)["evaluated_tokens"] == 1


class TargetMeanModel(nn.Module):
    def forward(self, x, y):
        assert not self.training and torch.is_inference_mode_enabled()
        return None, y.float().mean()


def test_model_loss_is_target_weighted_including_short_tail(tmp_path):
    windows = TokenWindows(split(tmp_path, list(range(10)), "test"), 4)
    model = TargetMeanModel().train()
    rng = torch.get_rng_state().clone()
    metrics = evaluate_model(model, windows)
    assert metrics["loss"] == 5 and metrics["evaluated_tokens"] == 9
    assert metrics["evaluated_windows"] == 3
    assert metrics["perplexity"] == pytest.approx(math.exp(5))
    assert model.training and torch.equal(torch.get_rng_state(), rng)
    limited = evaluate_model(model, windows, 2)
    assert limited["loss"] == 4.5 and limited["evaluated_tokens"] == 8


def test_mode_restored_on_evaluation_failure(tmp_path):
    class FailingModel(nn.Module):
        def forward(self, x, y):
            return None, torch.tensor(float("nan"))

    model = FailingModel().train()
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_model(model, TokenWindows(split(tmp_path, [0, 1], "test"), 1))
    assert model.training


@pytest.mark.parametrize(
    "change",
    [
        {"split": "all"},
        {"cpu_threads": 0},
        {"max_windows": -1},
        {"seed": True},
        {"seed": 2**63},
        {"smoothing": 0},
        {"smoothing": float("nan")},
    ],
)
def test_invalid_evaluation_config(change):
    with pytest.raises(ValueError):
        EvaluationConfig(**change)


@pytest.mark.parametrize(
    "size,smoothing", [(0, 1), (65537, 1), (True, 1), (3, -1), (3, float("inf"))]
)
def test_invalid_bigram_config(size, smoothing):
    with pytest.raises(ValueError):
        BigramBaseline(size, smoothing)


def test_baseline_rejects_leakage_and_invalid_ids(tmp_path):
    baseline = BigramBaseline(3)
    with pytest.raises(ValueError, match="fit"):
        baseline.log_probability(0, 1)
    with pytest.raises(ValueError, match="training split"):
        baseline.fit(split(tmp_path, [0, 1], "validation"))
    baseline.fit(split(tmp_path, [0, 1]))
    for token in [-1, 3, True]:
        with pytest.raises(ValueError):
            baseline.log_probability(token, 1)
    with pytest.raises(ValueError, match="identities"):
        baseline.evaluate(TokenWindows(split(tmp_path, [0, 1], "test", identity="b" * 64), 1))
    with pytest.raises(ValueError):
        baseline.fit(split(tmp_path, [0, 4]))


def test_sparse_large_vocabulary_and_extreme_smoothing(tmp_path):
    train = split(tmp_path, [65535, 65535, 0])
    baseline = BigramBaseline(65536, 1e300).fit(train)
    assert len(baseline.counts) == 2
    assert math.isfinite(baseline.log_probability(65535, 0))
    assert math.exp(baseline.log_probability(1, 0)) == pytest.approx(1 / 65536)


def test_checkpoint_dataset_compatibility_and_cli(training_setup, tmp_path, capsys):
    model, config, prepared = training_setup
    trainer = create_trainer(model, config)
    trainer.run(until_step=2)
    checkpoint = Path(config.output_dir) / "latest.pt"
    previous_threads = torch.get_num_threads()
    result = evaluate_checkpoint(checkpoint, config.dataset_dir, EvaluationConfig(split="test"))
    assert result["transformer"]["evaluated_tokens"] == result["bigram"]["evaluated_tokens"]
    assert torch.get_num_threads() == previous_threads
    assert result["dataset_sha256"] == prepared.metadata["sources"][0]["sha256"]
    args = ["evaluate", "--checkpoint", str(checkpoint), "--dataset", config.dataset_dir]
    assert main([*args, "--split", "test", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["transformer"]["evaluated_tokens"] > 0
    assert main(args) == 0
    assert "validation transformer:" in capsys.readouterr().out
    assert (
        main(
            [
                "evaluate",
                "--baseline-only",
                "--dataset",
                config.dataset_dir,
                "--context-length",
                "8",
                "--json",
            ]
        )
        == 0
    )
    assert "bigram" in json.loads(capsys.readouterr().out)
    alternate = tmp_path / "alternate"
    prepare_data(
        [tmp_path / "source.txt"],
        alternate,
        PreparationConfig(vocab_size=257, context_length=8, seed=7),
    )
    with pytest.raises(ValueError, match="identities"):
        evaluate_checkpoint(checkpoint, alternate, EvaluationConfig())


def test_evaluation_configuration_file(tmp_path):
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({"format_version": 1, "evaluation": {"split": "test"}}))
    assert EvaluationConfig.load(path).split == "test"
    for data in [
        {},
        {"format_version": True, "evaluation": {}},
        {"format_version": 1, "evaluation": {"unknown": 1}},
    ]:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            EvaluationConfig.load(path)


def test_invalid_window_limit(tmp_path):
    windows = TokenWindows(split(tmp_path, [0, 1]), 1)
    for limit in [-1, True]:
        with pytest.raises(ValueError):
            evaluate_model(TargetMeanModel(), windows, limit)
        with pytest.raises(ValueError):
            BigramBaseline(2).fit(windows.split).evaluate(windows, limit)
