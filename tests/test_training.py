import json
import math
import signal
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from llm_core.cli import main
from llm_core.config import TrainingConfig
from llm_core.data import TokenWindows
from llm_core.train import (
    LearningRateSchedule,
    build_optimizer,
    controlled_signals,
    create_trainer,
    validate,
)


@pytest.mark.parametrize(
    "change",
    [
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1},
        {"gradient_clip": float("inf")},
        {"gradient_clip": 0},
        {"batch_size": True},
        {"max_steps": 0},
        {"validation_interval": 0},
        {"checkpoint_interval": -1},
        {"cpu_threads": 0},
        {"seed": -1},
        {"seed": 2**63},
        {"warmup_steps": 1000},
        {"schedule": "bad"},
        {"min_lr_ratio": 1.5},
        {"validation_max_windows": -1},
        {"dataset_dir": ""},
        {"output_dir": None},
    ],
)
def test_invalid_training_config(change):
    with pytest.raises(ValueError):
        replace(TrainingConfig(), **change)


def test_training_config_json(tmp_path):
    path = tmp_path / "training.json"
    config = TrainingConfig(max_steps=15)
    config.save(path)
    assert TrainingConfig.load(path) == config
    for payload in [
        {},
        {"format_version": True, "training": {}},
        {"format_version": 1, "training": {"unknown": 1}},
    ]:
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            TrainingConfig.load(path)
    path.write_text("{")
    with pytest.raises(ValueError):
        TrainingConfig.load(path)


def test_optimizer_groups_are_complete_disjoint_and_exclude_tied_embeddings(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    groups = trainer.optimizer.param_groups
    decayed, excluded = [{id(p) for p in group["params"]} for group in groups]
    assert not decayed & excluded
    assert decayed | excluded == {id(p) for p in trainer.model.parameters()}
    assert id(trainer.model.lm_head.weight) in excluded
    assert len(groups[0]["params"]) + len(groups[1]["params"]) == len(
        list(trainer.model.parameters())
    )
    for module in trainer.model.modules():
        if isinstance(module, (nn.LayerNorm, nn.Embedding)):
            assert all(id(p) in excluded for p in module.parameters(recurse=False))
        if isinstance(module, nn.Linear) and module.bias is not None:
            assert id(module.bias) in excluded
    assert groups[0]["weight_decay"] == 0.01 and groups[1]["weight_decay"] == 0


def test_scheduler_boundaries_and_restoration(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    config = replace(config, max_steps=10, schedule="cosine", warmup_steps=2, min_lr_ratio=0.1)
    scheduler = LearningRateSchedule(build_optimizer(trainer.model, config), config)
    assert scheduler.lr_for_step(1) == config.learning_rate / 2
    assert scheduler.lr_for_step(2) == config.learning_rate
    assert scheduler.lr_for_step(10) == pytest.approx(config.learning_rate * 0.1)
    rates = [scheduler.lr_for_step(i) for i in range(2, 11)]
    assert rates == sorted(rates, reverse=True)
    for _ in range(4):
        scheduler.step()
    state = scheduler.state_dict()
    restored = LearningRateSchedule(build_optimizer(trainer.model, config), config)
    restored.load_state_dict(state)
    assert restored.optimizer.param_groups[0]["lr"] == scheduler.optimizer.param_groups[0]["lr"]
    with pytest.raises(ValueError):
        restored.load_state_dict(state | {"completed_steps": True})
    with pytest.raises(ValueError):
        scheduler.lr_for_step(0)
    constant = LearningRateSchedule(
        trainer.optimizer, replace(config, schedule="constant", warmup_steps=0)
    )
    assert constant.lr_for_step(1) == constant.lr_for_step(10) == config.learning_rate


def test_single_batch_overfits(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(
        model, replace(config, max_steps=80, learning_rate=0.02, weight_decay=0.0)
    )
    x = torch.arange(1, 9).repeat(2, 1)
    y = x + 1
    initial = trainer.model(x, y)[1].item()
    losses = [trainer.train_step((x, y))["training_loss"] for _ in range(80)]
    final = trainer.model(x, y)[1].item()
    assert final < 0.2 and final < initial * 0.05
    assert losses[-1] < losses[0]


def test_validation_is_token_weighted_and_preserves_mode_and_rng(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    trainer.model.train()
    rng = torch.get_rng_state().clone()
    result = validate(trainer.model, trainer.validation)
    assert trainer.model.training and torch.equal(rng, torch.get_rng_state())
    total, count = 0, 0
    with torch.inference_mode():
        for x, y in trainer.validation.evaluation_windows():
            total += trainer.model(x[None], y[None])[1].item() * y.numel()
            count += y.numel()
    assert result["validation_tokens"] == count
    assert result["validation_loss"] == pytest.approx(total / count)
    assert result["validation_perplexity"] == pytest.approx(math.exp(total / count))
    assert validate(trainer.model, trainer.validation, 1)["validation_windows"] == 1


def test_validation_restores_mode_on_error(training_setup, monkeypatch):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    trainer.model.eval()

    def fail(*args, **kwargs):
        raise ValueError("test error")

    monkeypatch.setattr(trainer.model, "forward", fail)
    with pytest.raises(ValueError, match="test error"):
        validate(trainer.model, trainer.validation)
    assert not trainer.model.training


def test_training_rejects_wrong_batch_shape_and_test_selection(training_setup):
    model, config, prepared = training_setup
    trainer = create_trainer(model, config)
    with pytest.raises(ValueError, match="batch shape"):
        trainer.train_step((torch.ones(1, 8, dtype=torch.long), torch.ones(1, 8, dtype=torch.long)))
    with pytest.raises(ValueError, match="validation split"):
        validate(trainer.model, TokenWindows(prepared.splits["test"], 8))


def test_bounded_run_metrics_best_latest_and_controlled_stop(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    result = trainer.run(stop_requested=lambda: trainer.step >= 3)
    assert result["step"] == 3 and result["stopped_early"]
    output = Path(config.output_dir)
    assert (output / "latest.pt").exists() and (output / "best.pt").exists()
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert result["processed_tokens"] == 3 * 2 * 8
    assert records[1]["validation_loss"] is not None
    assert all(r["training_tokens_per_second"] > 0 for r in records)
    assert result["peak_process_rss_kib"] > 0
    with pytest.raises(ValueError, match="not empty"):
        create_trainer(model, config).run()


@pytest.mark.parametrize("which", ["loss", "gradient"])
def test_nonfinite_rejected_before_optimizer_step(training_setup, which):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    if which == "loss":
        trainer.model.lm_head.register_forward_hook(
            lambda module, args, output: output * float("nan")
        )
    else:
        next(trainer.model.parameters()).register_hook(lambda gradient: gradient * float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        trainer.train_step()
    assert trainer.step == 0
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters(), strict=True))


def test_signal_handlers_request_boundary_stop_and_restore():
    prior = signal.getsignal(signal.SIGINT)
    with controlled_signals() as requested:
        assert not requested()
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert requested()
    assert signal.getsignal(signal.SIGINT) is prior


def test_training_cli_and_resume(training_setup, tmp_path, capsys):
    model, config, _ = training_setup
    model_path, training_path = tmp_path / "model.json", tmp_path / "train.json"
    model.save(model_path)
    config.save(training_path)
    args = ["train", "--config", str(model_path), "--training-config", str(training_path)]
    assert main([*args, "--stop-after", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 3
    assert main([*args, "--resume", str(Path(config.output_dir) / "latest.pt")]) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 8
    assert main([*args, "--steps", "0"]) == 2
