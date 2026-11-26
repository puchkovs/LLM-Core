import copy
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from llm_core.checkpoint import (
    atomic_save,
    capture_random_state,
    load_model,
    read_checkpoint,
    restore_random_state,
)
from llm_core.train import create_trainer


def test_all_rng_states_are_safe_serializable_and_restored(tmp_path):
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)
    state = capture_random_state()
    expected = (random.random(), np.random.random(), torch.rand(4))
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    restore_random_state(loaded)
    actual = (random.random(), np.random.random(), torch.rand(4))
    assert expected[:2] == actual[:2]
    assert torch.equal(expected[2], actual[2])


def test_round_trip_restores_output_optimizer_step_and_next_batch(training_setup):
    model, config, prepared = training_setup
    trainer = create_trainer(model, config)
    trainer.run(until_step=3)
    path = Path(config.output_dir) / "latest.pt"
    ids = torch.tensor([[1, 2, 3]])
    trainer.model.eval()
    expected = trainer.model(ids)[0].detach().clone()
    next_batch = trainer.sampler.next_batch()
    restored = create_trainer(model, config)
    restored.resume(path)
    restored.model.eval()
    assert torch.equal(restored.model(ids)[0], expected)
    assert restored.step == 3 and len(restored.optimizer.state) > 0
    assert all(
        torch.equal(x, y) for x, y in zip(next_batch, restored.sampler.next_batch(), strict=True)
    )
    loaded_model, state = load_model(
        path, prepared.tokenizer.checksum, prepared.tokenizer.vocab_size
    )
    assert state["step"] == 3 and torch.equal(loaded_model(ids)[0], expected)
    with pytest.raises(ValueError, match="tokenizer"):
        load_model(path, "0" * 64, prepared.tokenizer.vocab_size)


def test_interrupted_resume_equals_uninterrupted_with_dropout_and_schedule(
    training_setup, tmp_path
):
    model, config, _ = training_setup
    model = replace(model, dropout=0.2)
    a_config = replace(config, output_dir=str(tmp_path / "full"), schedule="cosine", warmup_steps=2)
    a = create_trainer(model, a_config)
    a.run()
    final = {k: v.clone() for k, v in a.model.state_dict().items()}
    b_config = replace(a_config, output_dir=str(tmp_path / "split"))
    b = create_trainer(model, b_config)
    b.run(until_step=3)
    c = create_trainer(model, b_config)
    c.resume(Path(b_config.output_dir) / "latest.pt")
    c.run()
    assert all(torch.equal(value, c.model.state_dict()[key]) for key, value in final.items())

    def records(directory):
        return [
            json.loads(line)
            for line in (Path(directory) / "metrics.jsonl").read_text().splitlines()
        ]

    full, split = records(a_config.output_dir), records(b_config.output_dir)
    assert [r["step"] for r in split] == list(range(1, 9))
    for key in ("training_loss", "learning_rate", "gradient_norm", "validation_loss"):
        assert [r[key] for r in full] == [r[key] for r in split]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(format_version=True),
        lambda p: p.update(step=-1),
        lambda p: p.update(elapsed_seconds=float("nan")),
        lambda p: p.update(dataset_identity="0" * 64),
        lambda p: p["scheduler_state"].update(completed_steps=7),
        lambda p: p["model_state"].update({"lm_head.weight": torch.zeros(257, 16)}),
        lambda p: p["sampler_state"].update(batch_size=99),
        lambda p: p["optimizer_state"]["state"][0].update(exp_avg=torch.zeros(1)),
        lambda p: p["random_state"].update(torch=torch.ones(1)),
        lambda p: p["optimizer_state"]["param_groups"][0].update(weight_decay=99),
        lambda p: p["optimizer_state"]["param_groups"][0].update(lr=99),
        lambda p: p["environment"].update(cpu_threads=99),
    ],
)
def test_corrupt_checkpoints_are_rejected_before_model_mutation(training_setup, tmp_path, mutation):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    trainer.train_step()
    payload = copy.deepcopy(trainer.snapshot())
    mutation(payload)
    path = tmp_path / "bad.pt"
    atomic_save(path, payload)
    target = create_trainer(model, config)
    before = {k: v.clone() for k, v in target.model.state_dict().items()}
    with pytest.raises(ValueError):
        target.resume(path)
    assert target.step == 0
    assert all(torch.equal(v, target.model.state_dict()[k]) for k, v in before.items())


def test_atomic_failure_keeps_previous_checkpoint(training_setup, tmp_path, monkeypatch):
    import llm_core.checkpoint as module

    model, config, _ = training_setup
    payload = create_trainer(model, config).snapshot()
    path = tmp_path / "model.pt"
    atomic_save(path, payload)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("simulated write failure")

    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError):
        atomic_save(path, payload)
    assert path.read_bytes() == before


def test_invalid_checkpoint_file_and_version(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        read_checkpoint(path)
    torch.save({}, path)
    with pytest.raises(ValueError):
        read_checkpoint(path)
