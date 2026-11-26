import json

import pytest

from llm_core.experiments import record_experiment


def test_experiment_record_identity_provenance_and_missing_metrics(tmp_path):
    path = tmp_path / "experiments.jsonl"
    row = record_experiment(path, "EXP-001", {"validation_loss": 1.5})
    assert json.loads(path.read_text()) == row
    assert row["git_commit"] and row["python_version"] and row["pytorch_version"]
    assert row["inference_tokens_per_second"] is None
    assert row["validation_loss"] == 1.5
    with pytest.raises(ValueError, match="already"):
        record_experiment(path, "EXP-001", {})


@pytest.mark.parametrize(
    "measurements",
    [
        {"git_commit": "invented"},
        {"training_loss": float("nan")},
        {"inference_tokens_per_second": -1},
    ],
)
def test_reject_fabricated_provenance_or_invalid_metrics(tmp_path, measurements):
    with pytest.raises(ValueError):
        record_experiment(tmp_path / "ledger.jsonl", "EXP-001", measurements)


def test_original_fixture_reproducibility_and_rng_isolation():
    import random

    from llm_core.experiments import synthetic_text

    state = random.getstate()
    text = synthetic_text(seed=11, sentences=30)
    assert text == synthetic_text(seed=11, sentences=30)
    assert text != synthetic_text(seed=12, sentences=30)
    assert text.count("\n") == 30
    assert random.getstate() == state
    for options in ({"sentences": 0}, {"seed": True}, {"sentences": 1.5}):
        with pytest.raises(ValueError):
            synthetic_text(**options)
