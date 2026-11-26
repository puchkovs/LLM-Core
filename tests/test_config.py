import json
from dataclasses import replace
from pathlib import Path

import pytest

from llm_core.config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("preset,count", [("micro", 136960), ("tiny", 875264), ("small", 5066752)])
def test_presets(preset, count):
    assert ModelConfig.load(ROOT / f"configs/{preset}.json").expected_parameters == count


def test_round_trip(tmp_path):
    path = tmp_path / "config.json"
    config = ModelConfig()
    config.save(path)
    assert ModelConfig.load(path) == config


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 256},
        {"vocab_size": 65537},
        {"context_length": 0},
        {"embedding_dim": 63},
        {"num_heads": 0},
        {"num_layers": -1},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"dropout": float("nan")},
        {"dropout": 1},
        {"dropout": -0.1},
        {"dropout": "0"},
        {"dropout": True},
        {"mlp_expansion": 2},
        {"device": "cuda"},
        {"precision": "float16"},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        replace(ModelConfig(), **kwargs)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"format_version": 2, "model": {}},
        {"format_version": True, "model": {}},
        {"format_version": 1, "model": []},
        {"format_version": 1, "model": {"unknown": 1}},
    ],
)
def test_invalid_schema(tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        ModelConfig.load(path)


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{")
    with pytest.raises(ValueError, match="invalid configuration"):
        ModelConfig.load(path)
