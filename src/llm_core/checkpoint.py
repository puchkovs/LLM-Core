"""Versioned, atomically written CPU checkpoints using weights-only deserialization."""

import math
import os
import pickle
import platform
import random
import tempfile
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from llm_core.config import ModelConfig, TrainingConfig
from llm_core.model import LLMCore

FORMAT_VERSION = 1


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "cpu_threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def capture_random_state() -> dict:
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state().clone(),
        "numpy": {
            "algorithm": algorithm,
            "keys": torch.tensor(keys.astype(np.int64)),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
    }


def restore_random_state(state: dict) -> None:
    """Validate all three RNG states on disposable generators before applying them."""
    try:
        if not isinstance(state, dict) or set(state) != {"python", "torch", "numpy"}:
            raise ValueError("invalid random state schema")
        n = state["numpy"]
        keys = n["keys"]
        if (
            not isinstance(keys, torch.Tensor)
            or keys.dtype != torch.int64
            or keys.shape != (624,)
            or keys.min() < 0
            or keys.max() >= 2**32
        ):
            raise ValueError("invalid NumPy RNG keys")
        numpy_state = (
            n["algorithm"],
            keys.numpy().astype(np.uint32),
            n["position"],
            n["has_gauss"],
            n["cached_gaussian"],
        )
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(numpy_state)
        torch.Generator(device="cpu").set_state(state["torch"])
        random.setstate(state["python"])
        np.random.set_state(numpy_state)
        torch.set_rng_state(state["torch"])
    except (KeyError, TypeError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"invalid checkpoint random state: {exc}") from exc


def atomic_save(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path: str | Path) -> dict:
    """Load trusted checkpoints only. Never fall back to unrestricted pickle loading."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise ValueError(f"invalid or unsupported checkpoint: {exc}") from exc
    required = {
        "format_version",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "step",
        "model_config",
        "training_config",
        "dataset_identity",
        "tokenizer_identity",
        "random_state",
        "sampler_state",
        "best_validation_loss",
        "processed_tokens",
        "elapsed_seconds",
        "environment",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid checkpoint schema")
    if type(payload["format_version"]) is not int or payload["format_version"] != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format_version")
    try:
        for name, config_class in (
            ("model_config", ModelConfig),
            ("training_config", TrainingConfig),
        ):
            if not isinstance(payload[name], dict) or set(payload[name]) != {
                f.name for f in fields(config_class)
            }:
                raise ValueError(f"invalid checkpoint {name}")
            config_class(**payload[name])
        steps = payload["training_config"]["max_steps"]
        if type(payload["step"]) is not int or not 0 <= payload["step"] <= steps:
            raise ValueError("invalid checkpoint step")
        for key in ("dataset_identity", "tokenizer_identity"):
            value = payload[key]
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError(f"invalid checkpoint {key}")
        if type(payload["processed_tokens"]) is not int or payload["processed_tokens"] < 0:
            raise ValueError("invalid processed_tokens")
        for key in ("elapsed_seconds", "best_validation_loss"):
            value = payload[key]
            if key == "best_validation_loss" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid checkpoint {key}")
    except (TypeError, KeyError) as exc:
        raise ValueError(f"invalid checkpoint metadata: {exc}") from exc
    return payload


def validate_model_state(model: LLMCore, state: dict) -> None:
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("checkpoint model tensors do not match model architecture")
    for name, tensor in expected.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != tensor.shape
            or value.dtype != tensor.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"invalid checkpoint model tensor: {name}")
    if not torch.equal(state["token_embedding.weight"], state["lm_head.weight"]):
        raise ValueError("checkpoint tied weights disagree")


def load_model(path: str | Path, tokenizer_checksum: str, vocab_size: int) -> tuple[LLMCore, dict]:
    payload = read_checkpoint(path)
    config = ModelConfig(**payload["model_config"])
    if payload["tokenizer_identity"] != tokenizer_checksum or config.vocab_size != vocab_size:
        raise ValueError("checkpoint and tokenizer are incompatible")
    # Constructing an inference model must not advance the caller's sampling RNG.
    with torch.random.fork_rng(devices=[]):
        model = LLMCore(config)
    validate_model_state(model, payload["model_state"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def compatible_training(saved: dict, current: TrainingConfig) -> bool:
    """Paths may relocate; the data identity is validated separately."""
    ignored = {"dataset_dir", "output_dir"}
    return {k: v for k, v in saved.items() if k not in ignored} == {
        k: v for k, v in asdict(current).items() if k not in ignored
    }
