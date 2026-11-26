"""Strict, versioned configuration for the decoder-only model."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    context_length: int = 64
    embedding_dim: int = 64
    num_layers: int = 2
    num_heads: int = 4
    mlp_expansion: int = 4
    batch_size: int = 16
    dropout: float = 0.0
    device: str = "cpu"
    precision: str = "float32"

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "context_length",
            "embedding_dim",
            "num_layers",
            "num_heads",
            "mlp_expansion",
            "batch_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 257 <= self.vocab_size <= 65536:
            raise ValueError("vocab_size must be between 257 and 65536")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.mlp_expansion != 4:
            raise ValueError("mlp_expansion must be 4 for the v0.1 architecture")
        if (
            type(self.dropout) not in (int, float)
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be finite and in [0, 1)")
        if self.device != "cpu":
            raise ValueError("only device='cpu' is supported in v0.1")
        if self.precision != "float32":
            raise ValueError("only precision='float32' is supported in v0.1")

    @property
    def expected_parameters(self) -> int:
        """Analytical count, NOT a measurement of an instantiated model."""
        d = self.embedding_dim
        return (
            self.num_layers * (12 * d * d + 13 * d)
            + (self.vocab_size + self.context_length + 2) * d
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"format_version": 1, "model": asdict(self)}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"invalid configuration JSON: {exc}") from exc
        if not isinstance(data, dict) or set(data) != {"format_version", "model"}:
            raise ValueError("configuration requires exactly format_version and model")
        if type(data["format_version"]) is not int or data["format_version"] != 1:
            raise ValueError("unsupported configuration format_version")
        model = data["model"]
        required = {field.name for field in fields(cls)}
        if not isinstance(model, dict) or set(model) != required:
            raise ValueError(f"model must contain exactly: {', '.join(sorted(required))}")
        return cls(**model)


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 16
    max_steps: int = 1000
    gradient_clip: float = 1.0
    validation_interval: int = 100
    checkpoint_interval: int = 100
    seed: int = 42
    cpu_threads: int = 4
    schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    validation_max_windows: int = 0
    dataset_dir: str = "data/prepared"
    output_dir: str = "runs/micro"

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "max_steps",
            "validation_interval",
            "checkpoint_interval",
            "cpu_threads",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "validation_max_windows", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed >= 2**63:
            raise ValueError("seed must be less than 2**63")
        if self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be less than max_steps")
        for name in ("learning_rate", "weight_decay", "gradient_clip", "min_lr_ratio"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.learning_rate <= 0 or self.gradient_clip <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate/gradient_clip must be positive and weight_decay >= 0")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.schedule not in ("constant", "cosine"):
            raise ValueError("schedule must be constant or cosine")
        for name in ("dataset_dir", "output_dir"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty path string")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"format_version": 1, "training": asdict(self)}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "TrainingConfig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or set(data) != {"format_version", "training"}
                or type(data["format_version"]) is not int
                or data["format_version"] != 1
                or not isinstance(data["training"], dict)
            ):
                raise ValueError("invalid training configuration schema/version")
            return cls(**data["training"])
        except (TypeError, json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"invalid training configuration: {exc}") from exc
