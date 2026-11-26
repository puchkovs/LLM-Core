"""Exact target-weighted model evaluation and an independent add-alpha bigram baseline."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from llm_core.checkpoint import load_model
from llm_core.data import PreparedDataset, TokenSplit, TokenWindows, load_prepared


@dataclass(frozen=True)
class EvaluationConfig:
    split: str = "validation"
    max_windows: int = 0
    cpu_threads: int = 2
    seed: int = 42
    smoothing: float = 1.0

    def __post_init__(self) -> None:
        if self.split not in ("train", "validation", "test"):
            raise ValueError("evaluation split must be train, validation, or test")
        for name, minimum in (("max_windows", 0), ("cpu_threads", 1), ("seed", 0)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**63:
            raise ValueError("seed must be less than 2**63")
        if (
            type(self.smoothing) not in (float, int)
            or not math.isfinite(self.smoothing)
            or self.smoothing <= 0
        ):
            raise ValueError("smoothing must be finite and positive")

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationConfig":
        try:
            obj = json.loads(Path(path).read_text(encoding="utf-8"))
            if (
                not isinstance(obj, dict)
                or set(obj) != {"format_version", "evaluation"}
                or type(obj["format_version"]) is not int
                or obj["format_version"] != 1
                or not isinstance(obj["evaluation"], dict)
            ):
                raise ValueError("invalid evaluation configuration schema/version")
            return cls(**obj["evaluation"])
        except (TypeError, json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"invalid evaluation configuration: {exc}") from exc


def _metrics(total_loss: float, tokens: int, windows: int) -> dict:
    if tokens == 0:
        raise ValueError("no evaluation target tokens")
    mean = total_loss / tokens
    if not math.isfinite(mean):
        raise ValueError("non-finite evaluation loss")
    try:
        perplexity = math.exp(mean)
    except OverflowError as exc:
        raise ValueError("evaluation perplexity overflow") from exc
    return {
        "loss": mean,
        "perplexity": perplexity,
        "evaluated_tokens": tokens,
        "evaluated_windows": windows,
    }


def evaluate_model(model, windows: TokenWindows, max_windows: int = 0) -> dict:
    if type(max_windows) is not int or max_windows < 0:
        raise ValueError("max_windows must be a nonnegative integer")
    previous = model.training
    total, count, number = 0.0, 0, 0
    try:
        model.eval()
        with torch.inference_mode():
            for x, y in windows.evaluation_windows():
                if max_windows and number >= max_windows:
                    break
                _, loss = model(x.unsqueeze(0), y.unsqueeze(0))
                if not torch.isfinite(loss):
                    raise ValueError("non-finite evaluation loss")
                total += loss.item() * y.numel()
                count += y.numel()
                number += 1
        return _metrics(total, count, number)
    finally:
        model.train(previous)


class BigramBaseline:
    """Sparse transition counts; P(next|prev)=(count+alpha)/(row_total+alpha*V)."""

    def __init__(self, vocab_size: int, smoothing: float = 1.0) -> None:
        if type(vocab_size) is not int or not 1 <= vocab_size <= 65536:
            raise ValueError("bigram vocabulary must be an integer in [1, 65536]")
        EvaluationConfig(smoothing=smoothing)
        self.vocab_size, self.smoothing = vocab_size, smoothing
        self.counts = {}
        self.row_totals = np.zeros(vocab_size, dtype=np.int64)
        self.dataset_identity = None

    def fit(self, split: TokenSplit) -> "BigramBaseline":
        if split.name != "train":
            raise ValueError("bigram must be fitted exclusively on the training split")
        if np.any(split.tokens < 0) or np.any(split.tokens >= self.vocab_size):
            raise ValueError("training tokens exceed bigram vocabulary")
        self.counts.clear()
        self.row_totals.fill(0)
        for a, b in split.spans:
            for start in range(a, b - 1, 65536):
                end = min(start + 65536, b - 1)
                previous = np.asarray(split.tokens[start:end], dtype=np.int64)
                targets = np.asarray(split.tokens[start + 1 : end + 1], dtype=np.int64)
                encoded, counts = np.unique(
                    previous * self.vocab_size + targets, return_counts=True
                )
                for pair, count in zip(encoded.tolist(), counts.tolist(), strict=True):
                    self.counts[pair] = self.counts.get(pair, 0) + count
                self.row_totals += np.bincount(previous, minlength=self.vocab_size)
        self.dataset_identity = split.dataset_identity
        return self

    def log_probability(self, previous: int, target: int) -> float:
        if self.dataset_identity is None:
            raise ValueError("fit the bigram baseline before evaluation")
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in (previous, target)):
            raise ValueError("invalid bigram token ID")
        count = self.counts.get(previous * self.vocab_size + target, 0)
        total = int(self.row_totals[previous])
        log_alpha = math.log(self.smoothing)
        numerator = np.logaddexp(math.log(count) if count else -math.inf, log_alpha)
        denominator = np.logaddexp(
            math.log(total) if total else -math.inf, log_alpha + math.log(self.vocab_size)
        )
        return float(numerator - denominator)

    def evaluate(self, windows: TokenWindows, max_windows: int = 0) -> dict:
        if type(max_windows) is not int or max_windows < 0:
            raise ValueError("max_windows must be a nonnegative integer")
        if self.dataset_identity != windows.split.dataset_identity:
            raise ValueError("baseline and evaluation dataset identities differ")
        total, count, number = 0.0, 0, 0
        for x, y in windows.evaluation_windows():
            if max_windows and number >= max_windows:
                break
            total -= sum(
                self.log_probability(a, b) for a, b in zip(x.tolist(), y.tolist(), strict=True)
            )
            count += y.numel()
            number += 1
        return _metrics(total, count, number)


def dataset_provenance(dataset: PreparedDataset) -> dict:
    hashes = [s["sha256"] for s in dataset.metadata["sources"]]
    return {
        "dataset_identity": dataset.identity,
        "source_sha256": hashes,
        "dataset_sha256": hashes[0] if len(hashes) == 1 else None,
        "tokenizer_checksum": dataset.tokenizer.checksum,
        "vocab_size": dataset.tokenizer.vocab_size,
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    directory: str | Path,
    config: EvaluationConfig,
    compare_bigram: bool = True,
) -> dict:
    dataset = load_prepared(directory)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.cpu_threads)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            model, state = load_model(
                checkpoint, dataset.tokenizer.checksum, dataset.tokenizer.vocab_size
            )
            if state["dataset_identity"] != dataset.identity:
                raise ValueError("checkpoint and evaluation dataset identities differ")
            dataset.validate_model(model.config)
            windows = TokenWindows(dataset.splits[config.split], model.config.context_length)
            result = {
                "format_version": 1,
                "configuration": asdict(config),
                **dataset_provenance(dataset),
                "model_config": asdict(model.config),
                "parameter_count": model.count_parameters(),
                "checkpoint_step": state["step"],
                "transformer": evaluate_model(model, windows, config.max_windows),
            }
            if compare_bigram:
                baseline = BigramBaseline(dataset.tokenizer.vocab_size, config.smoothing)
                baseline.fit(dataset.splits["train"])
                result["bigram"] = baseline.evaluate(windows, config.max_windows)
            return result
    finally:
        torch.set_num_threads(previous_threads)
