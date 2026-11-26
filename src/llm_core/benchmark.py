"""Bounded CPU model-only timings; setup/tokenization are excluded from timed loops."""

import copy
import json
import os
import platform
import resource
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from llm_core.checkpoint import load_model, read_checkpoint
from llm_core.config import ModelConfig, TrainingConfig
from llm_core.model import LLMCore
from llm_core.train import build_optimizer


@dataclass(frozen=True)
class BenchmarkConfig:
    warmup: int = 2
    iterations: int = 5
    batch_size: int | None = None
    sequence_length: int | None = None
    generation_tokens: int = 16
    cpu_threads: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        for name, low, high in (
            ("warmup", 0, 100),
            ("iterations", 1, 100),
            ("generation_tokens", 1, 256),
            ("cpu_threads", 1, 256),
            ("seed", 0, 2**63 - 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        for name in ("batch_size", "sequence_length"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")


def cpu_environment() -> dict:
    cpu = "unavailable"
    path = Path("/proc/cpuinfo")
    if path.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in path.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "cpu_model": cpu,
        "logical_cpus": os.cpu_count(),
        "cpu_threads": torch.get_num_threads(),
        "cuda_build": torch.version.cuda,
        "mkl_available": torch.backends.mkl.is_available(),
        "scope": "current execution process; not a user-machine claim",
    }


def _measure(operation, config: BenchmarkConfig) -> dict:
    for _ in range(config.warmup):
        operation()
    samples = []
    for _ in range(config.iterations):
        start = time.perf_counter()
        result = operation()
        samples.append(time.perf_counter() - start)
        del result
    return {
        "seconds": samples,
        "mean_seconds": statistics.mean(samples),
        "median_seconds": statistics.median(samples),
    }


def benchmark(
    model_config: ModelConfig, config: BenchmarkConfig, checkpoint: str | Path | None = None
) -> dict:
    batch = config.batch_size or model_config.batch_size
    length = config.sequence_length or model_config.context_length
    if length > model_config.context_length:
        raise ValueError("benchmark sequence_length exceeds model context")
    # Reject unexpectedly large model/batch settings before allocating attention/activations.
    if (
        model_config.expected_parameters > 10_000_000
        or batch * length * model_config.embedding_dim > 2_000_000
    ):
        raise ValueError("benchmark exceeds the bounded CPU model/activation budget")
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(config.cpu_threads)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            initialization = _measure(lambda: LLMCore(model_config), config)
            checkpoint_size = None
            if checkpoint is None:
                model = LLMCore(model_config)
            else:
                state = read_checkpoint(checkpoint)
                if state["model_config"] != asdict(model_config):
                    raise ValueError("benchmark checkpoint/model configuration mismatch")
                model, _ = load_model(
                    checkpoint, state["tokenizer_identity"], model_config.vocab_size
                )
                checkpoint_size = Path(checkpoint).stat().st_size
            x = torch.randint(model_config.vocab_size, (batch, length))
            y = torch.randint(model_config.vocab_size, (batch, length))
            model.eval()

            def forward():
                with torch.inference_mode():
                    model(x)

            forward_timing = _measure(forward, config)
            training_model = copy.deepcopy(model).train()
            optimizer = build_optimizer(training_model, TrainingConfig())

            def update():
                optimizer.zero_grad(set_to_none=True)
                _, loss = training_model(x, y)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite benchmark training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    training_model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()

            training_timing = _measure(update, config)
            prompt = x[:1, : min(8, length)].clone()

            def autoregression():
                tokens = prompt
                with torch.inference_mode():
                    for _ in range(config.generation_tokens):
                        logits, _ = model(tokens[:, -model_config.context_length :])
                        tokens = torch.cat(
                            (tokens, logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1
                        )

            inference_timing = _measure(autoregression, config)
            return {
                "format_version": 1,
                "configuration": asdict(config),
                "model_config": asdict(model_config),
                "environment": cpu_environment(),
                "parameter_count": model.count_parameters(),
                "batch_size": batch,
                "sequence_length": length,
                "initialization": initialization,
                "forward": forward_timing,
                "training_step": training_timing,
                "autoregressive_generation": inference_timing,
                "training_tokens_per_second": batch * length / training_timing["mean_seconds"],
                "inference_tokens_per_second": config.generation_tokens
                / inference_timing["mean_seconds"],
                "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "checkpoint_size_bytes": checkpoint_size,
                "estimated_fp32_weight_bytes": model.count_parameters() * 4,
                "method": {
                    "timed_setup": "excluded except initialization measurement",
                    "training": "independent in-memory copy; checkpoint file unchanged",
                    "generation": "model-only greedy fixed token count; no tokenizer or EOD stop",
                    "memory": "whole-process RSS high-water mark including setup and torch",
                },
            }
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def write_result(result: dict, path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        raise ValueError("result output already exists; choose a new path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
