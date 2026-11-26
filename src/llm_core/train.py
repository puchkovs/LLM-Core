"""CPU FP32 training, deterministic validation, scheduling and exact checkpoint resume."""

import json
import math
import random
import resource
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from llm_core.checkpoint import (
    atomic_save,
    capture_random_state,
    compatible_training,
    environment,
    read_checkpoint,
    restore_random_state,
    validate_model_state,
)
from llm_core.config import ModelConfig, TrainingConfig
from llm_core.data import BatchSampler, PreparedDataset, TokenWindows, load_prepared
from llm_core.model import LLMCore


def configure_cpu(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def build_optimizer(model: LLMCore, config: TrainingConfig) -> torch.optim.AdamW:
    no_decay, decay = set(), set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm)):
            no_decay.update(id(p) for p in module.parameters(recurse=False))
        if isinstance(module, nn.Linear):
            decay.add(id(module.weight))
            if module.bias is not None:
                no_decay.add(id(module.bias))
    decay -= no_decay  # the output head shares its weight with the token embedding
    parameters = [p for p in model.parameters() if p.requires_grad]
    if any(id(p) not in decay | no_decay for p in parameters):
        raise ValueError("optimizer encountered an unclassified model parameter")
    groups = [
        {"params": [p for p in parameters if id(p) in decay], "weight_decay": config.weight_decay},
        {"params": [p for p in parameters if id(p) in no_decay], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False
    )


class LearningRateSchedule:
    """1-indexed update LR; state points to the next update after completed_steps."""

    def __init__(self, optimizer: torch.optim.Optimizer, config: TrainingConfig) -> None:
        self.optimizer, self.config = optimizer, config
        self.completed_steps = 0
        self._apply()

    def lr_for_step(self, step: int) -> float:
        c = self.config
        if type(step) is not int or not 1 <= step <= c.max_steps:
            raise ValueError("schedule step is outside [1, max_steps]")
        if c.warmup_steps and step <= c.warmup_steps:
            return c.learning_rate * step / c.warmup_steps
        if c.schedule == "constant":
            return c.learning_rate
        start = max(1, c.warmup_steps)
        progress = (step - start) / max(1, c.max_steps - start)
        factor = c.min_lr_ratio + (1 - c.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
        return c.learning_rate * factor

    def _apply(self) -> None:
        lr = self.lr_for_step(min(self.completed_steps + 1, self.config.max_steps))
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> None:
        if self.completed_steps >= self.config.max_steps:
            raise ValueError("schedule is already complete")
        self.completed_steps += 1
        self._apply()

    def state_dict(self) -> dict:
        return {
            "format_version": 1,
            "completed_steps": self.completed_steps,
            "schedule": self.config.schedule,
            "max_steps": self.config.max_steps,
            "warmup_steps": self.config.warmup_steps,
            "base_lr": self.config.learning_rate,
            "min_lr_ratio": self.config.min_lr_ratio,
        }

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        if (
            not isinstance(state, dict)
            or set(state) != set(expected)
            or any(
                type(state[k]) is not type(v) or state[k] != v
                for k, v in expected.items()
                if k != "completed_steps"
            )
            or type(state["completed_steps"]) is not int
            or not 0 <= state["completed_steps"] <= self.config.max_steps
        ):
            raise ValueError("incompatible scheduler state")
        self.completed_steps = state["completed_steps"]
        self._apply()


def validate(model: LLMCore, windows: TokenWindows, max_windows: int = 0) -> dict:
    if windows.split.name != "validation":
        raise ValueError("training checkpoint selection requires the validation split")
    if type(max_windows) is not int or max_windows < 0:
        raise ValueError("max_windows must be a nonnegative integer")
    previous_mode = model.training
    total_loss, count, evaluated_windows = 0.0, 0, 0
    try:
        model.eval()
        with torch.inference_mode():
            for x, y in windows.evaluation_windows():
                if max_windows and evaluated_windows >= max_windows:
                    break
                _, loss = model(x.unsqueeze(0), y.unsqueeze(0))
                if not torch.isfinite(loss):
                    raise ValueError("non-finite validation loss")
                total_loss += loss.item() * y.numel()
                count += y.numel()
                evaluated_windows += 1
        if not count:
            raise ValueError("no validation target tokens were evaluated")
        mean = total_loss / count
        try:
            perplexity = math.exp(mean)
        except OverflowError as exc:
            raise ValueError("validation perplexity overflow") from exc
        return {
            "validation_loss": mean,
            "validation_perplexity": perplexity,
            "validation_tokens": count,
            "validation_windows": evaluated_windows,
        }
    finally:
        model.train(previous_mode)


def _validate_optimizer(optimizer: torch.optim.AdamW, step: int) -> None:
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if step == 0 and not state:
                continue
            if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("invalid AdamW checkpoint state")
            for name in ("exp_avg", "exp_avg_sq"):
                tensor = state[name]
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.shape != parameter.shape
                    or tensor.dtype != parameter.dtype
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError(f"invalid AdamW {name}")
            if (
                not isinstance(state["step"], torch.Tensor)
                or state["step"].numel() != 1
                or state["step"].item() != step
            ):
                raise ValueError("AdamW step disagrees with checkpoint global step")


class Trainer:
    def __init__(self, model: LLMCore, dataset: PreparedDataset, config: TrainingConfig) -> None:
        dataset.validate_model(model.config)
        if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("training supports CPU FP32 model weights only")
        self.model, self.dataset, self.config = model, dataset, config
        self.sampler = BatchSampler(
            TokenWindows(dataset.splits["train"], model.config.context_length),
            config.batch_size,
            config.seed,
        )
        self.validation = TokenWindows(dataset.splits["validation"], model.config.context_length)
        self.optimizer = build_optimizer(model, config)
        self.scheduler = LearningRateSchedule(self.optimizer, config)
        self.step, self.processed_tokens, self.elapsed_seconds = 0, 0, 0.0
        self.best_validation_loss = None
        self.resumed = False

    def train_step(self, batch: tuple | None = None) -> dict:
        if self.step >= self.config.max_steps:
            raise ValueError("maximum training step budget reached")
        self.model.train()
        x, y = self.sampler.next_batch() if batch is None else batch
        if (
            not isinstance(x, torch.Tensor)
            or not isinstance(y, torch.Tensor)
            or tuple(x.shape) != (self.config.batch_size, self.model.config.context_length)
            or x.shape != y.shape
        ):
            raise ValueError("training batch shape must match configured batch_size/context_length")
        lr = self.optimizer.param_groups[0]["lr"]
        _, loss = self.model(x, y)
        if not torch.isfinite(loss):
            raise ValueError("non-finite training loss; optimizer step was not executed")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        try:
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True
            )
        except RuntimeError as exc:
            raise ValueError(
                "non-finite training gradient; optimizer step was not executed"
            ) from exc
        self.optimizer.step()
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError(
                "optimizer produced non-finite parameters; keep the previous checkpoint"
            )
        self.scheduler.step()
        self.step += 1
        self.processed_tokens += y.numel()
        return {
            "step": self.step,
            "training_loss": loss.detach().item(),
            "learning_rate": lr,
            "gradient_norm": norm.item(),
            "processed_tokens": self.processed_tokens,
            "validation_loss": None,
            "validation_perplexity": None,
            "validation_tokens": 0,
            "validation_windows": 0,
        }

    def snapshot(self) -> dict:
        return {
            "format_version": 1,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "step": self.step,
            "model_config": asdict(self.model.config),
            "training_config": asdict(self.config),
            "dataset_identity": self.dataset.identity,
            "tokenizer_identity": self.dataset.tokenizer.checksum,
            "random_state": capture_random_state(),
            "sampler_state": self.sampler.state_dict(),
            "best_validation_loss": self.best_validation_loss,
            "processed_tokens": self.processed_tokens,
            "elapsed_seconds": self.elapsed_seconds,
            "environment": environment(),
        }

    def save(self, path: str | Path) -> None:
        atomic_save(path, self.snapshot())

    def resume(self, path: str | Path) -> None:
        state = read_checkpoint(path)
        if (
            state["model_config"] != asdict(self.model.config)
            or not compatible_training(state["training_config"], self.config)
            or state["dataset_identity"] != self.dataset.identity
            or state["tokenizer_identity"] != self.dataset.tokenizer.checksum
        ):
            raise ValueError("checkpoint model/training/dataset/tokenizer compatibility mismatch")
        if state["environment"] != environment():
            raise ValueError(
                "exact resume requires the same Python/PyTorch/NumPy/threads environment"
            )
        if (
            state["processed_tokens"]
            != state["step"] * self.config.batch_size * self.model.config.context_length
        ):
            raise ValueError("checkpoint processed token count disagrees with completed steps")
        # Preflight model/optimizer/scheduler/sampler/RNG on temporary objects first.
        with torch.random.fork_rng(devices=[]):
            candidate = LLMCore(self.model.config)
        validate_model_state(candidate, state["model_state"])
        candidate.load_state_dict(state["model_state"])
        optimizer = build_optimizer(candidate, self.config)
        expected_groups = optimizer.state_dict()["param_groups"]
        try:
            optimizer.load_state_dict(state["optimizer_state"])
            loaded_groups = optimizer.state_dict()["param_groups"]
            for loaded, expected in zip(loaded_groups, expected_groups, strict=True):
                if {k: v for k, v in loaded.items() if k != "lr"} != {
                    k: v for k, v in expected.items() if k != "lr"
                }:
                    raise ValueError("AdamW groups/hyperparameters disagree with configuration")
            saved_lrs = [g["lr"] for g in optimizer.param_groups]
            _validate_optimizer(optimizer, state["step"])
            scheduler = LearningRateSchedule(optimizer, self.config)
            scheduler.load_state_dict(state["scheduler_state"])
            if saved_lrs != [g["lr"] for g in optimizer.param_groups]:
                raise ValueError("optimizer learning rate disagrees with scheduler state")
            if scheduler.completed_steps != state["step"]:
                raise ValueError("scheduler and global step disagree")
            sampler = BatchSampler(self.sampler.windows, self.config.batch_size, self.config.seed)
            sampler.load_state_dict(state["sampler_state"])
        except (KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"invalid checkpoint restoration state: {exc}") from exc
        before = capture_random_state()
        try:
            restore_random_state(state["random_state"])
        finally:
            restore_random_state(before)
        self.model.load_state_dict(candidate.state_dict())
        self.optimizer.load_state_dict(state["optimizer_state"])
        self.scheduler.load_state_dict(state["scheduler_state"])
        self.sampler = sampler
        self.step, self.processed_tokens = state["step"], state["processed_tokens"]
        self.elapsed_seconds, self.best_validation_loss = (
            state["elapsed_seconds"],
            state["best_validation_loss"],
        )
        restore_random_state(state["random_state"])
        self.resumed = True

    def run(self, until_step: int | None = None, stop_requested=None) -> dict:
        target = self.config.max_steps if until_step is None else until_step
        if type(target) is not int or not self.step <= target <= self.config.max_steps:
            raise ValueError("run target must be between the restored step and max_steps")
        output = Path(self.config.output_dir)
        if output.exists() and any(output.iterdir()) and not self.resumed:
            raise ValueError("output directory is not empty; choose a new run or use --resume")
        if self.resumed and (output / "run.json").exists():
            prior = json.loads((output / "run.json").read_text(encoding="utf-8"))
            if (
                prior.get("dataset_identity") != self.dataset.identity
                or prior.get("model") != asdict(self.model.config)
                or not compatible_training(prior.get("training", {}), self.config)
            ):
                raise ValueError("resume output directory belongs to an incompatible run")
        output.mkdir(parents=True, exist_ok=True)
        metadata = {
            "format_version": 1,
            "model": asdict(self.model.config),
            "training": asdict(self.config),
            "dataset_identity": self.dataset.identity,
            "tokenizer_identity": self.dataset.tokenizer.checksum,
            "environment": environment(),
            "parameters": self.model.count_parameters(),
        }
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        self.dataset.tokenizer.save(output / "tokenizer.json")
        log_path = output / "metrics.jsonl"
        if self.resumed and log_path.exists():
            retained = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    break  # a process may have died during its final log append
                if entry["step"] <= self.step:
                    retained.append(json.dumps(entry, allow_nan=False))
            log_path.write_text("".join(line + "\n" for line in retained), encoding="utf-8")
        start, previous_elapsed = time.perf_counter(), self.elapsed_seconds
        final_record = None
        with log_path.open("a", encoding="utf-8") as log:
            while self.step < target and not (stop_requested and stop_requested()):
                record = self.train_step()
                best = False
                if (
                    self.step % self.config.validation_interval == 0
                    or self.step == self.config.max_steps
                ):
                    record.update(
                        validate(self.model, self.validation, self.config.validation_max_windows)
                    )
                    if (
                        self.best_validation_loss is None
                        or record["validation_loss"] < self.best_validation_loss
                    ):
                        self.best_validation_loss = record["validation_loss"]
                        best = True
                self.elapsed_seconds = previous_elapsed + time.perf_counter() - start
                record.update(
                    elapsed_seconds=self.elapsed_seconds,
                    training_tokens_per_second=self.processed_tokens / self.elapsed_seconds,
                )
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if best:
                    self.save(output / "best.pt")
                if self.step % self.config.checkpoint_interval == 0:
                    self.save(output / "latest.pt")
                final_record = record
        self.elapsed_seconds = previous_elapsed + time.perf_counter() - start
        self.save(output / "latest.pt")
        return {
            "step": self.step,
            "processed_tokens": self.processed_tokens,
            "elapsed_seconds": self.elapsed_seconds,
            "training_tokens_per_second": self.processed_tokens / max(self.elapsed_seconds, 1e-12),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "best_validation_loss": self.best_validation_loss,
            "last_record": final_record,
            "checkpoint": str(output / "latest.pt"),
            "stopped_early": self.step < self.config.max_steps,
        }


def create_trainer(model_config: ModelConfig, config: TrainingConfig) -> Trainer:
    dataset = load_prepared(config.dataset_dir)
    configure_cpu(config.seed, config.cpu_threads)
    return Trainer(LLMCore(model_config), dataset, config)


@contextmanager
def controlled_signals():
    """SIGINT/SIGTERM request a stop at a fully completed step boundary."""
    requested = [False]

    def request_stop(signum, frame):
        requested[0] = True

    previous = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: requested[0]
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
