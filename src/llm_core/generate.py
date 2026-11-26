"""Autoregressive CPU inference with local RNG and stable ranked sampling filters."""

import math
from dataclasses import dataclass

import torch

from llm_core.model import LLMCore
from llm_core.tokenizer import ByteBPETokenizer


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 100
    greedy: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = 42
    utf8_errors: str = "replace"

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if type(self.greedy) is not bool:
            raise ValueError("greedy must be a boolean")
        if (
            type(self.temperature) not in (int, float)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive; use --greedy for argmax")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if self.top_p is not None and (
            type(self.top_p) not in (int, float)
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be finite and in (0, 1]")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63) or None")
        if self.greedy and (
            self.top_k is not None or self.top_p is not None or self.temperature != 1
        ):
            raise ValueError(
                "greedy cannot be combined with temperature/top-k/top-p sampling options"
            )
        if self.utf8_errors not in ("strict", "replace", "ignore"):
            raise ValueError("utf8_errors must be strict, replace, or ignore")

    def validate_vocabulary(self, vocab_size: int) -> None:
        if self.top_k is not None and self.top_k > vocab_size:
            raise ValueError("top_k must not exceed the model vocabulary size")


def filtered_logits(logits: torch.Tensor, config: GenerationConfig) -> torch.Tensor:
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 1
        or logits.numel() < 1
        or not logits.is_floating_point()
        or logits.device.type != "cpu"
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("sampling requires a finite nonempty 1D floating-point CPU logit tensor")
    config.validate_vocabulary(logits.numel())
    # Center before dividing; huge finite FP32 values or tiny temperatures stay stable.
    scores = logits.detach().to(torch.float64)
    scores = (scores - scores.max()) / config.temperature
    order = torch.argsort(scores, descending=True, stable=True)
    if config.top_k is not None:
        scores[order[config.top_k :]] = -torch.inf
    if config.top_p is not None and config.top_p < 1:
        probabilities = torch.softmax(scores[order], dim=-1)
        remove = probabilities.cumsum(dim=-1) > config.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False  # retain the token that crosses the threshold
        scores[order[remove]] = -torch.inf
    return scores


def select_token(
    logits: torch.Tensor, config: GenerationConfig, generator: torch.Generator | None = None
) -> int:
    scores = filtered_logits(logits, config)
    if config.greedy:
        return int(scores.argmax().item())
    if generator is None:
        generator = torch.Generator(device="cpu")
        if config.seed is None:
            generator.seed()
        else:
            generator.manual_seed(config.seed)
    if generator.device.type != "cpu":
        raise ValueError("sampling requires a CPU torch.Generator")
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=generator).item())


@dataclass(frozen=True)
class GenerationResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    text: str
    completion_text: str
    stopped_on_eod: bool


def generate(
    model: LLMCore,
    tokenizer: ByteBPETokenizer,
    prompt: str,
    config: GenerationConfig | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    config = config or GenerationConfig(seed=None if generator is not None else 42)
    if generator is not None and config.seed is not None:
        raise ValueError("supply either a sampling seed or an explicit generator, not both")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model and tokenizer vocabulary sizes must match")
    config.validate_vocabulary(model.config.vocab_size)
    if generator is None:
        generator = torch.Generator(device="cpu")
        if config.seed is None:
            generator.seed()
        else:
            generator.manual_seed(config.seed)
    prompt_ids = tokenizer.encode(prompt)
    context = list(prompt_ids) or [tokenizer.eod_id]
    generated, stopped = [], False
    previous_mode = model.training
    try:
        model.eval()
        with torch.inference_mode():
            for _ in range(config.max_new_tokens):
                tokens = torch.tensor([context[-model.config.context_length :]], dtype=torch.long)
                logits, _ = model(tokens)
                token = select_token(logits[0, -1], config, generator)
                generated.append(token)
                if token == tokenizer.eod_id:
                    stopped = True
                    break
                context.append(token)
    finally:
        model.train(previous_mode)
    return GenerationResult(
        prompt_ids,
        generated,
        tokenizer.decode_text(prompt_ids + generated, errors=config.utf8_errors),
        tokenizer.decode_text(generated, errors=config.utf8_errors),
        stopped,
    )
