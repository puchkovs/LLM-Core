"""Raw text -> deterministic CPU batch -> forward/backward, without optimizer training."""

import tempfile
from pathlib import Path

import torch

from llm_core.config import ModelConfig
from llm_core.data import BatchSampler, PreparationConfig, TokenWindows, prepare_data
from llm_core.model import LLMCore

torch.manual_seed(42)
torch.set_num_threads(2)
fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/training.txt"
with tempfile.TemporaryDirectory() as temporary:
    prepared = prepare_data(
        [fixture], Path(temporary) / "prepared", PreparationConfig(vocab_size=257, context_length=4)
    )
    config = ModelConfig(vocab_size=prepared.tokenizer.vocab_size, context_length=4)
    prepared.validate_model(config)
    sampler = BatchSampler(TokenWindows(prepared.splits["train"], config.context_length), 2, 42)
    inputs, targets = sampler.next_batch()
    model = LLMCore(config)
    logits, loss = model(inputs, targets)
    loss.backward()
    assert torch.isfinite(loss)
    print(
        {
            "batch_shape": list(inputs.shape),
            "logits_shape": list(logits.shape),
            "loss": loss.detach().item(),
            "parameters": model.count_parameters(),
            "status": "forward/backward verified; no optimizer step",
        }
    )
