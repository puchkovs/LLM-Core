"""Bounded synthetic training verification; no downloads or general language-quality claim."""

import argparse
import hashlib
import json
import random
import resource
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import torch

from llm_core.checkpoint import environment
from llm_core.config import ModelConfig, TrainingConfig
from llm_core.data import PreparationConfig, prepare_data
from llm_core.model import LLMCore
from llm_core.train import Trainer, configure_cpu, create_trainer, validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/smoke-demo", help="new experiment directory")
    parser.add_argument("--steps", type=int, default=120, help="bounded Micro steps, 1–200")
    args = parser.parse_args()
    if not 1 <= args.steps <= 200:
        parser.error("smoke steps must be in [1, 200]")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(2026)
    adjectives = "quiet curious patient careful cheerful clever gentle calm".split()
    subjects = "robot reader painter teacher student sailor writer gardener".split()
    verbs = "studies draws describes observes finds carries inspects remembers".split()
    objects = "map notebook picture flower letter book basket stone".split()
    places = "river garden window bridge library village forest harbor".split()
    text = "".join(
        f"The {rng.choice(adjectives)} {rng.choice(subjects)} {rng.choice(verbs)} "
        f"a {rng.choice(objects)} beside the {rng.choice(places)}.\n"
        for _ in range(1400)
    )
    source = output / "synthetic.txt"
    source.write_text(text, encoding="utf-8")
    prepared = prepare_data(
        [source], output / "prepared", PreparationConfig(vocab_size=512, context_length=64, seed=42)
    )
    assert prepared.tokenizer.vocab_size == 512
    configure_cpu(42, 2)
    overfit_model = ModelConfig(
        vocab_size=512, context_length=8, embedding_dim=16, num_heads=2, num_layers=1, batch_size=2
    )
    base = TrainingConfig(
        batch_size=2,
        max_steps=80,
        cpu_threads=2,
        learning_rate=0.02,
        weight_decay=0.0,
        dataset_dir=str(output / "prepared"),
        output_dir=str(output / "overfit-unused"),
    )
    debug = Trainer(LLMCore(overfit_model), prepared, base)
    x = torch.arange(1, 9).repeat(2, 1)
    y = x + 1
    initial_overfit = debug.model(x, y)[1].item()
    for _ in range(80):
        debug.train_step((x, y))
    final_overfit = debug.model(x, y)[1].item()
    assert final_overfit < 0.2 and final_overfit < initial_overfit * 0.05
    root = Path(__file__).resolve().parents[1]
    model = ModelConfig.load(root / "configs/micro.json")
    config = replace(
        base,
        batch_size=16,
        learning_rate=3e-4,
        weight_decay=0.01,
        max_steps=args.steps,
        validation_interval=40,
        checkpoint_interval=40,
        output_dir=str(output / "train"),
    )
    trainer = create_trainer(model, config)
    assert trainer.model.count_parameters() == 136960
    sampler_state = trainer.sampler.state_dict()
    fixed = trainer.sampler.next_batch()
    trainer.sampler.load_state_dict(sampler_state)
    trainer.model.eval()
    initial_loss = trainer.model(*fixed)[1].item()
    initial_validation = validate(trainer.model, trainer.validation)
    result = trainer.run()
    trainer.model.eval()
    final_loss = trainer.model(*fixed)[1].item()
    final_validation = validate(trainer.model, trainer.validation)
    assert final_loss < initial_loss
    record = {
        "purpose": "functional synthetic smoke verification, not a quality benchmark",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "synthetic_source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "dataset_identity": prepared.identity,
        "tokenizer_checksum": prepared.tokenizer.checksum,
        "model": asdict(model),
        "training": {
            k: v for k, v in asdict(config).items() if k not in {"dataset_dir", "output_dir"}
        },
        "environment": environment(),
        "hardware_scope": "remote Linux container, not local Ubuntu",
        "single_batch_overfit": {
            "steps": 80,
            "model": asdict(overfit_model),
            "initial_loss": initial_overfit,
            "final_loss": final_overfit,
        },
        "initial_fixed_batch_loss": initial_loss,
        "final_fixed_batch_loss": final_loss,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "training_steps": result["step"],
        "processed_tokens": result["processed_tokens"],
        "elapsed_seconds": result["elapsed_seconds"],
        "training_tokens_per_second": result["training_tokens_per_second"],
        "throughput_definition": "training target tokens / wall time including validation and I/O",
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "latest_checkpoint_bytes": (output / "train/latest.pt").stat().st_size,
    }
    (output / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
