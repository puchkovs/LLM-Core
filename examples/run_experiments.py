"""EXP-001..005 on original synthetic text, with fixed budgets and deferred test scoring."""

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from llm_core.benchmark import BenchmarkConfig, benchmark, cpu_environment
from llm_core.checkpoint import load_model, read_checkpoint
from llm_core.config import ModelConfig, TrainingConfig
from llm_core.data import PreparationConfig, TokenWindows, prepare_data
from llm_core.evaluate import (
    BigramBaseline,
    EvaluationConfig,
    dataset_provenance,
    evaluate_checkpoint,
)
from llm_core.experiments import git_provenance, record_experiment, synthetic_text
from llm_core.generate import GenerationConfig, generate
from llm_core.model import LLMCore
from llm_core.train import Trainer, configure_cpu, create_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/phase7", help="new experiment directory")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "synthetic.txt"
    source.write_text(synthetic_text(), encoding="utf-8")
    prepared = prepare_data(
        [source], output / "prepared", PreparationConfig(vocab_size=512, context_length=128)
    )
    if prepared.tokenizer.vocab_size != 512:
        raise ValueError("synthetic experiment requires the preset's exact 512-token vocabulary")
    configure_cpu(42, 2)
    common = {
        **dataset_provenance(prepared),
        "random_seed": 42,
        "corpus_kind": "original synthetic text",
        "natural_corpus_status": "separate protocol; see docs/experiments.md",
    }
    root = Path(__file__).resolve().parents[1]
    micro = ModelConfig.load(root / "configs/micro.json")
    tiny = ModelConfig.load(root / "configs/tiny.json")
    records, trained, pilots = [], {}, {}
    # EXP-001: train-only baseline; test loss is deliberately deferred.
    start = time.perf_counter()
    baseline = BigramBaseline(512, 1.0).fit(prepared.splits["train"])
    fit_seconds = time.perf_counter() - start
    baseline_validation = baseline.evaluate(TokenWindows(prepared.splits["validation"], 64))
    records.append(
        (
            "EXP-001",
            {
                **common,
                "baseline": "add-alpha sparse bigram",
                "smoothing": 1.0,
                "baseline_fit_seconds": fit_seconds,
                "transition_types": len(baseline.counts),
                "training_steps": 0,
                "processed_tokens": sum(baseline.counts.values()),
                "validation_loss": baseline_validation["loss"],
                "perplexity": baseline_validation["perplexity"],
            },
        )
    )
    # EXP-002: exact Micro architecture, one train-only window repeated across the batch.
    overfit_config = TrainingConfig(
        batch_size=16,
        max_steps=100,
        learning_rate=0.003,
        weight_decay=0,
        cpu_threads=2,
        dataset_dir=str(output / "prepared"),
        output_dir=str(output / "overfit-unused"),
    )
    configure_cpu(42, 2)
    overfit = Trainer(LLMCore(micro), prepared, overfit_config)
    x, y = TokenWindows(prepared.splits["train"], 64)[0]
    batch = (x.repeat(16, 1), y.repeat(16, 1))
    initial = overfit.model(*batch)[1].item()
    start = time.perf_counter()
    for _ in range(100):
        overfit.train_step(batch)
    duration = time.perf_counter() - start
    final = overfit.model(*batch)[1].item()
    if final >= 0.15 or final >= initial * 0.05:
        raise ValueError("bounded Micro overfit did not meet the declared loss threshold")
    records.append(
        (
            "EXP-002",
            {
                **common,
                "model_config": asdict(micro),
                "parameter_count": 136960,
                "training_steps": 100,
                "processed_tokens": overfit.processed_tokens,
                "training_duration_seconds": duration,
                "initial_training_loss": initial,
                "training_loss": final,
                "training_tokens_per_second": overfit.processed_tokens / duration,
                "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
        )
    )
    del overfit
    # Pilots decide CPU budgets only; test data is never scored before training completes.
    for name, model in (("micro", micro), ("tiny", tiny)):
        pilots[name] = benchmark(
            model, BenchmarkConfig(warmup=1, iterations=2, generation_tokens=4)
        )
        step_seconds = pilots[name]["training_step"]["mean_seconds"]
        if step_seconds > 0.5:
            raise ValueError(f"{name} pilot exceeds the bounded step-time budget")
        steps = 120 if name == "micro" else min(60, max(5, math.floor(8 / step_seconds)))
        config = TrainingConfig(
            batch_size=model.batch_size,
            max_steps=steps,
            cpu_threads=2,
            validation_interval=max(1, steps // 3),
            checkpoint_interval=max(1, steps // 3),
            dataset_dir=str(output / "prepared"),
            output_dir=str(output / name),
        )
        trainer = create_trainer(model, config)
        sampler_state = trainer.sampler.state_dict()
        fixed = trainer.sampler.next_batch()
        trainer.sampler.load_state_dict(sampler_state)
        trainer.model.eval()
        initial = trainer.model(*fixed)[1].item()
        run = trainer.run()
        trainer.model.eval()
        final = trainer.model(*fixed)[1].item()
        checkpoint = output / name / "best.pt"
        selected = read_checkpoint(checkpoint)
        validation = evaluate_checkpoint(
            checkpoint, output / "prepared", EvaluationConfig(split="validation")
        )
        trained[name] = {
            "checkpoint": checkpoint,
            "model": model,
            "run": run,
            "selected": selected,
            "initial": initial,
            "final": final,
            "validation": validation,
            "training_config": config,
        }
        del trainer
    # EXP-005: each benchmark uses a fresh CLI process; RSS may retain an inherited floor.
    benchmarks = {}
    for name, entry in trained.items():
        command = [
            sys.executable,
            "-m",
            "llm_core",
            "benchmark",
            "--checkpoint",
            str(entry["checkpoint"]),
            "--warmup",
            "1",
            "--iterations",
            "3",
            "--generation-tokens",
            "16",
            "--threads",
            "2",
            "--json",
        ]
        benchmarks[name] = json.loads(
            subprocess.run(command, check=True, capture_output=True, text=True).stdout
        )
    # Fixed budgets, validation-selected checkpoints and smoothing are now frozen: score test once.
    final_test, generations = {}, {}
    for name, entry in trained.items():
        final_test[name] = evaluate_checkpoint(
            entry["checkpoint"], output / "prepared", EvaluationConfig(split="test")
        )
        model, _ = load_model(entry["checkpoint"], prepared.tokenizer.checksum, 512)
        sample = generate(
            model,
            prepared.tokenizer,
            "The quiet robot ",
            GenerationConfig(max_new_tokens=16, greedy=True),
        )
        generations[name] = asdict(sample)
        run, selected = entry["run"], entry["selected"]
        records.append(
            (
                "EXP-003" if name == "micro" else "EXP-004",
                {
                    **common,
                    "model_config": asdict(entry["model"]),
                    "training_config": {
                        k: v
                        for k, v in asdict(entry["training_config"]).items()
                        if k not in {"output_dir", "dataset_dir"}
                    },
                    "parameter_count": benchmarks[name]["parameter_count"],
                    "training_steps": run["step"],
                    "selected_checkpoint_step": selected["step"],
                    "processed_tokens": run["processed_tokens"],
                    "training_duration_seconds": run["elapsed_seconds"],
                    "initial_fixed_batch_loss": entry["initial"],
                    "final_fixed_batch_loss": entry["final"],
                    "training_loss": run["last_record"]["training_loss"],
                    "validation_loss": entry["validation"]["transformer"]["loss"],
                    "test_loss": final_test[name]["transformer"]["loss"],
                    "perplexity": final_test[name]["transformer"]["perplexity"],
                    "checkpoint_size_bytes": entry["checkpoint"].stat().st_size,
                    "peak_process_rss_kib": run["peak_process_rss_kib"],
                    "training_tokens_per_second": run["training_tokens_per_second"],
                    "inference_tokens_per_second": benchmarks[name]["inference_tokens_per_second"],
                    "status": "synthetic complete; natural-corpus run pending",
                },
            )
        )
    records[0][1].update(
        test_loss=final_test["micro"]["bigram"]["loss"],
        test_perplexity=final_test["micro"]["bigram"]["perplexity"],
    )
    records.append(
        (
            "EXP-005",
            {
                **common,
                "benchmarks": benchmarks,
                "budget_pilots": pilots,
                "status": "bounded CPU measurements complete",
            },
        )
    )
    ledger = output / "experiments.jsonl"
    written = [record_experiment(ledger, experiment_id, data) for experiment_id, data in records]
    summary = {
        "format_version": 1,
        **git_provenance(),
        "environment": cpu_environment(),
        "dataset": common,
        "experiments": written,
        "final_test": final_test,
        "generations": generations,
        "phase_7_status": "partial: natural-corpus EXP-003/004 deferred",
        "external_corpus": "not downloaded; edition-specific license not verified",
        "small_training": "not performed",
        "test_selection_policy": "test scored only after budgets and checkpoints frozen",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "summary": str(output / "summary.json"),
                "experiments": len(written),
                "phase_7_status": summary["phase_7_status"],
            }
        )
    )


if __name__ == "__main__":
    main()
