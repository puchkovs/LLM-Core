"""Bounded equal-token literary experiment, with validation-only checkpoint selection."""

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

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
from llm_core.experiments import git_provenance, record_experiment
from llm_core.generate import GenerationConfig, generate
from llm_core.train import configure_cpu, create_trainer, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, required=True, help="acquire_alice.py output directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="new experiment directory")
    parser.add_argument("--steps", type=int, help="replay a fixed horizon: multiple of 64, 64..768")
    args = parser.parse_args()
    if args.steps is not None and (not 64 <= args.steps <= 768 or args.steps % 64):
        parser.error("steps must be a multiple of 64 in [64, 768]")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    provenance = json.loads((args.corpus / "provenance.json").read_text())
    configure_cpu(42, 2)
    environment = cpu_environment()
    environment.update(
        os_release=platform.freedesktop_os_release()["PRETTY_NAME"],
        memory_kib={
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:"))
        },
        disk_available_bytes=shutil.disk_usage(output).free,
    )
    configs = {name: ModelConfig.load(root / f"configs/{name}.json") for name in ("micro", "tiny")}
    pilots = {}
    for name, config in configs.items():
        pilots[name] = benchmark(
            config, BenchmarkConfig(warmup=2, iterations=3, generation_tokens=8)
        )
        print(
            f"pilot {name}: {pilots[name]['training_step']['mean_seconds']:.4f}s/step",
            file=sys.stderr,
            flush=True,
        )
    worst = max(p["training_step"]["mean_seconds"] for p in pilots.values())
    if worst > 0.5:
        raise ValueError("CPU pilot too slow for the bounded experiment")
    # Predeclare both horizons from pilot latency, before validation or test inspection.
    steps = min(768, math.floor(45 / worst / 64) * 64)
    if args.steps is not None:
        if args.steps * worst > 90:
            raise ValueError("fixed horizon exceeds 90s pilot-estimated optimization budget")
        steps = args.steps
    if steps < 64:
        raise ValueError("insufficient budget for a meaningful bounded run")
    plan = {
        "max_steps_each": steps,
        "targets_per_step": 1024,
        "targets_each": steps * 1024,
        "policy": (
            "same token budget; default <=768 steps and <=45s estimated optimization; "
            "explicit replay <=768 steps and <=90s estimated optimization"
        ),
        "validation_interval": 128,
        "smoothing": 1.0,
        "seed": 42,
        "cpu_threads": 2,
        "learning_rate": 0.0003,
        "schedule": "constant",
        "test_policy": "score only after both validation-selected checkpoints and budgets frozen",
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    data = output / "prepared"
    prepare_config = PreparationConfig(vocab_size=512, context_length=128, split_mode="characters")
    prepared = prepare_data([args.corpus / "alice.txt"], data, prepare_config)
    replica = prepare_data(
        [args.corpus / "alice.txt"], output / "preparation-check", prepare_config
    )
    assert replica.identity == prepared.identity
    for name in configs:
        assert prepared.tokenizer.vocab_size == configs[name].vocab_size == 512
    common = {
        **dataset_provenance(prepared),
        "random_seed": 42,
        "corpus_kind": "natural English literature",
        "corpus": provenance,
    }
    start = time.perf_counter()
    baseline = BigramBaseline(512, 1).fit(prepared.splits["train"])
    baseline_seconds = time.perf_counter() - start
    baseline_validation = baseline.evaluate(TokenWindows(prepared.splits["validation"], 64))
    results, benchmarks, generations = {}, {}, []
    for name, model_config in configs.items():
        config = TrainingConfig(
            batch_size=model_config.batch_size,
            max_steps=steps,
            validation_interval=128,
            checkpoint_interval=128,
            cpu_threads=2,
            dataset_dir=str(data),
            output_dir=str(output / name),
        )
        model_config.save(output / f"{name}-model.json")
        config.save(output / f"{name}-training.json")
        trainer = create_trainer(model_config, config)
        sampler = trainer.sampler.state_dict()
        fixed = trainer.sampler.next_batch()
        trainer.sampler.load_state_dict(sampler)
        with torch.inference_mode():
            initial = trainer.model(*fixed)[1].item()
        initial_validation = validate(trainer.model, trainer.validation)
        print(f"train {name}: {steps} steps, {steps * 1024} targets", file=sys.stderr, flush=True)
        run = trainer.run()
        trainer.model.eval()
        with torch.inference_mode():
            final = trainer.model(*fixed)[1].item()
        selected = read_checkpoint(output / name / "best.pt")
        assert run["processed_tokens"] == plan["targets_each"]
        validation = evaluate_checkpoint(output / name / "best.pt", data, EvaluationConfig(), False)
        results[name] = {
            "model_config": asdict(model_config),
            "training_config": asdict(config),
            "training": run,
            "initial_fixed_batch_loss": initial,
            "final_fixed_batch_loss": final,
            "initial_validation": initial_validation,
            "validation": validation["transformer"],
            "selected_step": selected["step"],
            "parameter_count": trainer.model.count_parameters(),
        }
        del trainer, selected
    # No training or hyperparameter changes below this line.
    baseline_test = baseline.evaluate(TokenWindows(prepared.splits["test"], 64))
    for name in configs:
        checkpoint = output / name / "best.pt"
        results[name]["test"] = evaluate_checkpoint(
            checkpoint, data, EvaluationConfig(split="test"), False
        )["transformer"]
        assert results[name]["test"]["evaluated_tokens"] == baseline_test["evaluated_tokens"]
        command = [
            sys.executable,
            "-m",
            "llm_core",
            "benchmark",
            "--checkpoint",
            str(checkpoint),
            "--warmup",
            "2",
            "--iterations",
            "5",
            "--generation-tokens",
            "32",
            "--threads",
            "2",
            "--json",
        ]
        benchmarks[name] = json.loads(
            subprocess.run(command, check=True, capture_output=True, text=True).stdout
        )
        model, _ = load_model(checkpoint, prepared.tokenizer.checksum, 512)
        prompts = ["Alice was ", "The Queen said, ", "Once upon a time "]
        settings = {
            "greedy": {"greedy": True},
            "temperature": {"temperature": 0.8},
            "top_k": {"temperature": 0.8, "top_k": 20},
            "top_p": {"temperature": 0.8, "top_p": 0.9},
        }
        for prompt in prompts:
            for method, options in settings.items():
                config = GenerationConfig(max_new_tokens=32, seed=123, **options)
                generated = generate(model, prepared.tokenizer, prompt, config)
                repeated = generate(model, prepared.tokenizer, prompt, config)
                assert generated == repeated
                generations.append(
                    {
                        "model": name,
                        "prompt": prompt,
                        "method": method,
                        "config": asdict(config),
                        **asdict(generated),
                    }
                )
        del model
    records = []
    baseline_result = {
        "validation": baseline_validation,
        "test": baseline_test,
        "smoothing": 1.0,
        "fit_seconds": baseline_seconds,
        "training_transitions": sum(baseline.counts.values()),
        "observed_transition_types": len(baseline.counts),
    }
    records.append(
        record_experiment(
            output / "experiments.jsonl",
            "NAT-EXP-001",
            {
                **common,
                "validation_loss": baseline_validation["loss"],
                "test_loss": baseline_test["loss"],
                "perplexity": baseline_test["perplexity"],
                "training_steps": 0,
                "processed_tokens": sum(baseline.counts.values()),
                "baseline": baseline_result,
            },
        )
    )
    for name, result in results.items():
        records.append(
            record_experiment(
                output / "experiments.jsonl",
                f"NAT-{name.upper()}",
                {
                    **common,
                    "model_config": result["model_config"],
                    "parameter_count": result["parameter_count"],
                    "training_steps": steps,
                    "processed_tokens": result["training"]["processed_tokens"],
                    "training_duration_seconds": result["training"]["elapsed_seconds"],
                    "training_loss": result["training"]["last_record"]["training_loss"],
                    "validation_loss": result["validation"]["loss"],
                    "test_loss": result["test"]["loss"],
                    "perplexity": result["test"]["perplexity"],
                    "training_tokens_per_second": result["training"]["training_tokens_per_second"],
                    "inference_tokens_per_second": benchmarks[name]["inference_tokens_per_second"],
                    "peak_process_rss_kib": result["training"]["peak_process_rss_kib"],
                    "checkpoint_size_bytes": benchmarks[name]["checkpoint_size_bytes"],
                },
            )
        )
    summary = {
        "format_version": 1,
        **git_provenance(),
        "environment": environment,
        "plan": plan,
        "dataset": common,
        "preparation": {
            "config": asdict(prepare_config),
            "repeat_identity_verified": True,
            "metadata": prepared.metadata,
        },
        "baseline": baseline_result,
        "models": results,
        "benchmarks": benchmarks,
        "pilots": pilots,
        "generations": generations,
        "records": records,
        "small_training": False,
        "phase_7_natural_experiments": "complete",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "summary": str(output / "summary.json"),
                "steps_each": steps,
                "test": {name: result["test"] for name, result in results.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
