"""Bounded end-to-end verification using only the public installed console script."""

import argparse
import json
import subprocess
from pathlib import Path


def run(cli: str, output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def command(*args):
        result = subprocess.run([cli, *map(str, args)], check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    source = output / "original.txt"
    source.write_text("A calm robot reads a blue map beside the river.\n" * 80, encoding="utf-8")
    data, run_dir = output / "prepared", output / "training"
    command(
        "prepare-data",
        "--input",
        source,
        "--output",
        data,
        "--vocab-size",
        280,
        "--context-length",
        8,
    )
    tokenizer = data / "tokenizer.json"
    probe = "Привет, мир! café 世界"
    ids = command("tokenizer", "encode", "--tokenizer", tokenizer, "--text", probe)
    decoded = output / "decoded.txt"
    subprocess.run(
        [
            cli,
            "tokenizer",
            "decode",
            "--tokenizer",
            str(tokenizer),
            "--ids",
            json.dumps(ids),
            "--output",
            str(decoded),
        ],
        check=True,
        capture_output=True,
    )
    assert decoded.read_bytes() == probe.encode()
    info = json.loads(tokenizer.read_text())
    # Read the public JSON schema; vocabulary includes 256 bytes, EOD and learned merges.
    vocab_size = 257 + len(info["merges"])
    model = {
        "vocab_size": vocab_size,
        "context_length": 8,
        "embedding_dim": 16,
        "num_layers": 1,
        "num_heads": 2,
        "mlp_expansion": 4,
        "batch_size": 2,
        "dropout": 0.1,
        "device": "cpu",
        "precision": "float32",
    }
    model_path, training_path = output / "model.json", output / "training.json"
    model_path.write_text(json.dumps({"format_version": 1, "model": model}))
    training_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "training": {
                    "max_steps": 4,
                    "batch_size": 2,
                    "cpu_threads": 1,
                    "seed": 7,
                    "learning_rate": 0.005,
                    "schedule": "cosine",
                    "warmup_steps": 1,
                    "validation_interval": 2,
                    "checkpoint_interval": 2,
                },
            }
        )
    )
    args = [
        "train",
        "--config",
        model_path,
        "--training-config",
        training_path,
        "--dataset",
        data,
        "--output",
        run_dir,
    ]
    first = command(*args, "--stop-after", 2)
    resumed = command(*args, "--resume", run_dir / "latest.pt")
    assert first["step"] == 2 and resumed["step"] == 4
    assert resumed["processed_tokens"] == 4 * 2 * 8
    checkpoint = run_dir / "best.pt"
    generated = command(
        "generate",
        "--checkpoint",
        checkpoint,
        "--prompt",
        "A calm robot",
        "--max-tokens",
        4,
        "--greedy",
        "--json",
    )
    evaluated = command(
        "evaluate", "--checkpoint", checkpoint, "--dataset", data, "--split", "test", "--json"
    )
    assert evaluated["transformer"]["evaluated_tokens"] == evaluated["bigram"]["evaluated_tokens"]
    assert evaluated["transformer"]["evaluated_tokens"] > 0
    measured = command(
        "benchmark",
        "--checkpoint",
        checkpoint,
        "--warmup",
        0,
        "--iterations",
        1,
        "--generation-tokens",
        2,
        "--threads",
        1,
        "--json",
    )
    assert measured["parameter_count"] > 0 and measured["checkpoint_size_bytes"] > 0
    result = {
        "training": resumed,
        "evaluation": evaluated,
        "generation": generated,
        "benchmark": measured,
        "unicode_roundtrip": True,
        "resume_steps": [2, 4],
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="llm-core")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.cli, args.output)
    print(json.dumps({"status": "passed", "step": result["training"]["step"]}))


if __name__ == "__main__":
    main()
