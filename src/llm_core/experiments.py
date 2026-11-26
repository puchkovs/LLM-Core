"""Lightweight local experiment records with explicit missing measurements."""

import json
import math
import platform
import random
import subprocess
from pathlib import Path

import torch


def synthetic_text(seed: int = 2026, sentences: int = 1400) -> str:
    """Original deterministic sentence generator; no external text or downloads."""
    if type(seed) is not int or type(sentences) is not int or sentences < 1:
        raise ValueError("synthetic seed/sentence count must be integers with sentences > 0")
    rng = random.Random(seed)
    adjectives = "quiet curious patient careful cheerful clever gentle calm".split()
    subjects = "robot reader painter teacher student sailor writer gardener".split()
    verbs = "studies draws describes observes finds carries inspects remembers".split()
    objects = "map notebook picture flower letter book basket stone".split()
    places = "river garden window bridge library village forest harbor".split()
    return "".join(
        f"The {rng.choice(adjectives)} {rng.choice(subjects)} {rng.choice(verbs)} "
        f"a {rng.choice(objects)} beside the {rng.choice(places)}.\n"
        for _ in range(sentences)
    )


def git_provenance() -> dict:
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    if commit.returncode:
        return {"git_commit": None, "working_tree_clean": None}
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, text=True, capture_output=True, check=True
    )
    return {
        "git_commit": commit.stdout.strip(),
        "working_tree_clean": not bool(status.stdout.strip()),
    }


def record_experiment(path: str | Path, experiment_id: str, measurements: dict) -> dict:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a nonempty string")
    if set(measurements) & {
        "format_version",
        "experiment_id",
        "git_commit",
        "working_tree_clean",
        "python_version",
        "pytorch_version",
    }:
        raise ValueError("measurements cannot replace experiment identity/provenance")
    record = {
        "format_version": 1,
        "experiment_id": experiment_id,
        **git_provenance(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        **dict.fromkeys(
            (
                "model_config",
                "dataset_sha256",
                "tokenizer_checksum",
                "random_seed",
                "parameter_count",
                "training_steps",
                "processed_tokens",
                "training_duration_seconds",
                "training_loss",
                "validation_loss",
                "test_loss",
                "perplexity",
                "checkpoint_size_bytes",
                "peak_process_rss_kib",
                "training_tokens_per_second",
                "inference_tokens_per_second",
            )
        ),
        **measurements,
    }
    if record["experiment_id"] != experiment_id or record["format_version"] != 1:
        raise ValueError("measurements cannot replace experiment identity/version")
    for key in (
        "training_loss",
        "validation_loss",
        "test_loss",
        "perplexity",
        "training_duration_seconds",
        "training_tokens_per_second",
        "inference_tokens_per_second",
    ):
        value = record[key]
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"invalid measured {key}")
    encoded = json.dumps(record, sort_keys=True, allow_nan=False)
    path = Path(path)
    if path.exists():
        existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if any(item["experiment_id"] == experiment_id for item in existing):
            raise ValueError("experiment_id already recorded; use a fresh ledger or unique ID")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
    return record
