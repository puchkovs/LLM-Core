"""Bounded, reproducible tokenizer timing on original synthetic documents.

Run from the repository root: uv run --locked python benchmarks/tokenizer.py
This measures the tokenizer only, not model training or inference.
"""

import hashlib
import json
import platform
import random
import resource
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from llm_core.tokenizer import ByteBPETokenizer


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rng = random.Random(2026)
    words = "robot river garden notebook reads writes morning quiet blue map bridge learns".split()
    text = " ".join(rng.choices(words, k=14000))
    results = []
    for limit in (16384, 65536):
        document = text[:limit]
        train_times, encode_times, decode_times = [], [], []
        for _ in range(3):
            start = time.perf_counter()
            tokenizer = ByteBPETokenizer.train([document], 512)
            train_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            ids = tokenizer.encode(document)
            encode_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            decoded = tokenizer.decode_bytes(ids)
            decode_times.append(time.perf_counter() - start)
            assert decoded == document.encode()
        results.append(
            {
                "input_bytes": len(document.encode()),
                "documents": 1,
                "input_sha256": hashlib.sha256(document.encode()).hexdigest(),
                "requested_vocab_size": 512,
                "actual_vocab_size": tokenizer.vocab_size,
                "tokenizer_checksum": tokenizer.checksum,
                "encoded_tokens": len(ids),
                "repetitions": 3,
                "train_seconds": train_times,
                "encode_seconds": encode_times,
                "decode_seconds": decode_times,
                "train_median_seconds": statistics.median(train_times),
                "encode_median_seconds": statistics.median(encode_times),
                "decode_median_seconds": statistics.median(decode_times),
            }
        )
    record = {
        "benchmark": "tokenizer-v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "working_tree_clean": not bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
        ),
        "tokenizer_source_sha256": hashlib.sha256(
            (root / "src/llm_core/tokenizer.py").read_bytes()
        ).hexdigest(),
        "python": platform.python_version(),
        "platform": "Linux x86-64 remote container",
        "seed": 2026,
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "method": "perf_counter wall time; pure Python; no external corpus; no torch import",
        "results": results,
    }
    output = root / "benchmarks/tokenizer-results.json"
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
