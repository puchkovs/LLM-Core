import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from llm_core.benchmark import BenchmarkConfig, benchmark, write_result
from llm_core.cli import main
from llm_core.train import create_trainer


@pytest.mark.parametrize(
    "change",
    [
        {"warmup": -1},
        {"iterations": 0},
        {"iterations": 101},
        {"generation_tokens": 0},
        {"generation_tokens": 257},
        {"cpu_threads": True},
        {"batch_size": 0},
        {"sequence_length": False},
        {"seed": -1},
    ],
)
def test_invalid_benchmark_config(change):
    with pytest.raises(ValueError):
        BenchmarkConfig(**change)


def test_benchmark_timings_counts_checkpoint_and_runtime_restoration(training_setup):
    model, config, _ = training_setup
    trainer = create_trainer(model, config)
    trainer.run(until_step=1)
    checkpoint = Path(config.output_dir) / "latest.pt"
    old_bytes = checkpoint.read_bytes()
    threads = torch.get_num_threads()
    rng = torch.get_rng_state().clone()
    deterministic = torch.are_deterministic_algorithms_enabled()
    result = benchmark(
        model, BenchmarkConfig(warmup=1, iterations=2, generation_tokens=2), checkpoint
    )
    assert result["parameter_count"] == model.expected_parameters
    assert result["checkpoint_size_bytes"] == len(old_bytes)
    assert result["training_tokens_per_second"] > 0 and result["inference_tokens_per_second"] > 0
    for key in ("initialization", "forward", "training_step", "autoregressive_generation"):
        assert len(result[key]["seconds"]) == 2
        assert all(value > 0 for value in result[key]["seconds"])
    assert checkpoint.read_bytes() == old_bytes
    assert torch.get_num_threads() == threads and torch.equal(rng, torch.get_rng_state())
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    with pytest.raises(ValueError, match="mismatch"):
        benchmark(replace(model, context_length=9), BenchmarkConfig(iterations=1), checkpoint)
    with pytest.raises(ValueError, match="context"):
        benchmark(model, BenchmarkConfig(sequence_length=99))


def test_benchmark_cli_and_safe_result_output(training_setup, tmp_path, capsys):
    model, _, _ = training_setup
    config_file = tmp_path / "model.json"
    model.save(config_file)
    args = [
        "benchmark",
        "--config",
        str(config_file),
        "--warmup",
        "0",
        "--iterations",
        "1",
        "--generation-tokens",
        "2",
        "--threads",
        "1",
    ]
    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["checkpoint_size_bytes"] is None
    assert main(args) == 0
    assert "parameters;" in capsys.readouterr().out
    target = tmp_path / "report.json"
    write_result({"measured": 1.0}, target)
    with pytest.raises(ValueError, match="already exists"):
        write_result({"overwritten": True}, target)
    assert json.loads(target.read_text()) == {"measured": 1.0}
