import json
import subprocess
import sys
from pathlib import Path

from tinygpt.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_model_info(capsys):
    assert main(["model-info", "--config", str(ROOT / "configs/micro.json")]) == 0
    assert json.loads(capsys.readouterr().out)["expected_parameters"] == 136960


def test_missing_file(capsys):
    assert main(["model-info", "--config", "/nonexistent-tinygpt-config.json"]) == 2
    assert "tinygpt:" in capsys.readouterr().err


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "tinygpt", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "0.1.0.dev0"
