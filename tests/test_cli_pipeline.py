"""Exercise installed entry points in separate processes, with no corpus downloads."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_complete_public_cli_pipeline(tmp_path):
    cli = shutil.which("llm-core")
    assert cli
    script = Path(__file__).resolve().parents[1] / "examples/cli_smoke.py"
    result = subprocess.run(
        [sys.executable, str(script), "--cli", cli, "--output", str(tmp_path / "pipeline")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {"status": "passed", "step": 4}
    report = json.loads((tmp_path / "pipeline/result.json").read_text())
    assert report["unicode_roundtrip"] and report["resume_steps"] == [2, 4]
