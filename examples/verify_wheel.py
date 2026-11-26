"""Build and install a wheel in a separate environment, then exercise its public CLI."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/wheel-check", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def run(*command):
        subprocess.run(list(map(str, command)), cwd=root, check=True)

    run("uv", "build", "--out-dir", output / "dist")
    requirements = output / "runtime.txt"
    run(
        "uv",
        "export",
        "--locked",
        "--no-dev",
        "--no-emit-project",
        "--no-hashes",
        "--output-file",
        requirements,
    )
    environment = output / "installed"
    run("uv", "venv", "--python", "3.12", environment)
    (wheel,) = (output / "dist").glob("*.whl")
    python = environment / "bin/python"
    lines = requirements.read_text().splitlines()
    torch_requirement = next(line for line in lines if line.startswith("torch=="))
    general = output / "general-runtime.txt"
    general.write_text("\n".join(line for line in lines if not line.startswith("torch==")) + "\n")
    run("uv", "pip", "install", "--python", python, "--no-deps", "-r", general, wheel)
    run(
        "uv",
        "pip",
        "install",
        "--python",
        python,
        "--no-deps",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
        torch_requirement,
    )
    check = subprocess.run(
        [
            str(python),
            "-c",
            "import json,llm_core,torch;print(json.dumps({'module':llm_core.__file__,"
            "'cuda':torch.version.cuda}))",
        ],
        cwd=output,
        check=True,
        capture_output=True,
        text=True,
    )
    installed = json.loads(check.stdout)
    assert str(environment) in installed["module"] and installed["cuda"] is None
    run(
        python,
        root / "examples/cli_smoke.py",
        "--cli",
        environment / "bin/llm-core",
        "--output",
        output / "pipeline",
    )
    (output / "installation.json").write_text(json.dumps(installed, indent=2) + "\n")


if __name__ == "__main__":
    main()
