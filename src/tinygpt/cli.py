"""Command parsing, separate from core algorithms."""

import argparse
import json
import sys
from dataclasses import asdict

from tinygpt import __version__
from tinygpt.config import ModelConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinygpt", description="CPU-first TinyGPT tools")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser("model-info", help="validate config and show analytical counts")
    info.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        config = ModelConfig.load(args.config)
        print(
            json.dumps(
                {
                    "model": asdict(config),
                    "expected_parameters": config.expected_parameters,
                    "count_kind": "analytical; model not implemented yet",
                },
                indent=2,
            )
        )
    except (OSError, ValueError) as exc:
        print(f"tinygpt: {exc}", file=sys.stderr)
        return 2
    return 0
