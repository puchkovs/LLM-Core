"""Command parsing, separate from core algorithms."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tinygpt import __version__
from tinygpt.config import ModelConfig
from tinygpt.tokenizer import ByteBPETokenizer


def _write_text(text: str, output: str | None) -> None:
    if output is None:
        sys.stdout.write(text)
    else:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _tokenizer_command(args: argparse.Namespace) -> None:
    if args.action == "train":
        documents = [Path(path).read_bytes().decode("utf-8") for path in args.input]
        tokenizer = ByteBPETokenizer.train(documents, args.vocab_size)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(output)
        print(
            json.dumps(
                {
                    "vocab_size": tokenizer.vocab_size,
                    "requested_vocab_size": args.vocab_size,
                    "checksum": tokenizer.checksum,
                    "output": str(output),
                }
            )
        )
        return
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if args.action == "encode":
        text = args.text if args.text is not None else Path(args.input).read_bytes().decode("utf-8")
        _write_text(json.dumps(tokenizer.encode(text, add_eod=args.add_eod)) + "\n", args.output)
        return
    raw = args.ids if args.ids is not None else Path(args.input).read_text(encoding="utf-8")
    ids = json.loads(raw)
    if not isinstance(ids, list):
        raise ValueError("token IDs must be a JSON array of integers")
    if args.output is not None:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(tokenizer.decode_bytes(ids))
    else:
        sys.stdout.write(tokenizer.decode_text(ids, errors=args.errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinygpt", description="CPU-first TinyGPT tools")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser("model-info", help="validate config and show analytical counts")
    info.add_argument("--config", required=True)
    tokenizer = commands.add_parser("tokenizer", help="train and use an independent byte BPE")
    actions = tokenizer.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="fit on explicit training documents only")
    train.add_argument(
        "--input",
        action="append",
        required=True,
        help="UTF-8 training document; repeat for separate documents",
    )
    train.add_argument("--vocab-size", type=int, default=512, help="upper bound, 257–65536")
    train.add_argument("--output", default="artifacts/tokenizer.json")
    encode = actions.add_parser("encode", help="encode UTF-8 text as a JSON array of IDs")
    encode.add_argument("--tokenizer", required=True)
    source = encode.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input", help="UTF-8 text file, preserved without normalization")
    encode.add_argument("--output", help="JSON output file; stdout if omitted")
    encode.add_argument("--add-eod", action="store_true", help="explicitly append EOD")
    decode = actions.add_parser("decode", help="decode IDs, skipping explicit EOD tokens")
    decode.add_argument("--tokenizer", required=True)
    source = decode.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", help="JSON array of token IDs")
    source.add_argument("--input", help="JSON file containing a token ID array")
    decode.add_argument("--output", help="write exact bytes; stdout otherwise decodes UTF-8")
    decode.add_argument(
        "--errors",
        choices=("strict", "replace", "ignore"),
        default="strict",
        help="UTF-8 policy for text stdout (binary --output preserves all bytes)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "tokenizer":
            _tokenizer_command(args)
            return 0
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
