"""Command parsing, separate from core algorithms."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from llm_core import __version__
from llm_core.config import ModelConfig, TrainingConfig
from llm_core.tokenizer import ByteBPETokenizer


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
    parser = argparse.ArgumentParser(prog="llm-core", description="CPU-first LLM Core tools")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser(
        "model-info", help="instantiate model and report actual parameter count"
    )
    info.add_argument("--config", required=True)
    train_cmd = commands.add_parser("train", help="bounded CPU FP32 training and checkpoint resume")
    train_cmd.add_argument("--config", required=True, help="model configuration JSON")
    train_cmd.add_argument("--training-config", help="training configuration JSON")
    train_cmd.add_argument("--dataset", help="prepared data directory")
    train_cmd.add_argument("--output", help="run directory")
    train_cmd.add_argument("--steps", type=int, help="total schedule horizon, unchanged on resume")
    train_cmd.add_argument(
        "--stop-after", type=int, help="stop at this global step, preserving horizon"
    )
    train_cmd.add_argument("--resume", help="trusted checkpoint path")
    gen = commands.add_parser("generate", help="generate text from a trusted trained checkpoint")
    gen.add_argument("--checkpoint", required=True)
    gen.add_argument("--tokenizer", help="default: tokenizer.json beside checkpoint")
    gen.add_argument("--prompt", default="")
    gen.add_argument("--max-tokens", type=int, default=100)
    gen.add_argument("--greedy", action="store_true")
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--top-k", type=int)
    gen.add_argument("--top-p", type=float)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--errors", choices=("strict", "replace", "ignore"), default="replace")
    gen.add_argument("--json", action="store_true", help="include generated IDs and EOD status")
    prepare = commands.add_parser(
        "prepare-data", help="split UTF-8 sources and prepare token memmaps"
    )
    prepare.add_argument(
        "--input",
        action="append",
        required=True,
        help="one document per UTF-8 file; repeat for separate documents",
    )
    prepare.add_argument("--output", required=True, help="new, nonexistent output directory")
    prepare.add_argument("--vocab-size", type=int, default=512)
    prepare.add_argument("--train-fraction", type=float, default=0.9)
    prepare.add_argument("--validation-fraction", type=float, default=0.05)
    prepare.add_argument(
        "--split-mode", choices=("auto", "documents", "characters"), default="auto"
    )
    prepare.add_argument(
        "--context-length",
        type=int,
        default=1,
        help="require a usable window in each split at this length",
    )
    prepare.add_argument(
        "--seed", type=int, default=42, help="record seed for later batch sampling"
    )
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
        if args.command == "generate":
            from llm_core.checkpoint import load_model
            from llm_core.generate import GenerationConfig, generate

            config = GenerationConfig(
                max_new_tokens=args.max_tokens,
                greedy=args.greedy,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
                utf8_errors=args.errors,
            )
            path = (
                Path(args.tokenizer)
                if args.tokenizer
                else Path(args.checkpoint).parent / "tokenizer.json"
            )
            tokenizer = ByteBPETokenizer.load(path)
            model, _ = load_model(args.checkpoint, tokenizer.checksum, tokenizer.vocab_size)
            result = generate(model, tokenizer, args.prompt, config)
            if args.json:
                print(json.dumps(asdict(result), ensure_ascii=True))
            else:
                print(result.text)
            return 0
        if args.command == "train":
            from llm_core.train import controlled_signals, create_trainer

            model_config = ModelConfig.load(args.config)
            training = (
                TrainingConfig.load(args.training_config)
                if args.training_config
                else TrainingConfig(batch_size=model_config.batch_size)
            )
            overrides = {
                field: value
                for field, value in (
                    ("dataset_dir", args.dataset),
                    ("output_dir", args.output),
                    ("max_steps", args.steps),
                )
                if value is not None
            }
            training = replace(training, **overrides)
            trainer = create_trainer(model_config, training)
            if args.resume:
                trainer.resume(args.resume)
            with controlled_signals() as stop_requested:
                result = trainer.run(until_step=args.stop_after, stop_requested=stop_requested)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        if args.command == "prepare-data":
            from llm_core.data import PreparationConfig, prepare_data

            config = PreparationConfig(
                vocab_size=args.vocab_size,
                train_fraction=args.train_fraction,
                validation_fraction=args.validation_fraction,
                split_mode=args.split_mode,
                context_length=args.context_length,
                seed=args.seed,
            )
            prepared = prepare_data(args.input, args.output, config)
            print(
                json.dumps(
                    {
                        "identity": prepared.identity,
                        "vocab_size": prepared.tokenizer.vocab_size,
                        "token_counts": {k: len(v.tokens) for k, v in prepared.splits.items()},
                        "duplicates": prepared.metadata["duplicates"],
                        "output": str(args.output),
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "tokenizer":
            _tokenizer_command(args)
            return 0
        config = ModelConfig.load(args.config)
        from llm_core.model import LLMCore

        model = LLMCore(config)
        count = model.count_parameters()
        if count != config.expected_parameters:
            raise ValueError("actual parameter count disagrees with the architecture formula")
        print(
            json.dumps(
                {
                    "model": asdict(config),
                    "expected_parameters": config.expected_parameters,
                    "parameter_count": count,
                    "context_length": config.context_length,
                    "vocab_size": config.vocab_size,
                    "estimated_fp32_weight_bytes": count * 4,
                    "count_kind": "actual parameters; FP32 weight bytes are theoretical",
                },
                indent=2,
            )
        )
    except (OSError, ValueError) as exc:
        print(f"llm-core: {exc}", file=sys.stderr)
        return 2
    return 0
