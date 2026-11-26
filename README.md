# LLM Core

An independent, CPU-first educational GPT-style language model project using Python
and PyTorch. Development is in progress; no trained language model is available yet.

## Development installation

Target: Ubuntu Linux x86-64, Python 3.12, uv. Run `uv sync --locked` from this
directory. uv installs PyTorch from the official CPU wheel index; CUDA packages
are not needed. Use uv rather than plain pip to honor this index configuration.

```bash
uv run --locked llm-core --help
uv run --locked llm-core model-info --config configs/micro.json
make check
```

Model counts are checked against actual instantiated models, including tied weights.

## Implemented features

- Independent byte-level BPE: deterministic frequency/ID tie breaking, rank-based
  encoding, document isolation, and exact byte round trips.
- Explicit EOD token, versioned JSON serialization, strict validation, checksum,
  and atomic tokenizer saves.
- Reproducible dataset preparation: train-only BPE, source checksums, document-safe
  splits/windows, uint16 memmaps, restorable random batches and fixed evaluation windows.
- Decoder-only Transformer: learned embeddings, causal multi-head SDPA, Pre-LN
  residual blocks, GELU MLP and tied token embedding/output weights.
- Strict model configurations, actual parameter counts, data/tokenizer CLI, tests
  and a CPU CI workflow (remote execution status is tracked separately).

## Tokenizer quick start

```bash
uv run --locked llm-core tokenizer train \
  --input tests/fixtures/training.txt --vocab-size 512 \
  --output artifacts/tokenizer.json
uv run --locked llm-core tokenizer encode \
  --tokenizer artifacts/tokenizer.json --text "The robot reads." \
  --add-eod --output artifacts/ids.json
uv run --locked llm-core tokenizer decode \
  --tokenizer artifacts/tokenizer.json --input artifacts/ids.json
uv run --locked python examples/tokenizer_roundtrip.py
```

Repeat `--input` in `tokenizer train` for separate training documents. The CLI
does not split a corpus: callers must supply **training data only**. Dataset
preparation is available through `prepare-data`. Inputs are not normalized;
CRLF, NUL and Unicode are preserved. Requested vocabulary is an upper bound and
the actual vocabulary is reported. A 512-token vocabulary has 256 byte tokens,
255 learned merges and one EOD token, if enough pairs exist.

EOD uses ID 256 and appears only when explicitly requested. Literal
`<|endoftext|>` is ordinary text. Decoding skips EOD; a binary `--output` file
preserves exact decoded bytes, whereas stdout uses strict UTF-8 by default.
Use `--errors replace` for partial UTF-8 fragments when text output is desired.
Python APIs additionally expose `encode_bytes` and `decode_bytes`.

## Tokenizer measurements

Run `uv run --locked python benchmarks/tokenizer.py` for a bounded synthetic
16/64 KiB timing run. It writes actual timings, corpus/tokenizer hashes, seed,
source revision and peak process RSS to `benchmarks/tokenizer-results.json`.
These measurements concern the straightforward tokenizer algorithm only;
they do not estimate language model throughput or accuracy.

## Dataset and model quick start

```bash
uv run --locked llm-core prepare-data \
  --input tests/fixtures/training.txt --output data/example \
  --vocab-size 257 --context-length 4 --seed 42
uv run --locked python examples/data_model_forward.py
uv run --locked llm-core model-info --config configs/tiny.json
```

Preparation requires a new output directory and fits BPE on the training split only.
This small fixture uses a byte-only vocabulary for a usable short-context smoke test.
For real corpora, request a larger vocabulary and match the model to the actual
prepared vocabulary. Sources remain in supplied order. Default split targets are
90/5/5; whole-document mode targets document counts, character mode targets Unicode
characters. Duplicate probes are reported; they are not exhaustive deduplication.
See [data contracts](docs/data-pipeline.md) and [model API](docs/model.md).

`data_model_forward.py` performs a raw-text-to-batch forward/backward check without
an optimizer step. `model-info` reports actual parameter count and theoretical FP32
weight bytes; this byte estimate is not peak process memory.

## Current limits

Model training, checkpoints, generation,
evaluation and model benchmarks are not implemented. No model quality or
model performance results are claimed. The BPE implementation rescans its input
for each merge and is intended as a correctness baseline on bounded corpora.
See [dataset provenance](docs/dataset.md) before acquiring an external corpus.

| Preset | Vocabulary | Context | Width | Layers | Heads | Batch | Verified parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LLM Core Micro | 512 | 64 | 64 | 2 | 4 | 16 | 136,960 |
| LLM Core Tiny | 512 | 128 | 128 | 4 | 4 | 8 | 875,264 |
| LLM Core Small | 1024 | 256 | 256 | 6 | 8 | 2 | 5,066,752 |

See [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and
[technical specification](docs/technical-spec.md). No PyPI publication is planned
for this MVP. The project name is not a claim of unique naming across the ecosystem.

## License

MIT. Dataset licensing is separate; no external corpus or model weights are bundled.
