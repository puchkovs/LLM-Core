# LLM Core

A CPU-friendly language model built from scratch with Python and PyTorch. It includes
an independent byte-level BPE tokenizer, a decoder-only Transformer, reproducible
CPU training, validated checkpoints and autoregressive inference. Development version:
0.1.0.dev0; target release: v0.1.0. This is an educational language model.

## Installation

Target: Ubuntu/Linux x86-64, Python 3.12 and uv.

```bash
uv sync --locked
uv run --locked llm-core --help
make check
```

The Python distribution/CLI is `llm-core`; import package is `llm_core`. PyPI
publication is outside this MVP. Use the isolated environment and uv's explicit
PyTorch CPU index; plain pip does not honor this uv index configuration.

## Implemented features

- Deterministic custom byte BPE, exact byte round trips, explicit EOD, versioned
  checksummed JSON and atomic tokenizer persistence.
- Strict UTF-8 sources, source hashes, deterministic train/validation/test splitting,
  train-only BPE, checked uint16 memmaps and document-safe shifted windows.
- Restorable random CPU batches and fixed, token-weighted validation windows.
- Learned token/position embeddings, causal multi-head SDPA, Pre-LN residual blocks,
  GELU MLP, tied bias-free output head and verified parameter counts.
- FP32 AdamW with correct tied-weight grouping, clipping, warmup/constant/cosine LR,
  structured metrics, best/latest atomic checkpoints and same-environment exact resume.
- Seeded generation, greedy/temperature/top-k/top-p, sliding context, EOD stopping
  and explicit partial-UTF-8 handling.
- Exact target-weighted held-out evaluation, independent smoothed bigram baseline,
  local experiment records and bounded CPU initialization/training/inference benchmarks.

## Bounded end-to-end demonstration

```bash
uv run --locked python examples/smoke_train.py --output runs/demo
uv run --locked llm-core generate --checkpoint runs/demo/train/best.pt \
  --prompt "The quiet robot " --greedy --max-tokens 12
```

Use a new output directory. The script generates original synthetic text locally,
checks a small single-batch overfit and trains Micro for 120 updates on CPU. It
makes no downloads and trains no Small model. The resulting text is a functional
smoke demonstration, not evidence of general language competence.

## Preparation and training

```bash
uv run --locked llm-core prepare-data --input data/corpus.txt \
  --output data/prepared --vocab-size 512 --context-length 64
uv run --locked llm-core train --config configs/micro.json \
  --training-config configs/train-micro.json
```

Acquire the corpus separately and inspect [provenance](docs/dataset.md). BPE may
exhaust pairs before the requested size; use the actual tokenizer vocabulary in
model configuration. Repeat --input for separate source documents. Sources remain
in order; default targets are 90/5/5 by documents (when possible), otherwise Unicode
characters. Duplicate diagnostics report probes, not exhaustive deduplication.

See [data contracts](docs/data-pipeline.md), [training/resume](docs/training.md),
[inference](docs/inference.md), [model API](docs/model.md) and [architecture](docs/architecture.md).
`--stop-after` bounds a run without changing its schedule horizon; `--resume` restores
latest.pt. No test data is used to select checkpoints.

## Configurations

| Preset | Vocabulary | Context | Width | Layers | Heads | Batch | Verified parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LLM Core Micro | 512 | 64 | 64 | 2 | 4 | 16 | 136,960 |
| LLM Core Tiny | 512 | 128 | 128 | 4 | 4 | 8 | 875,264 |
| LLM Core Small | 1024 | 256 | 256 | 6 | 8 | 2 | 5,066,752 |

`llm-core model-info --config configs/micro.json` reports actual unique parameters
and theoretical FP32 weight bytes. Those bytes are not measured peak memory.

## Measured synthetic smoke run

Micro, 120 updates, 122,880 training target tokens, two CPU threads:

| Measurement | Initial | Final |
| --- | ---: | ---: |
| Fixed training-batch cross-entropy | 6.257885 | 4.217948 |
| Validation cross-entropy (290 targets) | 6.261737 | 4.182620 |
| Validation perplexity | 524.128507 | 65.537358 |

Run wall time: 2.572 s; end-to-end training throughput: 47,773 tokens/s including
validation/I/O; peak whole-process RSS: 342,284 KiB. These are measurements from a
remote Linux container, not a typical laptop measurement.
The separate 80-update debug single-batch test reduced loss 6.257220 -> 0.000857.
Actual trained-checkpoint output and seeded CLI/API agreement are in
[generation-examples.json](docs/generation-examples.json). Full configurations,
identities and the measured training implementation commit are in
[smoke-results.json](docs/smoke-results.json). Old tokenizer-only measurements remain
in benchmarks/tokenizer-results.json with their original revision/hashes.

## Limits and license

Bounded synthetic Micro and Tiny training, held-out metrics and bigram comparison
are verified; [experiments](docs/experiments.md) contain measured results and limits.
Natural-corpus EXP-003/004 remain incomplete pending source/edition rights review.
No v0.1.0 release is published; see [roadmap](docs/roadmap.md) and
[model card](MODEL_CARD.md). Small has only architecture/CPU forward-backward checks.

MIT software license. External corpus editions require separate licensing review.
No external text corpus or pretrained weights are bundled in the source repository.

## Evaluation and quality checks

```bash
uv run llm-core evaluate --checkpoint runs/demo/train/best.pt \
  --dataset runs/demo/prepared --split test --json
uv run llm-core benchmark --config configs/micro.json --threads 2 --json
uv run python examples/cli_smoke.py --output runs/cli-check
uv run python examples/verify_wheel.py
```

Use the actual prepared dataset directory from your run. See [evaluation contracts](docs/evaluation.md).
The wheel check builds and installs into a separate environment before running the
complete CLI workflow; no GPU, paid service or external dataset is required.
