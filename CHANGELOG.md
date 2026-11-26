# Changelog

## Unreleased — 0.1.0.dev0

- Added LLM Core distribution/import/CLI identity without changing historical commits.
- Added validated CPU training, AdamW grouping, schedules, token-weighted validation,
  JSONL metrics, atomic weights-only checkpoints, RNG/sampler restoration and signals.
- Added greedy/temperature/top-k/top-p generation, local seeded sampling, context and
  EOD handling, partial UTF-8 policy and trained-checkpoint CLI.
- Recorded actual bounded synthetic Micro training and single-batch overfit results.

- Added LLM Core distribution, package and CLI identity while preserving Git history.
- Added reproducible UTF-8 preparation, train-only BPE, checked source manifests,
  uint16 memmaps, document-safe windows and restorable CPU batch sampling.
- Added decoder-only Transformer, causal SDPA, tied weights, initialization, loss,
  actual model-info counts and mathematical output/gradient reference tests.

- Added Python 3.12 / uv packaging with official CPU PyTorch dependency resolution.
- Added strict Micro, Tiny and Small configurations and analytical parameter counts.
- Added deterministic byte-level BPE with exact bytes, explicit EOD, document-aware
  training, ranked encoding, strict checksummed JSON and atomic saves.
- Added tokenizer train/encode/decode CLI, synthetic fixtures, automated tests,
  tokenizer timing script, CPU CI workflow and continuation documentation.

No v0.1.0 release or trained model is available yet.
