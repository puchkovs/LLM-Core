# Changelog

## 0.1.0 — 2026-11-26

- Independent deterministic byte-level BPE with explicit EOD, byte/Unicode round
  trips, strict versioned JSON, checksum validation and atomic serialization.
- Reproducible UTF-8 dataset preparation, train-only BPE, source identities, checked
  uint16 memory maps, document-safe shifted windows and restorable batch sampling.
- Decoder-only Pre-LN Transformer with causal multi-head SDPA, learned positions,
  GELU MLP, tied weights, loss and verified Micro/Tiny/Small parameter counts.
- CPU FP32 AdamW training, parameter grouping, gradient clipping, LR schedules,
  fixed validation, structured metrics and graceful step-boundary interruption.
- Atomic versioned best/latest checkpoints with safe CPU loading, compatibility
  checks and exact same-environment optimizer/RNG/sampler continuation.
- Autoregressive greedy, temperature, top-k and top-p decoding, seeded sampling,
  context truncation, EOD stopping and explicit partial-UTF-8 behavior.
- Target-weighted held-out evaluation, perplexity, independent smoothed bigram,
  local JSONL experiment records and bounded CPU performance measurements.
- Tokenizer/data/model/train/generate/evaluate/benchmark CLI commands; wheel/sdist
  packaging, full CLI pipeline tests and separate installed-wheel verification.
- Bounded original synthetic and hash-pinned public-domain literary experiments,
  complete generation samples, measured results and learning curves.
- CPU-only CI configuration, regression tests and English technical documentation.

Source publication and GitHub Actions are verified. Release assets are wheel, sdist
and SHA-256 checksums; corpora and trained weights are excluded. No PyPI publication.
