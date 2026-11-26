# TinyGPT engineering instructions

- Implement TinyGPT independently with Python 3.12, PyTorch primitives and NumPy.
  No pretrained weights, complete Transformer classes or external core tokenizer.
- Target Ubuntu x86-64, CPU FP32. Use `uv sync --locked`; CPU torch index is explicit.
  Never install global packages, CUDA dependencies or use sudo.
- Respect module boundaries in docs/architecture.md. Avoid placeholder modules.
- Public documentation is English; record only verified features and measurements.
- Dataset provenance and licenses must be accurate. Never bundle external corpora
  until redistribution rights are verified. Tests use original synthetic data.
- Never fit tokenizers on validation/test data. Preserve bytes and document boundaries.
- Keep datasets, token files, checkpoints, logs, environments and secrets out of Git.
- Verify logical units using `make check`; run meaningful tests for algorithms.
- Commit Conventional Commits on main. Never force push or overwrite existing repos.
- Read docs/roadmap.md and docs/verification.md before continuing. Update state after
  verified phases; report blockers honestly. GitHub publication and CI success require
  remote verification, not a local workflow file.
- This session authorizes phases 0–2 only. Stop before implementing the data pipeline.
  A later phase requires explicit authorization. Do not publish v0.1.0 until all
  final acceptance gates in docs/technical-spec.md pass.
