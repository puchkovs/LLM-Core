# Contributing

LLM Core is independently implemented. Use established mathematics and Python/
PyTorch primitives; do not submit copied external model implementations, pretrained
weights or complete GPT/Transformer classes. Retain dependency notices and dataset
provenance; disclose any reused material rather than misrepresenting authorship.

## Environment

Linux x86-64, Python 3.12, uv 0.13.9 and CPU FP32 are the tested target. From a fresh
checkout run `uv sync --locked --python 3.12`. Do not install CUDA dependencies or
change the explicit torch CPU index. The lockfile fixes the tested environment;
intentional dependency changes must update pyproject.toml and uv.lock together.

## Checks

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=llm_core --cov-report=term-missing
uv run --locked python examples/verify_wheel.py
```

`make check` runs lint/format and tests. Tests use original synthetic fixtures and
must remain independent of network downloads, GPUs, secrets and paid services.
Keep causal invariance, mathematical attention/gradient reference, byte round trips,
split isolation, exact resume and checkpoint atomicity checks meaningful.

## Workflow

Work on a branch with focused commits. Use Conventional Commit prefixes such as
`feat:`, `fix:`, `test:` and `docs:`. Describe behavior and relevant validation in
review requests. Preserve existing history: no rebasing historical public commits,
squashing the project history or force pushes. Avoid architecture refactoring
without a measured problem. Update README/contracts when a public behavior changes.

## Reproducible experiments

Use `examples/acquire_alice.py` to acquire the exact hash-pinned literary edition;
never infer dataset permissions from a software license. Then run the bounded
natural_experiment.py command in docs/experiments.md. Record configs, seed, source/
tokenizer identities, code revision, actual timings and complete output, including
unfavorable results. Choose checkpoints on validation only; score test after the
protocol is frozen. Distinguish synthetic and literary results, model-only timings
and end-to-end throughput, estimates and measured process memory. Null means not
measured, not zero.

Keep corpora, token files, checkpoints, environments, logs and private operational
reports out of Git. Curated JSON metrics/plots belong in docs; large original
artifacts belong in a separate delivery artifact directory. Plotting is optional:
`uv run --with matplotlib==3.10.8 python examples/plot_results.py --run runs/natural/experiment --output docs/figures`.

## Release discipline

Version 0.1.0 metadata is prepared, not a public-release claim. Do not create the
final v0.1.0 tag or publish packages until actual remote CI and remaining publication
audit gates are resolved. Local workflow success does not establish hosted success.
