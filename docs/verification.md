# Verification log

## Foundation

- `uv sync --python 3.12`: isolated CPU dependencies installed and uv.lock generated.
- `uv run ruff check . --fix`: passed after import/style normalization.
- `uv run ruff format .`: formatted source/tests.
- `uv run pytest`: 30 tests passed before tokenizer implementation.
- torch CPU check: 2.15.0+cpu, no CUDA build, no available CUDA device, tensor sum 6.0.
- Configurations produce analytical counts 136,960 / 875,264 / 5,066,752.
- Actual nn.Module parameter counts deferred to Phase 4.

## Publication blocker

GitHub connection resolves the expected account. Repository metadata lookup returned
404 (could mean absent or inaccessible; not proof of availability). The connector
does not expose repository creation. `gh auth status` reports no authenticated host.
Browser navigation to repository creation redirects to sign-in. No repository was
created, no push occurred, and GitHub Actions has not run. No release is published.

## Reproduction

`uv sync --locked`, `make check`, and CLI examples in README run without external
datasets or paid services. Dependency installation needs package-index access; tests
themselves do not need network, GPUs or external corpora.

## Tokenizer — implementation revision 972720d

- `uv run --locked pytest --cov=tinygpt --cov-report=term-missing`: 119 passed in
  2.28 seconds with coverage. Overall coverage 99% (branch accounting enabled),
  tokenizer 99%, config and CLI 100%. The subprocess-only __main__ entry point is
  verified functionally but not counted by in-process coverage.
- `make check`: 119 passed in 0.97 seconds without coverage; Ruff and format pass.
- Console CLI train -> encode with EOD -> decode to bytes -> `cmp`: exact fixture
  match; actual tokenizer vocabulary 444, requested ceiling 512.
- `uv build --out-dir artifacts/dist`: sdist and wheel built successfully.
- Wheel installed with `uv pip install --no-deps` into a fresh isolated environment;
  console version and model-info work independently of editable installation.
  This is an entry-point/package smoke check, not a full dependency-environment test.
- `uv run --locked python examples/tokenizer_roundtrip.py`: byte round trip passed.
- `uv run --locked python benchmarks/tokenizer.py`: three repetitions each on
  16 KiB and 64 KiB synthetic input; all round trips verified. Median train times
  0.171 s / 0.754 s, encode 0.146 s / 0.639 s. Peak process RSS 14,976 KiB for this
  tokenizer-only run. Exact timings, revisions and hashes are in
  benchmarks/tokenizer-results.json. These are remote-container measurements.

No model training, model inference, model evaluation or real-corpus preparation
was executed. No Phase 3 module was created.
