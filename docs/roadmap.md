# LLM Core roadmap

Current scope: phases 5–6, completed. Do not start Phase 7 without a new instruction.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | specification and environment constraints | verified for remote development environment |
| 1 | CPU packaging, configuration, CLI and CI workflow | complete locally; hosted publication unverified |
| 2 | independent byte BPE | complete |
| 3 | source identities, train-only BPE, memmaps, windows and batches | complete |
| 4 | decoder-only Transformer and mathematical checks | complete |
| 5 | CPU training, scheduling, validation, checkpoints and resume | complete; bounded synthetic measurements recorded |
| 6 | autoregression and greedy/temperature/top-k/top-p | complete; trained-checkpoint generation verified |
| 7 | test evaluation, bigram baseline, broader experiments/benchmarks | not started |
| 8 | final quality gates | pending Phase 7 |
| 9 | final documentation and v0.1.0 release | unreleased |

## Verified state

281 tests passed; coverage with branch accounting 95.04% overall.
Model and configuration modules: 100%. Ruff check/format, package build, train/resume
CLI, generation CLI and exact restored-state checks pass. The module entry point is
exercised in subprocesses outside in-process coverage. Git history is preserved.
`git log` is authoritative for the latest commit without self-referential hash fields.

Micro/Tiny/Small retain 136,960 / 875,264 / 5,066,752 unique parameters. Only Micro
received bounded synthetic training; Small has architecture/forward/backward checks.
The separate single-batch debug overfit and 120-step Micro measurements, including
revision and identities, are in smoke-results.json. Exact same-environment resume
is verified with dropout and warmup/cosine scheduling, including subsequent losses,
gradients, learning rates, validation results and final tensor equality.

Generation verifies local seeded sampling, stable top-k and threshold-crossing top-p,
context truncation, empty prompts, EOD and partial UTF-8. Synthetic output is a
functional demonstration, not evidence of general language competence.

Hosted GitHub creation/push/Actions are unverified; no v0.1.0 release is published.
No external corpus has been downloaded or trained, no Small training was run, and
Phase 7 modules are absent. The local Ubuntu machine was not involved in measurements.

## Next phase (not authorized in the current session)

Implement independent smoothed bigram baseline, deterministic token-weighted test
and validation comparison, held-out quality evaluation, reproducible model training
and inference benchmarks, and bounded real-corpus experiments after source/edition
verification. Never choose a checkpoint using test data. Record exact evaluated
counts and source/tokenizer/config/revision identities. Do not interpret smoke
metrics as a general quality benchmark. Resolve hosted publication separately.

## Continuation contracts

Read AGENTS.md, training.md, inference.md and the technical specification. Resume
requires fixed total LR horizon and matching algorithmic config/environment; paths
may move only with matching data identities. Copy the full run to retain historical
best.pt. Use --stop-after to bound continuation. All runtime datasets/logs/weights
remain ignored by Git. Public source contains no private operational reports.

## Verified implementation revisions

- `efa171f`: final distribution/package/CLI identity, all 192 restored tests pass.
- `6316297`: CPU training, validation, safe checkpoints and exact resume.
- `14a5b31`: measured synthetic Micro run and debug overfit.
- `c2b377e`: generation, resume-state hardening and complete 281-test verification.

See generation-examples.json for actual trained-checkpoint output, exact repeat
under a fixed seed, unchanged global torch RNG and independent CLI/API agreement.
The full commit hashes are available in Git log and the measured result files.
