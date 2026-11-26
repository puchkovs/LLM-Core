# Roadmap and continuation state

Authorized session scope: phases 0–2. Do not begin phase 3 in this session.

| Phase | Work | State |
| --- | --- | --- |
| 0 | environment, specification, budgets, naming, dataset source | remote audit and design complete; local Ubuntu audit deferred |
| 1 | packaging, CPU dependencies, configs, CLI, tests, CI, GitHub | local foundation verified; remote creation/push/CI blocked by authentication |
| 2 | independent byte BPE, serialization, CLI, tests, timing | complete: 119 tests pass, CLI round trip verified, timings recorded |
| 3 | reproducible dataset pipeline | not started |
| 4 | decoder-only Transformer and mathematical tests | not started |
| 5 | training, checkpoints, resume, overfit | not started |
| 6 | autoregressive inference | not started |
| 7 | baseline, evaluation, experiments, CPU benchmarks | not started |
| 8 | complete quality gates | not started |
| 9 | docs, model card, release | not started |

See docs/verification.md for commands, exact test results, commits and blockers.
Git log is authoritative for the latest commit (a commit cannot contain its own hash).

## Phase 2 acceptance

Byte and Unicode round trips, deterministic pair selection and rank encoding,
non-overlap, document isolation, explicit EOD, strict serialized schema/checksum,
vocabulary exhaustion, CLI train/encode/decode round trip, bounded timings, lint and
tests. Keep actual features separate from the final MVP specification.

## Latest verified implementation

Implementation commit: `972720dcbc29e2234c621816e5e4d187d697b61f`.
Foundation commit: `712ef3c13a24b6a04eb286ae89ae91d34f799024`.
119 tests pass; Ruff lint and formatting pass. Coverage including branch accounting:
99% overall, 99% tokenizer, 100% CLI and configuration. Package sdist/wheel build and
isolated wheel entry points verified. No Phase 3 implementation has started.

Next unblocked work in this session: preserve measured results and handoff archive.
Remote creation, push and Actions require GitHub authentication; do not report them
as completed. See docs/session-report.md for reproduction and publication instructions.

## Next development phase (requires a new instruction)

Phase 3: acquire the corpus separately, record its immutable source and SHA-256,
split before fitting BPE, encode independently, save actual vocabulary metadata,
use uint16/memmap, construct shifted targets and reproducible batches, report
duplicates and test leakage prevention. No data.py exists yet by design.
