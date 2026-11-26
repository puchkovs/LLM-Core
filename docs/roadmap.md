# Roadmap and continuation state

Authorized session scope: phases 0–2. Do not begin phase 3 in this session.

| Phase | Work | State |
| --- | --- | --- |
| 0 | environment, specification, budgets, naming, dataset source | remote audit and design complete; local Ubuntu audit deferred |
| 1 | packaging, CPU dependencies, configs, CLI, tests, CI, GitHub | local foundation verified; remote creation/push/CI blocked by authentication |
| 2 | independent byte BPE, serialization, CLI, tests, timing | in progress |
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

## Next authorized-session tasks

Finish and verify Phase 2. Preserve a clean commit and accurate continuation state.
Publish only if expected account authentication and a safe empty target are verified.

## Next development phase (requires a new instruction)

Phase 3: acquire the corpus separately, record its immutable source and SHA-256,
split before fitting BPE, encode independently, save actual vocabulary metadata,
use uint16/memmap, construct shifted targets and reproducible batches, report
duplicates and test leakage prevention. No data.py exists yet by design.
