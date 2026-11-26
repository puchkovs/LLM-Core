# LLM Core roadmap

Current scope: phases 7–8. Phase 7 is partial because natural-corpus experiments
remain unverified; Phase 8 software quality assurance is complete locally.
Publication, Phase 9 and release were not attempted in this session.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | specification and environment constraints | verified for remote development environment |
| 1 | CPU packaging, configuration, CLI and CI workflow | complete locally; hosted CI unverified |
| 2 | independent byte BPE | complete |
| 3 | source identities, train-only BPE, memmaps, windows and batches | complete |
| 4 | decoder-only Transformer and mathematical checks | complete |
| 5 | CPU training, scheduling, validation, checkpoints and resume | complete |
| 6 | autoregression and greedy/temperature/top-k/top-p | complete |
| 7 | held-out evaluation, bigram, experiments and CPU benchmarks | infrastructure and synthetic EXP-001..005 complete; natural-corpus EXP-003/004 pending |
| 8 | regression, critical invariants, public CLI and installed-wheel pipeline | complete locally |
| 9 | final documentation and v0.1.0 release | not started; outside current scope |

## Verified state — 2026-11-26

Restored the original bundle from LLM-Core-ready-to-push.zip. All 15 prior commits,
including HEAD 8320768245143d21c790fa9fec312d6aaa6e867a, remain preserved.
Baseline: 281 passing tests and Ruff. New logical commits extend, never rewrite,
that history. `git log` is authoritative for current HEAD.

Final regression: **319 tests pass; 95.21% overall branch-aware coverage**.
Model and configuration modules: 100%. Ruff check/format pass. Wheel and sdist
build; the wheel installs into an independent environment with locked CPU torch,
and its console script passes the complete synthetic workflow. Module-entrypoint
subprocess execution is functional but not included in in-process coverage.

Micro/Tiny/Small retain 136,960 / 875,264 / 5,066,752 unique parameters. Existing
causal invariance, reference attention outputs/gradients, tied weights, CPU
forward/backward, malformed tokenizer/data and checksum checks all pass. Exact
same-environment interrupted resume remains verified with dropout and cosine
warmup, subsequent batches/losses/gradients/learning rates and final tensor equality.
Atomic failure retains the previous checkpoint, and safe CPU loading is retained.

The public CLI integration test performs raw text -> train-only BPE/prepared data ->
Transformer training -> checkpoint -> resumed training -> generation -> held-out
evaluation -> benchmark, including Unicode tokenizer byte round trip. All test
fixtures are original synthetic text, with no external downloads or paid APIs.
CI uses the correct llm_core coverage import target, CPU-only dependencies, Ruff,
regression coverage and a separate installed-wheel pipeline. Hosted execution
cannot be marked successful because no publication or GitHub Actions run occurred.

## Experiment state

See [experiments.md](experiments.md) and [phase7-results.json](phase7-results.json)
for exact source revisions, data/tokenizer identities, configurations, raw timing
samples, actual generations and limitations. Five bounded synthetic experiments
completed: train-only add-alpha bigram; exact Micro single-batch overfit; Micro
120-step run; Tiny 60-step run; CPU training/inference benchmarks. Small was not
trained. Test data was scored after budgets and validation-selected checkpoints
were frozen. Both Transformers beat the fixed bigram only on this synthetic split.

Natural-corpus source/edition licensing remains unresolved, so natural-corpus
EXP-003/004 are incomplete and Phase 7 cannot be claimed complete. No external
corpus was downloaded. Measurements describe the remote Debian CPU environment,
not the user's local Ubuntu. No general-language competence is claimed.

## Continuation contracts

Read AGENTS.md, architecture.md, technical-spec.md, evaluation.md, training.md and
inference.md. Evaluation counts actual targets once and preserves document/split
isolation. Bigram fits training transitions only. Never select hyperparameters or
checkpoints using test metrics. Model-only timing excludes setup/tokenization;
whole-process RSS is not theoretical weight storage and can retain a parent floor.

Resume requires fixed total LR horizon and matching algorithm/config/environment;
paths may move only with matching data identities. Retain historical best.pt with
the full run. Use --stop-after to bound continuation. Runtime datasets/logs/weights
remain ignored by Git. Public source contains no new private operational reports.

Before completing Phase 7, verify a licensed natural corpus, record its exact hash,
predeclare CPU-friendly budgets and conduct the remaining held-out experiments.
Phase 9/release requires separate authorization and all remaining acceptance gates;
there is no v0.1.0 release or remotely verified CI claim.
