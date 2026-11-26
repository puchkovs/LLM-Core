# Roadmap and release gates

Current status: **v0.1.0 release candidate**. Implementation, bounded experiments
and local verification are complete. Remote CI, publication and public release are
pending. No final release tag exists; no authentication or publication was attempted
in this session.

| Phase | Scope | Actual status |
| --- | --- | --- |
| 0 | specification and CPU environment constraints | complete for remote development environment |
| 1 | package/configuration/CLI and CI workflow | implemented; hosted CI pending |
| 2 | independent byte BPE | complete and tested |
| 3 | reproducible data, train-only fitting, memmaps and batching | complete and tested |
| 4 | decoder-only Transformer | complete; all three parameter counts verified |
| 5 | CPU training, schedules, checkpoints and exact resume | complete and tested |
| 6 | autoregressive inference and sampling | complete and tested |
| 7 | evaluation, baseline, synthetic and natural experiments, CPU benchmarks | complete for the documented bounded protocol |
| 8 | regression, coverage, package/install and full CLI verification | complete locally |
| 9 | professional documentation and release engineering | candidate preparation complete locally; final release pending remote gates |

## Preserved baseline

Restored LLM-Core-phases-0-8.zip including its original .git and eligible runtime
artifacts. All 18 existing commits, including initial main HEAD
`d44b79a4f23f652e510f7e729644d9408afa411a`, are retained unchanged. Baseline 319 tests
passed. Stored synthetic logs/checkpoint steps and actual loaded-model test metrics
were checked against the prior report. New work adds logical commits only.
`git log` is authoritative for the final HEAD; no self-referential revision is stored.

## Completed natural-language work

PG eBook 11, Lewis Carroll's original English literary work, hash-pinned mirror
edition, documented source conditions and retained full license. Literary input
150,404 bytes; training-only BPE 512; deterministic 90/5/5 character spans. Bigram,
Micro and Tiny share the same tokenizer/splits. Repeated preparation identity was
verified. Both Transformers trained 448 updates / 458,752 target tokens after fresh
CPU pilots selected the bounded equal-token budget. Small was not trained.
Validation selected checkpoints; final test 3,495 targets was scored after protocol
freeze. All 24 unedited greedy/temperature/top-k/top-p outputs are recorded. See
experiments.md, natural-results.json, corpus-provenance.json and figure artifacts.
The models remain incoherent educational models; no general capability is claimed.

## Quality and packaging

325 tests pass; branch-aware coverage 95.21%, model/config 100%. Existing tokenizer,
data, causal attention/reference gradients, weight tying, CPU optimization, safe
atomic checkpoints, exact dropout/cosine resume and sampling invariants remain
covered. Public CLI workflows and an isolated installed-wheel pipeline are checked.
CPU dependencies are locked; CI includes Ruff, format, coverage, CPU build assertion,
model-info and fresh wheel installation with bounded synthetic workflow. No external
corpus/network training is required by tests/CI. Local success is not hosted success.

Package version 0.1.0 is aligned across pyproject, lock and import metadata; this is
candidate preparation, not a release claim. README, architecture, technical spec,
model card, experiment/provenance docs, contribution/security guidance, changelog
and release notes describe actual behavior. Runtime text/logs/weights remain out of
source Git. No unnecessary core dependency was introduced; matplotlib is optional
for regenerating figures only.

## Remaining release gates

1. Review the separate full-history publication audit. A historical operational
   session report remains in earlier commits; original history is not rewritten.
   No secret-pattern match was found, but this is not an exhaustive security proof.
2. In a separately authorized publication session, inspect the existing remote,
   preserve its history, push normally and verify exact local/remote commit sets.
3. Observe successful actual GitHub Actions execution for the candidate commit.
4. Review final candidate artifacts/provenance, then authorize final tag/release.

No final tag before all mandatory gates. Do not publish to PyPI or create a hosted
release implicitly. Ubuntu restoration and future push commands accompany the
candidate delivery outside public project documentation; they were not executed.

## Continuation rules

Preserve every existing SHA/author/date/message and branch/tag. Never use pretrained
weights, copied external implementations, force push or rewritten history. Read
AGENTS.md, technical-spec.md and experiments.md first. Keep total schedule horizon
fixed on resume; move paths only with matching data identities. Use trusted checkpoint
sources, bounded CPU budgets, train-only fits and validation-only model selection.
Never tune using final test scores or confuse remote Debian measurements with local
Ubuntu performance. Larger corpora, more seeds, longer training or GPU support are
future independently scoped work, not promised release capabilities.
