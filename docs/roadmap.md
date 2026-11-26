# VeyraLM roadmap

Current authorization: rebranding and phases 3–4. Do not begin Phase 5.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | environment, specification, budgets | remote audit verified; local Ubuntu unverified |
| 1 | CPU packaging, configs, CLI, CI | local foundation verified; hosted publication blocked |
| 2 | independent byte-level BPE | restored, 119 tests pass before rebranding |
| 3 | reproducible data preparation and batching | implemented; 161 tests including previous 119 pass |
| 4 | decoder-only Transformer | next implementation task |
| 5 | optimization, training, checkpoint/resume | not started; outside current scope |
| 6 | autoregressive generation | not started |
| 7 | baseline, evaluation, experiments, benchmarks | not started |
| 8 | complete quality gates | pending remaining implementation |
| 9 | documentation, model card, release | unreleased |

Git log preserves the three original commits; history has not been rewritten.
GitHub authentication for creation/push remains unavailable. No hosted CI success
is claimed. All current test results refer to a remote Linux container, not the
owner's Ubuntu machine. No external corpus is bundled.

Phase 3 gates: train-only tokenizer fitting, deterministic splits, validated uint16
memmaps, document-safe shifted windows, restorable sampler and fixed evaluation
windows, CLI and corruption/leakage tests. Phase 4 gates: exact preset parameter
counts, tied weights, causal invariance, attention output/gradient reference tests,
CPU forward/backward, finite logits/loss and validated model-info.
