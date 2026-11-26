# LLM Core roadmap

Current authorization: rebranding and phases 3–4. Do not begin Phase 5.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | environment, specification, budgets | remote audit verified; local Ubuntu unverified |
| 1 | CPU packaging, configs, CLI, CI | local foundation verified; hosted publication blocked |
| 2 | independent byte-level BPE | restored, 119 tests pass before rebranding |
| 3 | reproducible data preparation and batching | complete; tested raw text to restorable CPU batches |
| 4 | decoder-only Transformer | complete; all preset counts and attention mathematics verified |
| 5 | optimization, training, checkpoint/resume | not started; outside current scope |
| 6 | autoregressive generation | not started |
| 7 | baseline, evaluation, experiments, benchmarks | not started |
| 8 | complete quality gates | pending remaining implementation |
| 9 | documentation, model card, release | unreleased |

Git log preserves the three original commits; history has not been rewritten.
GitHub authentication for creation/push remains unavailable. No hosted CI success
is claimed. All current test results refer to a remote Linux container, not the
owner's Ubuntu machine. No external corpus is bundled.

Passed Phase 3 gates: train-only tokenizer fitting, deterministic splits, validated uint16
memmaps, document-safe shifted windows, restorable sampler and fixed evaluation
windows, CLI and corruption/leakage tests. Passed Phase 4 gates: exact preset parameter
counts, tied weights, causal invariance, attention output/gradient reference tests,
CPU forward/backward, finite logits/loss and validated model-info.

## Latest verified state

192 tests passed. Coverage with branches enabled: 97% overall, model 100%, data 95%,
tokenizer 99%, CLI 98%, config 100% (rounded console values). The module entry point
is exercised in a subprocess outside in-process coverage. Ruff lint/format pass.
The raw-text-to-model example performs forward/backward without an optimizer step.

Actual unique parameter counts: Micro 136,960; Tiny 875,264; Small 5,066,752.
No long-running training, external corpus preparation or Phase 5 implementation
has been performed. Hosted CI has not run. Local checks used remote Debian/Linux
and CPU PyTorch; the owner's Ubuntu hardware remains unverified.

Verified implementation history: `d3fc1f2` rebranding, `5e92aff` data pipeline,
`2db900e` decoded-source integrity, and
`d32b41eb9b85a5646a359ba9047cba123e329b3c` complete model implementation.
`git log` is authoritative for the latest hash, without requiring self-referential
commit IDs in subsequent documentation commits.

## Next task: Phase 5 (requires authorization)

Implement AdamW parameter grouping without double counting tied weights, controlled
global/model and sampler RNG state, bounded CPU training, token-weighted validation,
atomic versioned checkpoints with safe loading and compatibility checks, exact resume,
then single-batch overfitting before a measured Micro smoke run. Fit no tokenizer on
validation/test data; select checkpoints on validation only. No Small training is
authorized automatically. Resolve hosted publication/authentication independently.
