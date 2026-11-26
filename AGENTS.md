# LLM Core engineering instructions

- Implement LLM Core independently with Python 3.12, PyTorch primitives and NumPy.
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
- Read docs/roadmap.md and docs/architecture.md before continuing. Update state after
  verified phases; report blockers honestly. GitHub publication and CI success require
  remote verification, not a local workflow file.
- Current authorization: finish Phase 7 natural-text experiments, repeat Phase 8
  and prepare Phase 9/v0.1.0 release candidate. No publication, authentication, final
  release tag, Small training or unrestricted runs. Remote CI remains mandatory.
- Preserve Git history; never rewrite old commits for branding changes.
- Keep private operational reports and machine details outside the public repository.
- Data artifacts must validate checksums, split/document boundaries and vocabulary.
  Sampling state must permit exact next-batch restoration. Evaluation targets must
  not receive duplicate weighting.
- Do not publish v0.1.0 until final acceptance gates pass. Never claim hosted CI or
  remote publication without observing success.
- Phases 3–4 are now implemented: read docs/data-pipeline.md and docs/model.md for
  the exact data/model contracts. A model forward returns (logits, optional loss);
  targets are already shifted. Match model vocabulary to actual prepared BPE size.

- Phases 5–6: use TrainingConfig/GenerationConfig and documented CPU FP32 contracts.
  Keep total schedule horizon fixed across exact resume; use --stop-after for a
  bounded continuation. Never select checkpoints using test data.
- Always load trusted checkpoints with weights_only=True and map_location='cpu';
  never bypass safe loading. Preserve tied weights, optimizer grouping, all RNGs
  and sampler state. Generation uses a dedicated RNG and restores model mode.
- Record measured smoke results with configs, source identities and actual revision.
  Synthetic output is a functionality demonstration, not general language quality.

- Phase 7 infrastructure, synthetic EXP-001..005 and bounded hash-pinned literary
  bigram/Micro/Tiny experiments are complete. Read docs/evaluation.md and docs/experiments.md before work.
- Count each fixed-window target once, include short tails and EOD, exclude each
  document's first token; fit bigram counts only on training spans. Never select
  parameters/checkpoints on test metrics. Preserve old validate() output keys.
- Keep model-only timings separate from end-to-end throughput; RSS includes the
  full process and can retain an inherited floor. Do not call FP32 byte estimates
  measured memory. Record unmeasured experiment fields as null.
- Phase 8 includes public CLI and separately installed-wheel pipelines. Hosted CI
  remains unverified; Phase 9 preparation is authorized, publication is not.

- Current candidate version is 0.1.0, not a public release. Phase 9 documentation
  preparation is complete locally; remote CI/publication/final-tag gates remain.
- Natural experiments use the exact Alice corpus in docs/dataset.md. Preserve both
  raw/normalized hashes, author/source credit and the original attached PG license.
  Do not infer text permissions from the mirror's software license.
- All 18 input commits remain immutable. A historical operational session report
  is a publication-audit finding, retained rather than silently rewriting history.
  Keep the detailed audit/Ubuntu delivery instructions outside public source Git.
- Record every generation, including incoherent output/UTF-8 replacements. Equal
  processed-token budgets do not imply equal context, batch, capacity or wall time.
