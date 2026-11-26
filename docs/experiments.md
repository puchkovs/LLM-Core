# Bounded synthetic experiments — 2026-11-26

Phase 7 infrastructure and synthetic EXP-001..005 are implemented and measured.
**Phase 7 remains partial:** natural-corpus EXP-003/004 have not been conducted.
The planned Tiny Shakespeare edition's distribution terms were not established;
the source repository license API returned 404. No external corpus was downloaded.
This does not establish that the corpus is unlicensed; source/edition review remains
required before those experiments. Phase 8 software checks are tracked separately.

Reproduce with a new directory:

```bash
uv run --locked python examples/run_experiments.py --output runs/phase7
```

Actual source revision: `8e64e49143ea124f4f32b2413126dd4d242f8626`, clean working
tree at recording. Raw samples, configurations, source/tokenizer hashes and actual
generations are in [phase7-results.json](phase7-results.json). This is a single
seed, not a statistical confidence study. The original generator creates 1,400
sentences (76,743 UTF-8 bytes), seed 2026; training/sampling seed 42. It fits BPE
only on the training portion of deterministic 90/5/5 character splits, with no
normalization. Actual vocabulary 512. Repeated sentence patterns intentionally
make this an easy in-distribution synthetic task; offsets do not imply independent
linguistic content. Neither natural-language generalization nor broad competence
can be inferred.

Environment: remote Debian 13.7 x86-64 container, AMD EPYC 9V74 virtual CPU, 9
logical CPUs available, approximately 9.7 GiB RAM, no swap, approximately 18 GiB
workspace disk free before experiments. Python 3.12.14, torch 2.15.0+cpu, NumPy
2.5.5, MKL, CPU FP32 with two torch threads. These are not measurements of the
user's Ubuntu computer. No GPU or Small training was used.

## Experiments

- EXP-001: train-only sparse bigram, fixed add-alpha smoothing 1. Validation loss
  4.645425 (PPL 104.107568). Test loss 4.818083 (PPL 123.727631).
- EXP-002: exact 136,960-parameter Micro, one training window, repeated batch 16,
  context 64, 100 AdamW updates, LR .003, no weight decay. Fixed-batch loss
  6.254461 -> 0.009135; 102,400 processed targets, 43,092 targets/s. This is
  intentional memorization, not validation performance.
- EXP-003: Micro, 120 updates, batch 16, context 64, 122,880 training targets.
  Fixed-batch loss 6.257885 -> 4.217948; validation-selected checkpoint step 120.
  End-to-end training 2.746 s, 44,750 targets/s including validation/checkpoint I/O.
- EXP-004: Tiny, 60 updates, batch 8, context 128, 61,440 training targets.
  Fixed-batch loss 6.249180 -> 3.924836; validation-selected checkpoint step 60.
  End-to-end training 4.799 s, 12,802 targets/s including validation/checkpoint I/O.
- EXP-005: one warmup and three measured iterations per operation in fresh CLI
  processes; 16-token model-only greedy generation. Pilots preceded each bounded
  end-to-end run; Tiny's budget was limited to 60 updates or eight seconds estimated
  optimization time, whichever was smaller. Both pilots passed the .5 s/step guard.

EXP-003/004 use LR .0003, AdamW weight decay .01, clip norm 1, constant LR. No
settings were selected from test results. Budgets, smoothing and best-validation
checkpoints were frozen before final test scoring; both models score the same 275
test targets, including EOD. Validation uses 290 targets. Context reset positions
differ with context length, but the bigram's test loss is identical in both cases.

| Model | Parameters | Validation loss | Test loss | Test PPL |
| --- | ---: | ---: | ---: | ---: |
| Bigram alpha=1 | count table | 4.645425 | 4.818083 | 123.727631 |
| Micro | 136,960 | 4.182620 | 4.242704 | 69.595781 |
| Tiny | 875,264 | 3.909671 | 3.989998 | 54.054801 |

Both Transformers beat this fixed baseline on this synthetic split. Tiny has lower
loss despite fewer updates/targets, but context, batch, capacity and budget differ;
this is not a controlled architecture ablation. No natural-corpus comparison is
claimed. All losses are actual target-weighted next-token cross-entropy in nats.

| Measured operation | Micro | Tiny |
| --- | ---: | ---: |
| Initialization mean, ms | 1.917 | 8.230 |
| Forward mean, ms | 5.525 | 19.554 |
| Training step mean, ms | 32.804 | 67.258 |
| Model-only training targets/s | 31,216 | 15,225 |
| Model-only generation tokens/s | 2,137 | 941 |
| Process peak RSS, KiB | 390,336 | 401,008 |
| Actual best checkpoint, bytes | 1,706,713 | 10,603,033 |
| Theoretical FP32 weight bytes | 547,840 | 3,501,056 |

RSS includes setup, torch and the independent optimization copy, and may retain
an inherited parent-process floor. It cannot establish incremental model memory.
Short noisy timings are functionality/performance probes, not deployment SLAs.

## Actual greedy checkpoint samples

Prompt: `The quiet robot `; 16 generated tokens, EOD not reached.

Micro begins:
`The quiet robot inspects a basket beside the forest.`
It continues by repeating the quiet-teacher/basket/forest pattern.

Tiny begins:
`The quiet robot inspects a flower beside the harbor.`
Then: `The quiet teacher observes a book beside the harbor.` (repeated).
Full IDs and exact decoded outputs are in phase7-results.json. These repetitive
synthetic completions demonstrate checkpoint inference, not general language skill.

## Remaining experimental work

Verify a real corpus's exact source, edition rights and checksum; predeclare bounded
training budgets and validation policy; run natural-corpus EXP-003/004 and report
held-out results without choosing settings on test data. More seeds and meaningful
corpora are needed before broader quality conclusions. Hosted CI and publication
were not attempted in this session; Phase 9 and release remain outside scope.
