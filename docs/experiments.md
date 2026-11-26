# Experiments and measured results

Phase 7 is complete for the declared bounded protocol: synthetic EXP-001..005 and
natural-language bigram/Micro/Tiny training, evaluation, generation and CPU benchmarks.
This is a single-seed educational experiment, not a general language benchmark.
No Small training, pretrained model or external training implementation was used.

## Synthetic versus natural text

Prior original-synthetic measurements are retained in [synthetic-experiments.md](synthetic-experiments.md)
and phase7-results.json under source revision 8e64e49143ea124f4f32b2413126dd4d242f8626.
Micro single-batch loss fell 6.254461 -> .009135 after 100 updates. Test perplexity:
bigram 123.727631, Micro 69.595781, Tiny 54.054801. Synthetic Micro/Tiny trained
120/60 steps respectively, so those are unequal-budget functionality demonstrations.
Do not compare their numeric losses directly with the different literary tokenizer.

## Natural-language methodology

Corpus: Lewis Carroll's *Alice's Adventures in Wonderland*, PG Millennium Fulcrum
Edition 3.0, 150,404 extracted bytes in one document. See [source/rights](dataset.md),
corpus-provenance.json and [complete structured results](natural-results.json).
The source blob and SHA-256 are pinned; PG's public-domain determination is US-specific.
Original text/full source license are retained in separate runtime artifacts.

Training/sampling seed 42; qualitative sampling seed 123. BPE vocabulary 512 fits
only the first 90% character span; validation/test each use approximately 5%, encoded
separately. EOD is explicit at split-fragment ends. All three models use exactly the
same tokenizer and split IDs. Preparation repeated identically; metadata includes
split boundaries, file/tokenizer hashes and limited duplicate probes. Test scores
cover 3,495 targets and validation 3,432, with no split-crossing windows.

Recorded training code revision: `6478ae7041f1b824f62244753afe09b1bbebb299`, clean
working tree. The later replay option accepts the recorded fixed 448-step horizon;
the optimization algorithm/architecture is unchanged. Actual JSONL metrics, run
configs, budget pilots and checkpoints remain outside source Git. Curated summary
and generation IDs are in natural-results.json; release artifacts retain full logs.

## Environment and predeclared budget

Remote Debian GNU/Linux 13 (trixie), x86-64, virtual AMD EPYC 9V74, nine exposed
logical CPUs, Python 3.12.14, torch 2.15.0+cpu, NumPy 2.5.5, MKL, CPU FP32, two
torch threads. Approximately 9.7 GiB RAM total, 8.8 GiB available, no swap, 17.3 GiB
disk available at audit. Host physical topology is unverified. These are not the
user's local Ubuntu hardware measurements.

Fresh two-warmup/three-measurement pilots measured .0372 s Micro and .0959 s Tiny
updates. Before validation/test inspection, the runner chose the same horizon of
448 steps, rounded to multiples of 64, within a 768-step cap and 45 s pilot-estimated
optimization budget per model. Each step processes 1,024 targets: Micro batch16 x
context64; Tiny batch8 x context128. Each processes 458,752 targets, about 7.49 times
the available training transitions, sampled with replacement. Equal tokens do not
mean equal wall time, context, batch size or parameter count.

Both runs: AdamW LR .0003, decay .01, clip1, constant LR, dropout0, seed42, validation
and checkpoint interval128 plus final validation. No loss target was promised or
used to extend the budget. Best validation chose step448 for both. Test scoring
occurred only after both runs, horizons, alpha=1 and checkpoint choices were frozen.
No settings were tuned from the final test scores.

## Learning and held-out metrics

| Model | Parameters | Initial -> final fixed-batch loss | Initial -> selected validation loss | Test loss | Test PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bigram alpha=1 | 11,179 observed transition types | not applicable | 4.418115 | 4.472459 | 87.571765 |
| Micro | 136,960 | 6.252752 -> 4.379191 | 6.252441 -> 4.426478 | 4.425960 | 83.592982 |
| Tiny | 875,264 | 6.265476 -> 3.886671 | 6.254328 -> 4.015725 | 4.023384 | 55.889910 |

Validation perplexity: bigram 82.939762; Micro 83.636347; Tiny 55.463497.
Losses are cross-entropy in nats, weighted by actual target count; PPL is exp(loss).
Validation-selected checkpoints are step448; final logged pre-update training losses
are Micro4.390417 / Tiny3.923999, distinct from post-training fixed-batch probes.
Gradient norms and LR are retained per step; finite optimization checks passed.

![Actual learning curves](figures/natural-learning-curves.png)

Thin training lines are all observed batch losses; thick lines are a trailing
32-step arithmetic mean. Validation markers include the measured initial point and
every scheduled/final observation. Lines connect observations, not additional data.
No unmeasured losses were invented. SVG versions are available beside the PNGs.

Micro is slightly worse than bigram on validation and slightly better on final test;
there is no consistent Micro superiority claim. Tiny improves both held-out losses,
but one book/seed and a short run do not establish broader superiority. Context and
capacity differ despite equal targets. Tiny uses about 6.39x Micro's parameters;
this experiment does not establish superior parameter efficiency or scaling laws.

## Measured resources

| Measurement | Micro | Tiny |
| --- | ---: | ---: |
| Training duration, seconds | 9.0071 | 34.6257 |
| End-to-end training targets/s | 50,932 | 13,249 |
| Model-only AdamW targets/s | 65,222 | 16,221 |
| Model-only generation tokens/s | 2,367 | 755 |
| Initialization mean, ms | 2.304 | 7.544 |
| Forward mean, ms | 3.068 | 20.554 |
| Training-step mean, ms | 15.700 | 63.127 |
| Training process peak RSS, KiB | 383,088 | 392,928 |
| Benchmark process peak RSS, KiB | 392,928 | 402,336 |
| Best checkpoint file bytes | 1,706,713 | 10,603,097 |
| Theoretical FP32 weight bytes | 547,840 | 3,501,056 |

Model-only samples use two warmups/five measurements and 32 greedy generated tokens,
excluding setup/tokenization and checkpoint I/O. The optimizer operates on a copy.
End-to-end trainer throughput includes validation/checkpoint work but excludes
corpus/tokenizer preparation. Checkpoint bytes include optimizer/RNG metadata.
RSS is whole-process high-water including Python/torch/setup, and can inherit a
parent floor; these values do not measure incremental model allocations. Timings
vary with contention; short probes are not deployment SLAs.

![Measured comparison](figures/natural-comparison.png)

## All qualitative outputs retained

Three fixed prompts (`Alice was `, `The Queen said, `, `Once upon a time `), four
methods (greedy; temperature .8; temperature .8 + top-k20; temperature .8 + top-p.9),
two checkpoints, 32 generated IDs each, seed123: all 24 unedited outputs and token
IDs are retained in natural-results.json. Repeating each configuration produced
identical output in the supported environment. No favorable subset was discarded.

Actual greedy Micro output for the first prompt, rendered with escaped line breaks:

```text
Alice was conded the fre conting\nmarded the baded\nmoting\nmoting
```

Actual greedy Tiny output for the same prompt:

```text
Alice was fally\nheaded to fally\naminking\ntting\nally\nally
```

Both outputs are incoherent and repetitive. Sampled modes vary the fragments but do
not fix language quality; some byte sequences decode with U+FFFD under the recorded
replace policy. A lower held-out loss is not evidence of conversational ability.

## Reproduction

```bash
uv run --locked python examples/acquire_alice.py --output runs/natural/corpus
uv run --locked python examples/natural_experiment.py \
  --corpus runs/natural/corpus --output runs/natural/experiment --steps 448
uv run --with matplotlib==3.10.8 python examples/plot_results.py \
  --run runs/natural/experiment --output docs/figures
```

Use new directories or restore the delivered artifacts. Saved model/training/plan
JSON lives in configs/experiments and the run. Original acquisition/normalization
is documented separately; fresh download timestamps may differ while pinned hashes
and preparation identities remain fixed. Replay refuses a workload whose new pilot
exceeds its bounded runtime policy. Exact numeric reproduction requires matching
runtime/threads; throughput is a new measurement on each machine.

The retained source revision has the original adaptive budget runner; it reproduces
algorithmic results with the saved configs. The later --steps option fixes the
recorded horizon independently of noisy pilot timing. Test comparisons remain
untouched. Remote CI, publication and final release have not occurred.
