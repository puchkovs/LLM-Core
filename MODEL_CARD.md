# LLM Core model card

## Description and status

LLM Core v0.1.0 is a compact experimental and educational decoder-only language
model. Version 0.1.0 is a software release without trained weights. It is not a
general-purpose assistant. Independently implemented from PyTorch primitives;
trained from random weights without external pretrained models.

## Architecture

Learned token/position embeddings, causal multi-head scaled dot-product attention,
Pre-LayerNorm residual blocks, 4x GELU MLP, final LayerNorm and tied bias-free output
head. CPU FP32. Unique parameters: Micro 136,960; Tiny 875,264; Small 5,066,752.
Micro context 64/width 64/2 layers/4 heads; Tiny context 128/width 128/4 layers/4 heads;
Small context 256/width 256/6 layers/8 heads. Small was not trained. Architecture and
counts are checked against tensors, causal/reference attention and gradient tests.

## Data and procedure

Natural experiment: original English *Alice's Adventures in Wonderland*, Lewis
Carroll (1832–1898), originally 1865, PG Millennium Fulcrum Edition 3.0 (file 2016-10-06).
The pinned original is 173,595 bytes; extracted literary input 150,404 bytes. Wrapper
removal/line-ending changes and source conditions are in docs/dataset.md; hashes
and acquisition metadata in docs/corpus-provenance.json. PG identifies the work as
public domain in the USA; its source license/trademark conditions are separate
from the MIT software license. No worldwide rights warranty is claimed.

Train/validation/test are deterministic 90/5/5 character spans of one book, each
ending in EOD. Byte BPE vocabulary 512 fits training text only. Tokens including EOD:
61,266 / 3,433 / 3,496. Same tokenizer and splits for bigram/Micro/Tiny. Adjacent
literary passages and common phrases limit independence; duplicate probes are not
exhaustive. Earlier synthetic runs are separately labeled in docs/experiments.md.

Both Transformers: random seed 42, AdamW LR .0003/decay .01, clip 1, constant LR,
448 updates and 458,752 processed targets. Micro batch 16/context 64; Tiny batch 8/
context 128. Two CPU threads, no dropout. Best validation selects step 448 for both;
final test is scored after all settings/checkpoints are frozen. No test tuning.
No instruction tuning, reinforcement learning or external data augmentation.

## Evaluation

Fixed per-document windows count targets once, including short tails/EOD and
excluding the first token. Context resets at each window. Mean CE is actual-token
weighted; perplexity is exp(CE). Validation 3,432 targets; test 3,495 targets for each
model. Bigram uses train-only add-alpha 1 smoothing.

| Model | Validation loss / PPL | Test loss / PPL |
| --- | ---: | ---: |
| Bigram | 4.418115 / 82.939762 | 4.472459 / 87.571765 |
| Micro | 4.426478 / 83.636347 | 4.425960 / 83.592982 |
| Tiny | 4.015725 / 55.463497 | 4.023384 / 55.889910 |

Micro loses slightly to bigram on validation; Tiny improves both measured splits.
Unequal capacity/context, one corpus and one seed prevent broad superiority claims.
Complete protocol/configs/metrics/outputs: docs/natural-results.json and experiments.md.

## Resource measurements

Remote Debian 13 x86-64 virtual AMD EPYC, Python 3.12.14, torch 2.15.0+cpu, two threads.
End-to-end training: Micro 9.007 s / 50,932 targets/s; Tiny 34.626 s / 13,249 targets/s.
Model-only greedy generation: 2367 / 755 tokens/s. Benchmark process peak RSS:
392,928 /402,336 KiB, including setup/library/copy overhead and possible inherited
floor. Best full training checkpoint sizes: 1,706,713 / 10,603,097 bytes. These are
not minimum memory requirements or measurements of the user's Ubuntu laptop.

## Intended and out-of-scope use

Intended for learning BPE, causal attention, optimization, reproducible checkpoints,
sampling and evaluation on CPU, and for compact engineering experiments. Out of
scope: production assistants, factual advice, safety-critical decisions, broad
language understanding claims, or unreviewed deployment to end users.

## Generation limitations

All 24 prompt/method outputs are retained, including unsuccessful ones. Greedy output
contains repetitions and malformed words; sampled text remains incoherent. Partial
UTF-8 may render replacement characters. The models learned some local token
statistics; they have not demonstrated general language competence, reasoning,
reliable factuality or instruction following. Old literary text can encode historical
biases. No dedicated harmful-content, privacy or fairness evaluation was performed.

No KV cache, GPU path, mixed precision, distributed training or broad benchmark is
provided. Only trusted checkpoint inputs should be loaded; weights-only parsing is
not a complete security boundary. See SECURITY.md.

## Licensing and artifact scope

LLM Core source: MIT. Project-produced model parameter files are distributed with
the software's MIT notice; this does not claim exclusive ownership or relicense
underlying public-domain literary text/PG branding. Retain corpus provenance and
source conditions when redistributing the separate artifacts. No PG endorsement.
Runtime text/checkpoints are outside source Git; full licenses accompany the
eligible corpus artifact. Source publication and hosted CI are verified; release
assets contain only wheel, sdist and checksums, without corpus or model weights.
