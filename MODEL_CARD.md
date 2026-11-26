# LLM Core model card — synthetic smoke model

## Status

Development version 0.1.0.dev0, target release v0.1.0. The tokenizer, dataset pipeline,
decoder-only Transformer, CPU training/checkpointing and generation are implemented.
A bounded Micro run learned original synthetic text; no general-purpose trained model
or v0.1.0 release is claimed. Runtime weights are not committed to the source repository.

## Intended use

Educational study of byte BPE, reproducible data preparation, causal attention and
language-model engineering on CPU. This project is not a general-purpose assistant
or a validated production language model.

## Architecture and configurations

Learned token/position embeddings, causal multi-head SDPA, Pre-LayerNorm residual
blocks, 4x GELU MLP, affine final LayerNorm and tied bias-free output head. CPU FP32.

| Variant | Width | Layers | Heads | Context | Vocabulary | Verified parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LLM Core Micro | 64 | 2 | 4 | 64 | 512 | 136,960 |
| LLM Core Tiny | 128 | 4 | 4 | 128 | 512 | 875,264 |
| LLM Core Small | 256 | 6 | 8 | 256 | 1024 | 5,066,752 |

The tokenizer may exhaust merge pairs before the requested vocabulary size; model
vocabulary must match the actual prepared tokenizer. See docs/model.md for details.

## Data and evaluation

Automated checks use original synthetic text only. Tiny Shakespeare is a planned,
separately acquired corpus; no external dataset or pretrained weights are bundled.
See docs/dataset.md for source identity and licensing status. Train-only BPE fitting,
source checksums, document-safe windows and duplicate diagnostics are implemented.

Synthetic Micro validation loss decreased from 6.261737 to 4.182620 (290 targets);
perplexity from 524.128507 to 65.537358 after 120 updates. The fixed training-batch
loss decreased from 6.257885 to 4.217948. See docs/smoke-results.json for identities,
configs and actual CPU measurements. These are in-distribution synthetic checks, not
a held-out test score or a measure of general language competence. Bigram comparison
and real-corpus quality evaluation are not performed. Greedy output repeats learned
sentence patterns and sampled text can have malformed grammar.

## Limitations and license

CPU training, atomic safe checkpoints, exact same-environment resume and sampling
are implemented. Test evaluation, baseline comparison and real-corpus experiments remain
future work. Small learned-context models have limited capacity; any later training corpus
can introduce repetition, bias and offensive content. Dataset split diagnostics are
exact-match probes rather than exhaustive deduplication.

Software: MIT. Dataset editions and future trained weights require their own licensing
review; the software license does not automatically license third-party corpora.
