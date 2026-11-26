# LLM Core model card — untrained architecture

## Status

Development version 0.1.0.dev0, target release v0.1.0. The tokenizer, dataset pipeline
and decoder-only Transformer are implemented. No trained checkpoint is distributed.
Random initialization and a successful backward pass do not demonstrate learning.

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

Validation/test quality, perplexity, bigram comparison, trained-text generation,
training throughput and model RSS are not yet measured. No quality metrics are claimed.
Tests demonstrate mathematical/software correctness within the checked cases.

## Limitations and license

Training, full checkpoints/resume, generation and evaluation engines remain future
work. Small learned-context models have limited capacity; any later training corpus
can introduce repetition, bias and offensive content. Dataset split diagnostics are
exact-match probes rather than exhaustive deduplication.

Software: MIT. Dataset editions and future trained weights require their own licensing
review; the software license does not automatically license third-party corpora.
