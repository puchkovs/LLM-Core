# LLM Core decoder-only Transformer

The model is independently composed from PyTorch embeddings, Linear, LayerNorm,
GELU, Dropout and functional scaled_dot_product_attention. No complete Transformer
class or pretrained model is used. It has no filesystem dependencies.

## Architecture

Input token embeddings and learned position embeddings are added. Each block applies:

1. Affine LayerNorm, then causal multi-head attention, then residual addition.
2. Affine LayerNorm, then Linear(d, 4d), exact GELU, Linear(4d, d), then residual addition.

Attention has separate biased Q, K and V projections. Each reshapes to
`(batch, heads, sequence, head_dimension)`. SDPA uses `is_causal=True` and the standard
inverse-square-root scale. Heads are concatenated and passed through a biased output
projection. During evaluation SDPA dropout is explicitly zero, independently of the
configured training dropout. Optional dropout also follows embedding addition,
attention output and MLP output; all presets default to zero.

The final affine LayerNorm precedes a bias-free vocabulary projection. Its weight is
the same Parameter object as the token embedding. Parameter enumeration counts this
shared tensor once. Position embeddings are learned up to the configured context.

All embedding and linear weights use N(0, 0.02²), each shared weight initialized once.
Linear biases are zero; LayerNorm scale is one and bias zero (default eps=1e-5).
Construction uses CPU FP32 even if the caller changed torch's global default dtype.

## API

```python
from llm_core.config import ModelConfig
from llm_core.model import LLMCore

config = ModelConfig.load("configs/micro.json")
model = LLMCore(config)
logits, loss = model(input_ids, targets)
loss.backward()
```

Inputs and optional targets must be nonempty int64 tensors `(batch, sequence)`,
on the same device as the model and with IDs in `[0, vocab_size)`. Sequence length
must be at most the configured context. Targets must have exactly the input shape.
They are **already shifted by the data pipeline**; the model does not shift again.
There is no padding/ignore-index target convention in this version.

Logits have shape `(batch, sequence, vocabulary)`. Loss is mean cross-entropy over
all supplied targets. Without targets, return `(logits, None)`. Training and generation
are implemented in separate modules. Before use, validate data/model compatibility.
Evaluation callers must use `eval()` and inference_mode; this module does not change
its own training/evaluation state on forward.

## Counts and memory estimates

For L blocks, width d, vocabulary V and context T:

`P = L*(12*d*d + 13*d) + (V + T + 2)*d`.

| Preset | Actual unique parameters | Estimated FP32 weight bytes |
| --- | ---: | ---: |
| LLM Core Micro | 136,960 | 547,840 |
| LLM Core Tiny | 875,264 | 3,501,056 |
| LLM Core Small | 5,066,752 | 20,267,008 |

Counts are verified programmatically against instantiated modules. Weight bytes are
`4*P`, excluding gradients, activations, optimizer states, allocator overhead and
process libraries; they are not measured RSS or checkpoint sizes.

## Correctness evidence

Automated tests compare double-precision attention outputs, input gradients and every
projection parameter gradient against an independent explicit masked-softmax formula
at multiple lengths/head counts. They also verify zero future-input gradients,
prefix invariance when future tokens change, prefix-only forward equivalence, exact
preset counts, tied weights, initialization, finite logits/loss/gradients, context
limits, dropout evaluation behavior and all-preset CPU forward/backward. An integration
test prepares original text, samples a batch, and backpropagates without training.

The SDPA dependency contract is documented in
[PyTorch's API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).
No numerical throughput or model-quality claim is made by these correctness checks.
