# Architecture

LLM Core is a local, CPU FP32 decoder-only language model, independently composed
from Python, NumPy and PyTorch primitives. It has no service layer, external LLM
provider, pretrained weights or complete external Transformer implementation.

## System boundaries

The CLI parses commands and imports numerical components lazily. The tokenizer
has no torch dependency; the model has no filesystem responsibility. Configuration,
preparation, optimization, persistence, generation and measurement are separate.

| Module | Responsibility |
| --- | --- |
| config.py | immutable validated ModelConfig/TrainingConfig, strict JSON and analytical counts |
| tokenizer.py | independent byte BPE and atomic checksummed tokenizer persistence |
| data.py | deterministic splits, train-only fit, validated memmaps, windows and sampler state |
| model.py | embeddings, causal attention, Pre-LN blocks, tied head, logits and loss |
| train.py | CPU/RNG setup, AdamW grouping, scheduler, step lifecycle, validation and metrics |
| checkpoint.py | atomic persistence, safe CPU deserialization and state compatibility |
| generate.py | context-limited autoregression and local-generator sampling |
| evaluate.py | actual-target-weighted scoring and sparse add-alpha bigram |
| benchmark.py | controlled model-only timings and whole-process resource reporting |
| experiments.py | original synthetic fixtures and JSONL experiment provenance |
| cli.py | public command parsing, help, summaries, JSON and actionable errors |

Examples orchestrate bounded synthetic/literary runs without adding core framework
dependencies. Corpus acquisition and plotting are opt-in, never part of tests/CI.

## Tokenizer

Bytes 0–255 form the initial vocabulary; EOD=256 has no byte representation.
Merge rank r introduces ID 257+r. Training counts adjacent pairs within individual
documents, chooses the most frequent pair with lexicographic tie-breaking, and
merges left-to-right without overlap. Encoding repeatedly applies the lowest-ranked
available learned pair. No external tokenizer is used. The requested vocabulary
is an upper bound; pair exhaustion can produce fewer tokens.

Raw-byte encoding/decoding is lossless. Literal special-token-looking strings are
ordinary bytes; special EOD insertion is explicit. decode_bytes normally skips
EOD; requesting its byte representation is rejected. Text decoding selects strict,
replace or ignore for incomplete UTF-8. Canonical checked JSON stores ordered merges,
actual vocabulary, special-token definition and SHA-256, with atomic replacement.
The initial O(M*N) merge scanning implementation prioritizes correctness over
large-corpus throughput. See data-pipeline.md for the input/output contracts.

## Data lifecycle

UTF-8 source bytes are hashed, split before fitting and preserved without pipeline
normalization. `auto` prefers whole documents when at least three exist; otherwise
splits by Unicode character offsets. Fractions target 90/5/5; explicit modes and
fractions are configurable. Each document fragment ends in EOD. Metadata records
source hashes, boundaries, preparation parameters and artifact identities.

Only training spans fit BPE. Every split is encoded independently to read-only
little-endian uint16 memmaps. Loading validates manifest/hash/schema, dtype, lengths,
IDs, spans, EOD, tokenizer and decoded content against recorded source identities.
Training windows never cross documents/splits. A T+1 window produces x=tokens[:-1]
and y=tokens[1:], both shape B x T after batching. The sampler uses a dedicated CPU
torch.Generator, with compatibility-checked restorable state. Exact-match duplicate
probes are diagnostics, not proof of exhaustive deduplication.

The literary acquisition helper is separate: it verifies a pinned PG mirror blob,
removes service wrappers and normalizes line endings before prepare-data sees the
text. These changes and both raw/normalized hashes are recorded explicitly.

## Transformer and shapes

For vocabulary V, context C, width d, L layers, H heads and sequence T<=C:

| Stage | Tensor shape |
| --- | --- |
| Input IDs / shifted targets | B x T, int64 |
| Token plus learned position embeddings | B x T x d |
| Q, K, V after head reshape | B x H x T x (d/H) |
| Attention output joined across heads | B x T x d |
| MLP expansion / projection | B x T x 4d / B x T x d |
| Final normalized logits | B x T x V |
| Cross-entropy | scalar mean across B*T targets |

Positions start at zero within every forward context. Token range, dtype, device,
shape, nonempty batch/sequence and context bounds are validated before embedding.
Each block is Pre-LN:

h' = h + Attention(LayerNorm(h))

h'' = h' + Linear_d(GELU(Linear_4d(LayerNorm(h'))))

Independent Q/K/V projections have biases. Attention computes
softmax(QK^T/sqrt(d/H) + causal_mask)V through PyTorch SDPA with is_causal=True.
Future positions cannot influence earlier logits. Dropout is disabled in eval mode.
Final LayerNorm precedes the bias-free head. The head shares the exact token
embedding parameter, initialized and counted once.

All embedding/linear weights use N(0, .02²), linear biases zero, LayerNorm scales
one and biases zero. Unique parameter count:

P = L(12d² + 13d) + (V + C + 2)d.

Actual tensor counts: Micro 136,960; Tiny 875,264; Small 5,066,752. Tests verify
attention outputs/gradients against a small mathematical reference and check causal
invariance, gradient flow, weight tying and CPU forward/backward behavior.

## Training lifecycle

configure_cpu establishes Python/NumPy/torch seeds, CPU threads and deterministic
algorithms. AdamW applies decay to linear matrices while excluding embeddings,
biases and normalization; tied parameters occur once. Each update gets a reproducible
batch, computes shifted-target loss, clears gradients, backpropagates, clips with
finite checks, updates the optimizer, advances the scheduler and records metrics.
Validation uses eval/inference mode and restores prior mode. Test data never selects
checkpoints. Schedules support constant LR, linear warmup and cosine decay.

Metrics record step, loss, LR, pre-clipping gradient norm, processed targets, actual
elapsed time, throughput and scheduled validation. SIGINT/SIGTERM request a stop
after a complete update; latest.pt is atomically saved. No partial optimizer step
is represented as completed. See training.md for precise restart semantics.

## Checkpoints

Format v1 contains model/optimizer/scheduler state, global step, configs, source/
tokenizer identities, processed targets, elapsed time, best validation loss, batch
sampler state, Python/NumPy/torch RNG states and environment metadata. NumPy state
is encoded with tensors/primitives, not unsafe arbitrary NumPy objects.

Writes use a temporary sibling, flush/fsync and atomic replacement. Reads always
use weights_only=True and map_location='cpu', without unsafe fallback. Resume
preflights state/config/environment compatibility before restoring all continuation
state. Exact resume requires the same supported runtime/threads and fixed total
schedule horizon; paths may move when identities match. Full run delivery retains
best.pt separately from latest.pt. Checks are not a sandbox for untrusted files.

## Inference lifecycle

Load a trusted checkpoint and matching tokenizer, encode the prompt, then repeatedly
forward the last C IDs, select the final-position logits, sample one ID and append.
Greedy uses argmax; otherwise stable temperature scaling precedes top-k and then
top-p filtering. Nucleus sampling retains the threshold-crossing token. A dedicated
CPU generator supports repeatable seeds without advancing global sampling RNG.
Empty prompts use EOD context; generated EOD stops. No KV cache is implemented.
Return IDs, full text/completion and EOD status; UTF-8 replacement is explicit.

## Evaluation and measurements

Fixed evaluation windows stride by context length, score each document target once,
include short tails and EOD, and exclude the first token. Loss is summed by actual
target count, then divided once; perplexity is exp(loss). Context resets distinguish
this protocol from full sliding-window scoring. The sparse bigram fits only training
transitions with P(b|a)=(count(a,b)+alpha)/(count(a)+alpha*V), alpha>0.

Benchmarks separate setup from initialization/forward/AdamW-step/autoregression
samples, optimize an independent copy and retain warmup/measurement parameters.
RSS is whole-process high-water memory, possibly retaining a parent floor; theoretical
FP32 bytes are labeled separately. Experiment JSONL retains actual code/data/config/
seed/environment provenance. See evaluation.md, experiments.md and natural-results.json.
