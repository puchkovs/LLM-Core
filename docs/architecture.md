# Architecture

## Implemented foundation

`config.py` owns immutable dataclass model configurations, strict JSON schema v1,
validation, serialization, and an analytical parameter count. It does not construct
a model. `cli.py` owns argument parsing and actionable exit codes. The package
entry points are `llm-core` and `python -m llm_core`.

Python is constrained to 3.12, with Linux x86-64 as the tested installation target.
`uv.lock` records exact dependencies. torch uses an explicit official CPU index;
general packages use PyPI. No CUDA runtime is needed. Plain pip does not honor uv's
index selection; use uv to avoid inadvertently installing a GPU build.

## Tokenizer decisions

- Byte IDs: 0–255. EOD ID: 256. Merge at rank r receives ID 257+r.
- Vocabulary bound: 257–65,536, compatible with future uint16 storage.
- Requested vocabulary is a ceiling. Training stops on pair exhaustion; actual
  vocabulary can be smaller. The future model must use the actual tokenizer size.
- Each document is UTF-8 encoded separately. Pair counts never cross documents.
- Highest count wins; ties use the smallest lexicographical pair of token IDs.
  Merging is left-to-right and non-overlapping, including during encoding.
- Encoding selects the applicable pair with lowest learned rank, never frequency.
- The tokenizer API also accepts raw bytes for lossless arbitrary byte round trips.
  Literal `<|endoftext|>` has no special meaning. Only `add_eod=True` inserts EOD.
- `decode_bytes` skips EOD by default; `skip_special=False` rejects EOD because it
  has no byte representation. `decode_text` defaults to strict UTF-8; callers may
  request `replace` or `ignore` for incomplete generated UTF-8.
- JSON format v1 stores ordered pairs, actual size, EOD definition and SHA-256 of
  canonical JSON excluding the checksum field. This detects corruption, not malicious
  tampering. Load validates schema, integer IDs, references, bounds, duplicate rules,
  format version, and checksum. Writes use atomic replacement in the same directory.
- The initial algorithm scans all current tokens for every merge: O(M*N) time,
  O(N+V) storage for M merges and N initial bytes. It is a correctness baseline,
  not a claim of efficient large-corpus training.

## Dataset pipeline (implemented)

`data.py` owns deterministic source spans, train-only BPE fitting, versioned data
manifests, little-endian uint16 files and read-only NumPy memmaps. Document-safe
windows and a dedicated CPU torch.Generator expose validated restorable batch state.
Fixed evaluation windows cover targets once, including short tails. See
[data-pipeline.md](data-pipeline.md) for complete split, identity and resume contracts.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| data.py | implemented: checksummed source, splits, train-only fit, token memmaps, windows, batches |
| model.py | implemented: embeddings, causal SDPA, Pre-LN blocks, MLP, tied output head; no filesystem |
| train.py | implemented: optimizer, controlled random state, validation, metrics |
| checkpoint.py | implemented: atomic versioned state, safe restoration and compatibility checks |
| generate.py | implemented: autoregression and sampling with explicit model/config |
| evaluate.py | implemented: shared exact-target evaluator and sparse smoothed bigram |
| benchmark.py | implemented: bounded model-only CPU timings, RSS and checkpoint size |

The tokenizer does not import torch or depend on the model. CLI imports
implemented features only. Model dimensions, weight tying and bias assumptions use
P = L(12d²+13d) + (V+T+2)d; actual tensor counts pass for all three presets.
See [model.md](model.md) for initialization, tensor/loss contracts and correctness tests.

## Training and inference contracts

Training consumes an explicit model, prepared data and validated TrainingConfig.
Checkpoint persistence is separate from optimization; it stores only primitive
metadata/tensors and always uses safe CPU loading. Dedicated batch RNG and restored
global RNGs support exact resume within the checked deterministic environment.
Validation scores fixed target positions with token weighting; test data is excluded
from checkpoint selection. See training.md for LR, interruptions and state contracts.

Generation consumes a model/tokenizer and GenerationConfig. Its local CPU generator
does not modify global sampling state. Ranked top-k then nucleus filtering includes
the threshold-crossing token; model mode and UTF-8 output policies are explicit.
The generate CLI loads validated trained weights independently of the original corpus.
See inference.md and evaluation.md. Evaluation, sparse baseline and bounded CPU
benchmarks are implemented; natural-corpus experiments remain incomplete.

## Evaluation and experiments (phases 7–8)

`evaluate.py` defines EvaluationConfig, structured checkpoint comparison and the
independent BigramBaseline. `train.validate` delegates to evaluate_model, preserving
validation-only selection. Both evaluators use TokenWindows.evaluation_windows;
short tails are weighted by target count. Tokenizer/data/model/checkpoint identities
are checked before scoring. Test metrics never flow into the trainer.

`benchmark.py` separates setup from measured model operations, preserves caller
RNG/thread settings and optimizes a copy without altering checkpoint files.
`experiments.py` owns original synthetic fixtures and append-only local JSONL
provenance; unmeasured metrics are null. examples/run_experiments.py executes bounded
train-only baseline, Micro memorization, Micro/Tiny training and CPU measurements.
No tracking service, extra dependency or external corpus is required.

examples/cli_smoke.py exercises the public executable in subprocesses, including
interrupted/resumed training. examples/verify_wheel.py builds both distributions,
installs the wheel and locked CPU runtime in a separate environment and reruns the
CLI pipeline. See evaluation.md for exact contracts and experiments.md for measured
results and the remaining natural-corpus experiment blocker.
