# LLM Core v0.1.0 technical specification

## Identity and scope

Project: LLM Core. Distribution/CLI: llm-core. Import: llm_core. Version: 0.1.0.
Software license: MIT. Destination: https://github.com/puchkovs/LLM-Core.
Status: v0.1.0 experimental software release; local and hosted CI verified.
Remote CI and publication remain independent mandatory release gates.

The implementation is standalone Python/PyTorch/NumPy, with no pretrained weights,
complete external GPT classes, copied project implementations, service/API layer
or external inference provider. Supported execution: Python >=3.12,<3.13, Linux
x86-64, CPU FP32. Dependencies are torch>=2.5,<3 and numpy>=2,<3; exact tested versions
are in uv.lock. uv explicitly selects the official CPU torch index. Other platforms,
accelerators, lower precision and distributed training are not supported contracts.

## Model configurations

| Name | V | C | d | L | H | MLP | Default B | Unique parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro | 512 | 64 | 64 | 2 | 4 | 4d | 16 | 136,960 |
| Tiny | 512 | 128 | 128 | 4 | 4 | 4d | 8 | 875,264 |
| Small | 1024 | 256 | 256 | 6 | 8 | 4d | 2 | 5,066,752 |

All dimensions must be positive integers; 257<=V<=65536; d divisible by H; expansion
exactly 4; finite 0<=dropout<1; device cpu and precision float32. Counts are actual
unique tensor parameters and match L(12d²+13d)+(V+C+2)d. No architecture change was
made for literary experiments. Small is tested but not trained.

## Public Python interfaces

These interfaces are available through their modules, not a broad root re-export:

| Interface | Contract |
| --- | --- |
| config.ModelConfig | immutable validated config; load/save strict v1 model JSON; expected_parameters is analytical |
| config.TrainingConfig | validated optimizer/schedule/data/output config; strict v1 JSON |
| tokenizer.ByteBPETokenizer | train documents; encode bytes/text, decode bytes/text; save/load checked tokenizer |
| data.PreparationConfig | deterministic splits, vocabulary ceiling, seed, context requirement; normalization none |
| data.prepare_data / load_prepared | produce/load checked PreparedDataset and read-only token splits |
| data.TokenWindows | shifted per-document windows and fixed evaluation target iterator |
| data.BatchSampler | next_batch, state_dict, load_state_dict with dedicated CPU RNG |
| model.LLMCore | forward(int64 BxT, optional shifted targets) -> (BxTxV logits, optional scalar CE); count_parameters |
| train.create_trainer / Trainer | train_step, run, snapshot/save, resume; bounded full-step continuation |
| checkpoint.read_checkpoint / load_model | validated trusted CPU weights-only loading |
| generate.GenerationConfig / generate | bounded autoregression, local seeded selection, structured IDs/text result |
| evaluate.EvaluationConfig / evaluate_checkpoint | checked fixed split/window evaluation with exact counts and optional bigram |
| evaluate.BigramBaseline | fit training transitions only, positive add-alpha smoothing, same-target evaluation |
| benchmark.BenchmarkConfig / benchmark | bounded measured CPU operations, config/environment/results |
| experiments.record_experiment | append unique local JSONL experiment ID; real provenance, null unmeasured fields |

The model expects targets already shifted; it does not shift internally. Invalid
IDs/shapes/context/device/target mismatches raise ValueError. Finite loss/logits,
causal invariance, reference attention/gradients and tied weights are tested.

## CLI

`llm-core` and `python -m llm_core` share the same implementation. --help and
--version work; argparse usage errors and handled validation/I/O errors exit 2.
Successful commands exit 0. No command initiates remote publication.

| Command | Main inputs and behavior |
| --- | --- |
| model-info | --config; actual counts/context/vocabulary and theoretical FP32 weight bytes |
| tokenizer train | repeat --input, --vocab-size, --output; fit explicit documents |
| tokenizer encode | --tokenizer; --text or --input; optional --add-eod, --output |
| tokenizer decode | --tokenizer; --ids or --input JSON; --output exact bytes or UTF-8 stdout policy |
| prepare-data | repeat --input, --output; vocabulary/fractions/mode/context/seed; checked dataset |
| train | --config, --training-config, --dataset, --output, --steps, --stop-after, --resume |
| generate | --checkpoint, optional --tokenizer, --prompt, --max-tokens, --greedy or sampling controls, --seed, --errors, --json |
| evaluate | --checkpoint or --baseline-only; --dataset, --split, --evaluation-config, --max-windows, --threads, --smoothing, --json, --output |
| benchmark | --config or --checkpoint; --warmup, --iterations, batch/context/token/thread/seed controls, --json, --output |

`evaluate --no-bigram` disables comparison; --context-length selects baseline-only
window size. Evaluation/benchmark output files must be new paths. JSON is machine
readable; human summaries are the default. Checkpoint loading requires trusted
files; no unsafe pickle fallback exists. See README for checked working commands.

## Config and serialization formats

Model JSON: exactly {format_version:1, model:{all ModelConfig fields}}. Training
JSON: {format_version:1, training:{supported TrainingConfig fields}}. Evaluation
JSON: {format_version:1, evaluation:{split,max_windows,cpu_threads,seed,smoothing}};
missing supported training/evaluation fields use documented dataclass defaults.
Unsupported versions, unknown keys and invalid/non-finite values are rejected.

Tokenizer v1 stores ordered merges, actual vocabulary, EOD definition and checksum
of canonical JSON excluding its checksum field. IDs 0..255 are bytes, 256 is EOD,
257+ are merges. No string literal automatically becomes a special token.

Prepared data v1 includes tokenizer.json, train.bin/validation.bin/test.bin (flat
little-endian uint16) and metadata.json. Metadata includes full preparation config,
source basenames/hash/bytes/chars, split byte/character/token spans, token-file
hashes/counts/dtype, duplicate probes and canonical manifest identity. Loader checks
all compatibility and reconstructed decoded-source identities, without requiring
original raw files. No data-dependent fitting uses validation/test text.

Checkpoint v1 includes model, optimizer, scheduler, step/configs, dataset/tokenizer
identity, sampler and Python/NumPy/torch RNG state, elapsed/processed metrics, best
validation loss and deterministic environment. Only tensors/primitives are stored.
Safe CPU loading, tensor/schema compatibility and finite values are required. Atomic
sibling-file replacement preserves the prior checkpoint under tested write failure.

Experiment/evaluation/benchmark JSON has format_version=1; JSONL experiments include
unique ID, Git SHA/clean state when available, config, source/tokenizer identities,
seed/versions/threads and actual metrics. Unmeasured fields are null. No external
tracking service is required. Curated results are not silently overwritten.

## Optimization and deterministic continuation

Defaults: AdamW LR .0003, decay .01, clip norm 1, CPU FP32, seed 42. Biases,
LayerNorm parameters and embeddings have no decay; tied parameters occur once.
Support constant LR, configurable linear warmup and cosine decay with minimum ratio.
Check finite loss/gradients before updates; measure pre-clipping norm. Validation
uses eval/inference mode and restores previous mode. Checkpoint selection uses
validation only. Test scores never influence the trainer or schedule.

Resume fixes the total LR horizon; --stop-after controls partial progress without
changing it. Exact continuation restores model/optimizer/scheduler/step/all RNGs and
sampler. It requires identical supported Python/PyTorch/NumPy/CPU-thread settings
and deterministic mode. Numerical equality across hardware/library changes is not
guaranteed. Relocating directories is permitted only with matching data identities.
Controlled signals request stopping after a completed optimizer step.

## Evaluation and sampling semantics

Each document fragment of N tokens contributes N-1 targets. Evaluation strides by
context length, includes short tails and EOD, excludes the first token and never
crosses documents/splits. Mean loss = total negative log likelihood / actual target
count; perplexity = exp(mean loss). Overflow/non-finite metrics are errors. Context
resets distinguish this from full sliding-window scoring. Window limits evaluate a
fixed prefix and must not be described as full-split metrics.

Bigram P(b|a)=(count(a,b)+alpha)/(count(a)+alpha*V), alpha>0; unseen rows are uniform.
Sparse transition counts avoid a V² dense matrix. The baseline fits training only.

Generation uses eval/inference mode, restores prior mode, forwards the last C IDs
and samples final-position logits. Greedy is incompatible with non-default sampling
controls. Temperature must be finite positive; 1<=K<=V; 0<P<=1. Top-p includes the
threshold-crossing token after top-k normalization. Raw non-finite logits are
rejected. A dedicated generator avoids modifying global sampling RNG. Empty prompts
use EOD context; generated EOD stops. No KV cache is implemented. UTF-8 errors are
strict/replace/ignore; default replace can emit U+FFFD for partial byte sequences.

## Resources, testing and release gates

Benchmarks use controlled warmup/measurement iterations and preserve caller RNG,
threads and deterministic setting. Model-only timing excludes setup/tokenization;
training uses a copy. RSS measures the whole process and may retain an inherited
parent floor. FP32 bytes = unique parameters*4 is theoretical. File bytes are actual
checkpoint size, not measured model memory. Large model/activation/iteration settings
are rejected by bounded CPU benchmark guards; inputs still require trusted resource
budgets. No unrestricted training or Small experiment is part of this release.

Tests use original synthetic fixtures without external data/network/GPU requirements.
Local gates: complete pytest/coverage, Ruff/format, wheel/sdist build, isolated wheel
installation, complete CLI pipeline and ML invariants. Actual hosted CI has passed for the published source.
Source publication also requires resolving the historical operational-report audit
finding. No final tag, PyPI upload, GitHub Release or publication is authorized here.
See roadmap.md, release-notes-0.1.0.md, MODEL_CARD.md and SECURITY.md.
