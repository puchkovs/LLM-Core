# CPU training and checkpoints

`TrainingConfig` is a validated dataclass with versioned JSON. It controls learning
rate, decay, clipping, batch size, total update horizon, validation/checkpoint intervals,
seed, CPU threads, constant/cosine schedule, warmup, minimum LR ratio, deterministic
validation window limit (0 means all), prepared data and output paths.

```bash
llm-core train --config configs/micro.json --training-config configs/train-micro.json
llm-core train --config configs/micro.json --training-config configs/train-micro.json \
  --stop-after 40
llm-core train --config configs/micro.json --training-config configs/train-micro.json \
  --resume runs/micro/latest.pt
```

Use a new run directory for the first command. The stop/resume commands illustrate
an alternative interrupted run; do not run them over an unrelated completed run.
Prepared tokenizer vocabulary must exactly match the model. For tiny fixtures, adapt
the model configuration to actual vocabulary/context instead of silently padding BPE.

`--steps` sets the total horizon, **not** an additional resume budget. To stop early
without changing a cosine schedule, use `--stop-after GLOBAL_STEP`. Exact resume
requires unchanged algorithmic training configuration; dataset/output paths may move
if dataset/tokenizer identities match. Python/PyTorch/NumPy versions, deterministic
settings and CPU threads must match the checkpoint. Cross-platform numerical identity
is not promised. `create_trainer` deliberately seeds Python/NumPy/PyTorch and configures
CPU threads/deterministic algorithms; constructing a Trainer directly leaves seeding
and runtime setup to the caller.

## Optimization and LR

CPU FP32 AdamW uses betas (0.9, 0.999), eps 1e-8 and non-fused/non-foreach updates.
Decay applies to Transformer Linear weight matrices. Embeddings, LayerNorm parameters
and all biases are excluded. The tied head/embedding is excluded and appears once.
The loop checks finite loss/gradient norm, clips before update, checks finite resulting
weights, advances the schedule, and only then increments global step.

The 1-indexed update rate warms linearly from base/warmup to base over warmup steps.
Constant mode then stays at base. Cosine mode decays from base at max(1,warmup_steps)
to base*min_lr_ratio on the final step. A one-step run uses base LR. Scheduler state
counts completed updates and restores the next update's rate without an off-by-one.

## Validation and metrics

Validation is deterministic, uses eval/inference_mode and restores the prior mode,
including on failure. Fixed document-safe windows include variable tails. Loss is
weighted by actual target counts; perplexity is exp(mean loss). Only validation data
selects best checkpoints. Test evaluation and bigram comparisons remain Phase 7.

Validation runs at its configured interval and the final total-horizon step. A partial
stop does not add an extra validation event. JSONL has one row per completed update:
step, training loss (before update), LR used, pre-clipping gradient norm, processed
training tokens, elapsed wall time, tokens/second and nullable validation loss/PPL plus
actual validation token/window counts. Wall time includes validation/checkpoint I/O;
it is not pure matrix-kernel throughput. `run.json` records configs, identities,
parameter count and environment. Runtime data/logs/checkpoints are ignored by Git.

## Checkpoint contract and interruption

`latest.pt` is saved on schedule and at a bounded stop. `best.pt` is saved only when
validation loss improves. Copy the whole run directory when relocating a run if you
want to retain its historical best file; a latest-only checkpoint restores the best
score but does not contain a second historical model snapshot.

Format v1 stores model/optimizer/scheduler, completed step, full configs, dataset and
tokenizer identities, Python/NumPy/PyTorch RNGs, sampler RNG, processed tokens, best
validation loss, elapsed time and runtime versions. NumPy state uses primitive metadata
and int64 key tensors, avoiding unsafe NumPy pickle objects. Same-directory temporary
writes are flushed/fsynced then atomically replaced; failed writes retain the old file.

Loading always uses map_location='cpu' and weights_only=True. Load only checkpoints
from trusted sources; safe loading is not a guarantee against resource-exhaustion or
all hostile artifacts. Resume preflights tensor shapes/dtypes/finiteness and tied
weight equality, optimizer moments/steps, scheduler, sampler, identities and RNG states
before mutating the target model. It restores all required RNG state after construction.
Rows beyond the loaded step and a torn final JSONL append are discarded on resume.

CLI SIGINT/SIGTERM handlers request a stop after a full update/log/validation boundary
and restore the prior signal handlers. SIGKILL, power loss and an arbitrary exception
inside an optimizer step cannot produce a new consistent snapshot; use the previous
atomic checkpoint. No partially completed optimizer state is saved by the handler.

## Bounded verification

`uv run --locked python examples/smoke_train.py --output runs/smoke-demo` runs an
80-step single-batch debug overfit and at most 200 Micro steps (default 120) on original
synthetic text. It downloads nothing, trains no Small model, records real loss,
validation/PPL, wall throughput, peak process RSS and checkpoint size. It demonstrates
functionality, not general language competence. RSS is the entire process high-water
mark, including torch and preparation. See smoke-results.json when measured.
