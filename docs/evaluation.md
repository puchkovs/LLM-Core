# Evaluation and CPU measurements

`evaluate.py` owns fixed-window evaluation and a separate sparse add-alpha bigram.
`train.validate` delegates to the same model evaluator, retaining validation-only
checkpoint selection. No test metric affects scheduling or best checkpoint choice.

Each document of N tokens contributes N-1 targets, including its final EOD. Its
first token is context, not a target. Windows advance by context length and include
short tails; targets are counted once, with no document or split boundary crossing.
The first prediction in each window has one preceding token: this is fixed-window
evaluation, not full sliding-context evaluation. Short tails receive their actual
weight: loss = sum(window_mean * window_targets) / sum(window_targets), and
perplexity = exp(loss). With `--max-windows`, metrics explicitly describe that fixed
prefix, not the complete split. Model evaluation uses eval/inference mode and
restores the previous mode. Checkpoint evaluation preserves the caller's torch RNG
and thread count; source/tokenizer/dataset/model identities must agree.

The bigram fits only within training-document spans. For vocabulary V and alpha>0:
P(b|a) = (count(a,b)+alpha)/(count(a)+alpha*V). Default alpha=1 is fixed before
scoring. Unseen contexts are uniform; unseen transitions have positive probability.
Counts are sparse, with O(V) row totals; no V-by-V dense matrix is allocated.
Log-space smoothing handles large finite alpha. Both evaluators score identical
target IDs, even when model context lengths differ.

```bash
uv run llm-core evaluate --checkpoint runs/micro/best.pt --dataset data/prepared \
  --split validation --json --output artifacts/validation.json
uv run llm-core evaluate --baseline-only --dataset data/prepared --split test \
  --context-length 64 --smoothing 1 --json
uv run llm-core benchmark --checkpoint runs/micro/best.pt --threads 2 \
  --warmup 2 --iterations 5 --generation-tokens 16 --json
```

Choose a new output file; existing result files are not overwritten. Evaluation
configuration JSON: `{"format_version":1,"evaluation":{"split":"test",
"max_windows":0,"cpu_threads":2,"seed":42,"smoothing":1.0}}`, supplied using
`--evaluation-config`. Unknown fields and non-finite/invalid values are rejected.
Human summaries are the default; `--json` produces machine-readable stdout.

Benchmarks independently time initialization, inference forward, a full AdamW step
on an in-memory model copy (zero/backward/clipping/update), and fixed-length greedy
autoregression. Setup, random input preparation, tokenization and checkpoint I/O are
excluded from timed model operations. Generation has no EOD early-stop or KV cache.
Warmup and measured samples are recorded separately; raw measured samples, mean and
median are retained. Training tokens/s = B*T / mean_step_seconds; generation
throughput = generated_tokens / mean_generation_seconds. End-to-end trainer
throughput additionally includes validation/checkpoint overhead and is labeled
separately. Thread settings, deterministic flag and torch RNG are restored.

RSS is Linux whole-process high-water memory including Python, torch, setup and
model copies; it is not model-only memory or a per-step allocation measurement.
A spawned process can inherit a parent's pre-exec high-water mark; separate process
measurements therefore do not guarantee isolation from that floor. FP32 weight
bytes = unique_parameters*4 is a theoretical estimate, not measured RSS. Checkpoint
bytes are actual file size and include optimizer/RNG metadata; absent checkpoint
means null. CPU model/config/versions are reported without hostname or user data.
Bounds reject unexpectedly large activation/model budgets and iteration counts;
measurements vary with CPU contention. No laptop performance claim is implied.

`experiments.py` writes local JSONL records, using null for unmeasured values. It
records the source Git revision/clean status when available, versions, configs,
source and tokenizer identities, seed, training/validation/test measurements and
resource data. Duplicate IDs and replacement provenance fields are rejected.
Do not merge metrics from different runs without retaining their identities.
