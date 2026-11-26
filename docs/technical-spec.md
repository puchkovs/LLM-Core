# LLM Core — Master Engineering Specification v1.0

## 1. ROLE AND MISSION

Act as a senior Machine Learning Engineer, LLM Engineer, and Python Software Engineer.

Build LLM Core, an independent, lightweight GPT-style language model from scratch using Python and PyTorch.

LLM Core is a standalone open-source engineering project demonstrating:

- Language model internals.
- Machine learning.
- Deep learning.
- Natural language processing.
- Custom tokenization.
- Transformer architecture.
- Model training from scratch.
- Reproducible evaluation.
- CPU-friendly inference.
- Professional software engineering.

Build a real, functional language model, not a wrapper around an existing model or external API.

The objective is a complete, tested, documented, reproducible v0.1.0 release.

## 2. PROJECT IDENTITY

Project name: LLM Core.

GitHub owner: puchkovs.

Repository: puchkovs/llm-core.

Repository visibility: Public.

Default branch: main.

License: MIT.

Target version: v0.1.0.

Working directory: ~/Projects/llm-core.

Primary platform: Ubuntu Linux.

Development target: approximately 2–3 days for a functional MVP, excluding potentially longer training experiments.

Repository description:

A CPU-friendly language model built from scratch with PyTorch, featuring custom BPE tokenization, decoder-only Transformer architecture, reproducible training, and evaluation.

Repository topics:

- artificial-intelligence
- machine-learning
- deep-learning
- llm
- transformer
- pytorch
- language-model
- tokenizer
- nlp
- python

LLM Core is a compact educational language model. Do not present it as a production-grade general-purpose LLM.

## 3. PERMANENT ENGINEERING POLICY

LLM Core must be independently implemented.

All project-specific source code, tests, documentation, configuration formats, and software organization must be developed specifically for LLM Core.

Do not copy external implementations.

Do not use pretrained model weights.

Do not use existing complete GPT or Transformer model classes.

Use established mathematical algorithms, standard Python libraries, and PyTorch primitives.

Public project materials must focus on LLM Core's own implementation, architecture, features, experiments, and limitations.

Do not add unnecessary external project comparisons, inspiration sections, or unrelated development history.

Accurately document actual dependencies, dataset provenance, applicable licenses, and legally required attribution.

Never conceal reused material or misrepresent authorship.

Apply this policy throughout all development phases.

## 4. EXECUTION BEHAVIOR

You are responsible for implementing the project, not merely proposing a plan.

Execute approved development tasks directly.

Inspect the environment, create files, write code, run tests, fix failures, create commits, and verify GitHub operations.

Do not stop after routine planning.

Do not request approval for routine engineering decisions within the authorized scope.

Continue automatically between authorized phases when acceptance criteria are satisfied.

Do not mark a task completed unless it has been implemented and verified.

If a genuine blocker prevents progress, document it and continue with independent tasks that are not blocked.

Do not modify unrelated projects or system configurations.

Do not use destructive Git operations or force pushes.

## 5. ENVIRONMENT AUDIT

Before installing dependencies, inspect the actual local environment.

Check:

- Current working directory.
- Ubuntu version.
- CPU model and architecture.
- Physical and logical CPU cores.
- CPU instruction support.
- Total and available RAM.
- Swap.
- Available disk space.
- Python version.
- Git version.
- GitHub CLI version.
- GitHub authentication.
- uv availability.
- Existing PyTorch installation.
- GPU and CUDA availability.

Expected hardware:

- Approximately four CPU cores.
- Approximately 8 GB RAM.
- No dedicated GPU assumed.
- Limited available disk space.

Treat these values as preliminary until verified.

Do not confuse remote execution environments with the actual local machine.

Use an isolated project environment.

Install CPU-compatible PyTorch from the official package index.

Avoid unnecessary CUDA dependencies.

Do not use sudo or install global Python packages.

Check available disk space before dependency installation.

Do not expose credentials or authentication tokens.

## 6. TECHNOLOGY STACK

Runtime:

- Python 3.12.
- PyTorch CPU.
- NumPy.
- Python standard library.

Development:

- uv.
- pytest.
- Ruff.
- Git.
- GitHub Actions.

Use:

- Dataclasses for configuration.
- JSON for configuration and tokenizer serialization.
- argparse for CLI.
- pathlib for filesystem operations.
- Standard logging.
- CSV or JSONL for training metrics.

Optional development tools:

- pytest-cov.
- mypy.

Add optional dependencies only when justified.

Do not introduce unnecessary frameworks.

Do not use Hugging Face Transformers for model implementation.

Do not use an external tokenizer library for the core BPE implementation.

## 7. PROJECT STRUCTURE

Use the following compact architecture:

```
llm-core/
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   └── llm_core/
│       ├── __init__.py
│       ├── __main__.py
│       ├── config.py
│       ├── tokenizer.py
│       ├── data.py
│       ├── model.py
│       ├── train.py
│       ├── checkpoint.py
│       ├── generate.py
│       ├── evaluate.py
│       ├── benchmark.py
│       └── cli.py
├── configs/
│   ├── micro.json
│   ├── tiny.json
│   └── small.json
├── tests/
│   ├── fixtures/
│   ├── test_config.py
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_checkpoint.py
│   ├── test_generation.py
│   ├── test_evaluation.py
│   └── test_cli.py
├── docs/
│   ├── architecture.md
│   ├── technical-spec.md
│   ├── roadmap.md
│   └── experiments.md
├── examples/
├── benchmarks/
├── AGENTS.md
├── README.md
├── MODEL_CARD.md
├── CHANGELOG.md
├── LICENSE
├── Makefile
├── pyproject.toml
├── uv.lock
└── .gitignore
```

Create files when their functionality is implemented.

Do not populate the repository with empty placeholder modules.

Runtime-generated datasets, token files, checkpoints, logs, virtual environments, and temporary artifacts must be ignored by Git.

Do not introduce unnecessary abstraction layers.

## 8. ARCHITECTURAL BOUNDARIES

config.py:

Configuration definitions, validation, serialization, and loading.

tokenizer.py:

Independent byte-level BPE implementation.

data.py:

Dataset preparation, splitting, token storage, windows, and batches.

model.py:

Embeddings, attention, Transformer blocks, and language modeling.

train.py:

Optimization, training, validation, and metrics.

checkpoint.py:

Checkpoint persistence, compatibility validation, and restoration.

generate.py:

Autoregressive generation and sampling.

evaluate.py:

Loss, perplexity, and bigram baseline.

benchmark.py:

Performance and resource measurements.

cli.py:

Command parsing and orchestration.

The model must not depend on filesystem operations.

The tokenizer must not depend on the model.

Training and inference must consume explicit configurations and model instances.

CLI orchestration must remain separate from core algorithms.

## 9. CUSTOM BYTE-LEVEL BPE TOKENIZER

Implement the tokenizer independently.

### Vocabulary

- Initial vocabulary contains all 256 byte values.
- Reserve one special token for end-of-document.
- A vocabulary size of 512 consists of 256 byte tokens, 255 merge tokens, and one special token.
- Define stable and explicit token ID allocation.
- Validate vocabulary bounds.

### Training

- Convert UTF-8 text into bytes.
- Count adjacent token pairs.
- Select the highest-frequency pair.
- Resolve equal frequencies deterministically using lexicographical token ID ordering.
- Merge non-overlapping occurrences.
- Repeat until the requested vocabulary size is reached or valid merges are exhausted.
- Never count pairs across document boundaries.
- Train exclusively on training data.
- Never fabricate unused merge entries.

Start with a straightforward correct algorithm.

Measure performance before introducing incremental pair-counting optimizations.

### Encoding

- Convert input text to UTF-8 bytes.
- Apply learned merges according to their ranks.
- Continue until no applicable merge remains.
- Do not select encoding merges based on current pair frequency.
- Treat literal text resembling special tokens as ordinary text.
- Insert special tokens only through explicit APIs.

### Decoding

Provide:

- decode_bytes()
- decode_text()

Preserve exact byte sequences.

Define explicit UTF-8 error handling.

Validate unknown token IDs.

### Serialization

Use a versioned JSON format containing:

- Format version.
- Actual vocabulary size.
- Ordered merge rules.
- Special token definitions.
- Deterministic checksum.

Validate malformed or incompatible tokenizer files.

### Required tests

- Empty input.
- ASCII.
- Unicode.
- Multibyte UTF-8.
- NUL bytes.
- Repeated characters.
- Deterministic merge selection.
- Non-overlapping merges.
- Special token handling.
- Document boundary isolation.
- Unknown token IDs.
- Save/load round-trip.
- Invalid serialized data.
- Vocabulary exhaustion.
- Exact byte round-trip.

Core invariant:

decode_bytes(encode(text)) == text.encode("utf-8")

## 10. DATASET PIPELINE

Implement a reproducible text dataset pipeline.

Initial training corpus:

Tiny Shakespeare, acquired separately from a verified source.

Do not bundle the corpus in the repository unless redistribution rights have been verified.

Document dataset provenance and acquisition instructions.

Use original synthetic text fixtures for automated tests.

### Preparation pipeline

1. Load UTF-8 text.
2. Record source identity and SHA-256.
3. Apply minimal documented normalization.
4. Split into train, validation, and test.
5. Train BPE exclusively on the training split.
6. Encode each split independently.
7. Store token IDs.
8. Store dataset metadata.
9. Construct training and evaluation windows.

Initial split target:

- Train: 90%.
- Validation: 5%.
- Test: 5%.

Respect meaningful document boundaries where practical.

Prevent windows from crossing split boundaries.

Detect and report relevant duplicated fragments.

Use uint16 token storage when vocabulary size permits.

Use NumPy memory mapping where appropriate.

A window of T+1 tokens produces:

- Input sequence of length T.
- Target sequence shifted by one token.

Training batch selection must use controlled random state.

Evaluation must use fixed positions and avoid accidental duplicate weighting of target tokens.

Record:

- Dataset checksum.
- Tokenizer checksum.
- Split boundaries.
- Token counts.
- Preparation configuration.
- Random seed.

## 11. TRANSFORMER ARCHITECTURE

Implement a decoder-only Transformer independently using PyTorch primitives.

### Embeddings

- Learned token embeddings.
- Learned positional embeddings.
- Configurable vocabulary size.
- Configurable context length.
- Configurable embedding dimension.

### Attention

Implement:

- Query projection.
- Key projection.
- Value projection.
- Multi-head reshaping.
- Causal scaled dot-product attention.
- Head concatenation.
- Output projection.

Use torch.nn.functional.scaled_dot_product_attention with is_causal=True for the working forward path.

Implement a small manual mathematical attention reference in tests.

Compare attention outputs and gradients against the reference.

Do not use complete existing Transformer or GPT classes.

### Transformer block

Use Pre-LayerNorm architecture:

Input
→ LayerNorm
→ Causal Multi-Head Self-Attention
→ Residual addition
→ LayerNorm
→ Feed-forward MLP
→ Residual addition
→ Output.

MLP:

Linear(d, 4d)
→ GELU
→ Linear(4d, d).

Use bias in linear layers within Transformer blocks.

Use affine LayerNorm.

### Model output

- Final LayerNorm.
- Language modeling head without bias.
- Weight tying between token embeddings and output projection.
- Logits shape: batch × sequence × vocabulary.
- Cross-entropy loss for next-token prediction.

### Initialization

- Documented normal initialization for embeddings and linear weights.
- Zero linear biases.
- Unit LayerNorm scale.
- Zero LayerNorm bias.

Validate finite initial logits and loss.

Initial dropout: 0.

### Mathematical correctness

Attention:

Q = XWq

K = XWk

V = XWv

Attention(Q,K,V) = softmax(QKᵀ / sqrt(head_dim) + causal_mask) V

Perplexity:

PPL = exp(mean_token_cross_entropy)

Average evaluation loss over actual evaluated target tokens.

## 12. MODEL CONFIGURATIONS

### Micro

```
vocab_size: 512
context_length: 64
embedding_dim: 64
num_layers: 2
num_heads: 4
mlp_expansion: 4
batch_size: 16
dropout: 0.0
```

Expected parameter count: 136,960.

Purpose: smoke tests, debugging, initial CPU training.

### Tiny

```
vocab_size: 512
context_length: 128
embedding_dim: 128
num_layers: 4
num_heads: 4
mlp_expansion: 4
batch_size: 8
dropout: 0.0
```

Expected parameter count: 875,264.

Purpose: primary trained model.

### Small

```
vocab_size: 1024
context_length: 256
embedding_dim: 256
num_layers: 6
num_heads: 8
mlp_expansion: 4
batch_size: 2
dropout: 0.0
```

Expected parameter count: 5,066,752.

Purpose: optional experiment.

Expected parameter count formula:

P = L × (12d² + 13d) + (V + T + 2) × d

Where:

- L: Transformer layers.
- d: embedding dimension.
- V: vocabulary size.
- T: context length.

These counts assume weight tying and the specified bias configuration.

Calculate and verify actual parameter counts programmatically.

Validate:

- Positive dimensions.
- Embedding dimension divisible by attention heads.
- Valid context length.
- Valid vocabulary.
- Valid batch size.
- Supported precision and device.

## 13. TRAINING ENGINE

Implement CPU-first training.

Initial defaults:

- Precision: FP32.
- Optimizer: AdamW.
- Learning rate: 3e-4.
- Weight decay: 0.01.
- Gradient clipping norm: 1.0.
- CPU threads: initially up to 4, adjusted after measurement.
- Seed: configurable.

Use weight decay for appropriate linear matrices.

Exclude biases, LayerNorm parameters, and embeddings from weight decay.

Avoid duplicate optimizer parameters caused by weight tying.

Training loop:

1. Set training mode.
2. Retrieve batch.
3. Compute logits.
4. Compute loss.
5. Clear gradients.
6. Backpropagate.
7. Clip gradients.
8. Execute optimizer step.
9. Record metrics.
10. Perform scheduled validation.
11. Save checkpoints.

Implement:

- Configurable training steps.
- Validation intervals.
- Checkpoint intervals.
- Learning rate configuration.
- Optional warmup and cosine scheduling after baseline validation.
- Controlled random seeds.
- Graceful interruption handling.
- Resume functionality.

Use eval() and inference_mode() during validation.

Never select the best checkpoint using test data.

First verify single-batch overfitting.

Then execute bounded Micro training.

Measure CPU throughput and peak memory before training Tiny.

Do not start Small training automatically.

Do not introduce distributed training, mixed precision, or torch.compile in the initial MVP.

## 14. CHECKPOINT SYSTEM

Implement versioned checkpoint persistence.

A resumable checkpoint must include:

- Model state dictionary.
- Optimizer state dictionary.
- Scheduler state when applicable.
- Current training step.
- Model configuration.
- Training configuration.
- Dataset identity.
- Tokenizer identity.
- Random state.
- Batch sampling state.
- Checkpoint format version.

Use atomic writes.

Validate compatibility before restoration.

Use map_location="cpu" where appropriate.

Use weights_only=True for compatible PyTorch checkpoint loading.

Represent metadata and random states using compatible tensors and primitive structures.

Do not disable safe loading merely to bypass serialization errors.

Document that checkpoints must come from trusted sources.

Verify:

- Save/load round-trip.
- Identical model output after restoration.
- Optimizer restoration.
- Correct training step restoration.
- Reproducible next-batch selection.
- Resume equivalence within the same supported environment.

## 15. INFERENCE ENGINE

Implement autoregressive generation.

Required capabilities:

- Greedy decoding.
- Temperature sampling.
- Top-K sampling.
- Seeded sampling.
- Configurable maximum generated tokens.
- Context window truncation.
- End-of-document stopping.
- Inference mode.

Validate sampling arguments.

Define behavior for empty prompts and invalid inputs.

Support partial UTF-8 output safely.

Add Top-P sampling after core sampling correctness is established.

Do not implement KV cache in the initial MVP unless measured performance demonstrates a clear requirement.

## 16. EVALUATION AND BENCHMARKS

Implement:

- Training loss.
- Validation loss.
- Test loss.
- Perplexity.
- Parameter count.
- Training tokens per second.
- Inference tokens per second.
- Peak process RSS.
- Checkpoint size.

Implement an independent smoothed bigram language model baseline.

Train the baseline on the same training data and tokenizer.

Evaluate the baseline and Transformer under comparable conditions.

Select checkpoints using validation metrics.

Evaluate the final selected model on test data.

Record actual evaluated token counts.

Do not fabricate measurements.

## 17. EXPERIMENTAL PLAN

Required experiments:

EXP-001 — Bigram baseline.

EXP-002 — Micro smoke training and single-batch overfitting.

EXP-003 — Micro training on the selected corpus.

EXP-004 — Tiny training on the selected corpus.

EXP-005 — CPU training and inference benchmark.

Optional experiments:

- Transformer depth.
- Context length.
- Sampling temperature.
- Small model training.

For every experiment record:

- Experiment identifier.
- Git commit.
- Dataset checksum.
- Tokenizer checksum.
- Model configuration.
- Training configuration.
- Random seed.
- Python and PyTorch versions.
- CPU thread count.
- Parameter count.
- Training steps.
- Processed tokens.
- Training duration.
- Training loss.
- Validation loss.
- Test metrics where applicable.
- Perplexity.
- Throughput.
- Peak RSS.
- Checkpoint size.

Store structured metrics.

Generate learning curves from actual measurements when practical.

Never present hypothetical results as measured results.

## 18. CLI DESIGN

Expose a llm-core command through Python packaging.

Target commands:

```
llm-core tokenizer train
llm-core tokenizer encode
llm-core tokenizer decode
llm-core prepare-data
llm-core model-info
llm-core train
llm-core generate
llm-core evaluate
llm-core benchmark
```

Target examples:

```
llm-core tokenizer train --input data/train.txt --vocab-size 512
```

```
llm-core prepare-data --input data/corpus.txt --output data/prepared
```

```
llm-core train --config configs/micro.json
```

```
llm-core generate --checkpoint checkpoints/micro.pt --prompt "Once upon a time" --max-tokens 100
```

```
llm-core evaluate --checkpoint checkpoints/micro.pt
```

```
llm-core benchmark --config configs/micro.json
```

Refine arguments as necessary to maintain consistent and explicit configuration.

Provide useful help messages and actionable errors.

Do not expose commands for unimplemented features.

## 19. DEVELOPMENT ROADMAP

### Phase 0 — Environment and Technical Specification

- Verify the local environment.
- Confirm hardware constraints.
- Validate model configurations.
- Establish memory and disk budgets.
- Verify dataset acquisition requirements.
- Check repository and package naming.
- Finalize technical specification.
- Establish acceptance criteria.
- Create persistent project instructions.

### Phase 1 — Project Foundation

- Initialize Git with main.
- Configure Python packaging.
- Configure uv.
- Create isolated environment.
- Install CPU-compatible PyTorch.
- Configure NumPy.
- Configure pytest.
- Configure Ruff.
- Implement configuration validation.
- Create model configuration files.
- Create initial CLI.
- Create README.
- Create MIT License.
- Configure GitHub Actions.
- Create public GitHub repository.
- Verify installation and initial tests.

### Phase 2 — Custom BPE Tokenizer

- Implement vocabulary initialization.
- Implement pair counting.
- Implement deterministic merge selection.
- Implement BPE training.
- Implement encoding.
- Implement decoding.
- Implement special token handling.
- Implement serialization.
- Implement tokenizer CLI.
- Add comprehensive tests.
- Measure tokenizer performance on bounded input.

### Phase 3 — Dataset Pipeline

- Implement dataset loading.
- Implement normalization.
- Implement deterministic splits.
- Implement tokenizer training on train only.
- Implement token storage.
- Implement memory-mapped loading.
- Implement sequence windows.
- Implement shifted targets.
- Implement batch generation.
- Implement metadata.
- Test leakage prevention.

### Phase 4 — Transformer Architecture

- Implement embeddings.
- Implement attention.
- Implement Transformer blocks.
- Implement MLP.
- Implement final normalization.
- Implement language modeling head.
- Implement weight tying.
- Implement loss.
- Verify parameter counts.
- Test causal invariance.
- Test gradients.
- Compare SDPA with mathematical reference.

### Phase 5 — Training Engine

- Implement optimizer.
- Implement training loop.
- Implement validation.
- Implement metrics.
- Implement checkpoints.
- Implement resume.
- Verify single-batch overfitting.
- Run bounded CPU smoke training.
- Measure throughput and memory.
- Determine realistic training budgets.

### Phase 6 — Inference Engine

- Implement autoregressive generation.
- Implement greedy decoding.
- Implement temperature sampling.
- Implement Top-K sampling.
- Implement context handling.
- Implement EOS handling.
- Implement generation CLI.
- Test generation correctness.

### Phase 7 — Evaluation and Benchmarks

- Implement bigram baseline.
- Implement weighted evaluation loss.
- Implement perplexity.
- Implement CPU benchmarks.
- Train Micro.
- Train Tiny within measured resource budgets.
- Record actual experiment results.
- Compare models under consistent conditions.

### Phase 8 — Quality Assurance

- Complete unit tests.
- Complete integration tests.
- Complete CPU smoke tests.
- Verify tokenizer correctness.
- Verify dataset integrity.
- Verify causal masking.
- Verify gradient flow.
- Verify checkpoint restoration.
- Verify resume behavior.
- Verify CLI end-to-end workflow.
- Run Ruff.
- Verify GitHub Actions.
- Fix all blocking defects.

### Phase 9 — Documentation and Release

- Complete English README.
- Complete architecture documentation.
- Complete technical specification.
- Complete model card.
- Document dataset provenance.
- Document installation.
- Document training.
- Document inference.
- Publish actual experiment results.
- Document limitations.
- Verify licenses.
- Prepare release artifacts.
- Publish v0.1.0 after all acceptance criteria pass.

## 20. TESTING STRATEGY

Required quality gates:

Tokenizer:

- Exact byte round-trip.
- Unicode correctness.
- Deterministic tie-breaking.
- Special token correctness.
- Serialization correctness.

Dataset:

- No split boundary crossing.
- Tokenizer fit only on train.
- Reproducible splitting.
- Correct shifted targets.
- Correct batch shapes.

Model:

- Correct output shapes.
- Exact parameter counts.
- Finite loss.
- Finite gradients.
- Causal invariance.
- Attention reference comparison.
- Weight tying correctness.

Training:

- Single-batch overfitting.
- CPU smoke training.
- Checkpoint round-trip.
- Resume correctness.
- Validation correctness.

Inference:

- Greedy correctness.
- Seeded sampling.
- Context truncation.
- EOS stopping.
- Invalid argument handling.

Evaluation:

- Token-weighted loss.
- Perplexity calculation.
- Bigram baseline correctness.
- Consistent comparison conditions.

End-to-end:

prepare-data → train → generate → evaluate.

Use small original synthetic datasets in CI.

Do not require external dataset downloads, GPU hardware, paid APIs, or network services for automated tests.

Do not add meaningless tests solely to inflate coverage.

## 21. GITHUB REPOSITORY AND VERSION CONTROL

Verify GitHub authentication.

Expected account: puchkovs.

Check whether puchkovs/llm-core already exists.

Do not overwrite an existing repository.

If the expected repository is available and authentication is valid, create a public GitHub repository.

Use main as the default branch.

Use the specified description, topics, and MIT License.

Check package naming before any PyPI publication.

PyPI publication is outside the current MVP scope.

Use meaningful Conventional Commits.

Example commit sequence:

- chore: initialize project foundation
- feat: implement byte-level BPE tokenizer
- feat: implement reproducible dataset pipeline
- feat: implement decoder-only transformer
- feat: add training and checkpoint engine
- feat: implement autoregressive generation
- feat: add evaluation and benchmarks
- test: complete end-to-end verification
- docs: prepare initial release

Commit verified logical units of work.

Push completed work.

Verify remote repository state.

Never force push.

## 22. PERSISTENT PROJECT STATE

Create AGENTS.md containing concise permanent engineering instructions.

Create docs/technical-spec.md containing the approved technical specification.

Create docs/architecture.md containing actual architectural decisions.

Create docs/roadmap.md containing all development phases and current progress.

Maintain:

- Completed phases.
- Current phase.
- Completed tasks.
- Remaining tasks.
- Acceptance criteria.
- Latest verified commit.
- Latest test results.
- Known blockers.
- Next implementation task.

Update progress after each verified phase.

Future Codex sessions must be able to continue development using repository files without relying on conversation history.

Do not store credentials, private machine identifiers, personal information, or unrelated materials in the public repository.

## 23. DOCUMENTATION REQUIREMENTS

All public documentation must be written in professional English.

README must eventually contain:

- Project overview.
- Features.
- Architecture.
- Installation.
- Quick start.
- Model configurations.
- Training instructions.
- Generation instructions.
- Evaluation methodology.
- Actual benchmarks.
- Actual experimental results.
- Limitations.
- License.

Do not claim features before implementation.

Do not claim experimental results before measurement.

MODEL_CARD.md must describe the trained model, intended use, dataset, configuration, evaluation, limitations, and applicable licensing information.

## 24. OUT OF SCOPE

Do not implement in v0.1.0:

- Web interface.
- Chat application.
- REST API server.
- RAG.
- External LLM API integrations.
- Pretrained weight imports.
- RLHF.
- DPO.
- LoRA.
- Distributed training.
- Mixture of Experts.
- Custom CUDA kernels.
- Kubernetes.
- Production model serving infrastructure.

Keep the project focused.

## 25. FINAL MVP ACCEPTANCE CRITERIA

LLM Core v0.1.0 must:

- Implement its own byte-level BPE tokenizer.
- Correctly encode and decode text.
- Prepare datasets without leakage.
- Implement a working decoder-only Transformer.
- Prevent attention to future tokens.
- Train from randomly initialized weights.
- Successfully overfit a small batch.
- Demonstrate actual learning.
- Measure validation and test loss.
- Measure perplexity.
- Compare against a bigram baseline.
- Save and restore checkpoints.
- Resume training.
- Generate text from trained weights.
- Run on CPU.
- Pass automated tests.
- Pass CI.
- Include reproducible usage instructions.
- Include actual experiment results.
- Clearly communicate limitations.

Do not publish a release if required acceptance criteria remain unverified.

## 26. CURRENT IMPLEMENTATION SCOPE

Preserve the implemented phases 0–6 and all historical commits. Current scope is
Phase 7 evaluation/experiments and Phase 8 quality assurance with bounded CPU runs.
Do not publish, start Phase 9, train Small or perform unrestricted training.
Operational delivery reports stay outside the public repository.

## 27. VERIFIED TRAINING AND INFERENCE CONTRACTS

Phases 5–6 implement TrainingConfig, CPU FP32 AdamW, tied-weight-safe parameter
groups, finite loss/gradient checks, clipping, constant/warmup/cosine LR, fixed
token-weighted validation and structured metrics. Checkpoint v1 uses atomic writes
and safe CPU loading; all model/optimizer/scheduler/RNG/sampler states are validated
and restored. Controlled SIGINT/SIGTERM stops occur at full step boundaries.
Exact resume fixes the total LR horizon; use --stop-after for partial runs.

GenerationConfig supports greedy or temperature/top-k/top-p with local seeded CPU
RNG, context truncation, explicit EOD/empty-prompt behavior and UTF-8 error policy.
Top-p includes the crossing token after top-k normalization. No KV cache is used.
See training.md and inference.md for the complete implemented contracts.
Phase 7 infrastructure and synthetic experiments are implemented; natural-corpus
EXP-003/004 remain deferred pending source/edition licensing verification. The MVP
release gates are not all satisfied.


## 28. IMPLEMENTED EVALUATION AND QUALITY CONTRACTS

EvaluationConfig v1 selects train/validation/test, fixed-window limit, CPU threads,
seed and positive add-alpha smoothing. CLI evaluate emits human or JSON output;
checkpoint/dataset/tokenizer/vocabulary compatibility is mandatory. Each document
contributes N-1 targets, including EOD; short tails use actual token weighting.
Perplexity is exp(total negative log likelihood / actual targets). Fixed context
resets are documented in evaluation.md. The independent sparse bigram fits training
transitions only and scores exactly the same held-out targets.

CLI benchmark records bounded warmup/measured samples for initialization, forward,
full AdamW update and fixed-length model-only greedy generation. Setup/tokenization
are excluded from timed operations. RSS is whole-process high-water, not theoretical
weight storage. Checkpoint size is measured from the actual file. Local JSONL stores
real configs, revision, identities, versions and measurements, with nulls for absent
values. See experiments.md and phase7-results.json for synthetic EXP-001..005;
no general-language or natural-corpus quality result is claimed.

Phase 8 verifies the complete public CLI path, including partial training and resume,
Unicode byte decoding, checkpoint generation, evaluation and benchmarking. CI runs
CPU-only locked dependencies, Ruff, coverage and a separate installed-wheel pipeline.
Hosted CI is unverified until actually executed after a later publication session.
