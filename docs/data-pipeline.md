# Reproducible dataset pipeline

`prepare-data` accepts one or more UTF-8 files, one document per `--input`. Files
are decoded strictly and **not normalized**: CRLF, BOM, NUL and Unicode code points
are preserved. Empty or invalid UTF-8 sources are rejected. Metadata records each
source basename, raw-byte SHA-256, byte length and character length. Absolute source
paths are not stored. No external corpus is downloaded by this command.

## Splitting before fitting

Sources retain command-line order. Splitting uses no RNG. The recorded seed is the
default recommended batch seed; changing it changes preparation identity but does
not shuffle or move source content. `auto` uses whole documents when at least three
documents exist; otherwise it uses global Unicode-character offsets while retaining
source boundaries. Explicit `documents` and `characters` modes are available.

For N units: train = min(N−2, max(1, floor(0.9N))); validation =
min(N−train−1, max(1, floor(0.05N))); test takes the remainder. Fractions are
configurable. At least three units and one nonempty span per split are required.
Whole-document splits target document counts, so token/byte fractions may differ
considerably for unequal documents. Character mode can cut across paragraphs or
words but cannot split a UTF-8 code point. All boundaries are recorded explicitly.

BPE fits on training spans only. Validation/test spans are encoded independently.
Each span receives an explicit EOD. Neither BPE pair counts nor training/evaluation
windows cross source document or split boundaries. Thus a source split into two
partitions produces two independent document fragments, each with its own EOD.

## Artifacts and identity

The destination must not exist. Preparation writes into a temporary sibling,
validates it, then renames it to the destination; failures clean up that temporary
directory. Concurrent preparation to the same destination is not supported.

- `tokenizer.json`: existing strict tokenizer v1 format.
- `train.bin`, `validation.bin`, `test.bin`: flat little-endian uint16 token arrays.
  The tokenizer limit of 65,536 makes every valid ID fit uint16.
- `metadata.json`: format v1, full preparation config, sources, actual vocabulary,
  tokenizer identity, raw-file hashes/counts/dtype, source character/byte boundaries,
  per-document token offsets, duplicate diagnostics, and manifest SHA-256 identity.

`load_prepared` checks schema/version, metadata hash, source metadata consistency,
the deterministic split plan, tokenizer identity, token-file sizes/hashes/ranges,
contiguous document spans and EOD boundaries. File names/dtypes are fixed by the
format. It returns read-only NumPy memmaps; batch conversion copies only the selected
window to int64 CPU tensors. Hash validation streams files; token scans are linear.
Original source files need not be present at load time: the loader incrementally
decodes stored token spans, validates UTF-8 character/byte boundaries and reconstructs
the original source hashes. This validates the stored source identity against token
content without reopening raw inputs. Checksums detect corruption and do not
authenticate a producer.

## Windows and state

`TokenWindows(split, T)` enumerates every valid T+1-token window within each document;
it rejects zero/invalid lengths or a split with no full window. Inputs have T tokens,
targets are shifted by exactly one. `BatchSampler` samples window positions uniformly
with a dedicated CPU torch.Generator, independent of global torch RNG. It returns
int64 tensors of shape `(batch_size, T)`.

Sampler state includes its format, dataset identity, split, T, batch size and a
cloned uint8 RNG tensor. Restoration validates compatibility before changing state.
The state is loadable using `torch.load(weights_only=True)`; full training checkpoints
and optimizer restoration are implemented in checkpoint.py/train.py.

`evaluation_windows()` walks each document at stride T and includes a shorter final
window. Target positions 1 through document_length−1 (including EOD) appear exactly
once. The first token of each document has no previous token and is not scored.
Evaluation callers must weight loss by actual target counts and handle variable tails.

## Duplicate diagnostics and limits

The manifest counts repeated whole prepared spans and non-overlapping fixed-width
character fragments (default 128), including groups shared by multiple splits.
Text content is not included in diagnostics. These are bounded exact-match probes,
not exhaustive substring or semantic deduplication. Repeats are reported, not silently
deleted. A caller must assess them before claiming an independent quality estimate.

Preparation loads raw text and BPE token lists into memory. Token loading and later
batching are memory mapped; preprocessing is not an unbounded streaming pipeline.

## Reproduction

```bash
uv run --locked llm-core prepare-data \
  --input tests/fixtures/training.txt --output data/example \
  --vocab-size 257 --context-length 4 --seed 42
```

Use a new output directory on every run. The small fixture uses a byte-only
257-token vocabulary so the validation/test fragments support this smoke context.
Actual model vocabulary must match the prepared tokenizer, including early BPE
exhaustion. Use `PreparedDataset.validate_model` before training.
