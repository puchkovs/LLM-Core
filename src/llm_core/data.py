"""Reproducible UTF-8 preparation, validated token memmaps and resumable batches."""

import bisect
import codecs
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from llm_core.config import ModelConfig
from llm_core.tokenizer import ByteBPETokenizer

SPLITS = ("train", "validation", "test")
DTYPE = np.dtype("<u2")


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(payload: dict) -> str:
    return _sha(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("ascii")
    )


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hash(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


@dataclass(frozen=True)
class PreparationConfig:
    vocab_size: int = 512
    train_fraction: float = 0.9
    validation_fraction: float = 0.05
    seed: int = 42
    split_mode: str = "auto"
    normalization: str = "none"
    context_length: int = 1
    duplicate_fragment_chars: int = 128

    def __post_init__(self) -> None:
        if type(self.vocab_size) is not int or not 257 <= self.vocab_size <= 65536:
            raise ValueError("vocab_size must be an integer in [257, 65536]")
        fractions = (self.train_fraction, self.validation_fraction)
        if (
            any(
                type(f) not in (int, float) or not math.isfinite(f) or not 0 < f < 1
                for f in fractions
            )
            or sum(fractions) >= 1
        ):
            raise ValueError("train/validation fractions must be positive with sum < 1")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if self.split_mode not in ("auto", "documents", "characters"):
            raise ValueError("split_mode must be auto, documents, or characters")
        if self.normalization != "none":
            raise ValueError("only normalization='none' is supported")
        _positive(self.context_length, "context_length")
        _positive(self.duplicate_fragment_chars, "duplicate_fragment_chars")


def _counts(total: int, config: PreparationConfig) -> tuple[int, int, int]:
    if total < 3:
        raise ValueError(
            "at least three split units are required for nonempty train/validation/test"
        )
    train = min(total - 2, max(1, math.floor(total * config.train_fraction)))
    validation = min(total - train - 1, max(1, math.floor(total * config.validation_fraction)))
    return train, validation, total - train - validation


def split_ranges(lengths: Sequence[int], config: PreparationConfig) -> dict[str, list[tuple]]:
    """Ordered source-index/Unicode-character spans, without shuffling or normalization."""
    if not lengths:
        raise ValueError("at least one source document is required")
    for length in lengths:
        _positive(length, "document length")
    mode = config.split_mode
    if mode == "auto":
        mode = "documents" if len(lengths) >= 3 else "characters"
    output = {name: [] for name in SPLITS}
    if mode == "documents":
        sizes = _counts(len(lengths), config)
        cursor = 0
        for name, size in zip(SPLITS, sizes, strict=True):
            output[name] = [(i, 0, lengths[i]) for i in range(cursor, cursor + size)]
            cursor += size
    else:
        sizes = _counts(sum(lengths), config)
        source_start = 0
        boundaries = (0, sizes[0], sizes[0] + sizes[1], sum(sizes))
        for i, length in enumerate(lengths):
            for j, name in enumerate(SPLITS):
                start = max(source_start, boundaries[j])
                end = min(source_start + length, boundaries[j + 1])
                if start < end:
                    output[name].append((i, start - source_start, end - source_start))
            source_start += length
    return output


def _duplicates(texts: dict[str, list[str]], width: int) -> dict:
    documents, fragments = defaultdict(list), defaultdict(list)
    for split, items in texts.items():
        for text in items:
            documents[_sha(text.encode())].append(split)
            for start in range(0, len(text) - width + 1, width):
                fragments[_sha(text[start : start + width].encode())].append(split)
    return {
        "fragment_chars": width,
        "duplicate_document_groups": sum(len(v) > 1 for v in documents.values()),
        "cross_split_document_groups": sum(len(set(v)) > 1 for v in documents.values()),
        "repeated_fragment_groups": sum(len(v) > 1 for v in fragments.values()),
        "cross_split_fragment_groups": sum(len(set(v)) > 1 for v in fragments.values()),
    }


def prepare_data(
    inputs: Sequence[str | Path],
    output: str | Path,
    config: PreparationConfig | None = None,
) -> "PreparedDataset":
    """Prepare a new directory. Existing output directories are never reused."""
    config = config or PreparationConfig()
    if not isinstance(config, PreparationConfig):
        raise ValueError("config must be a PreparationConfig")
    if isinstance(inputs, (str, bytes, Path)) or not inputs:
        raise ValueError("inputs must contain one or more UTF-8 file paths")
    output = Path(output)
    if output.exists():
        raise ValueError("output already exists; choose a new preparation directory")
    sources, documents = [], []
    for item in inputs:
        path = Path(item)
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise ValueError(f"source {path.name!r} is not valid UTF-8") from exc
        if not text:
            raise ValueError(f"source {path.name!r} is empty")
        documents.append(text)
        sources.append(
            {"name": path.name, "sha256": _sha(raw), "bytes": len(raw), "characters": len(text)}
        )
    plan = split_ranges([len(text) for text in documents], config)
    texts = {name: [documents[i][a:b] for i, a, b in spans] for name, spans in plan.items()}
    tokenizer = ByteBPETokenizer.train(texts["train"], config.vocab_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        tokenizer.save(temporary / "tokenizer.json")
        splits = {}
        for name in SPLITS:
            spans, token_count = [], 0
            token_path = temporary / f"{name}.bin"
            with token_path.open("wb") as handle:
                for (source, a, b), text in zip(plan[name], texts[name], strict=True):
                    ids = tokenizer.encode(text, add_eod=True)
                    np.asarray(ids, dtype=DTYPE).tofile(handle)
                    byte_a = len(documents[source][:a].encode("utf-8"))
                    spans.append(
                        {
                            "source_index": source,
                            "char_start": a,
                            "char_end": b,
                            "byte_start": byte_a,
                            "byte_end": byte_a + len(text.encode()),
                            "token_start": token_count,
                            "token_end": token_count + len(ids),
                        }
                    )
                    token_count += len(ids)
            if not any(s["token_end"] - s["token_start"] > config.context_length for s in spans):
                raise ValueError(
                    f"{name}: insufficient tokens for context_length="
                    f"{config.context_length}; use more text or a shorter context"
                )
            splits[name] = {
                "file": f"{name}.bin",
                "dtype": DTYPE.str,
                "token_count": token_count,
                "sha256": _file_sha(token_path),
                "spans": spans,
            }
        payload = {
            "format_version": 1,
            "preparation": asdict(config),
            "sources": sources,
            "tokenizer": {
                "file": "tokenizer.json",
                "checksum": tokenizer.checksum,
                "vocab_size": tokenizer.vocab_size,
            },
            "splits": splits,
            "duplicates": _duplicates(texts, config.duplicate_fragment_chars),
        }
        payload["identity"] = _fingerprint(payload)
        (temporary / "metadata.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        prepared = load_prepared(temporary)
        del prepared
        os.rename(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return load_prepared(output)


@dataclass(frozen=True)
class TokenSplit:
    name: str
    tokens: np.memmap
    spans: tuple[tuple[int, int], ...]
    dataset_identity: str


@dataclass(frozen=True)
class PreparedDataset:
    metadata: dict
    tokenizer: ByteBPETokenizer
    splits: dict[str, TokenSplit]

    @property
    def identity(self) -> str:
        return self.metadata["identity"]

    def validate_model(self, config: ModelConfig) -> None:
        if config.vocab_size != self.tokenizer.vocab_size:
            raise ValueError("model vocabulary must equal the actual prepared tokenizer vocabulary")
        for split in self.splits.values():
            TokenWindows(split, config.context_length)


def load_prepared(directory: str | Path) -> PreparedDataset:
    """Validate identity, files, token range and source/document/split compatibility."""
    directory = Path(directory)
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return _load_validated(directory, metadata)
    except (KeyError, TypeError, OverflowError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid prepared dataset metadata: {exc}") from exc


def _load_validated(directory: Path, meta: dict) -> PreparedDataset:
    keys = {
        "format_version",
        "preparation",
        "sources",
        "tokenizer",
        "splits",
        "duplicates",
        "identity",
    }
    if not isinstance(meta, dict) or set(meta) != keys:
        raise ValueError("invalid prepared dataset schema")
    if type(meta["format_version"]) is not int or meta["format_version"] != 1:
        raise ValueError("unsupported dataset format_version")
    if not _is_hash(meta["identity"]) or meta["identity"] != _fingerprint(
        {k: v for k, v in meta.items() if k != "identity"}
    ):
        raise ValueError("dataset metadata checksum mismatch")
    if not isinstance(meta["preparation"], dict) or set(meta["preparation"]) != set(
        asdict(PreparationConfig())
    ):
        raise ValueError("invalid preparation configuration")
    config = PreparationConfig(**meta["preparation"])
    sources = meta["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("invalid dataset sources")
    for source in sources:
        if (
            not isinstance(source, dict)
            or set(source) != {"name", "sha256", "bytes", "characters"}
            or not isinstance(source["name"], str)
            or not source["name"]
            or not _is_hash(source["sha256"])
        ):
            raise ValueError("invalid source identity")
        _positive(source["characters"], "source characters")
        if _positive(source["bytes"], "source bytes") < source["characters"]:
            raise ValueError("source byte/character counts are inconsistent")
    plan = split_ranges([s["characters"] for s in sources], config)
    tokenizer = ByteBPETokenizer.load(directory / "tokenizer.json")
    if (
        not isinstance(meta["tokenizer"], dict)
        or type(meta["tokenizer"].get("vocab_size")) is not int
        or meta["tokenizer"]
        != {
            "file": "tokenizer.json",
            "checksum": tokenizer.checksum,
            "vocab_size": tokenizer.vocab_size,
        }
    ):
        raise ValueError("tokenizer identity or vocabulary mismatch")
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError("actual tokenizer vocabulary exceeds requested vocabulary")
    if not isinstance(meta["splits"], dict) or set(meta["splits"]) != set(SPLITS):
        raise ValueError("dataset must contain train, validation and test splits")
    duplicates = meta["duplicates"]
    if (
        not isinstance(duplicates, dict)
        or set(duplicates)
        != {
            "fragment_chars",
            "duplicate_document_groups",
            "cross_split_document_groups",
            "repeated_fragment_groups",
            "cross_split_fragment_groups",
        }
        or any(type(v) is not int or v < 0 for v in duplicates.values())
        or duplicates["fragment_chars"] != config.duplicate_fragment_chars
    ):
        raise ValueError("invalid duplicate diagnostics")
    splits = {}
    byte_cursors = [0] * len(sources)
    source_hashers = [hashlib.sha256() for _ in sources]
    for name in SPLITS:
        info = meta["splits"][name]
        if (
            not isinstance(info, dict)
            or set(info) != {"file", "dtype", "token_count", "sha256", "spans"}
            or info["file"] != f"{name}.bin"
            or info["dtype"] != DTYPE.str
        ):
            raise ValueError(f"invalid {name} token storage metadata")
        count = _positive(info["token_count"], "token_count")
        path = directory / info["file"]
        if path.stat().st_size != count * DTYPE.itemsize:
            raise ValueError(f"{name} token file size mismatch")
        if not _is_hash(info["sha256"]) or _file_sha(path) != info["sha256"]:
            raise ValueError(f"{name} token checksum mismatch")
        tokens = np.memmap(path, dtype=DTYPE, mode="r", shape=(count,))
        if int(tokens.max()) >= tokenizer.vocab_size:
            raise ValueError(f"{name} contains an out-of-vocabulary token")
        spans = info["spans"]
        if not isinstance(spans, list) or len(spans) != len(plan[name]):
            raise ValueError(f"invalid {name} document spans")
        token_cursor, intervals = 0, []
        for span, (source, a, b) in zip(spans, plan[name], strict=True):
            if (
                not isinstance(span, dict)
                or set(span)
                != {
                    "source_index",
                    "char_start",
                    "char_end",
                    "byte_start",
                    "byte_end",
                    "token_start",
                    "token_end",
                }
                or any(type(v) is not int for v in span.values())
                or (span["source_index"], span["char_start"], span["char_end"]) != (source, a, b)
                or span["token_start"] != token_cursor
                or not token_cursor + 1 < span["token_end"] <= count
                or span["byte_start"] != byte_cursors[source]
                or not span["byte_start"] < span["byte_end"] <= sources[source]["bytes"]
            ):
                raise ValueError(f"{name} document boundaries are invalid")
            end = span["token_end"]
            if tokens[end - 1] != tokenizer.eod_id or np.any(
                tokens[token_cursor : end - 1] == tokenizer.eod_id
            ):
                raise ValueError(f"{name} has invalid document EOD boundaries")
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            decoded_bytes, decoded_characters = 0, 0
            for offset in range(token_cursor, end - 1, 16384):
                chunk = tokenizer.decode_bytes(
                    tokens[offset : min(offset + 16384, end - 1)].tolist(), skip_special=False
                )
                source_hashers[source].update(chunk)
                decoded_bytes += len(chunk)
                decoded_characters += len(decoder.decode(chunk))
            decoded_characters += len(decoder.decode(b"", final=True))
            if (
                decoded_bytes != span["byte_end"] - span["byte_start"]
                or decoded_characters != b - a
            ):
                raise ValueError(f"{name} decoded tokens disagree with source boundaries")
            intervals.append((token_cursor, end))
            token_cursor = end
            byte_cursors[source] = span["byte_end"]
        if token_cursor != count:
            raise ValueError(f"{name} token spans do not cover the file")
        split = TokenSplit(name, tokens, tuple(intervals), meta["identity"])
        TokenWindows(split, config.context_length)
        splits[name] = split
    if byte_cursors != [source["bytes"] for source in sources]:
        raise ValueError("source byte boundaries are incomplete")
    if [h.hexdigest() for h in source_hashers] != [s["sha256"] for s in sources]:
        raise ValueError("decoded token content disagrees with source SHA-256")
    return PreparedDataset(meta, tokenizer, splits)


class TokenWindows:
    """All document-safe fixed-length training windows; no split concatenation."""

    def __init__(self, split: TokenSplit, context_length: int) -> None:
        self.split = split
        self.context_length = _positive(context_length, "context_length")
        self._starts, self._cumulative = [], []
        total = 0
        for a, b in split.spans:
            available = b - a - context_length
            if available > 0:
                self._starts.append(a)
                total += available
                self._cumulative.append(total)
        if not total:
            raise ValueError(
                f"{split.name}: insufficient document tokens for context_length="
                f"{context_length}; use more text or a shorter context"
            )

    def __len__(self) -> int:
        return self._cumulative[-1]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("window index is out of range")
        document = bisect.bisect_right(self._cumulative, index)
        previous = self._cumulative[document - 1] if document else 0
        start = self._starts[document] + index - previous
        return self._tensors(start, self.context_length)

    def _tensors(self, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = torch.from_numpy(
            np.array(self.split.tokens[start : start + length + 1], dtype=np.int64)
        )
        return sequence[:-1], sequence[1:]

    def evaluation_windows(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Cover every target after each document's first token once, including tails."""
        for a, b in self.split.spans:
            for start in range(a, b - 1, self.context_length):
                yield self._tensors(start, min(self.context_length, b - start - 1))


class BatchSampler:
    """CPU batches with isolated torch RNG state suitable for safe checkpoint loading."""

    def __init__(self, windows: TokenWindows, batch_size: int, seed: int = 42) -> None:
        self.windows = windows
        self.batch_size = _positive(batch_size, "batch_size")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(len(self.windows), (self.batch_size,), generator=self.generator)
        pairs = [self.windows[i] for i in indices.tolist()]
        return tuple(torch.stack(items) for items in zip(*pairs, strict=True))

    def state_dict(self) -> dict:
        return {
            "format_version": 1,
            "dataset_identity": self.windows.split.dataset_identity,
            "split": self.windows.split.name,
            "context_length": self.windows.context_length,
            "batch_size": self.batch_size,
            "rng_state": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        if (
            not isinstance(state, dict)
            or set(state) != set(expected)
            or any(
                type(state[k]) is not type(v) or state[k] != v
                for k, v in expected.items()
                if k != "rng_state"
            )
        ):
            raise ValueError("incompatible batch sampling state")
        rng = state["rng_state"]
        if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise ValueError("invalid batch RNG state tensor")
        candidate = torch.Generator(device="cpu")
        try:
            candidate.set_state(rng.clone())
        except RuntimeError as exc:
            raise ValueError("invalid batch RNG state") from exc
        self.generator = candidate
