"""Deterministic byte-level BPE with explicit document and special-token semantics."""

import hashlib
import hmac
import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

EOD_ID = 256
EOD_TEXT = "<|endoftext|>"
MIN_VOCAB_SIZE = 257
MAX_VOCAB_SIZE = 65536
FORMAT_VERSION = 1


def _integer(value: object) -> bool:
    return type(value) is int


def _merge(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace non-overlapping occurrences, scanning left to right."""
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


class ByteBPETokenizer:
    """Immutable learned merge table. Special ID 256 never participates in merges."""

    def __init__(self, merges: Iterable[tuple[int, int]] = ()) -> None:
        rules = tuple(merges)
        if len(rules) > MAX_VOCAB_SIZE - MIN_VOCAB_SIZE:
            raise ValueError("too many merge rules")
        vocab = {i: bytes([i]) for i in range(256)}
        seen = set()
        for rank, pair in enumerate(rules):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(not _integer(i) or i not in vocab for i in pair)
            ):
                raise ValueError(
                    f"invalid merge at rank {rank}: expected two previous byte-token IDs"
                )
            if pair in seen:
                raise ValueError(f"duplicate merge at rank {rank}")
            seen.add(pair)
            vocab[MIN_VOCAB_SIZE + rank] = vocab[pair[0]] + vocab[pair[1]]
        self._merges = rules
        self._vocab = vocab
        self._ranks = {pair: rank for rank, pair in enumerate(rules)}

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return self._merges

    @property
    def vocab_size(self) -> int:
        return MIN_VOCAB_SIZE + len(self._merges)

    @property
    def eod_id(self) -> int:
        return EOD_ID

    @classmethod
    def train(cls, documents: Iterable[str], vocab_size: int = 512) -> "ByteBPETokenizer":
        """Fit on explicit training documents only; requested size is an upper bound."""
        if not _integer(vocab_size) or not MIN_VOCAB_SIZE <= vocab_size <= MAX_VOCAB_SIZE:
            raise ValueError("vocab_size must be an integer between 257 and 65536")
        if isinstance(documents, (str, bytes)):
            raise ValueError("documents must be an iterable of strings, not a single string")
        sequences = []
        for document in documents:
            if not isinstance(document, str):
                raise ValueError("every document must be a UTF-8 encodable string")
            sequences.append(list(document.encode("utf-8")))
        rules = []
        for new_id in range(MIN_VOCAB_SIZE, vocab_size):
            counts: Counter[tuple[int, int]] = Counter()
            for tokens in sequences:
                counts.update(zip(tokens, tokens[1:], strict=False))
            if not counts:
                break
            pair = min(counts, key=lambda item: (-counts[item], item))
            sequences = [_merge(tokens, pair, new_id) for tokens in sequences]
            rules.append(pair)
        return cls(rules)

    def encode_bytes(self, data: bytes, *, add_eod: bool = False) -> list[int]:
        if not isinstance(data, bytes):
            raise ValueError("data must be bytes")
        if type(add_eod) is not bool:
            raise ValueError("add_eod must be a boolean")
        tokens = list(data)
        while len(tokens) > 1:
            best_rank = len(self._merges)
            best_pair = None
            for pair in zip(tokens, tokens[1:], strict=False):
                rank = self._ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            tokens = _merge(tokens, best_pair, MIN_VOCAB_SIZE + best_rank)
        if add_eod:
            tokens.append(EOD_ID)
        return tokens

    def encode(self, text: str, *, add_eod: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return self.encode_bytes(text.encode("utf-8"), add_eod=add_eod)

    def decode_bytes(self, ids: Iterable[int], *, skip_special: bool = True) -> bytes:
        if type(skip_special) is not bool:
            raise ValueError("skip_special must be a boolean")
        chunks = []
        for token in ids:
            if not _integer(token) or not 0 <= token < self.vocab_size:
                raise ValueError(f"unknown token ID: {token!r}")
            if token == EOD_ID:
                if not skip_special:
                    raise ValueError("EOD has no byte representation; use skip_special=True")
            else:
                chunks.append(self._vocab[token])
        return b"".join(chunks)

    def decode_text(
        self, ids: Iterable[int], *, errors: str = "strict", skip_special: bool = True
    ) -> str:
        if errors not in ("strict", "replace", "ignore"):
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        return self.decode_bytes(ids, skip_special=skip_special).decode("utf-8", errors=errors)

    def _payload(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self._merges],
            "special_tokens": {EOD_TEXT: EOD_ID},
        }

    @property
    def checksum(self) -> str:
        return hashlib.sha256(_canonical(self._payload())).hexdigest()

    def save(self, path: str | Path) -> None:
        """Atomically replace a JSON file; parent directory must already exist."""
        path = Path(path)
        data = self._payload() | {"checksum": self.checksum}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as handle:
                temporary = Path(handle.name)
                json.dump(data, handle, indent=2, ensure_ascii=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        try:
            data = json.loads(
                Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object
            )
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"invalid tokenizer JSON: {exc}") from exc
        keys = {"format_version", "vocab_size", "merges", "special_tokens", "checksum"}
        if not isinstance(data, dict) or set(data) != keys:
            raise ValueError("invalid tokenizer schema")
        if not _integer(data["format_version"]) or data["format_version"] != FORMAT_VERSION:
            raise ValueError("unsupported tokenizer format_version")
        size = data["vocab_size"]
        if not _integer(size) or not MIN_VOCAB_SIZE <= size <= MAX_VOCAB_SIZE:
            raise ValueError("invalid tokenizer vocab_size")
        special = data["special_tokens"]
        if (
            not isinstance(special, dict)
            or set(special) != {EOD_TEXT}
            or not _integer(special[EOD_TEXT])
            or special[EOD_TEXT] != EOD_ID
        ):
            raise ValueError("invalid tokenizer special_tokens")
        rules = data["merges"]
        if (
            not isinstance(rules, list)
            or len(rules) != size - MIN_VOCAB_SIZE
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in rules)
        ):
            raise ValueError("invalid tokenizer merges or inconsistent vocab_size")
        tokenizer = cls(tuple(pair) for pair in rules)
        checksum = data["checksum"]
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
            or not hmac.compare_digest(checksum, tokenizer.checksum)
        ):
            raise ValueError("tokenizer checksum mismatch")
        return tokenizer
