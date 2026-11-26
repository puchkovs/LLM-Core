import hashlib
import io
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from llm_core.cli import main
from llm_core.config import ModelConfig
from llm_core.data import (
    BatchSampler,
    PreparationConfig,
    TokenSplit,
    TokenWindows,
    load_prepared,
    prepare_data,
    split_ranges,
)
from llm_core.tokenizer import ByteBPETokenizer


def source(tmp_path, text, name="source.txt"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def prepared(tmp_path):
    text = "A quiet machine reads beside the river.\r\nТихая машина.\x00😀\n" * 30
    path = source(tmp_path, text)
    return prepare_data([path], tmp_path / "prepared", PreparationConfig(vocab_size=257))


def test_utf8_metadata_memmap_and_independent_encoding(tmp_path, prepared):
    text = (tmp_path / "source.txt").read_bytes().decode()
    metadata = prepared.metadata
    assert metadata["sources"][0]["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert metadata["preparation"]["normalization"] == "none"
    assert metadata["preparation"]["seed"] == 42
    for name, split in prepared.splits.items():
        assert isinstance(split.tokens, np.memmap)
        assert not split.tokens.flags.writeable
        assert split.tokens.dtype == np.dtype("<u2")
        expected = []
        for span in metadata["splits"][name]["spans"]:
            fragment = text[span["char_start"] : span["char_end"]]
            expected.extend(prepared.tokenizer.encode(fragment, add_eod=True))
            assert text.encode()[span["byte_start"] : span["byte_end"]].decode() == fragment
        assert split.tokens.tolist() == expected
    loaded = load_prepared(tmp_path / "prepared")
    assert loaded.identity == prepared.identity


def test_reproducibility_and_train_only_fit(tmp_path):
    path = source(tmp_path, "a" * 90 + "bcdef" + "ζηθικ")
    a = prepare_data([path], tmp_path / "a", PreparationConfig(vocab_size=280))
    b = prepare_data([path], tmp_path / "b", PreparationConfig(vocab_size=280))
    assert a.metadata == b.metadata
    train_text = "".join(
        path.read_text()[s["char_start"] : s["char_end"]]
        for s in a.metadata["splits"]["train"]["spans"]
    )
    fit = ByteBPETokenizer.train([train_text], 280)
    assert a.tokenizer.checksum == fit.checksum
    assert not any(98 in pair or 99 in pair for pair in a.tokenizer.merges)
    assert a.tokenizer.decode_text(a.splits["test"].tokens.tolist()).endswith("θικ")


def test_split_proportions_and_document_isolation():
    cfg = PreparationConfig()
    ranges = split_ranges([100], cfg)
    assert ranges == {"train": [(0, 0, 90)], "validation": [(0, 90, 95)], "test": [(0, 95, 100)]}
    ranges = split_ranges([7] * 20, cfg)
    assert [len(ranges[name]) for name in ranges] == [18, 1, 1]
    assert ranges["validation"] == [(18, 0, 7)]
    assert split_ranges([3], cfg)["train"] == [(0, 0, 1)]
    ranges = split_ranges([4, 4], replace(cfg, split_mode="characters"))
    assert ranges["train"] == [(0, 0, 4), (1, 0, 2)]
    assert ranges["validation"] == [(1, 2, 3)]
    assert ranges["test"] == [(1, 3, 4)]


def test_multiple_sources_keep_documents_and_report_duplicates(tmp_path):
    paths = [source(tmp_path, "Same original text. " * 12, f"{i}.txt") for i in range(3)]
    prepared = prepare_data(paths, tmp_path / "output", PreparationConfig(vocab_size=257))
    assert prepared.metadata["duplicates"]["cross_split_document_groups"] == 1
    assert prepared.metadata["duplicates"]["cross_split_fragment_groups"] > 0
    for split in prepared.splits.values():
        assert len(split.spans) == 1
        assert split.tokens.tolist().count(256) == 1


def test_training_windows_shift_and_never_cross_documents(tmp_path):
    paths = [source(tmp_path, chr(65 + i) * 20, f"{i}.txt") for i in range(20)]
    prepared = prepare_data(paths, tmp_path / "output", PreparationConfig(vocab_size=257))
    windows = TokenWindows(prepared.splits["train"], 4)
    assert len(windows) == 18 * (21 - 4)
    for i in range(len(windows)):
        x, y = windows[i]
        assert x.shape == y.shape == (4,)
        assert x.dtype == y.dtype == torch.int64
        assert torch.equal(x[1:], y[:-1])
        assert len(set(x.tolist())) == 1
        assert 256 not in x.tolist()
    for index in [-1, len(windows), True]:
        with pytest.raises(IndexError):
            windows[index]


def test_fixed_eval_covers_each_available_target_once_with_short_tail(tmp_path):
    path = tmp_path / "tokens.bin"
    values = np.arange(19, dtype="<u2")
    values.tofile(path)
    tokens = np.memmap(path, mode="r", dtype="<u2")
    split = TokenSplit("validation", tokens, ((0, 10), (10, 19)), "a" * 64)
    windows = TokenWindows(split, 4)
    pairs = list(windows.evaluation_windows())
    expected_targets = list(range(1, 10)) + list(range(11, 19))
    targets = [token for _, y in pairs for token in y.tolist()]
    assert targets == expected_targets
    assert len(targets) == len(set(targets))
    assert [len(x) for x, _ in pairs] == [4, 4, 1, 4, 4]
    assert all(torch.equal(x[1:], y[:-1]) for x, y in pairs)


def test_sampling_state_restores_exact_next_batches_and_is_safe_loadable(prepared):
    windows = TokenWindows(prepared.splits["train"], 8)
    a, b = BatchSampler(windows, 3, 12), BatchSampler(windows, 3, 12)
    for _ in range(2):
        assert all(torch.equal(x, y) for x, y in zip(a.next_batch(), b.next_batch(), strict=True))
    state = a.state_dict()
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=True, map_location="cpu")
    expected = [a.next_batch() for _ in range(3)]
    b.next_batch()
    b.load_state_dict(restored)
    for target in expected:
        actual = b.next_batch()
        assert actual[0].shape == actual[1].shape == (3, 8)
        assert actual[0].device.type == "cpu"
        assert all(torch.equal(x, y) for x, y in zip(actual, target, strict=True))


@pytest.mark.parametrize(
    "change",
    [
        {"dataset_identity": "b" * 64},
        {"split": "test"},
        {"context_length": 3},
        {"batch_size": 99},
        {"format_version": True},
        {"rng_state": torch.tensor([1.0])},
        {"rng_state": torch.tensor([1], dtype=torch.uint8)},
    ],
)
def test_sampler_rejects_incompatible_state_without_changing_rng(prepared, change):
    sampler = BatchSampler(TokenWindows(prepared.splits["train"], 4), 2)
    before = sampler.state_dict()
    with pytest.raises(ValueError):
        sampler.load_state_dict(before | change)
    assert torch.equal(sampler.state_dict()["rng_state"], before["rng_state"])


def resign(meta):
    meta.pop("identity", None)
    raw = json.dumps(
        meta, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    meta["identity"] = hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda m: m.update(format_version=2),
        lambda m: m["splits"]["train"].update(file="../source.txt"),
        lambda m: m["splits"]["train"].update(dtype="<u4"),
        lambda m: m["splits"]["train"].update(token_count=1),
        lambda m: m["splits"]["train"]["spans"][0].update(char_end=2),
        lambda m: m["splits"]["train"]["spans"][0].update(token_start=1),
        lambda m: m["splits"]["validation"]["spans"][0].update(byte_start=0),
        lambda m: m["tokenizer"].update(checksum="f" * 64),
        lambda m: m["preparation"].update(seed=-1),
        lambda m: m["sources"][0].update(sha256="x"),
        lambda m: m["sources"][0].update(characters=0),
        lambda m: m["duplicates"].update(fragment_chars=-1),
        lambda m: m["splits"].pop("test"),
    ],
)
def test_semantic_metadata_validation_even_with_updated_checksum(tmp_path, prepared, mutation):
    path = tmp_path / "prepared/metadata.json"
    meta = json.loads(path.read_text())
    mutation(meta)
    resign(meta)
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_prepared(path.parent)


def test_metadata_checksum_and_malformed_metadata(tmp_path, prepared):
    path = tmp_path / "prepared/metadata.json"
    meta = json.loads(path.read_text())
    meta["sources"][0]["name"] = "tampered"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(path.parent)
    for raw in ["[", "[]", "{}", '{"format_version":1}']:
        path.write_text(raw)
        with pytest.raises(ValueError):
            load_prepared(path.parent)


def test_token_checksum_and_invalid_eod(tmp_path, prepared):
    directory = tmp_path / "prepared"
    path = directory / "train.bin"
    tokens = np.fromfile(path, dtype="<u2")
    tokens[-1] = 7
    tokens.tofile(path)
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(directory)
    meta = json.loads((directory / "metadata.json").read_text())
    meta["splits"]["train"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    resign(meta)
    (directory / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="EOD"):
        load_prepared(directory)


def test_invalid_input_and_small_dataset_cleanup(tmp_path):
    output = tmp_path / "output"
    for text in ["", "a", "ab"]:
        path = source(tmp_path, text)
        with pytest.raises(ValueError):
            prepare_data([path], output)
        assert not output.exists()
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        prepare_data([path], output)
    path = source(tmp_path, "abc")
    with pytest.raises(ValueError, match="insufficient"):
        prepare_data([path], output, PreparationConfig(context_length=4))
    assert not output.exists()
    assert not list(tmp_path.glob(".output.*"))
    with pytest.raises(ValueError):
        prepare_data([], output)
    with pytest.raises(ValueError):
        prepare_data(str(path), output)
    output.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        prepare_data([path], output)


def test_source_checksum_validates_decoded_tokens_even_if_manifest_is_resigned(tmp_path, prepared):
    directory = tmp_path / "prepared"
    path = directory / "train.bin"
    tokens = np.fromfile(path, dtype="<u2")
    tokens[0] = ord("Z")
    tokens.tofile(path)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["splits"]["train"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    resign(metadata)
    (directory / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="source SHA-256"):
        load_prepared(directory)


@pytest.mark.parametrize(
    "change",
    [
        {"vocab_size": 256},
        {"train_fraction": True},
        {"validation_fraction": 0.5},
        {"train_fraction": float("nan")},
        {"context_length": 0},
        {"split_mode": "random"},
        {"normalization": "NFC"},
        {"seed": True},
        {"seed": -1},
        {"duplicate_fragment_chars": 0},
    ],
)
def test_invalid_preparation_config(change):
    with pytest.raises(ValueError):
        PreparationConfig(**(asdict(PreparationConfig()) | change))


def test_insufficient_windows_and_model_compatibility(prepared):
    with pytest.raises(ValueError, match="insufficient"):
        TokenWindows(prepared.splits["test"], 100000)
    with pytest.raises(ValueError):
        TokenWindows(prepared.splits["train"], True)
    with pytest.raises(ValueError, match="vocabulary"):
        prepared.validate_model(ModelConfig())
    prepared.validate_model(replace(ModelConfig(), vocab_size=257, context_length=4))
    windows = TokenWindows(prepared.splits["train"], 4)
    with pytest.raises(ValueError):
        BatchSampler(windows, 0)
    with pytest.raises(ValueError):
        BatchSampler(windows, 2, -1)
    with pytest.raises(ValueError):
        split_ranges([3], PreparationConfig(split_mode="documents"))


def test_prepare_data_cli(tmp_path, capsys):
    path = source(tmp_path, "Original text beside the river. " * 60)
    output = tmp_path / "prepared"
    assert (
        main(
            [
                "prepare-data",
                "--input",
                str(path),
                "--output",
                str(output),
                "--vocab-size",
                "257",
                "--context-length",
                "4",
                "--seed",
                "7",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["vocab_size"] == 257
    assert load_prepared(output).identity == result["identity"]
    assert main(["prepare-data", "--input", str(path), "--output", str(output)]) == 2
    assert "already exists" in capsys.readouterr().err
