import hashlib
import json
import random

import pytest

from llm_core.tokenizer import EOD_ID, EOD_TEXT, ByteBPETokenizer


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world",
        "Привет, мир",
        "你好",
        "🧠🌍",
        "a\x00b",
        "a" * 31,
        "e\u0301é",
        "line\r\nnext\n",
        EOD_TEXT,
    ],
)
def test_text_round_trip(text):
    tokenizer = ByteBPETokenizer.train([text], 512)
    ids = tokenizer.encode(text)
    assert tokenizer.decode_bytes(ids) == text.encode("utf-8")
    assert tokenizer.decode_text(ids) == text
    assert EOD_ID not in ids


def test_all_bytes_and_seeded_random_round_trips():
    rng = random.Random(812)
    tokenizer = ByteBPETokenizer.train(["banana bandana\n" * 30, "Русский текст"], 300)
    for data in [bytes(range(256))] + [rng.randbytes(n) for n in range(0, 600, 13)]:
        assert tokenizer.decode_bytes(tokenizer.encode_bytes(data)) == data


def test_deterministic_tie_break_and_repeatability():
    # ab, bc, ca all occur once; (97,98) wins.
    tokenizer = ByteBPETokenizer.train(["abca"], 258)
    assert tokenizer.merges == ((97, 98),)
    assert tokenizer.checksum == ByteBPETokenizer.train(["abca"], 258).checksum
    assert tokenizer.checksum == ByteBPETokenizer.train(["ca", "ab", "bc"], 258).checksum


def test_non_overlapping_merge():
    tokenizer = ByteBPETokenizer.train(["aaaaa"], 258)
    assert tokenizer.encode("aaaaa") == [257, 257, 97]
    assert tokenizer.merges == ((97, 97),)


def test_encoding_uses_rank_not_current_pair_frequency():
    tokenizer = ByteBPETokenizer(((97, 98), (98, 99)))
    assert tokenizer.encode("abcbcbc") == [257, 99, 258, 258]


def test_recursive_merges():
    tokenizer = ByteBPETokenizer(((97, 98), (257, 257)))
    assert tokenizer.encode("ababab") == [258, 257]
    assert tokenizer.decode_bytes([258]) == b"abab"


def test_document_boundary_isolation():
    assert ByteBPETokenizer.train(["a", "b"], 512).merges == ()
    assert ByteBPETokenizer.train(["ab"], 258).merges == ((97, 98),)
    assert ByteBPETokenizer.train(["aa", "aa"], 300).merges == ((97, 97),)


def test_exhaustion_and_size_allocation():
    tokenizer = ByteBPETokenizer.train(["ab"], 512)
    assert tokenizer.vocab_size == 258
    assert tokenizer.encode("ab", add_eod=True) == [257, 256]
    assert ByteBPETokenizer.train([], 65536).vocab_size == 257
    assert ByteBPETokenizer.train(["", "a"], 512).vocab_size == 257
    assert ByteBPETokenizer.train(["hello"], 257).merges == ()


def test_full_512_vocabulary_is_not_fabricated():
    rng = random.Random(99)
    text = "".join(chr(rng.randrange(32, 127)) for _ in range(6000))
    tokenizer = ByteBPETokenizer.train([text], 512)
    assert tokenizer.vocab_size == 512
    assert len(tokenizer.merges) == 255
    assert tokenizer.decode_text(tokenizer.encode(text)) == text


def test_special_token_explicit_only():
    tokenizer = ByteBPETokenizer.train([EOD_TEXT] * 3, 300)
    assert EOD_ID not in tokenizer.encode(EOD_TEXT)
    assert tokenizer.encode("", add_eod=True) == [EOD_ID]
    assert tokenizer.eod_id == EOD_ID
    assert tokenizer.decode_bytes([97, EOD_ID, 98]) == b"ab"
    with pytest.raises(ValueError, match="no byte representation"):
        tokenizer.decode_bytes([EOD_ID], skip_special=False)


@pytest.mark.parametrize("value", [-1, 257, 100000, True, 1.0, "1", None])
def test_unknown_ids(value):
    with pytest.raises(ValueError, match="unknown token"):
        ByteBPETokenizer().decode_bytes([value])


def test_partial_utf8():
    tokenizer = ByteBPETokenizer()
    ids = tokenizer.encode("😀")[:2]
    assert tokenizer.decode_bytes(ids) == b"\xf0\x9f"
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode_text(ids)
    assert tokenizer.decode_text(ids, errors="replace") == "�"
    assert tokenizer.decode_text(ids, errors="ignore") == ""
    with pytest.raises(ValueError, match="errors must"):
        tokenizer.decode_text(ids, errors="unknown")


@pytest.mark.parametrize("size", [0, 256, 65537, True, 512.0, "512"])
def test_invalid_vocab(size):
    with pytest.raises(ValueError, match="vocab_size"):
        ByteBPETokenizer.train(["abc"], size)


@pytest.mark.parametrize("documents", ["abc", b"abc", [42], [None], [b"abc"]])
def test_invalid_training_documents(documents):
    with pytest.raises(ValueError):
        ByteBPETokenizer.train(documents)


@pytest.mark.parametrize(
    "rules",
    [
        ((256, 97),),
        ((257, 97),),
        ((-1, 1),),
        ((True, 1),),
        ((1.0, 2),),
        ((1, 2), (1, 2)),
        ((1,),),
        ([1, 2],),
    ],
)
def test_invalid_merge_tables(rules):
    with pytest.raises(ValueError):
        ByteBPETokenizer(rules)


def test_invalid_api_arguments():
    tokenizer = ByteBPETokenizer()
    with pytest.raises(ValueError):
        tokenizer.encode(b"abc")
    with pytest.raises(ValueError):
        tokenizer.encode_bytes("abc")
    with pytest.raises(ValueError):
        tokenizer.encode("abc", add_eod=1)
    with pytest.raises(ValueError):
        tokenizer.decode_bytes([], skip_special="yes")


def test_serialization_round_trip_and_deterministic_bytes(tmp_path):
    tokenizer = ByteBPETokenizer.train(["abracadabra", "Жизнь\x00"], 300)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    tokenizer.save(first)
    tokenizer.save(second)
    assert first.read_bytes() == second.read_bytes()
    restored = ByteBPETokenizer.load(first)
    assert restored.merges == tokenizer.merges
    assert restored.vocab_size == tokenizer.vocab_size
    assert restored.checksum == tokenizer.checksum
    assert restored.encode("Жизнь и abracadabra") == tokenizer.encode("Жизнь и abracadabra")


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 2},
        {"format_version": True},
        {"vocab_size": 256},
        {"vocab_size": True},
        {"vocab_size": 65537},
        {"vocab_size": 258},
        {"special_tokens": []},
        {"special_tokens": {EOD_TEXT: 0}},
        {"special_tokens": {EOD_TEXT: 256.0}},
        {"merges": {}},
        {"merges": [[1]]},
        {"merges": [[256, 1]], "vocab_size": 258},
        {"merges": [[257, 1]], "vocab_size": 258},
        {"merges": [[1, 2], [1, 2]], "vocab_size": 259},
        {"checksum": "0" * 64},
        {"checksum": ""},
        {"checksum": None},
        {"checksum": "😀" * 64},
        {"unknown": 1},
    ],
)
def test_rejects_malformed_or_tampered_serialization(tmp_path, change):
    path = tmp_path / "bad.json"
    ByteBPETokenizer().save(path)
    payload = json.loads(path.read_text()) | change
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        ByteBPETokenizer.load(path)


@pytest.mark.parametrize("raw", ["{", "[]", "{}", '{"format_version":1,"format_version":1}'])
def test_invalid_json_schema(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    with pytest.raises(ValueError):
        ByteBPETokenizer.load(path)


def test_checksum_definition_is_independently_verified(tmp_path):
    path = tmp_path / "tokenizer.json"
    ByteBPETokenizer.train(["abc abc"], 260).save(path)
    payload = json.loads(path.read_text())
    checksum = payload.pop("checksum")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert checksum == hashlib.sha256(canonical.encode("ascii")).hexdigest()


def test_atomic_save_failure_keeps_existing_file(tmp_path, monkeypatch):
    import llm_core.tokenizer as module

    path = tmp_path / "tokenizer.json"
    original = ByteBPETokenizer()
    original.save(path)
    previous = path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        ByteBPETokenizer.train(["abc"], 260).save(path)
    assert path.read_bytes() == previous
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tokenizer.json"]


def test_encode_matches_independent_rank_reference():
    rng = random.Random(123)
    tokenizer = ByteBPETokenizer.train(["".join(rng.choices("abcde ", k=1000))], 300)
    # Independent ordered-rule implementation: apply ranks once in learning order.
    for _ in range(50):
        text = "".join(rng.choices("abcde ", k=100))
        expected = list(text.encode())
        for rank, pair in enumerate(tokenizer.merges):
            output = []
            index = 0
            while index < len(expected):
                if expected[index : index + 2] == list(pair):
                    output.append(257 + rank)
                    index += 2
                else:
                    output.append(expected[index])
                    index += 1
            expected = output
        assert tokenizer.encode(text) == expected
