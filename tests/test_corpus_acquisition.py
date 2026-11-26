"""Original miniature wrapper fixtures; no external text or network requests."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "acquire_alice", Path(__file__).resolve().parents[1] / "examples/acquire_alice.py"
)
CORPUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORPUS)


def test_wrapper_extraction_preserves_unicode_and_internal_space():
    raw = (
        "Header\r\n*** START OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\n\r\n"
        "A quiet robot.  Café.\r\nSecond line.\r\n\r\n"
        "*** END OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\nLicense"
    )
    assert CORPUS.extract(raw.encode()) == "A quiet robot.  Café.\nSecond line.\n".encode()


@pytest.mark.parametrize("raw", [b"", b"no markers", b"\xff"])
def test_malformed_wrapper(raw):
    with pytest.raises((ValueError, UnicodeError)):
        CORPUS.extract(raw)


def test_checksum_failure_creates_no_artifact(tmp_path):
    source = tmp_path / "bad.txt"
    source.write_bytes(b"original synthetic fixture")
    with pytest.raises(ValueError, match="checksum"):
        CORPUS.acquire(tmp_path / "result", source)
    assert not (tmp_path / "result").exists()


def test_acquisition_retains_original_license_and_provenance(tmp_path, monkeypatch):
    import hashlib
    import json

    raw = (
        b"Fixture header\r\n*** START OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\n"
        b"A robot reads.\r\nEnd of Project Gutenberg fixture\r\n"
        b"*** END OF THIS PROJECT GUTENBERG EBOOK FIXTURE ***\r\n"
        b"*** START: FULL LICENSE ***\r\nOriginal synthetic license notice.\r\n"
    )
    monkeypatch.setattr(CORPUS, "RAW_SHA256", hashlib.sha256(raw).hexdigest())
    source = tmp_path / "original.txt"
    source.write_bytes(raw)
    output = tmp_path / "corpus"
    result = CORPUS.acquire(output, source)
    assert (output / "original-with-license.txt").read_bytes() == raw
    assert (output / "alice.txt").read_bytes() == b"A robot reads.\n"
    assert (
        "Original synthetic license notice."
        in (output / "PROJECT-GUTENBERG-LICENSE.txt").read_text()
    )
    assert json.loads((output / "provenance.json").read_text()) == result
    assert result["normalized_sha256"] == hashlib.sha256(b"A robot reads.\n").hexdigest()
    with pytest.raises(ValueError, match="exists"):
        CORPUS.acquire(output, source)
