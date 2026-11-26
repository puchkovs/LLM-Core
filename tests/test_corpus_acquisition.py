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
