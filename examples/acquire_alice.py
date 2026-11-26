"""Acquire a hash-pinned public-domain literary text; never fetch during tests/CI."""

import argparse
import base64
import hashlib
import json
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

BLOB_SHA = "0f25e9af379233267a09623e0c650472f9e463ea"
RAW_SHA256 = "49a0b2726606e1290ac03a63978fa1dd1bd38a8d805704d98265f393533ea094"
SOURCE_URL = (
    "https://api.github.com/repos/GITenberg/Alice-s-Adventures-in-Wonderland_11/"
    f"git/blobs/{BLOB_SHA}"
)


def extract(raw: bytes) -> bytes:
    """Only strip the PG wrapper, normalize CRLF/CR to LF, trim outer blank space."""
    text = raw.decode("utf-8-sig")
    start = re.search(
        r"^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK .*?\*\*\*\r?$", text, re.MULTILINE
    )
    end = re.search(
        r"^\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK .*?\*\*\*\r?$", text, re.MULTILINE
    )
    if not start or not end or end.start() <= start.end():
        raise ValueError("expected unique ordered Project Gutenberg wrapper markers")
    body = text[start.end() : end.start()].replace("\r\n", "\n").replace("\r", "\n").strip()
    body = re.sub(r"\nEnd of Project Gutenberg[^\n]*\s*$", "", body).rstrip()
    if not body or "Project Gutenberg" in body:
        raise ValueError("empty corpus or unexpected wrapper reference inside body")
    return (body + "\n").encode("utf-8")


def acquire(output: Path, source: Path | None = None) -> dict:
    if output.exists():
        raise ValueError("output exists; choose a fresh corpus directory")
    if source:
        raw = source.read_bytes()
    else:
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "LLM-Core-corpus/0.1"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read(1_000_001))
        if payload.get("encoding") != "base64" or payload.get("sha") != BLOB_SHA:
            raise ValueError("source response is not the pinned Git blob")
        raw = base64.b64decode(payload["content"], validate=False)
    if hashlib.sha256(raw).hexdigest() != RAW_SHA256:
        raise ValueError("raw corpus checksum mismatch; do not substitute a newer edition")
    body = extract(raw)
    output.mkdir(parents=True)
    (output / "original-with-license.txt").write_bytes(raw)
    (output / "alice.txt").write_bytes(body)
    footer = raw.decode("utf-8").split("*** START: FULL LICENSE ***", 1)[1]
    (output / "PROJECT-GUTENBERG-LICENSE.txt").write_text(
        "*** START: FULL LICENSE ***" + footer, encoding="utf-8"
    )
    result = {
        "title": "Alice's Adventures in Wonderland",
        "author": "Lewis Carroll (1832–1898)",
        "original_publication_year": 1865,
        "edition": "Millennium Fulcrum Edition 3.0; PG file updated 2016-10-06",
        "catalog_url": "https://www.gutenberg.org/ebooks/11",
        "acquisition_url": SOURCE_URL,
        "mirror": "GITenberg; original file retains full Project Gutenberg license",
        "git_blob_sha": BLOB_SHA,
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "copyright_status": "Public domain in the USA per Project Gutenberg eBook 11",
        "usage_conditions_url": "https://www.gutenberg.org/policy/permission.html",
        "redistribution": (
            "Free noncommercial source delivery retains unmodified original and full PG "
            "license; no PG endorsement. Underlying old literary text is not MIT "
            "software. "
        ),
        "jurisdiction_note": (
            "PG determination is US-specific; this is the original English work by an "
            "author who died in 1898, not a modern translation. No worldwide legal "
            "guarantee is claimed. "
        ),
        "raw_sha256": RAW_SHA256,
        "raw_bytes": len(raw),
        "normalized_sha256": hashlib.sha256(body).hexdigest(),
        "normalized_bytes": len(body),
        "documents": 1,
        "normalization": (
            "UTF-8; PG wrapper removed; CRLF/CR to LF; outer whitespace stripped; one "
            "final LF; internal wording/case/Unicode unchanged; closing PG attribution "
            "removed from training body "
        ),
    }
    (output / "provenance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="optional locally cached exact pinned source")
    args = parser.parse_args()
    print(json.dumps(acquire(args.output, args.input), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
