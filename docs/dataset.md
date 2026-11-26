# Dataset acquisition and provenance

Planned initial corpus: Tiny Shakespeare, file `data/tinyshakespeare/input.txt` in
[the source repository](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).
The source file page was verified on 2026-11-26; it reports approximately 1.06 MB.
The source repository's current commit was resolved to
`6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e` on that date.

Acquire separately before a real-corpus experiment (not executed in this session):

```bash
mkdir -p data
curl --fail --location \
  https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt \
  --output data/corpus.txt
sha256sum data/corpus.txt
```

Verify this path at the pinned commit before use. Record the downloaded file's actual
hash, byte size, source URL and acquisition configuration in prepared metadata.
There is no claimed dataset checksum yet because the corpus has not been downloaded.
Do not silently substitute Gutenberg's complete works: that is a different corpus.

Shakespeare's original works and a particular digital edition's distribution terms
are separate issues. Dataset-specific redistribution rights have not been established
here; the repository software license is not a blanket dataset license. No corpus,
external excerpts or derived model weights are bundled. Review source/edition terms
before redistribution. Tests and timing inputs are original synthetic text.

The implemented pipeline uses no normalization, deterministic 90/5/5 targets,
UTF-8-safe boundaries, train-only BPE and duplicate probes. Whole documents are used
when practical. Do not infer split independence solely from offsets; inspect reported
repeated passages. See [data-pipeline.md](data-pipeline.md) for exact contracts.
