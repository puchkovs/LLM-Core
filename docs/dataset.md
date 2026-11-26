# Literary corpus provenance and acquisition

## Selected source

*Alice's Adventures in Wonderland*, Lewis Carroll (1832–1898), originally published
1865. Dataset edition: Millennium Fulcrum Edition 3.0, Project Gutenberg eBook 11;
the acquired file identifies its last update as 2016-10-06. English original, not a
modern translation. Credits and the full source license remain in the original.

Catalog: https://www.gutenberg.org/ebooks/11

Conditions: https://www.gutenberg.org/policy/permission.html and
https://www.gutenberg.org/policy/license.html

The catalog identifies the work as public domain in the USA. That finding is
jurisdiction-specific, not a worldwide legal warranty. PG distinguishes underlying
public-domain text from its trademark/license and permits source credit. The old
English literary work by an author who died in 1898 is used here; no modern
translation, annotations or images are included. Software MIT licensing does not
license third-party text. No PG endorsement is claimed.

The direct PG text endpoints returned HTTP 503 during acquisition. We used the
GITenberg mirror's exact Git blob, checked against its Git SHA and raw SHA-256;
no external project implementation was copied. Immutable acquisition endpoint:

https://api.github.com/repos/GITenberg/Alice-s-Adventures-in-Wonderland_11/git/blobs/0f25e9af379233267a09623e0c650472f9e463ea

Git blob SHA: `0f25e9af379233267a09623e0c650472f9e463ea`.
Acquired 2026-11-26 UTC. Complete machine-readable facts: [corpus-provenance.json](corpus-provenance.json).

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| Original source including license | 173,595 | 49a0b2726606e1290ac03a63978fa1dd1bd38a8d805704d98265f393533ea094 |
| Literary training input | 150,404 | 8848bba43e5c75c5a2b1e248b51edab248878cca60d916b6685a57f491ac86d3 |

Acquisition decodes UTF-8, removes PG start/end wrapper and closing service
attribution, changes CRLF/CR to LF, trims outer whitespace and appends one LF.
Internal wording, case, spacing and Unicode remain unchanged. The original file,
full attached license and a separate license copy are retained with runtime artifacts.
This free noncommercial delivery retains those conditions; it does not relicense
PG branding or literary content as MIT. Corpus files are absent from source Git.

The catalog and permission/license policy were rechecked on 2026-11-26. Source
credit here is an acknowledgement, not product branding. The free delivery keeps
the complete original, attached full license and a prominent notice beside the
extracted/prepared artifacts; downstream redistribution must retain applicable
conditions. No rights are inferred from the mirror's software license. The original
English work was published in 1865 and its author died in 1898; the ordinary UK
literary term is life plus 70 years ([official guidance](https://www.gov.uk/copyright/how-long-copyright-lasts)).
That supports expiry of the underlying literary copyright in the author's home
jurisdiction; it is not a worldwide claim about every edition or added material.

## Reproduction

```bash
uv run --locked python examples/acquire_alice.py --output runs/natural/corpus
uv run --locked python examples/natural_experiment.py \
  --corpus runs/natural/corpus --output runs/natural/experiment --steps 448
```

Use new directories. The acquisition script refuses changed content rather than
silently accepting a newer edition. If the endpoint is unavailable or rate-limited,
use the exact source delivered with this candidate:

```bash
uv run python examples/acquire_alice.py \
  --input artifacts/corpora/alice/original-with-license.txt --output runs/natural/corpus
```

The original source is credited above. The mirror is a transport source; its
repository software license is not used to infer literary-text permissions.

Equivalent preparation command:

```bash
uv run llm-core prepare-data --input runs/natural/corpus/alice.txt \
  --output runs/natural/experiment/prepared --vocab-size 512 \
  --split-mode characters --context-length 128 --seed 42
```

The experiment runner performs preparation itself; do not pre-create its output.
To use this command manually, create only the parent directory first. Preparation
performs no further normalization. The single source is split by character offsets
90/5/5 before BPE fitting; each split fragment receives EOD. Training tokenizer
vocabulary is exactly 512. The runner repeats preparation in a separate directory
and verifies identical manifest identity, without fitting on held-out text.

| Split | Tokens including EOD | Scored target tokens |
| --- | ---: | ---: |
| Train | 61,266 | 61,265 available transitions |
| Validation | 3,433 | 3,432 |
| Test | 3,496 | 3,495 |

Byte/character/token split boundaries, identities and exact-match duplicate probe
results are in natural-results.json. No window crosses a split/document boundary.
Adjacent passages from a single book are not independent books; the duplicate
probe is limited and cannot prove absence of all repeated phrases or semantic
leakage. No test metric was used to choose settings or checkpoints.
