# Phase 0–2 session report — 2026-11-26

## Outcome and scope

The local project foundation and Phase 2 tokenizer are implemented and verified.
Phase 0's remote environment audit is complete; the owner's actual Ubuntu machine
was not accessible. Phase 1's GitHub creation, push and hosted CI remain blocked by
authentication/capability limitations. Phase 3 has not started. No v0.1.0 release
was published. The development package version is 0.1.0.dev0.

The project was created at `~/Projects/tinygpt` in the remote environment. The
delivery archive contains the source and a Git bundle preserving commit history.
It excludes environments, external data, runtime tokenizers, caches and build output.

## Audit

Debian 13.7 x86-64 remote container; AMD EPYC virtual CPU with 9 exposed logical CPUs;
physical host topology unverified; AVX2/FMA/AVX512F available. RAM 9.7 GiB,
initial available 9.2 GiB, no swap; workspace disk initially 19 GiB free, home tmpfs
4.9 GiB. Python 3.12.14, Git 2.56.1, gh 2.46.0 (not signed in), uv 0.13.9.
Installed project environment: torch 2.15.0+cpu, NumPy 2.5.5, about 900 MiB on disk.
torch reports no CUDA build or available CUDA device. See environment.md for budgets.

## Implemented architecture and features

- `config.py`: immutable dataclass, versioned strict JSON, dimensions/device/precision
  validation, analytical counts for three presets.
- `tokenizer.py`: independently written 256-byte initial vocabulary, EOD 256,
  merge IDs 257 onward, deterministic frequency/lexicographic training, isolated
  documents, ranked non-overlapping encoding, exact bytes, explicit UTF-8 policies,
  strict checksummed v1 JSON and atomic saves.
- `cli.py`: model-info and tokenizer train/encode/decode. Repeated training input
  paths represent distinct documents. Core modules do not import the CLI or torch.
- Packaging: Python 3.12, uv lock, isolated environment, official CPU torch index,
  pytest, Ruff, Makefile, MIT license, push/PR CPU CI workflow.
- English architecture/specification, dataset provenance, continuation instructions,
  synthetic fixture, usage example and bounded tokenizer measurements.

The requested vocabulary is a ceiling, not a promise to fabricate merges. The future
model config must be adapted to the actual tokenizer vocabulary. Analytical model
counts match 136,960 / 875,264 / 5,066,752. Actual tensor counts await Phase 4.

## Commands and verification

Environment inspection used `pwd`, `/etc/os-release`, `/proc/cpuinfo`, `lscpu`,
`free -h`, `df -h`, Python/Git/gh/uv version checks, `gh auth status`, and a torch
CPU tensor smoke check. No credentials were printed or global packages installed.
`lscpu` was unavailable due to missing sysfs topology; Python and /proc were used.

Implementation and acceptance commands:

```bash
git init -b main
uv sync --python 3.12
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=tinygpt --cov-report=term-missing
make check
uv build --out-dir artifacts/dist
uv run --locked python examples/tokenizer_roundtrip.py
uv run --locked python benchmarks/tokenizer.py
```

The command line tokenizer workflow in README was additionally checked with a
fixture-to-JSON-to-bytes round trip and `cmp`. The built wheel was installed into
a separate temporary environment without dependencies to check packaged CLI entry
points; the full project environment was verified separately with CPU torch.

119 tests pass. Ruff check and format check pass. Coverage including branches is
99% overall and 99% for tokenizer, 100% for CLI and config. This does not imply
exhaustive correctness; the future data/model/training modules are not present.

## Measured tokenizer performance

Three repetitions; Python 3.12.14; one original synthetic ASCII document per size;
seed 2026; requested and actual vocabulary 512; source revision 972720d.

| Input | Training median | Encoding median | Decoding median |
| --- | ---: | ---: | ---: |
| 16 KiB | 0.170876 s | 0.146218 s | 0.000223 s |
| 64 KiB | 0.753859 s | 0.638547 s | 0.001134 s |

Peak process RSS across that entire tokenizer-only process: 14,976 KiB (14.625 MiB).
These are remote measurements on repetitive synthetic text. They do not predict
real-corpus timing or model performance. The initial algorithm is O(M*N), so measure
on the selected corpus before considering incremental pair-count optimization.
Raw repetitions, corpus and tokenizer checksums, source hash and revision are in
`benchmarks/tokenizer-results.json`.

## Commits and remote verification

- `712ef3c13a24b6a04eb286ae89ae91d34f799024`: foundation, verified with 30 tests.
- `972720dcbc29e2234c621816e5e4d187d697b61f`: tokenizer, verified with 119 tests.
- A subsequent documentation commit records results and handoff state; use `git log`
  for its hash, since a commit cannot include its own hash.

Intended remote: `puchkovs/tinygpt`. No repository URL is claimed as a created result.
Repository lookup returned 404, which can mean absent or inaccessible. The connected
account matched the expected owner, but that connector has no create-repository
capability, gh has no login, and the browser creation page redirects to sign-in.
Push verification: not performed. GitHub Actions status: not run, not verified.

## Publication after authentication

From the restored repository, sign into gh, verify the account is `puchkovs`, and
inspect whether the remote exists. Do not overwrite or merge an unrelated repository.
If the repository is confirmed absent and available, these publish the authorized
public project (not a release):

```bash
gh auth login
gh api user --jq .login
gh repo view puchkovs/tinygpt
# Only after confirming the repository does not already exist:
gh repo create puchkovs/tinygpt --public --source . --remote origin \
  --description "A lightweight GPT-style language model built from scratch with PyTorch, featuring custom BPE tokenization, reproducible training, evaluation, and CPU-friendly inference." \
  --push
gh repo edit puchkovs/tinygpt --default-branch main \
  --add-topic artificial-intelligence,machine-learning,deep-learning,llm,transformer,pytorch,gpt,tokenizer,nlp,python
git ls-remote origin refs/heads/main
gh run list --repo puchkovs/tinygpt
```

The specified repository description describes the project target. The README
explicitly distinguishes implemented features from future training/evaluation.
Watch the resulting CI run and inspect any failure before recording a successful
remote verification. Do not tag or release v0.1.0 at this stage.

## Readiness for Phase 3

The tested tokenizer is ready for integration after a new phase authorization.
Remaining work: audit the actual local Ubuntu machine, resolve publication, acquire
and checksum the corpus separately, verify edition terms before redistribution,
implement reproducible train/validation/test splits and train-only tokenizer fit,
token memmaps/windows/batches, duplicate diagnostics and leakage tests. Subsequent
model, training, inference, evaluation and release phases remain unimplemented.

## Files delivered

`git ls-files` is the authoritative inventory. It includes package/build metadata,
uv.lock, MIT license, Makefile, CI, AGENTS.md, README, changelog; three model presets;
the package's init/main/config/CLI/tokenizer modules; three test modules and an
original fixture; tokenizer example and timing script/raw results; technical spec,
architecture, dataset, environment, roadmap, verification and this report.
