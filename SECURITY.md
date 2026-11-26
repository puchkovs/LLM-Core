# Security boundaries

LLM Core is experimental local CPU software. It is not a hosted service, security
sandbox or validated assistant. No security support SLA or comprehensive audit is
claimed. Version 0.1.0 is prepared as a release candidate, not publicly released.

Only load checkpoints from sources you trust. Loading uses CPU placement and
`weights_only=True`, validates schema/configuration/tensors and never enables
unsafe pickle fallback. These checks reduce particular risks; they do not prevent
all denial-of-service or parser/library vulnerabilities. Untrusted weights, source
text, metadata, configuration and very large inputs can consume CPU, RAM or disk.
Use bounded inputs and isolated environments. Checksums detect accidental mismatch,
not authenticity unless the expected digest is independently trusted.

Atomic checkpoint replacement protects against partial writes in tested local
failure cases. It is not a promise of power-loss durability on every filesystem.
Exact resume is limited to the supported matching deterministic environment.
Generated text is untrusted and may be incoherent, biased or inappropriate. Do not
execute generated content or treat it as reliable advice.

Do not place credentials or personal/private data in datasets, issues, logs or Git.
For a suspected vulnerability, avoid posting exploit details or secrets publicly.
Use the repository's private vulnerability-reporting channel if the owner enables
it; no enabled private channel is claimed here. Provide affected revision, a minimal
synthetic reproduction and impact without confidential files. Dependency updates
require a reviewed lockfile change and regression verification.
