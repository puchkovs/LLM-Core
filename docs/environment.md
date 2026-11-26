# Environment audit — 2026-11-26

This audit describes an ephemeral remote development container, not the owner's
Ubuntu computer. Local Ubuntu hardware, disk and authentication remain unverified.
No unrelated projects or system settings were changed.

| Item | Observed |
| --- | --- |
| OS | Debian GNU/Linux 13.7, x86-64 |
| CPU | AMD EPYC virtual CPU, 9 logical CPUs exposed |
| Physical cores | Host topology not verifiable; /proc advertises 9 cores |
| Instructions | SSE4.2, AVX, AVX2, AVX512F, FMA exposed |
| RAM | 9.7 GiB total, 9.2 GiB initially available |
| Swap | None |
| Workspace disk | 19 GiB available before installation |
| Home filesystem | tmpfs, 4.9 GiB initially available |
| Python | 3.12.14 |
| Git | 2.56.1 |
| gh | 2.46.0, no authenticated hosts |
| uv | 0.13.9 |
| Initial torch | Not installed in the selected Python |
| Installed torch | 2.15.0+cpu; torch.version.cuda is None |
| Installed NumPy | 2.5.5 |
| GPU | No NVIDIA device exposed; torch.cuda.is_available() is False |
| Isolated environment | Project .venv, approximately 900 MiB |
| GitHub connector | Expected account verified; target lookup returned 404 |
| GitHub creation | Connector lacks repository-creation API; browser requires sign-in |

`lscpu` cannot read this container's missing sysfs CPU topology. /proc/cpuinfo and
Python os.cpu_count were used; no host core count is claimed. Credential values
were never printed or included in the project.

## Budgets and acceptance

Reserve at least 2 GiB for environment plus dependency cache, and 1 GiB for future
small corpora/checkpoints. Recheck actual disk before dataset/training work. Start
with at most 4 torch threads; benchmark before selecting a final count.

Analytical FP32 parameters + gradients + AdamW moments cost approximately 16P bytes:
Micro 2.09 MiB, Tiny 13.36 MiB, Small 77.31 MiB. These exclude activations, optimizer
temporaries, interpreter and torch overhead and are NOT measured peak RSS values.
Actual model memory and throughput will be measured before Tiny training. No Small
training is authorized automatically.

Package naming: the PyPI JSON endpoint for tinygpt returned 404 on this date; that is
not a reserved name or a guarantee of future availability. Other projects use the
TinyGPT name. No package publication or claim of unique branding is made.
