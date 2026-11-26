# TinyGPT

An independent, CPU-first educational GPT-style language model project using Python
and PyTorch. Development is in progress; no trained language model is available yet.

## Development installation

Target: Ubuntu Linux x86-64, Python 3.12, uv. Run `uv sync --locked` from this
directory. uv installs PyTorch from the official CPU wheel index; CUDA packages
are not needed. Use uv rather than plain pip to honor this index configuration.

```bash
uv run --locked tinygpt --help
uv run --locked tinygpt model-info --config configs/micro.json
make check
```

Model counts are analytical until Phase 4 implements and checks the actual model.

| Preset | Vocabulary | Context | Width | Layers | Heads | Batch | Expected parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro | 512 | 64 | 64 | 2 | 4 | 16 | 136,960 |
| Tiny | 512 | 128 | 128 | 4 | 4 | 8 | 875,264 |
| Small | 1024 | 256 | 256 | 6 | 8 | 2 | 5,066,752 |

See [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and
[technical specification](docs/technical-spec.md). No PyPI publication is planned
for this MVP. The project name is not a claim of unique naming across the ecosystem.

## License

MIT. Dataset licensing is separate; no external corpus or model weights are bundled.
