# Audio Codec Benchmarks

**Measurement-Based Bitrate–Energy–Quality Analysis of Neural Audio Codec Decoders on Laptop and Phone Platforms**

[Preprint on arXiv](https://arxiv.org/abs/2609.34524)

## Contents

- `benchmarks/` — Model export, input preparation, Windows and Android benchmarks, and ViSQOL evaluation
- `configs/` — Model settings, operating points, and measurement schedules
- `energy/`, `quality/`, `runtime/` — Processed measurements and analysis
- `diagnostics/`, `setup/` — Execution diagnostics and experimental settings
- `docs/` — Setup and run instructions

## Benchmark

Prepare [models](docs/models.md) and [inputs](docs/inputs.md). Choose a benchmark.

- [Surface receiver](docs/surface.md)
- [Android receiver](docs/android.md)
- [Decoder calls](docs/runtime.md)
- [ViSQOL](docs/quality.md)

## Analyze

Run from the repository root with Python 3.10+ and fresh output directories.

```sh
python analyze.py --out ../results
```

## Plot

```sh
python -m pip install matplotlib==3.10.8
python plot_results.py --results ../results --out ../plots
```
