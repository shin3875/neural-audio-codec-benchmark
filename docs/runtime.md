# Decoder calls

Use the [Surface environment](surface.md), [models](models.md) exported with `--scope all` and [code banks](inputs.md) in `../assets`. Run from the repository root with AC power and LibreHardwareMonitor access.

```sh
python benchmarks/surface/runtime/suite.py plan
python benchmarks/surface/runtime/suite.py smoke
python benchmarks/surface/runtime/suite.py measure --out ../decoder_runs
```

Each repetition runs the [operating points](../configs/runtime/points.csv) in CSV order. Each path starts its warm-up, timing probe and measured load at slot zero. The cycle lengths come from `ov_cycle` and `ort_cycle`.

Use the new run table in the analysis.

```sh
python analyze.py --runs ../decoder_runs/runs.csv --out ../results_runtime
```
