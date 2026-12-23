# Prepare inputs

Use the [export environment](models.md) from the repository root.

## Receiver records

Generate [reference clips](quality.md), then build the 32 one-second inputs for each condition. The script extracts seconds 4 to 5 after resampling. The two receivers share the neural records.

```sh
python benchmarks/inputs/prepare_surface.py --clips ../private/references --assets ../assets --hil-onnx-dir ../hilcodec/onnx
```

## Decoder calls

Supply 36 audio files in WAV, FLAC or Ogg format. The script resamples along the time axis and uses the same shuffled segment sequence for each audio encoder. HILCodec uses synthetic indices.

```sh
python benchmarks/inputs/prepare_runtime.py --corpus ../wav-corpus --assets ../assets
```

See the [bank sizes](../configs/models/runtime_banks.csv) and [cycle lengths](../configs/runtime/points.csv).
