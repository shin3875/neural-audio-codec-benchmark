# Export decoder models

Use Windows CMD from the repository root. Place the official [HILCodec](https://github.com/aask1357/hilcodec) ONNX files and initial caches in `../hilcodec/onnx`. Other codecs use the [checkpoint files](../configs/models/checkpoints.csv) from Hugging Face.

```bat
py -3.11 -m venv ..\codec-export
call ..\codec-export\Scripts\activate.bat
python -m pip install -r configs\models\requirements.txt
set "OMP_NUM_THREADS=4"
python benchmarks/models/export_all.py --assets ../assets --hil-onnx-dir ../hilcodec/onnx --scope surface
```

Choose `surface` for the Surface and Android receivers, `all` for all decoder calls or `smoke` for a short export. Append `--dry-run` to list the [models](../configs/models/decoders.csv).
