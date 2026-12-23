# ViSQOL

Use the [export environment](models.md) and VCTK and MUSDB18-HQ datasets.

## Prepare reference clips

```sh
python benchmarks/quality/prepare_visqol_inputs.py speech-vctk --vctk-root ../datasets/VCTK-Corpus-0.92 --outdir ../private/references/speech
python benchmarks/quality/prepare_visqol_inputs.py music-musdb --musdb-root ../datasets/musdb18hq --outdir ../private/references/music
```

The [speech](../configs/quality/speech_starts.csv) and [music](../configs/quality/music_starts.csv) selections produce ten-second mono clips.

## Score reconstructions

Install FFmpeg. Place decoded WAV files in `../private/reconstructed/<domain>/<instance_key>/fp32/` with the reference filenames. Set the path to the ViSQOL executable.

```sh
python benchmarks/quality/run_visqol_instances.py --mode speech --references-root ../private/references/speech --instances-root ../private/reconstructed/speech --output-root ../scores-speech --visqol-bin ../visqol/visqol.exe
python benchmarks/quality/run_visqol_instances.py --mode audio --references-root ../private/references/music --instances-root ../private/reconstructed/music --output-root ../scores-music --visqol-bin ../visqol/visqol.exe
```
