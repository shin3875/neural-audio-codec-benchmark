# Android receiver

Use an arm64 Galaxy S25 with USB debugging. Prepare [models](models.md) and [inputs](inputs.md) in `../assets`. Install FFmpeg with libopus, JDK 17, Gradle 9.2.1, Android SDK 36 and platform-tools.

## Build and install

```sh
python benchmarks/android/convert.py --assets ../assets
python benchmarks/android/run.py prepare
gradle -p benchmarks/android :app:assembleCpuDebug :app:assembleQnnDebug
adb install -r -g benchmarks/android/app/build/outputs/apk/cpu/debug/app-cpu-debug.apk
adb install -r -g benchmarks/android/app/build/outputs/apk/qnn/debug/app-qnn-debug.apk
```

## Run

Use each [session](../configs/android/schedule.csv) with a fresh batch directory. The sequence is `P_music_anchor`, `P_speech_anchor`, `P_music_fixed`, `P_speech_fixed`.

Check the outputs over USB. Wait for **Check complete** before pulling.

```sh
python benchmarks/android/run.py probe ../work/check_music P_music_anchor
python benchmarks/android/run.py pull ../work/check_music
python benchmarks/android/report.py ../work/check_music
```

Enable airplane mode, turn off Wi-Fi and Bluetooth, then stage the measurement.

```sh
python benchmarks/android/run.py measure ../work/music_anchor P_music_anchor
```

Disconnect power, wait 15 minutes and tap **Start measurement**. Reconnect USB after completion or the 15% battery alert.

```sh
python benchmarks/android/run.py pull ../work/music_anchor
python benchmarks/android/report.py ../work/music_anchor
```

To resume, recharge and run `measure` with a new directory and `--from-block` followed by the reported block number. Include each batch directory in the report.

```sh
python benchmarks/android/report.py ../work/music_anchor ../work/speech_anchor ../work/music_fixed ../work/speech_fixed --out ../phone_results
python analyze.py --phone ../phone_results/phone.csv --out ../results_phone
```
