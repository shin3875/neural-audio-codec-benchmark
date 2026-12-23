"""Score full-length FP32 reconstructions with ViSQOL."""
import argparse
import csv
import math
import statistics
import subprocess
import wave
from pathlib import Path


def stage(ffmpeg, src, dst, hz):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-n", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(hz), str(dst)], check=True)
    with wave.open(str(dst), "rb") as pcm:
        if (pcm.getframerate(), pcm.getnchannels(), pcm.getsampwidth()) != (hz, 1, 2):
            raise ValueError(f"Expected signed 16-bit mono PCM at {hz} Hz")
        return pcm.getnframes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references-root", type=Path, required=True)
    p.add_argument("--instances-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--mode", choices=("speech", "audio"), required=True)
    p.add_argument("--ffmpeg-bin", default="ffmpeg")
    scoring = p.add_mutually_exclusive_group(required=True)
    scoring.add_argument("--stage-only", action="store_true")
    scoring.add_argument("--visqol-bin", type=Path)
    args = p.parse_args()
    hz = 48000 if args.mode == "audio" else 16000
    ref = {}
    for path in args.references_root.rglob("*.wav"):
        if path.name in ref:
            p.error(f"Duplicate reference basename: {path.name}")
        ref[path.name] = path
    inputs = sorted(folder for folder in args.instances_root.glob("*/fp32") if folder.is_dir())
    if not inputs or not ref:
        p.error("Expected reference WAVs and <instance>/fp32/*.wav")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    summary = []
    for folder in inputs:
        name = folder.parent.name
        target = root / name / "fp32"
        files = sorted(folder.glob("*.wav"))
        if not files or {f.name for f in files} != set(ref):
            raise ValueError(f"{name}: expected one FP32 reconstruction per reference")
        pairs = []
        for f in files:
            original = target / "staging" / "reference" / f.name
            decoded = target / "staging" / "degraded" / f.name
            n = stage(args.ffmpeg_bin, ref[f.name], original, hz)
            m = stage(args.ffmpeg_bin, f, decoded, hz)
            if n != hz * 10 or m < n:
                raise ValueError(f"{name}: expected 10 seconds and a complete reconstruction, got {n} and {m} samples")
            pairs.append((original, decoded))
        table = target / "pairs.csv"
        with table.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(("reference", "degraded"))
            writer.writerows(pairs)
        if args.stage_only:
            print(f"{name}: staged {len(pairs)} pairs at {hz} Hz")
            continue
        result = target / "results_raw.csv"
        command = [str(args.visqol_bin.resolve()), "--batch_input_csv", str(table), "--results_csv", str(result)]
        if args.mode == "speech":
            command.append("--use_speech_mode")
        subprocess.run(command, check=True)
        with result.open(encoding="utf-8-sig", newline="") as fp:
            scores = list(csv.DictReader(fp))
        expected = {(str(a), str(b)) for a, b in pairs}
        actual = {(row["reference"],row["degraded"]) for row in scores}
        if len(scores) != len(pairs) or actual != expected:
            raise ValueError(f"{name}: returned pairs differ from request")
        values = [float(row["moslqo"]) for row in scores]
        if not all(math.isfinite(x) and 1 <= x <= 5 for x in values):
            raise ValueError(f"{name}: invalid MOS-LQO")
        summary.append((name, "fp32", len(values), statistics.mean(values)))
    if summary:
        with (root / "instance_summary.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(("instance", "precision", "n", "mean"))
            writer.writerows(summary)


if __name__ == "__main__":
    main()
