"""Recreate the ten-second mono ViSQOL references from the published clip selections."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CONFIG = Path(__file__).resolve().parents[2] / "configs/quality"


def selections(domain):
    with (CONFIG / f"{domain}_starts.csv").open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def mono(path, rate, start_s=0, duration_s=None):
    with sf.SoundFile(path) as source:
        source.seek(start_s * source.samplerate)
        frames = -1 if duration_s is None else duration_s * source.samplerate
        audio = source.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        return resample_poly(audio, rate, source.samplerate)


def speech_clips(root):
    for row in selections("speech"):
        speaker = "p" + row["speaker"]
        folder = root / "wav48_silence_trimmed" / speaker
        files = [folder / f"{speaker}_{int(i):03d}_mic1.flac" for i in row["utterances"].split()]
        audio = np.concatenate([mono(file, 16000) for file in files])[:160000]
        audio[-80:] *= np.linspace(1, 0, 80, dtype=np.float32)  # 5 ms tail fade
        yield f"speech_vctk_{speaker}_seg001.wav", audio, 16000


def music_clips(root):
    tracks = sorted((root / "test").glob("*/mixture.wav"), key=lambda p: p.parent.name.lower())
    for track, row in zip(tracks, selections("music"), strict=True):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", track.parent.name.strip()).strip("_")
        for segment, key in enumerate(("first_s", "second_s"), start=1):
            audio = mono(track, 48000, int(row[key]), 10)
            yield f"music_musdb_test_{name}_seg{segment:03d}.wav", audio, 48000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for command, option, clips in (("speech-vctk", "--vctk-root", speech_clips),
                                   ("music-musdb", "--musdb-root", music_clips)):
        sub = commands.add_parser(command)
        sub.add_argument(option, dest="root", type=Path, required=True)
        sub.add_argument("--outdir", type=Path, required=True)
        sub.set_defaults(clips=clips)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["output_filename", "output_sample_rate", "output_duration_sec"])
        for name, audio, rate in args.clips(args.root):
            if len(audio) != 10 * rate:
                raise ValueError(f"Expected ten seconds for {name}")
            sf.write(args.outdir / name, audio, rate, subtype="PCM_16")
            writer.writerow([name, rate, 10])


if __name__ == "__main__":
    main()
