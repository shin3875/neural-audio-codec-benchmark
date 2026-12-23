"""Prepare one-second code banks for decoder-call benchmarks."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from prepare_surface import encoder

CONFIG = Path(__file__).resolve().parents[2] / "configs"


def segments(corpus, count, seed):
    """Use the same initial segment sequence for each bank."""
    files = sorted(p for p in corpus.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".ogg"})
    if len(files) < 36:
        raise ValueError("Supply a corpus with at least 36 audio files")
    rng = np.random.default_rng(seed)
    pool = []
    for path in files[:36]:
        span = sf.info(path).duration - 1
        pool.extend((path, rng.random() * span if span > 0 else 0.) for _ in range(8))
    np.random.default_rng(seed).shuffle(pool)
    return pool[:count]


def waveform(path, codec, hz):
    audio, sr = sf.read(path, dtype="float32")
    audio = resample_poly(audio, hz, sr, axis=0)
    if audio.ndim == 2:
        audio = audio.T[:2] if codec == "encodec" and hz == 48000 else audio.mean(axis=1)
    return audio / max(1.0, float(np.abs(audio).max()))


def dac_encoder(hz):
    from transformers import AutoProcessor, DacModel
    name = f"descript/dac_{hz // 1000}khz"
    processor = AutoProcessor.from_pretrained(name)
    model = DacModel.from_pretrained(name).eval()

    def encode(pcm):
        inputs = processor(raw_audio=pcm, sampling_rate=hz, return_tensors="pt")
        return model.encode(inputs["input_values"]).audio_codes[0].numpy(), None
    return encode


@torch.no_grad()
def build(row, hz, corpus):
    codec = row["codec"]
    count, books, frames, seed = (int(row[k]) for k in ("inputs", "codebooks", "frames", "seed"))
    shape = count, books, frames
    if codec == "hilcodec":
        return {"audio_codes": np.random.default_rng(seed).integers(1024, size=shape, dtype=np.int64)}
    bank = {}
    if codec == "dac":
        encode = dac_encoder(hz)
    else:
        prefix = "SN" if codec == "snac" else "EC"
        encode = encoder(f"{prefix}{hz // 1000}", None)
    if codec == "encodec":
        bank["audio_scales"] = np.empty((count, 1), np.float32)

    @lru_cache(maxsize=36)
    def load(path):
        return waveform(path, codec, hz)

    codes = np.zeros(shape, dtype=np.int64)
    for i, (path, start) in enumerate(segments(corpus, count, seed)):
        pos = round(start * hz)
        pcm = load(path)[..., pos:pos+hz]
        if pcm.shape[-1] < hz:
            pcm = np.pad(pcm, [(0, 0)] * (pcm.ndim - 1) + [(0, hz - pcm.shape[-1])])
        values, scale = encode(pcm)
        codes[i, :, :values.shape[-1]] = values[:, :frames]
        if scale is not None:
            bank["audio_scales"][i] = scale
    bank["audio_codes"] = codes
    return bank


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, required=True)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--family", choices=("dac", "encodec", "hilcodec", "snac"))
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    with (CONFIG / "runtime/points.csv").open(encoding="utf8") as f:
        rates = {r["npz"]: int(r["sample_rate_hz"]) for r in csv.DictReader(f)}
    with (CONFIG / "models/runtime_banks.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if args.family and row["codec"] != args.family:
                continue
            target = args.assets / "codes" / row["codec"] / row["file"]
            hz = rates[target.name]
            print(target, flush=True)
            if not args.dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                bank = build(row, hz, args.corpus)
                with target.open("xb") as out:
                    np.savez_compressed(out, **bank)


if __name__ == "__main__":
    main()
