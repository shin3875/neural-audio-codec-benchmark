"""Build receiver inputs from ten-second mono PCM16 references."""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
RECEIVER = ROOT / "benchmarks/surface/receiver"


def select(clips, output):
    """Use one RNG per domain. Slice only after resampling the full clip."""
    rows, audio = [], {}
    for domain, source_hz, rates in [("music", 48000, (48000, 44100)), ("speech", 16000, (24000,))]:
        candidates = sorted((clips/domain).glob("*seg001.wav"), key=lambda p: p.name)
        if len(candidates) < 32:
            raise ValueError(f"Need at least 32 {domain} clips, one *seg001.wav per source")
        print(f"{domain}: {len(candidates)} eligible 10 s clips")
        for slot, index in enumerate(np.random.default_rng(42).permutation(len(candidates))[:32]):
            file = candidates[index]
            sr, samples = wavfile.read(file)
            if sr != source_hz or samples.dtype != np.int16 or samples.shape != (10 * sr,):
                raise ValueError(f"{file}: expected 10 s mono PCM16 at {source_hz} Hz")
            mono = samples.astype(np.float32) / 32768.0
            for hz in rates:
                pcm = resample_poly(mono, hz, sr)[4*hz:5*hz].astype("<f4")
                path = Path(domain) / str(hz) / f"{slot:02d}.wav"
                target = output / "common" / path
                target.parent.mkdir(exist_ok=True, parents=True)
                wavfile.write(target, hz, pcm)
                audio[domain, hz, slot] = pcm
                tag = f"{domain}_{slot:02d}"
                rows.append(dict(domain=domain, slot=slot, clip_id=tag, source_id=tag,
                                 source_hz=sr, start_s=4, end_s=5, target_hz=hz,
                                 wav=path.as_posix(), start_frame=4*sr, end_frame=5*sr))
    with (output/"common/manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return audio


def hil_encoder(directory):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1

    def load(name):
        return ort.InferenceSession(str(directory/f"hil_speech_{name}.onnx"), opt,
                                    providers=["CPUExecutionProvider"])
    enc, levels = load("enc"), [load(f"vq{k}") for k in range(8)]
    with np.load(directory/"hil_speech_cache_enc.npz") as f:
        init = dict(f)

    def encode(pcm):
        state = init.copy()
        books = np.empty((8, 75), dtype=np.int64)
        for t in range(75):
            state["wav_in"] = pcm[None, None, 320*t:320*(t+1)]
            residual, *caches = enc.run(None, state)
            state.update({f"e_in{k}": value for k, value in enumerate(caches)})
            for k, level in enumerate(levels):
                quantized, index = level.run(None, {"x": residual})
                books[k, t] = index.item()
                residual = residual - quantized
        return books, None
    return encode


def encoder(fmt, hil_dir):
    import torch
    if fmt == "HI24":
        return hil_encoder(hil_dir)
    if fmt.startswith("EC"):
        from transformers import EncodecModel
        music = fmt == "EC48"
        key = "48khz" if music else "24khz"
        model = EncodecModel.from_pretrained("facebook/encodec_"+key).cpu().eval()

        def encode(pcm):
            x = torch.from_numpy(pcm).reshape(1, -1, pcm.shape[-1])
            if music and x.shape[1] == 1:
                x = x.repeat(1, 2, 1)
            codes, scale = model._encode_frame(x, 24.0)
            return codes[0].numpy(), scale.item() if music else 1.0
    elif fmt.startswith("DA"):
        from transformers import DacModel
        key = "44khz" if fmt == "DA44" else "24khz"
        model = DacModel.from_pretrained("descript/dac_"+key).cpu().eval()

        def encode(pcm):
            x = torch.from_numpy(pcm).view(1, 1, -1)
            if fmt == "DA44":
                x = torch.nn.functional.pad(x, (0, 87 * 512 - len(pcm)))
            return model.encode(x).audio_codes[0].numpy(), None
    elif fmt.startswith("SN"):
        from snac import SNAC
        model = SNAC.from_pretrained(f"hubertsiuzdak/snac_{fmt[2:]}khz").cpu().eval()

        def encode(pcm):
            levels = model.encode(torch.from_numpy(pcm).view(1, 1, -1))
            return np.stack([np.repeat(x.numpy().reshape(-1), stride)
                             for x, stride in zip(levels, model.vq_strides, strict=True)]), None
    else:
        raise ValueError(fmt)
    return encode


def create(audio, rows, hil_dir, output):
    import torch
    sys.path.insert(0, str(RECEIVER))
    from neural import Wire
    torch.set_num_threads(4)
    groups = {}
    for row in rows:
        if row["record_key"]:
            groups.setdefault(row["wire_format"], []).append(row)
    if len(groups) != 6 or sum(map(len, groups.values())) != 15:
        raise ValueError("Expected 15 neural conditions across six wire formats")
    for fmt, group in groups.items():
        encode = encoder(fmt, hil_dir)
        wires = [(Wire(row), output/row["domain"]/"records"/row["record_key"]) for row in group]
        for wire, folder in wires:
            folder.mkdir(parents=True)
        with torch.inference_mode():
            for slot in range(32):
                codes, scale = encode(audio[group[0]["domain"], int(group[0]["sample_rate"]), slot])
                for wire, folder in wires:
                    x = np.ascontiguousarray(codes[:wire.books], dtype=np.int64)
                    if x.shape != (wire.books, wire.steps) or x.min() < 0 or x.max() >= 2**wire.width:
                        raise ValueError(f"Unexpected {fmt} geometry or code range: {x.shape}")
                    b = wire.pack(x, scale)
                    y, s = wire.unpack(b)
                    if not np.array_equal(x, y[0]) or scale != s:
                        raise ValueError(f"Round trip failed for {fmt} slot {slot}")
                    (folder/f"{slot:02d}.bin").write_bytes(b)
        print(f"{fmt}: {32*len(group)} records checked", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True, help="Parent of music/ and speech/")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--hil-onnx-dir", type=Path, required=True)
    args = parser.parse_args()
    with (ROOT/"configs/surface/conditions.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    args.assets.mkdir(parents=True, exist_ok=True)
    for name in ("common", "music", "speech"):
        if (args.assets/name).exists():
            raise FileExistsError(f"Choose a fresh assets directory. Existing {args.assets/name}")
    with TemporaryDirectory(dir=args.assets) as temp:
        stage = Path(temp)
        create(select(args.clips, stage), rows, args.hil_onnx_dir, stage)
        for name in ("common", "music", "speech"):
            (stage/name).rename(args.assets/name)
    print("Ready: 96 mono WAVs and 480 compressed records.")


if __name__ == "__main__":
    main()
