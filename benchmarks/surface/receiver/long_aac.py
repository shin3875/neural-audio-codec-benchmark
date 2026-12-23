"""Mono SA24 edition of the Surface Fixed 24 kb/s legacy-probe and PCM receiver."""
import io
import struct

import numpy as np
import legacy

RATE = SAMPLES = 24000
AAC_TRIM = struct.Struct("<II")


def require(test, message):
    if not test:
        raise ValueError(message)


class Receiver:
    samples = SAMPLES

    def __init__(self, route, items):
        import av
        self.route = route
        self.items = items
        require(route == "aac" and len(items) == 32, "Invalid SA24 receiver bank")
        self.av = av
        # Only the original decoder is used here. The AAC-only input builder
        # already encoded each record once from the common mono waveform.
        self.codec = legacy.AACCodec(RATE, 24)
        self.prepared = [r[AAC_TRIM.size:] for r in items]
        self.details = dict(route=route, n_records=len(items), source_s_per_clip=1,
                            sample_rate=RATE, returned_samples=SAMPLES, caller_dtype="float32",
                            channels=1, execution_devices=["CPU"], pyav=av.__version__,
                            ffmpeg=av.library_versions, native_channels=1, native_samples=25600,
                            head_trim=1024, tail_trim=576, mono_conversion="none")

    def reset(self):
        pass

    def run_old(self, index):
        self.codec.decode_single_pass(self.prepared[index])

    def run_common(self, index, destination):
        require(destination.shape == (SAMPLES,) and destination.dtype == np.float32
                and destination.flags.owndata and destination.flags.c_contiguous
                and destination.flags.writeable, "Expected caller-owned float32 PCM")
        rec = self.items[index]
        skip, tail = AAC_TRIM.unpack_from(rec)
        n = 0
        with self.av.open(io.BytesIO(memoryview(rec)[AAC_TRIM.size:]), format="aac") as container:
            for frame in container.decode(audio=0):
                a = frame.to_ndarray()
                lo, hi = max(n, skip), min(n + frame.samples, skip + SAMPLES)
                if hi > lo:
                    destination[lo-skip:hi-skip] = a[0, lo-n:hi-n]
                n += frame.samples
        require(n == skip + SAMPLES + tail, "Unexpected AAC end padding")
        return SAMPLES

    def functional(self, index):
        rec = self.items[index]
        require(AAC_TRIM.unpack_from(rec) == (1024, 576), "SA24 trim mismatch")
        with self.av.open(io.BytesIO(self.prepared[index]), format="aac") as c:
            ctx = c.streams.audio[0].codec_context
            require(ctx.name == "aac" and ctx.profile == "LC" and ctx.sample_rate == RATE
                    and ctx.layout.name == "mono", "SA24 requires mono AAC-LC at 24 kHz")
            frames = list(c.decode(audio=0))
            require(len(frames) == 25 and all(f.format.name == "fltp" and f.samples == 1024
                    and f.layout.name == "mono" for f in frames), "Unexpected AAC frame geometry")
            raw = np.concatenate([f.to_ndarray() for f in frames], axis=1)
        require(raw.shape == (1, 25600), "Unexpected native duration")
        expected = raw[0, 1024:1024+SAMPLES]
        dest = np.full(SAMPLES, np.nan, dtype=np.float32)
        n = self.run_common(index, dest)
        err = float(np.max(np.abs(dest - expected)))
        require(n == SAMPLES and np.isfinite(dest).all() and np.array_equal(dest, expected),
                f"SA24 slot {index} differs from aligned native PCM, max error {err}")
        return dict(slot=index, wire_bytes=len(rec),
                    native_reference_equal=True, returned_samples=dest.size, max_abs_difference=err)
