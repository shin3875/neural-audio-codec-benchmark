"""One-second Surface CPU receivers. Only build() reads sources and encodes."""
import io
import struct

import av
import numpy as np
try:
    import opuslib
    from opuslib.api import info
except ModuleNotFoundError as exc:
    if exc.name != "opuslib":
        raise
    # A standalone AAC input check can run without opuslib. The Surface plan requires it.
    opuslib = info = None

TRIM = struct.Struct("<II")
HEADER = struct.Struct("<4sIH")
LENGTH = struct.Struct("<H")
DELAY = 1024
PACKETS = 50
SAMPLE_RATE_INDEX = {48000: 3, 44100: 4, 24000: 6}
SETTINGS = {
    "MA48": ("music", 44100, 48),
    "MA12": ("music", 48000, 12),
    "MA24": ("music", 48000, 24),
    "SA16": ("speech", 24000, 16),
    "SA12": ("speech", 24000, 12),
    "SA24": ("speech", 24000, 24),
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _packets(record, magic, rate):
    _check(HEADER.unpack_from(record) == (magic, rate, PACKETS), "Invalid Opus header")
    offset = HEADER.size
    for _ in range(PACKETS):
        size, = LENGTH.unpack_from(record, offset)
        offset += LENGTH.size
        _check(size and offset + size <= len(record), "Invalid Opus packet length")
        yield record[offset:offset + size]
        offset += size
    _check(offset == len(record), "Trailing data after the 50th Opus packet")


def _encode_mono(codec, padded):
    """Use legacy AACCodec settings, explicitly setting the output stream as well as its input frames."""
    data = io.BytesIO()
    with av.open(data, mode="w", format="adts") as out:
        stream = out.add_stream("aac", rate=codec.sample_rate)
        stream.bit_rate = codec.bitrate
        stream.codec_context.layout = "mono"
        for start in range(0, len(padded), codec.frame_size):
            chunk = padded[start:start+codec.frame_size]
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = codec.sample_rate
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return data.getvalue()


def _aac_stream(container, rate):
    stream = container.streams.audio[0]
    ctx = stream.codec_context
    _check(ctx.name == "aac" and ctx.profile == "LC" and ctx.sample_rate == rate
           and ctx.layout.name == "mono" and ctx.channels == 1, "Expected mono AAC-LC")
    return stream


def inspect_record(record, rate):
    """Untimed independent validation of trim fields and every ADTS header in a record."""
    _check(TRIM.unpack_from(record) == (DELAY, (-rate) % DELAY), "Incorrect lead/tail trim")
    pos, frames = TRIM.size, 0
    while pos < len(record):
        h = record[pos:pos+7]
        _check(len(h) == 7 and h[0] == 0xFF and (h[1] & 0xF6) == 0xF0, "Invalid ADTS header")
        profile = (h[2] >> 6) + 1
        channels = ((h[2] & 1) << 2) | (h[3] >> 6)
        _check(profile == 2 and channels == 1 and ((h[2] >> 2) & 15) == SAMPLE_RATE_INDEX[rate],
               f"Expected mono AAC-LC at {rate} Hz in ADTS frame {frames}")
        size = ((h[3] & 3) << 11) | (h[4] << 3) | (h[5] >> 5)
        _check(size > (7 if h[1] & 1 else 9) and pos + size <= len(record) and (h[6] & 3) == 0,
               f"Invalid ADTS frame length or raw block count in frame {frames}")
        pos += size
        frames += 1
    _check(pos == len(record) and frames == 1 + (rate + DELAY-1)//DELAY, "ADTS frame count mismatch")
    return frames


def _geometry(row):
    rate = row["sample_rate"]
    if row["codec"] == "opus":
        if info is None:
            raise RuntimeError("Restore the Surface opuslib environment before preparing Opus.")
        options = {"MO12": ("music",48000,12), "MO16": ("music",48000,16),
                   "MO24": ("music",48000,24), "SO12": ("speech",24000,12),
                   "SO24": ("speech",24000,24)}
        magic = f"OP{rate//1000}"
        _check(options.get(row["condition_id"]) == (row["domain"], rate, row["nominal_kbps"])
               and row["frames"] == PACKETS and row["device"] == "CPU"
               and row["channels"] == 1 and row["samples"] == rate
               and row["bank_size"] == 32 and row["wire_format"] == magic, "Invalid Opus condition")
        return rate, False, magic.encode("ascii")
    _check(SETTINGS.get(row["condition_id"]) == (row["domain"], rate, row["nominal_kbps"])
           and row["codec"] == "aac" and row["wire_format"] == "ADTS"
           and row["device"] == "CPU" and row["precision"] == "software"
           and row["channels"] == 1 and row["samples"] == rate and row["bank_size"] == 32
           and int(row["source_seconds"]) == 1 and row["frames"] == (rate+DELAY-1)//DELAY,
           f"Invalid mono AAC condition {row['condition_id']}")
    return rate, True, b"ADTS"


def build(row):
    """Preserve the original Opus build and explicitly request mono AAC output."""
    import legacy
    rate, aac, magic = _geometry(row)
    kbps = int(row["nominal_kbps"])
    from common_a import read_wavs
    segments, sources = read_wavs(row)
    codec = legacy.AACCodec(rate, kbps) if aac else legacy.OpusCodec(rate, 1, kbps)
    records, slots = [], []
    for index, (pcm, src) in enumerate(zip(segments, sources)):
        padded, steps, n = legacy._pad_to_frames(pcm, codec.frame_size)
        if aac:
            _check(n == steps * DELAY and steps == row["frames"] and index == src["slot"], "Bad AAC slot or frame count")
            body = _encode_mono(codec, padded)
            lead, tail = DELAY, n-rate
            record = TRIM.pack(lead, tail) + body
            adts_frames = inspect_record(record, rate)
            with av.open(io.BytesIO(body), format="aac") as container:
                frames = list(container.decode(_aac_stream(container, rate)))
                _check(len(frames) == adts_frames and all(f.format.name == "fltp" and f.layout.name == "mono"
                       and f.samples == DELAY and f.sample_rate == rate for f in frames),
                       f"Unexpected AAC frame geometry at slot {index}")
            _check(record[TRIM.size:] == body, "ADTS framing round trip failed")
        else:
            packets = codec.encode((np.clip(padded, -1, 1) * 32767.0).astype(np.int16))
            _check(len(packets) == steps == PACKETS and n == rate, "Opus 20 ms packet count changed")
            body = b"".join(packets)
            record = HEADER.pack(magic, rate, PACKETS) + b"".join(LENGTH.pack(len(p)) + p for p in packets)
            _check(list(_packets(record, magic, rate)) == packets, "Opus framing round trip failed")
            lead, tail = 0, 0
        records.append(record)
        slots.append(dict(src, padded_input_samples=n, encoder_frames=steps, body_bytes=len(body),
                          framing_bytes=len(record) - len(body), native_channels=1,
                          native_samples_per_channel=rate + lead + tail, head_trim=lead, tail_trim=tail))
        if aac:
            slots[-1].update(adts_frames=adts_frames, channel_configuration=1)
    mean = sum(x["body_bytes"] for x in slots) / len(slots)
    source = dict(
        origin="One pass of the Surface encoders on the common 32-slot mono bank.",
        manifest="common/manifest.csv", nominal_kbps=kbps,
        preprocessing="common mono PCM at target sample rate, legacy._pad_to_frames",
        mean_bytes_no_framing=mean,
        pyav=av.__version__, ffmpeg=av.library_versions, libopus=info.get_version_string().decode().strip() if info else None,
        encoder="ffmpeg/aac LC" if aac else "opuslib APPLICATION_AUDIO",
        lookahead_samples=DELAY if aac else int(codec.encoder.lookahead),
        wire="<II lead and tail trim + mono ADTS" if aac else "<4sIH header + 50 (<H length + Opus packet)")
    if aac:
        source.update(input_layout="mono", stream_layout="mono", native_channels=1)
    return records, slots, source


class Receiver:
    def __init__(self, row, records):
        self.rate, self.aac, self.magic = _geometry(row)
        _check(len(records) == row["bank_size"], "Unexpected native bank size")
        self.records = records
        self.details = dict(execution_devices=["CPU"], requested_device="CPU", codec=row["codec"],
                            sample_rate=self.rate, channels=1, samples=self.rate, precision="software")
        if self.aac:
            with av.open(io.BytesIO(records[0][TRIM.size:]), format="aac") as container:
                stream = _aac_stream(container, self.rate)
                next(container.decode(stream))
                ctx = stream.codec_context
                self.details.update(decoder=ctx.name, profile=ctx.profile, thread_count=ctx.thread_count,
                                    thread_type=str(ctx.thread_type), pyav=av.__version__, ffmpeg=av.library_versions,
                                    native_channels=ctx.channels, native_layout=ctx.layout.name, channel_transform="mono copy",
                                    head_trim=DELAY, tail_trim=(-self.rate) % DELAY)
        else:
            self.frame_size = self.rate // PACKETS
            self.details.update(decoder="opuslib", libopus=info.get_version_string().decode().strip(),
                                native_channels=1, frame_size=self.frame_size, packets=PACKETS,
                                head_trim=0, tail_trim=0, extra_lookahead_frames=0,
                                state="reset before warmup, continuous across calls and cycles")
        self.reset()

    def profile(self, out_dir):
        summary = dict(execution_devices=["CPU"], backend="software", decoder=self.details["decoder"])
        if self.aac:
            summary.update(native_channels=self.details["native_channels"], native_layout=self.details["native_layout"],
                           channel_transform=self.details["channel_transform"])
        return summary

    def reset(self):
        if not self.aac:
            self.decoder = opuslib.Decoder(self.rate, 1)
            self.reference_decoder = opuslib.Decoder(self.rate, 1)

    def decode(self, index, destination):
        """Timed path. Parse all framing here, then write the caller's entire PCM buffer."""
        _check(destination.shape == (1, self.rate) and destination.dtype == np.float32
               and destination.flags.owndata and destination.flags.c_contiguous and destination.flags.writeable,
               "Expected caller-owned contiguous mono float32 PCM")
        record = self.records[index]
        dest = destination[0]
        n = 0
        if self.aac:
            lead, tail = TRIM.unpack_from(record)
            _check(lead == DELAY and tail < DELAY, "Invalid AAC trim fields")
            with av.open(io.BytesIO(memoryview(record)[TRIM.size:]), format="aac") as container:
                for frame in container.decode(audio=0):
                    buf = frame.to_ndarray()
                    lo, hi = max(n, lead), min(n + frame.samples, lead + self.rate)
                    if hi > lo:
                        dest[lo-lead:hi-lead] = buf[0, lo-n:hi-n]
                    n += frame.samples
            _check(n == self.rate + lead + tail, "Wrong decoded AAC duration")
            return n - lead - tail
        for packet in _packets(record, self.magic, self.rate):
            pcm = np.frombuffer(self.decoder.decode(packet, self.frame_size), dtype="<i2")
            _check(pcm.size == self.frame_size, "Opus frame is not 20 ms")
            np.multiply(pcm, np.float32(1 / 32768), out=dest[n:n + pcm.size])
            n += pcm.size
        _check(n == self.rate, "Wrong decoded Opus duration")
        return n

    def reference(self, index):
        """Untimed decoding of the original payload verified byte-for-byte by build()."""
        record = self.records[index]
        if self.aac:
            frame_count = inspect_record(record, self.rate)
            with av.open(io.BytesIO(record[TRIM.size:]), format="aac") as container:
                frames = container.decode(_aac_stream(container, self.rate))
                raw = np.concatenate([f.to_ndarray() for f in frames], axis=1)
            _check(raw.shape == (1, frame_count*DELAY) and np.isfinite(raw).all(), "Invalid mono reference PCM")
            return raw[:, DELAY:DELAY+self.rate]
        packets = list(_packets(record, self.magic, self.rate))
        raw = b"".join(self.reference_decoder.decode(p, self.frame_size) for p in packets)
        return np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(1, self.rate) / 32768
