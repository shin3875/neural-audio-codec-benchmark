"""Codec setup and the decoder-only timing probes."""
import io
import numpy as np


class OpusCodec:
    def __init__(self, sample_rate, channels, bitrate_kbps):
        import opuslib
        self.encoder = opuslib.Encoder(sample_rate, channels, opuslib.APPLICATION_AUDIO)
        self.decoder = opuslib.Decoder(sample_rate, channels)
        self.encoder.bitrate = bitrate_kbps * 1000
        self.frame_size = sample_rate // 50

    def encode(self, pcm):
        n = self.frame_size
        return [self.encoder.encode(pcm[i:i+n].tobytes(), n) for i in range(0, len(pcm), n)]

    def decode_single_pass(self, packets):
        for packet in packets:
            self.decoder.decode(packet, self.frame_size)


class AACCodec:
    frame_size = 1024

    def __init__(self, sample_rate, bitrate_kbps):
        import av
        self.av = av
        self.sample_rate = sample_rate
        self.bitrate = bitrate_kbps * 1000

    def decode_single_pass(self, data):
        with self.av.open(io.BytesIO(data), format="aac") as container:
            for frame in container.decode(audio=0):
                frame.to_ndarray()


def _pad_to_frames(x, frame_size):
    extra = -len(x) % frame_size
    padded = np.pad(x, (0, extra)) if extra else x
    return padded, len(padded) // frame_size, len(padded)
