"""Long-window EnCodec and Opus, 24 kHz. Only the two retained Fixed routes."""
import struct
import numpy as np
import legacy
from paths import ASSETS as ROOT

ROUTES = ("encodec", "opus")
COUNT = dict.fromkeys(ROUTES, 32)
RATE = SAMPLES = 24000
BOOKS, STEPS = 32, 75
CODE_HEAD = struct.Struct("<4sI")
OP_HEAD = struct.Struct("<4sIH")
SIZE = struct.Struct("<H")
MAGIC = dict(encodec=b"EC24")
WEIGHTS = 1 << np.arange(9, -1, -1, dtype=np.int64)


def require(test, message):
    if not test:
        raise ValueError(message)


def codes_of(record, route):
    require(len(record)==CODE_HEAD.size+3000 and CODE_HEAD.unpack_from(record)==(MAGIC[route],SAMPLES),
            f"Invalid {route} 32-codebook record")
    bits = np.unpackbits(np.frombuffer(record, np.uint8, offset=CODE_HEAD.size), bitorder="big").reshape(-1,10)
    return (bits @ WEIGHTS).reshape(1,BOOKS,STEPS)


def packets_of(record):
    magic, samples, count = OP_HEAD.unpack_from(record)
    require((magic,samples,count)==(b"OP24",SAMPLES,50),"Invalid Opus packet header")
    off = OP_HEAD.size
    packets = []
    for _ in range(count):
        n, = SIZE.unpack_from(record,off)
        off += SIZE.size
        require(n>0 and off+n<=len(record),"Invalid Opus packet size")
        packets.append(record[off:off+n])
        off += n
    require(off==len(record),"Trailing data in Opus record")
    return packets


class Receiver:
    samples = SAMPLES

    def __init__(self, route, items):
        self.route = route
        self.items = items
        require(route in ROUTES and len(items)==COUNT[route],"Invalid receiver bank")
        self.details = dict(route=route,n_records=len(items),source_s_per_clip=1,sample_rate=RATE,
                            returned_samples=SAMPLES,caller_dtype="float32", channels=1)
        if route in MAGIC:
            import openvino as ov
            self.device = "NPU"
            path = ROOT/f"models/{route}/{route}_24khz_decoder_32cb_fp16.onnx"
            self.core = ov.Core()
            model = self.core.read_model(str(path))
            shapes = {"audio_codes":[1,BOOKS,STEPS]}
            if route=="encodec":
                shapes["audio_scales"]=[1]
            model.reshape(shapes)
            self.native_samples = int(model.output(0).shape[-1])
            require(self.native_samples==24000,"Model output shape")
            config = {"INFERENCE_PRECISION_HINT":"f16"}
            self.compiled = self.core.compile_model(model,self.device,config)
            actual = self.compiled.get_property("EXECUTION_DEVICES")
            actual = [actual] if isinstance(actual,str) else list(actual)
            require(actual and all(d.split(".")[0]==self.device for d in actual),f"Unexpected {route} execution device: {actual}")
            self.request = self.compiled.create_infer_request()
            self.unit_scale = np.ones(1,np.float16)
            self.prepared = [self._tensor(rec) for rec in items]
            self.details.update(execution_devices=actual,model=path.relative_to(ROOT).as_posix(),
                                model_variant="original",runtime=ov.__version__,compile_config=config,
                                native_samples=self.native_samples,end_pad=SAMPLES-self.native_samples,
                                calls_per_record=1,graph_inputs=shapes)
        else:
            import opuslib
            from opuslib.api import info
            self.opuslib = opuslib
            self.codec = legacy.OpusCodec(RATE,1,24)
            self.prepared = [packets_of(r) for r in items]
            self.details.update(execution_devices=["CPU"],libopus=info.get_version_string().decode(),
                                frame_size=self.codec.frame_size,reset="once per warmup, continuous within window",
                                original_encoder_lookahead=int(self.codec.encoder.lookahead),head_trim=0,tail_trim=0)
            self.reset()

    def reset(self):
        if self.route=="opus":
            self.codec.decoder = self.opuslib.Decoder(RATE,1)
            self.common_decoder = self.opuslib.Decoder(RATE,1)

    def _tensor(self, record):
        d = {"audio_codes":codes_of(record,self.route)}
        if self.route=="encodec":
            d["audio_scales"]=self.unit_scale
        return d

    def run_old(self, index):
        if self.route=="encodec":
            self.request.infer(self.prepared[index])
        else:
            self.codec.decode_single_pass(self.prepared[index])

    def _common_opus(self, record, dest, decoder):
        pos = 0
        for pkt in packets_of(record):
            pcm = np.frombuffer(decoder.decode(pkt,self.codec.frame_size),dtype="<i2")
            n = pcm.size
            np.multiply(pcm,np.float32(1/32768),out=dest[pos:pos+n])
            pos += n
        require(pos==SAMPLES,"Unexpected Opus native length")

    def run_common(self, index, destination):
        require(destination.shape==(SAMPLES,) and destination.dtype==np.float32 and destination.flags.owndata and
                destination.flags.c_contiguous and destination.flags.writeable,"Expected caller-owned float32 PCM")
        rec = self.items[index]
        if self.route in MAGIC:
            result = self.request.infer(self._tensor(rec))[0][0,0]
            n = self.native_samples
            destination[:n] = result
            if n<SAMPLES:
                destination[n:]=0
        else:
            self._common_opus(rec,destination,self.common_decoder)
        return SAMPLES

    def functional(self,index):
        # Compare the very same native inputs against each service record. No sensor reads.
        rec = self.items[index]
        dest = np.full(SAMPLES,np.nan,dtype=np.float32)
        if self.route=="opus":
            self._common_opus(rec,dest,self.opuslib.Decoder(RATE,1))
            dec = self.opuslib.Decoder(RATE,1)
            raw = b"".join(dec.decode(p,self.codec.frame_size) for p in self.prepared[index])
            expected = np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768
        else:
            self.run_common(index,dest)
            native = self.request.infer(self.prepared[index])[0][0,0].astype(np.float32)
            expected = np.pad(native,(0,SAMPLES-self.native_samples))
        err = float(np.max(np.abs(dest-expected)))
        require(np.isfinite(dest).all() and np.array_equal(dest,expected),
                f"{self.route} slot {index}: common PCM differs from identically aligned native reference: {err}")
        return dict(slot=index,wire_bytes=len(rec),native_reference_equal=True,
                    returned_samples=dest.size,max_abs_difference=err)

