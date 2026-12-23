"""Surface D neural record preparation, synchronous receiver and diagnostic profile."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from paths import N
from report_d import save_json
from paths import ASSETS as ROOT

HEAD = struct.Struct("<4sI")  # route, source PCM frames; one second per call
SCALE = struct.Struct("<f")
SNAC_STRIDES = (8, 4, 2, 1)
BITS = {width: 1 << np.arange(width - 1, -1, -1, dtype=np.int64) for width in (10, 12)}

# codec, sample rate, CB -> wire length in bytes, time steps, channels, emitted samples, pad
FORMAT = {
    "EC24": ("encodec", 24000, {4:383, 8:758, 16:1508, 32:3008}, 75, 1, 24000, 0),
    "DA24": ("dac", 24000, {4:383, 8:758, 16:1508, 32:3008}, 75, 1, 23992, 8),
    "HI24": ("hilcodec", 24000, {4:383, 8:758}, 75, 1, 24000, 0),
    "EC48": ("encodec", 48000, {2:387, 8:1512, 16:3012}, 150, 2, 48000, 0),
    "DA44": ("dac", 44100, {4:443}, 87, 1, 44544, 0),
    "SN44": ("snac", 44100, {4:368}, 128, 1, 49152, 0),
}


class Wire:
    def __init__(self, row):
        self.name = row["wire_format"]
        codec, rate, sizes, steps, channels, native, pad = FORMAT[self.name]
        self.books = int(row["codebooks"])
        self.size = sizes[self.books]
        self.rate = rate
        self.steps = steps
        self.channels = channels
        self.native = native
        self.pad = pad
        self.codec = codec
        self.device = "GPU" if codec == "dac" else "NPU"
        self.count = N
        if (row["codec"] != codec or row["device"] != self.device or row["precision"].lower() != "fp16"
                or int(row["sample_rate"]) != rate or int(row["frames"]) != steps
                or int(row["channels"]) != channels or int(row["samples"]) != native + pad
                or int(row["bank_size"]) != self.count):
            raise ValueError(f"Inconsistent neural contract for {row['condition_id']}")
        self.width = 12 if codec == "snac" else 10
        self.weights = BITS[self.width]
        self.prefix = (self.name.encode("ascii"), rate)
        self.header = HEAD.pack(*self.prefix)
        self.offset = HEAD.size + (SCALE.size if self.name == "EC48" else 0)
        self.model_shape = (1, self.books, steps)

    def pack(self, codes, scale):
        if self.codec == "snac":
            # Keep the first value in each run. All repeats are checked by the round trip.
            codes = np.concatenate([codes[i, ::stride] for i, stride in enumerate(SNAC_STRIDES)])
        bits = (codes.reshape(-1, 1) & self.weights) != 0
        aux = SCALE.pack(scale) if self.name == "EC48" else b""
        return self.header + aux + np.packbits(bits, axis=None, bitorder="big").tobytes()

    def unpack(self, record):
        if len(record) != self.size or HEAD.unpack_from(record) != self.prefix:
            raise ValueError(f"Invalid {self.name} size or route/frame-count header")
        scale = None
        if self.name == "EC48":
            scale, = SCALE.unpack_from(record, HEAD.size)
        elif self.name == "EC24":
            scale = 1.0
        data = np.frombuffer(record, dtype=np.uint8, offset=self.offset)
        groups = np.unpackbits(data, bitorder="big").reshape(-1, self.width)
        indices = groups @ self.weights
        if self.codec == "snac":
            levels = np.split(indices, (16, 48, 112))
            indices = np.stack([np.repeat(v, s) for v, s in zip(levels, SNAC_STRIDES)])
        return indices.reshape(self.model_shape), scale

    def source(self, row):
        from common_a import scalar_reference
        return scalar_reference(row)


def build(row):
    """Validate and use the portable records, leaving unpack and decode unchanged."""
    from common_a import record_blobs
    wire = Wire(row)
    segments, codes, scales = wire.source(row)
    records, slots = record_blobs(row), []
    for i, (values, blob) in enumerate(zip(codes, records)):
        scale = None if scales is None else float(scales[i, 0])
        decoded, restored = wire.unpack(blob)
        if wire.pack(values,scale) != blob or not np.array_equal(values, decoded[0]) or scale != restored:
            raise ValueError(f"{row['condition_id']} slot {i} code or scale round trip mismatch")
        slots.append(dict(segment=segments[i], scale_f32=scale))
    source = dict(record_key=row["record_key"], model=row["model"], source_seconds_per_call=1,
                  source_kind="shared receiver records from the common 32-slot source",
                  original_slot_order=True, code_and_scale_round_trip_count=len(records),
                  header="<4sI route, source PCM frames", wire_format=wire.name,
                  code_shape=list(wire.model_shape), index_bits=wire.width, order="codebook-major, MSB first",
                  scale={"EC48":"per-record little-endian f32","EC24":"verified constant 1"}.get(wire.name),
                  snac_repeat_strides=list(SNAC_STRIDES) if wire.codec == "snac" else None)
    return records, slots, source


def _devices(net, expected):
    actual = net.get_property("EXECUTION_DEVICES")
    actual = [actual] if isinstance(actual, str) else list(actual)
    families = {d.split(".")[0].upper() for d in actual}
    allowed = {"GPU", "CPU"} if expected == "GPU" else {"NPU"}
    if expected not in families or not families <= allowed:
        raise RuntimeError(f"Requested {expected}, actual EXECUTION_DEVICES {actual}")
    return actual


def _effective(net):
    properties = {}
    for key in ("INFERENCE_PRECISION_HINT", "PERFORMANCE_HINT", "NUM_STREAMS",
                "INFERENCE_NUM_THREADS", "PERF_COUNT"):
        try:
            value = net.get_property(key)
            # streams.Num's default string contains its process-specific address.
            properties[key] = str(value.to_integer() if hasattr(value, "to_integer") else value)
        except (RuntimeError, TypeError, ValueError):
            properties[key] = None  # unavailable in this plugin
    return properties


def _placement(exec_type, device):
    """Classify explicit labels and known plugin kernels; never default to target."""
    label = exec_type.lower().strip()
    if any(mark in label for mark in ("cpu", "avx", "sse4", "amx", "brgconv")):
        return "CPU"
    if any(mark in label for mark in ("dpu", "npu", "vpu", "shave")):
        return "NPU"
    if any(mark in label for mark in ("gpu", "ocl", "cldnn", "sycl", "level_zero", "opencl")):
        return "GPU"
    # Arc's direct GPU plugin exposes these kernels by name without an "ocl" prefix.
    if device == "GPU" and label.split("__")[0] in {"eltwise_blocked_opt", "activation_opt"}:
        return "GPU"
    return "unknown"


def _profile_entry(info, device):
    label = info.exec_type or ""
    return dict(node=info.node_name, node_type=info.node_type, exec_type=label,
                status=str(info.status).split(".")[-1], placement=_placement(label, device),
                real_time_us=info.real_time.total_seconds()*1e6,
                cpu_time_us=info.cpu_time.total_seconds()*1e6)


class Receiver:
    """One synchronous request. Each measured call reconstructs tensors from bytes."""

    def __init__(self, row, records):
        import openvino as ov
        w = self.wire = Wire(row)
        self.row = row
        self.records = records
        if len(records) != w.count:
            raise ValueError("Incomplete record bank")
        self.pcm_shape = (w.channels, w.native + w.pad)
        self.native_shape = (1, w.channels, w.native)
        self.shapes = {"audio_codes":list(w.model_shape)}
        if w.codec == "encodec":
            self.shapes["audio_scales"] = [1]
        self.core = ov.Core()
        self.config = {"INFERENCE_PRECISION_HINT":"f16"}
        if w.codec == "snac":
            self.config.update(PERFORMANCE_HINT="LATENCY", NUM_STREAMS="1")
        self.compiled = self._compile(self.config)
        self.request = self.compiled.create_infer_request()
        self._originals = None  # loaded only by the unmetered reference check
        self.details = dict(condition_id=row["condition_id"], model=row["model"], model_variant="original",
                            runtime=ov.__version__, requested_device=w.device,
                            device_name=str(self.core.get_property(w.device, "FULL_DEVICE_NAME")),
                            execution_devices=_devices(self.compiled, w.device), compile_config=self.config,
                            effective_config=_effective(self.compiled), threads_request="plugin default",
                            graph_inputs=self.shapes, channels=w.channels, native_samples=w.native, end_pad=w.pad,
                            samples_per_channel=w.native+w.pad, caller_dtype="float32", graph_dtype="float16",
                            batch=1, calls_per_record=1, synchronous=True, source_seconds_per_record=1)

    def _compile(self, config):
        import openvino as ov
        graph = self.core.read_model(str(ROOT / self.row["model"]))
        graph.reshape(self.shapes)
        if (graph.input("audio_codes").element_type != ov.Type.i64
                or ("audio_scales" in self.shapes and graph.input("audio_scales").element_type != ov.Type.f16)
                or graph.output(0).element_type != ov.Type.f16
                or tuple(graph.output(0).shape) != self.native_shape):
            raise ValueError(f"{self.row['condition_id']}: unexpected model I/O")
        return self.core.compile_model(graph, self.wire.device, config)

    def reset(self):
        # Each record decodes independently.
        pass

    def _inputs(self, index):
        codes, scale = self.wire.unpack(self.records[index])
        inputs = {"audio_codes":codes}
        if scale is not None:
            inputs["audio_scales"] = np.array([scale], dtype=np.float16)
        return inputs

    def decode(self, index, destination):
        if (destination.shape != self.pcm_shape or destination.dtype != np.float32
                or not destination.flags.c_contiguous or not destination.flags.writeable):
            raise ValueError("Expected a writable contiguous caller PCM buffer")
        result = self.request.infer(self._inputs(index))[0]
        if result.shape != self.native_shape:
            raise ValueError(f"Incorrect graph output length for record {index}: {result.shape}")
        n = self.wire.native
        destination[:, :n] = result[0]
        if self.wire.pad:
            destination[:, n:] = 0.0
        return destination.size

    def reference(self, index):
        if self._originals is None:
            self._originals = self.wire.source(self.row)
        _, codes, scales = self._originals
        inputs = {"audio_codes":codes[index:index+1]}
        if scales is not None:
            inputs["audio_scales"] = scales[index].astype(np.float16)
        original = self.request.infer(inputs)[0]
        if original.shape != self.native_shape:
            raise ValueError(f"Unexpected native PCM shape at slot {index}: {original.shape}")
        pcm = original[0].astype(np.float32)
        if self.wire.pad:
            pcm = np.pad(pcm, ((0, 0), (0, self.wire.pad)))
        return pcm

    def profile(self, out_path):
        """Profile slot zero on a separate compilation. No counters in the workload."""
        folder = Path(out_path)
        folder.mkdir(parents=True, exist_ok=True)
        device = self.wire.device
        config = dict(self.config, PERF_COUNT="YES")
        net = self._compile(config)
        devices = _devices(net, device)
        req = net.create_infer_request()
        req.infer(self._inputs(0))
        req.infer(self._inputs(0))
        nodes = [_profile_entry(info, device) for info in req.profiling_info]
        executed = [e for e in nodes if e["status"] == "EXECUTED"]
        groups = ("GPU", "NPU", "CPU", "unknown")
        counts = {g:sum(e["placement"] == g for e in executed) for g in groups}
        times = {g:sum(e["real_time_us"] for e in executed if e["placement"] == g) for g in groups}
        ok = counts[device] > 0 and times[device] > 0 and devices == self.details["execution_devices"]
        summary = dict(condition_id=self.row["condition_id"], profile="profile.json", slot=0, requested=device,
                       execution_devices=devices, compile_config=config, effective_config=_effective(net),
                       executed_nodes=counts, real_time_us=times, requested_execution_verified=ok)
        save_json(folder / "profile.json",dict(summary, nodes=nodes))
        if not ok:
            raise RuntimeError(f"No matching timed {device} execution in {folder / 'profile.json'}")
        return summary

