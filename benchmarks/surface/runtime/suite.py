"""Benchmark prepared audio codes with OpenVINO and ONNX Runtime."""
import argparse
import csv
import math
import sys
import time
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "meter")]
from energy.rebuild import read, write
from runtime.aggregate import FIELDS, PATHS, aggregate

HOPS = {r["file"]: int(r["hop_samples"]) for r in read(ROOT / "configs/models/runtime_banks.csv")}


def schedule(points, smoke):
    if smoke:
        first = {}
        for point in points:
            if point["sample_rate_hz"] == "24000" and point["variant"] != "hil_music":
                first.setdefault(point["codec_family"], point)
        return product([1], first.values(), (PATHS[1], PATHS[-1]))
    return product((1, 2, 3), points, PATHS)


def inputs(args, p, ort):
    import numpy as np

    n = int(p["ort_cycle" if ort else "ov_cycle"])
    books = int(p["codebooks"])
    with np.load(args.codes / p["codec_family"] / p["npz"]) as data:
        codes = np.ascontiguousarray(data["audio_codes"][:n, :books], dtype=np.int64)
        if codes.shape[:2] != (n, books):
            raise ValueError(p["npz"])
        feeds = [{"audio_codes": codes[i:i + 1]} for i in range(n)]
        if p["codec_family"] == "encodec":
            scales = np.asarray(data["audio_scales"], dtype=np.float32).reshape(-1)
            for i, feed in enumerate(feeds):
                feed["audio_scales"] = scales[i:i + 1]
    return feeds


def off_target(codec, label):
    name = label.lower()
    cpu = ["cpu", "jit", "ref", "avx"]
    other = ["npu", "vpu", "gpu", "opencl"]
    if codec == "dac":
        cpu += ["sse", "amx", "dnnl", "onednn", "brgconv", "dpu", "npu", "vpu", "gna"]
        other = []
    if codec == "encodec":
        cpu += ["onednn"]
        other += ["ocl", "cldnn"]
    if codec == "snac":
        cpu += ["acl"]
        other += ["cldnn", "cuda"]
    return any(x in name for x in cpu) and not any(x in name for x in other)


def gpu_profile(core, model, config, codec, feed):
    compiled = core.compile_model(model, "GPU", dict(config, PERF_COUNT="YES"))
    req = compiled.create_infer_request()
    req.infer(feed)
    req.infer(feed)
    total = off = 0
    for node in req.profiling_info:
        if node.status == node.Status.EXECUTED:
            us = round(node.real_time.total_seconds() * 1e6)
            total += us
            if off_target(codec, node.exec_type):
                off += us
    field = "fallback_non_target_ratio_percent" if codec == "dac" else "fallback_ratio_percent"
    return dict(fallback_source=field, fallback_percent=100 * off / total,
                off_target_us=off, profiled_us=total)


def decoder(path, stack, codec, sample):
    if stack == PATHS[-1]:
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return lambda feed: session.run(None, feed)[0], {}

    import openvino as ov
    device, precision = stack.split("_")[-2:]
    config = {}
    if device == "cpu" or codec == "snac":
        config.update(PERFORMANCE_HINT="LATENCY", NUM_STREAMS=ov.properties.streams.Num(1))
    if device != "cpu" or codec == "dac":
        config["INFERENCE_PRECISION_HINT"] = precision.replace("fp", "f")
    core = ov.Core()
    model = core.read_model(path)
    model.reshape({name: list(value.shape) for name, value in sample.items()})
    compiled = core.compile_model(model, device.upper(), config)
    req = compiled.create_infer_request()
    profile = gpu_profile(core, model, config, codec, sample) if device == "gpu" else {}
    return lambda feed: req.infer(feed)[0], profile


def measure(decode, feeds, meter):
    def loop(count):
        for i in range(count):
            decode(feeds[i % len(feeds)])

    loop(300)
    start = time.perf_counter()
    loop(100)
    call_s = (time.perf_counter() - start) / 100
    count = max(3000, math.ceil(120 / call_s))
    time.sleep(20 + 180)  # Probe rest and pre-baseline cooldown.
    meter.measure_baseline(180)
    meter.start()
    loop(count)
    energy = meter.stop()
    meter.idle_verification(5)
    return count, energy["net_energy_joules_raw"]


def execute(job, args, meter):
    rep, p, stack = job
    codec = p["codec_family"]
    ort = stack == PATHS[-1]
    path = args.models / codec / p[stack.split("_")[-1]]
    feeds = inputs(args, p, ort)
    decode, profile = decoder(path, stack, codec, feeds[0])
    result = {key: p[key] for key in FIELDS[:4]}
    result.update(stack=stack, repetition=rep, **profile)
    if codec == "hilcodec":
        result["codes_provenance"] = p["indices"]
    if meter is None:
        import numpy as np
        for i in range(4):
            pcm = decode(feeds[i])
            if not np.isfinite(pcm).all():
                raise ValueError(path)
        print(codec, stack, pcm.shape, profile)
    else:
        count, net = measure(decode, feeds, meter)
        frames = feeds[0]["audio_codes"].shape[-1]
        seconds = frames * HOPS[p["npz"]] * count / int(p["sample_rate_hz"])
        result.update(total_audio_decoded_sec=seconds, net_package_j=net,
                      energy_j_per_decoded_s=net / seconds)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan", "check", "smoke", "measure"))
    cli.add_argument("--models", type=Path, default=Path("../assets/models"))
    cli.add_argument("--codes", type=Path, default=Path("../assets/codes"))
    cli.add_argument("--out", type=Path, default=Path("../decoder_runs"))
    args = cli.parse_args()
    points = read(ROOT / "configs/runtime/points.csv")
    jobs = list(schedule(points, args.action == "smoke"))
    if args.action == "plan":
        print(len(points), "operating points,", len(PATHS), "paths,", len(jobs), "runs")
        return
    if args.action == "check":
        for p in points:
            for field in ("fp32", "fp16"):
                path = args.models / p["codec_family"] / p[field]
                if not path.is_file():
                    raise FileNotFoundError(path)
            inputs(args, p, False)
        print("Model files and code bank dimensions checked.")
        return
    if args.action == "smoke":
        for job in jobs:
            execute(job, args, None)
        return

    import energy_study as power
    power.check_power()
    power.priority()
    args.out.mkdir(parents=True)
    with power.open_meter() as meter, (args.out / "runs.csv").open("x", newline="") as f:
        table = csv.DictWriter(f, FIELDS, lineterminator="\n")
        table.writeheader()
        for i, job in enumerate(jobs, 1):
            print(i, "/", len(jobs), job[1]["fp32"], job[2], flush=True)
            table.writerow(execute(job, args, meter))
            f.flush()
    for name, rows in aggregate(read(args.out / "runs.csv")).items():
        write(args.out / name, rows)


if __name__ == "__main__":
    main()
