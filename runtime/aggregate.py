"""Average repeated decoder calls and summarize results across operating points."""
from collections import defaultdict
from statistics import geometric_mean, mean, median

PATHS = ("laptop_openvino_cpu_fp32", "laptop_openvino_gpu_fp16", "laptop_openvino_gpu_fp32",
         "laptop_openvino_npu_fp16", "laptop_onnxruntime_cpu_fp32")
FIELDS = ("codec_family", "variant", "sample_rate_hz", "codebooks", "stack", "repetition",
          "total_audio_decoded_sec", "net_package_j", "energy_j_per_decoded_s",
          "fallback_source", "fallback_percent", "off_target_us", "profiled_us", "codes_provenance")


def aggregate(rows):
    groups = defaultdict(dict)
    for row in rows:
        point = tuple(row[k] for k in FIELDS[:5])
        repeat = int(row["repetition"])
        energy = float(row["energy_j_per_decoded_s"])
        if abs(float(row["net_package_j"]) / float(row["total_audio_decoded_sec"]) - energy) > 5.1e-7:
            raise ValueError(f"Check energy units for {point}")
        if repeat in groups[point]:
            raise ValueError(f"Repeated observation for {point}")
        groups[point][repeat] = row

    values, ratios = defaultdict(dict), defaultdict(list)
    for (codec, variant, hz, cb, stack), repeats in groups.items():
        if repeats.keys() != {1, 2, 3}:
            raise ValueError(f"Incomplete group for {codec} {variant} {cb} {stack}")
        values[codec, stack][variant, hz, cb] = mean(float(r["energy_j_per_decoded_s"]) for r in repeats.values())
        if stack in PATHS[1:3]:
            ratios[codec, stack].append(mean(float(r["fallback_percent"]) for r in repeats.values()))

    energy, fallback = [], []
    for codec in ("encodec", "dac", "hilcodec", "snac"):
        points = set.intersection(*(set(values[codec, p]) for p in PATHS))
        for stack in PATHS:
            table = values[codec, stack]
            if len(points) != len(table) or not points:
                raise ValueError(f"Check common operating points for {codec}")
            value = geometric_mean(table[k] for k in sorted(points))
            label = (f"{value:.3f}" if value < 1 else f"{value:.2f}").rstrip("0").rstrip(".")
            energy.append(dict(codec_family=codec, stack=stack, n_instances=len(points),
                               energy_geomean=value, display=label))
    for codec in ("snac", "hilcodec", "encodec", "dac"):
        for stack in PATHS[1:3]:
            series = ratios[codec, stack]
            value = median(series)
            fallback.append(dict(codec_family=codec, stack=stack, n_instances=len(series),
                                 fallback_percent=value, display=f"{value:.0f}%"))
    return {"fig13.csv": energy, "fig14.csv": fallback}
