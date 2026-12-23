"""Compute receiver energy, timing and paired break-even thresholds."""
import csv
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PLATFORMS = ("Laptop", "Phone")
PAIRS = (("music", ("ME2", "MD4", "MSN4"), ("MA48", "MO16"), 9),
         ("speech", ("SE6", "SH3", "SD6"), ("SA16",), 11))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def close(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-11), f"{label}: {x} vs {y}")


def windows(inputs, meta):
    groups = defaultdict(dict)
    configs = ROOT.parent / "configs"
    for device, rows in inputs.items():
        if device == "Phone":
            routes = {r["condition"]: r["route"] for r in read(configs / "android/schedule.csv")}
        else:
            routes = {r["condition_id"]: r["device"] for r in read(configs / "surface/conditions.csv")}
        for r in rows:
            key = device, r["condition"]
            expected = routes[r["condition"]]
            actual = r["device_or_route"]
            if device == "Laptop":
                devices = {re.sub(r"\.\d+$", "", part.strip()) for part in actual.split("|")}
                matches = devices == {expected} or (expected == "GPU" and devices == {"GPU", "CPU"})
            else:
                matches = actual == expected
            require(matches, f"{device} {r['condition']}: expected {expected}, got {actual}")
            repeat = int(r["repeat"])
            require(r["platform"] == device and repeat not in groups[key], key)
            require(int(r["pcm_values_per_input"]) == int(meta[key]["pcm_values_per_input"]), key)
            seconds = float(r["source_s"])
            require(seconds == int(r["calls"]) > 0, key)
            if device == "Laptop":
                require(seconds == int(r["cycles"]) * 32, key)
                close(1000 * float(r["workload_s"]) / seconds, r["ms_per_source_s"], key)
            net = float(r["gross_J"]) - float(r["pre_W"]) * float(r["energy_window_s"])
            close(net / seconds, r["net_J_per_source_s"], key)
            close(.008 * int(r["record_bytes"]) / seconds, r["record_kbps"], key)
            groups[key][repeat] = dict(r, energy=net / seconds)
    for device, c in meta:
        if device in inputs:
            n = 16 if device == "Laptop" and c in ("SE24", "SA24", "SO24") else 3
            require(groups[device, c].keys() == set(range(1, n + 1)), (device, c))
    return groups


def compute(inputs):
    meta = {(r["platform"], r["condition"]): r for r in read(ROOT / "conditions.csv")}
    groups = windows(inputs, meta)
    labels = read(ROOT.parent / "quality/figure_labels.csv")
    devices = [p for p in PLATFORMS if p in inputs]
    bars, timing, pairs, thresholds = [], [], [], []

    for label, device in product(labels, devices):
        f, c = int(label["figure"]), label["condition"]
        rows = groups[device, c].values()
        a = meta[device, c]
        info = {k: a[k] for k in ("domain", "codec", "cb", "hz", "nominal_kbps", "route")}
        values = [r["energy"] for r in rows]
        group = 0 if f < 7 else int(float(a["nominal_kbps"]))
        bars.append(dict(figure=f, platform=device, condition=c, group=group,
                         order=int(label["row_in_figure"]) - 1, **info, q=label["mean_moslqo"],
                         n=len(rows), lo=min(values), j=median(values), hi=max(values)))
        if f < 7:
            ms = median(float(r["ms_per_source_s"]) for r in rows)
            timing.append(dict(domain=a["domain"], condition=c, platform=device, codec=a["codec"],
                               hz=a["hz"], cb=a["cb"], nominal_kbps=a["nominal_kbps"], route=a["route"],
                               n=len(rows), ms_per_source_s=ms, display=format(ms, ".3g" if ms < 1000 else ".0f"),
                               real_time=ms <= 1000))

    order = [c for _, neural, refs, _ in PAIRS for c in neural + refs]
    timing.sort(key=lambda r: (order.index(r["condition"]), devices.index(r["platform"])))
    for domain, neural, refs, offset in PAIRS:
        for device, c, b in product(devices, neural, refs):
            rn, rb = (float(meta[device, k]["nominal_kbps"]) for k in (c, b))
            key = dict(figure=offset + PLATFORMS.index(device), platform=device, domain=domain,
                       neural_condition=c, ref_condition=b, nominal_neural_kbps=rn, nominal_ref_kbps=rb)
            values = []
            for repeat in (1, 2, 3):
                x, y = groups[device, c][repeat], groups[device, b][repeat]
                require(all(x[k] == y[k] for k in ("session", "boot", "block")), (device, c, b, repeat))
                alpha = 1000 * (x["energy"] - y["energy"]) / (rb - rn)
                values.append(alpha)
                pairs.append(dict(**key, session=x["session"], block=x["block"], repeat=repeat,
                                  neural_window=x["window"], ref_window=y["window"],
                                  neural_J_s=x["energy"], ref_J_s=y["energy"], alpha=alpha))
            thresholds.append(dict(**key, alpha_lo=min(values), alpha=median(values), alpha_hi=max(values)))
    return {"bars.csv": bars, "pairs.csv": pairs, "thresholds.csv": thresholds, "table05.csv": timing}
