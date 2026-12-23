"""Build analysis tables from processed benchmark results."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from energy.rebuild import close, compute, read, require, write
from runtime.aggregate import aggregate

ROOT = Path(__file__).resolve().parent


def quality():
    curves = read(ROOT / "quality/curves.csv")
    anchors = read(ROOT / "quality/anchors.csv")
    labels = read(ROOT / "quality/figure_labels.csv")
    for row in anchors:
        groups = defaultdict(list)
        for p in curves:
            if p["domain"] == row["domain"]:
                groups[p["codec"]].append((float(p["mean_moslqo"]), float(p["nominal_kbps"]), p))
        low = max(min(x[0] for x in series) for series in groups.values())
        high = min(max(x[0] for x in series) for series in groups.values())
        target = (low + high) / 2
        require(low <= high, "Empty quality overlap")
        close(target, row["anchor_moslqo"], row["domain"])
        row.update(overlap_low=low, overlap_high=high, anchor_moslqo=target)
        for series in groups.values():
            best = min(series, key=lambda x: (abs(x[0] - target), x[1]))[2]
            for _, _, p in series:
                p["selected"] = int(p is best)

    points = {p["instance_key"]: p for p in curves}
    bounds = {p["instance_key"]: p for p in read(ROOT / "configs/quality/fixed_intervals.csv")}
    for r in labels:
        key = r["instance_key"]
        p = points.setdefault(key, {**r, **bounds.get(key, {})})
        close(p["mean_moslqo"], r["mean_moslqo"], key)
        if r["figure"] in ("5", "6"):
            require(p["selected"], key)
    for p in points.values():
        require(1 <= float(p["ci95_low"]) <= float(p["mean_moslqo"]) <= float(p["ci95_high"]) <= 5,
                p["instance_key"])
    print(len(points), "quality points,", sum(p["selected"] for p in curves), "selected")
    return {"curves.csv": curves, "anchors.csv": anchors}


def comparisons():
    groups = defaultdict(list)
    for r in read(ROOT / "diagnostics/cpu_htp_runs.csv"):
        net = float(r["gross_J"]) - float(r["pre_W"]) * float(r["t_s"])
        label = "CPU" if r["route"] == "cpu" else "NPU_path"
        groups[r["condition"], label].append((net / float(r["source_s"]), float(r["run_ms"])))
    rows = read(ROOT / "diagnostics/cpu_htp.csv")
    for row in rows:
        for label in ("CPU", "NPU_path"):
            energy, ms = zip(*groups[row["condition"], label])
            row[label + "_J_s"] = median(energy)
            row[label + "_ms"] = median(ms)
        row["reduction_pct"] = 100 * (1 - row["NPU_path_J_s"] / row["CPU_J_s"])
        row["time_ratio"] = row["NPU_path_ms"] / row["CPU_ms"]
    return {"cpu_htp.csv": rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--laptop", type=Path, default=ROOT / "energy/laptop.csv")
    cli.add_argument("--phone", type=Path, default=ROOT / "energy/phone.csv")
    cli.add_argument("--runs", type=Path, default=ROOT / "runtime/runs.csv")
    args = cli.parse_args()
    windows = {"Laptop": read(args.laptop), "Phone": read(args.phone)}
    tables = {"quality": quality(), "energy": compute(windows),
              "runtime": aggregate(read(args.runs)), "diagnostics": comparisons()}
    args.out.mkdir(parents=True)
    for folder, files in tables.items():
        path = args.out / folder
        path.mkdir()
        for file, rows in files.items():
            write(path / file, rows)
            print(path / file, len(rows), "rows")


if __name__ == "__main__":
    main()
