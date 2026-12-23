"""Check USB probes or integrate battery readings from collected Android runs."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
from statistics import mean

from run import jobs, package
from energy.rebuild import compute, require, write


def window(job, data, session, boot):
    samples = data["energy"]["fig8_samples"]
    require(all(s[8:10] == [0, 3] for s in samples), "Check discharge status")
    baseline = [s for s in samples if s[0] == "baseline"][1:]
    load = [s for s in samples if s[0] == "load"]
    require(len(baseline) == 48 and sum(s[0] == "post" for s in samples) == 11, "Incomplete idle")
    require(len(load) >= 2 and all(a[1] < b[1] for a, b in zip(load, load[1:])), "Load timestamps")

    def watts(s):
        return abs(s[2] if s[2] is not None else s[3]) * s[4] / 1e9

    pre = mean(map(watts, baseline))
    seconds = (load[-1][1] - load[0][1]) / 1e9
    require(seconds >= 180, "Short load")
    gross = sum((watts(a) + watts(b)) * (b[1] - a[1]) / 2e9 for a, b in zip(load, load[1:]))
    n, size = data["iterations"], data["received_bytes"]
    counts = [n // 32 + int((i - 30) % 32 < n % 32) for i in range(32)]
    require(data["input_counts"] == counts, "Input order")
    require(data["caller_samples_per_input"] == job["pcm_values_per_input"], "PCM length")
    c, rep = job["condition"], job["repeat"]
    return dict(platform="Phone", condition=c, session=session, window=f"{c}_{rep}",
                block=job["block"], repeat=rep, boot=boot, device_or_route=job["route"],
                source_s=n, calls=n, cycles="", pcm_values_per_input=job["pcm_values_per_input"],
                record_bytes=size, record_kbps=.008 * size / n, energy_window_s=seconds,
                gross_J=gross, pre_W=pre, workload_s="", ms_per_source_s=data["latency_mean_ms"],
                net_J_per_source_s=(gross - pre * seconds) / n)


def output(batch, index, job):
    return batch / "out" / package(job) / f"{index:02}"


def receipt(batch, index, job):
    path = output(batch, index, job) / "result.json"
    if path.is_file():
        result = json.loads(path.read_bytes())
        require(result["batch"] == batch.name and result["index"] == index and result["job"] == job, path)
        if result["status"] == "ok":
            return result
        print(path, result.get("error"))


def measure(batch, plan):
    require(plan == jobs(plan[0]["session"], start=plan[0]["block"]), "Check measurement plan")
    for block, entries in groupby(enumerate(plan), key=lambda x: x[1]["block"]):
        results = [receipt(batch, i, job) for i, job in entries]
        if not all(results):
            print(batch.name, "resume at block", block)
            break
        require(len({r["boot_count"] for r in results}) == 1, "Mixed boots")
        for r in results:
            yield window(r["job"], r["data"], batch.name, r["boot_count"])


def probe(batch, plan):
    import numpy as np
    cpu = {}
    for i, j in enumerate(plan):
        r = receipt(batch, i, j)
        require(r and r["data"]["samples_per_input"] == [j["pcm_values_per_input"]] * 32, j)
        folder = output(batch, i, j)
        x = np.fromfile(folder / "outputs.f32", "<f4").reshape(32, j["pcm_values_per_input"])
        c = j["condition"]
        require(np.isfinite(x).all(), c)
        if j["route"] == "cpu":
            print(c, "32 CPU outputs")
            if j["cb"]:
                cpu[c] = x
            continue
        events = json.loads(next(folder.glob("ort*.json")).read_bytes())
        providers = Counter(e["args"]["provider"] for e in events if e.get("args", {}).get("provider"))
        qnn, host = providers["QNNExecutionProvider"], providers["CPUExecutionProvider"]
        y = cpu.pop(c)
        cosine = (x*y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        print(c, "QNN/CPU events per call", qnn / 32, host / 32, "min cosine", cosine.min())
        require(qnn > 0 and (j["route"] == "htp_partial" or host == 0) and cosine.min() >= .95, c)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batches", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, help="New directory for measurement tables")
    args = cli.parse_args()
    rows = []
    for batch in args.batches:
        plan = json.loads((batch / "plan.json").read_bytes())
        if plan == jobs(plan[0]["session"], probe=True):
            probe(batch, plan)
        else:
            rows.extend(measure(batch, plan))
    if rows:
        rows.sort(key=lambda r: (r["condition"], r["repeat"]))
        require(len({r["window"] for r in rows}) == len(rows), "Duplicate windows")
        print(len(rows), "complete windows")
        if args.out:
            tables = compute({"Phone": rows}) if len(rows) == 78 else {}
            args.out.mkdir(parents=True)
            write(args.out / "phone.csv", rows)
            for name, records in tables.items():
                write(args.out / name, records)


if __name__ == "__main__":
    main()
