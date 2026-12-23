"""Read complete windows and export receiver energy and latency."""
import csv
import json
from paths import PLAN, REPO

SESSIONS = ("L_fixed", "L_mono52")
LONG = {"SE24": "encodec", "SA24": "aac", "SO24": "opus"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def schedule(session):
    return [w for w in read_rows(PLAN / "schedule.csv") if w["session"] == session]


def archived_long(out, w):
    """Read earlier long windows, which stored the PCM measurements separately."""
    block = out / "long24" / f"block_{int(w['rep']):03}"
    groups = sorted(block.glob("group_*"))
    if groups:
        route = LONG[w["condition_id"]]
        attempts = sorted((groups[-1] / route).glob("attempt_*"))
        if attempts and (attempts[-1] / "accepted.json").exists():
            raw = read_json(attempts[-1] / "common.json")
            x = raw["window"]
            return dict(boot=raw["boot"], cycles=x["cycles"], calls=x["calls"],
                        wire_bytes=x["input_representation_bytes"], returned_samples=x["returned_caller_samples"],
                        workload_s=x["workload_s"], pre_idle_W=x["pre_idle_W"],
                        sensor_s=x["sensor_s"], gross_J=x["gross_J"])


def selected(out, plan):
    chosen = {}
    for w in plan:
        block, wid = out / "raw" / w["block_id"], w["window_id"]
        if not (block / "epoch.json").exists():
            if w["stage"] == "long" and (raw := archived_long(out, w)):
                chosen[wid] = raw
            continue
        epoch = read_json(block / "epoch.json")
        for path in sorted((block / wid).glob("attempt_*/result.json"), reverse=True):
            raw = read_json(path)
            if raw["epoch"] == epoch["id"] and raw["accepted"]:
                if "meter" in raw:
                    meter = raw["meter"]
                    raw.update(sensor_s=meter["duration_sec"], gross_J=meter["domains"]["cpu_package"]["total_joules"])
                chosen[wid] = raw
                break
    return chosen


def processed(out):
    plan = schedule(out.name)
    chosen = selected(out, plan)
    spec = read_json(out.parent / "bank/manifest.json")["variants"]
    devices = read_json(out / "devices.json")
    for w in plan:
        cid, wid = w["condition_id"], w["window_id"]
        if wid not in chosen:
            raise ValueError(f"Pending window {out.name}/{wid}")
        x = chosen[wid]
        calls, wire = x["calls"], x["wire_bytes"]
        duration, work = x["sensor_s"], x["workload_s"]
        if (calls != 32 * x["cycles"] or wire != x["cycles"] * spec[cid]["bytes_per_cycle"]
                or duration < int(w["minimum_load_s"])):
            raise ValueError(f"Check input cycles or duration for {wid}")
        net = (x["gross_J"] - duration * x["pre_idle_W"]) / calls
        yield dict(platform="Laptop", condition=cid, session=out.name, window=wid, block=w["block_id"],
                   repeat=int(w["rep"]), boot=x["boot"], device_or_route="|".join(devices[cid]["execution_devices"]),
                   source_s=calls, calls=calls, cycles=x["cycles"], pcm_values_per_input=x["returned_samples"] // calls,
                   record_bytes=wire, record_kbps=.008 * wire / calls, energy_window_s=duration,
                   gross_J=x["gross_J"], pre_W=x["pre_idle_W"], workload_s=work, ms_per_source_s=1000 * work / calls,
                   net_J_per_source_s=net)


def export(work, dest):
    import sys
    sys.path.insert(0, str(REPO))
    from energy import rebuild
    rows = sorted((row for session in SESSIONS for row in processed(work / session)),
                  key=lambda row: (row["condition"], row["repeat"]))
    boots = sorted({r["boot"] for r in rows})
    for r in rows:
        r["boot"] = f"B{boots.index(r['boot']) + 1}"
    results = rebuild.compute({"Laptop": rows})
    dest.mkdir(parents=True)
    for name, data in {"laptop.csv": rows, **results}.items():
        rebuild.write(dest / name, data)
    print(f"Wrote {len(rows)} windows and {len(results)} tables to {dest}")
