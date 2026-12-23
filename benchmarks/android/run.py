"""Prepare Android records, stage a session over USB and collect its outputs."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from energy.rebuild import read, require

APP = "org.codecbench.android"
SCHEDULE = read(ROOT / "configs/android/schedule.csv")
CONDITIONS = {r["condition_id"]: r for r in read(ROOT / "configs/surface/conditions.csv")}
PHONE = {r["condition"]: r for r in read(ROOT / "energy/conditions.csv") if r["platform"] == "Phone"}


def check_record(path):
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}")


def prepare(assets, ffmpeg):
    records = assets / "android/records"
    if records.exists():
        require(records.is_dir() and not any(records.iterdir()),
                f"Existing output in {records}. Run probe with prepared inputs "
                "or use an empty records directory to regenerate them.")
    for key, r in PHONE.items():
        if int(r["cb"]):
            continue
        hz = r["hz"]
        source = assets / "common" / r["domain"] / hz
        target = records / key
        target.mkdir(parents=True, exist_ok=True)
        opts = (["-c:a", "aac", "-profile:a", "aac_low", "-f", "ipod"] if r["codec"] == "AAC-LC"
                else ["-c:a", "libopus", "-application", "audio", "-vbr", "constrained", "-f", "webm"])
        for i in range(32):
            path = target / f"{i:02}.bin"
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1", "-n",
                            "-i", source / f"{i:02}.wav", "-vn", "-sn", "-dn", "-map", "a:0",
                            "-ac", "1", "-ar", hz, "-b:a", f'{float(r["nominal_kbps"]):g}k',
                            *opts, path], check=True)
            check_record(path)
        print(key, "32 records")


def jobs(session, probe=False, start=None):
    plan = []
    for row in SCHEDULE:
        if row["session"] != session:
            continue
        c = row["condition"]
        if probe and int(row["repeat"]) != 1:
            continue
        p = PHONE[c]
        books = int(p["cb"])
        job = dict(condition=c, codec=CONDITIONS[c]["codec"], hz=int(p["hz"]), cb=books,
                   model=f"{c}.onnx" if books else p["implementation"], route=row["route"],
                   pcm_values_per_input=int(p["pcm_values_per_input"]), session=session,
                   **{k: int(row[k]) for k in ("block", "repeat", "estimate_s")})
        if probe and books:
            plan.append(dict(job, route="cpu"))
        plan.append(job)
    if start is not None:
        first = [j["block"] for j in plan].index(start)
        return plan[first:]
    return plan


def package(job):
    return APP if job["route"] == "cpu" else APP + ".qnn"


def remote(pkg, batch):
    return f"/sdcard/Android/data/{pkg}/files/{batch.name}"


def adb(*args):
    subprocess.run(["adb", *args], check=True)


def stage(batch, assets, plan, mode):
    banks = {}
    for c in sorted({job["condition"] for job in plan}):
        r = CONDITIONS[c]
        folder = (assets / r["domain"] / "records" / r["record_key"] if r["record_key"]
                  else assets / "android/records" / c)
        banks[c] = [folder / f"{i:02}.bin" for i in range(32)]
        for path in banks[c]:
            check_record(path)

    batch.mkdir(parents=True)
    manifest = batch / "plan.json"
    manifest.write_text(json.dumps(plan, indent=2), encoding="utf8")
    for pkg in sorted(set(map(package, plan))):
        root = remote(pkg, batch)
        conditions = sorted({j["condition"] for j in plan if package(j) == pkg})
        adb("shell", "mkdir", "-p", root.rsplit("/", 1)[0])
        adb("shell", "run-as", pkg, "mkdir", root)
        adb("shell", "run-as", pkg, "mkdir", root + "/records", root + "/models", root + "/out",
            *(root + "/records/" + c for c in conditions))
        adb("push", manifest, root + "/plan.json")
        for c in conditions:
            r = CONDITIONS[c]
            if r["record_key"]:
                model = assets / "android/models" / f"{c}.onnx"
                if pkg == APP:
                    model = assets / r["model"].replace("_fp16.onnx", ".onnx")
                adb("push", model, root + f"/models/{c}.onnx")
            adb("push", *banks[c], root + "/records/" + c)
    adb("shell", "am", "start", "--activity-clear-top", "-n", package(plan[0]) + "/" + APP + ".MainActivity",
        "--es", "batch", batch.name, "--es", "mode", mode)


def pull(batch):
    plan = json.loads((batch / "plan.json").read_bytes())
    for pkg in sorted(set(map(package, plan))):
        target = batch / "out" / pkg
        target.mkdir(parents=True, exist_ok=True)
        adb("pull", remote(pkg, batch) + "/out/.", target)
    print("Collected", len(list(batch.glob("out/*/*/result.json"))), "of", len(plan))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for command in ("prepare", "probe", "measure", "pull"):
        p = sub.add_parser(command)
        if command != "pull":
            p.add_argument("--assets", type=Path, default=Path("../assets"))
        if command == "prepare":
            p.add_argument("--ffmpeg", default="ffmpeg")
        else:
            p.add_argument("batch", type=Path)
        if command in ("probe", "measure"):
            p.add_argument("session", choices=sorted({r["session"] for r in SCHEDULE}))
        if command == "measure":
            p.add_argument("--from-block", type=int)
    args = cli.parse_args()
    if args.action == "prepare":
        return prepare(args.assets, args.ffmpeg)
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,70}", args.batch.name), "Use a simple batch name")
    if args.action == "pull":
        return pull(args.batch)
    probe = args.action == "probe"
    plan = jobs(args.session, probe, getattr(args, "from_block", None))
    stage(args.batch, args.assets, plan, "probe" if probe else "ready")


if __name__ == "__main__":
    main()
