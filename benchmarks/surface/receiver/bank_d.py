"""Prepare 32-record banks and compare caller PCM with the decoder reference."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common_a import check_sources
from paths import PLAN, OUT, N
from report_d import read_json, save_json, table, read_rows

BANK = OUT / "bank"


def module(row):
    if row["codec"] in ("aac", "opus"):
        import native
        return native
    import neural
    return neural


def conditions(ids=None):
    rows = {}
    for r in read_rows(PLAN / "conditions.csv"):
        for field in ("sample_rate", "codebooks", "frames", "channels", "samples", "bank_size"):
            r[field] = int(r[field])
        r["nominal_kbps"] = float(r["nominal_kbps"])
        rows[r["condition_id"]] = r
    return rows if ids is None else {cid: rows[cid] for cid in ids}


def prepare(ids=None, create=True):
    rows = conditions(ids)
    if BANK.exists() or not create:
        manifest = BANK / "manifest.json"
        specs = read_json(manifest)["variants"] if manifest.is_file() else {}
        missing = [cid for cid in rows if cid not in specs or not (BANK / f"{cid}.bin").is_file()]
        if missing:
            raise ValueError(f"Missing conditions in {BANK}: {', '.join(missing)}. Use a new --work directory.")
        bank = {}
        for cid, row in rows.items():
            sizes = specs[cid]["lengths"]
            with (BANK / f"{cid}.bin").open("rb") as f:
                records = [f.read(size) for size in sizes]
                if len(records) != N or list(map(len, records)) != sizes or f.read(1):
                    raise ValueError(f"{cid} record lengths")
            if row["codec"] == "aac":
                for data in records:
                    module(row).inspect_record(data, row["sample_rate"])
            bank[cid] = records
        return rows, bank

    check_sources(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    bank, variants = {}, {}
    with TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp) / "bank"
        stage.mkdir()
        for cid, row in rows.items():
            records, _, source = module(row).build(row)
            if len(records) != N or not all(records):
                raise ValueError(f"{cid} needs {N} records")
            data = b"".join(records)
            (stage / f"{cid}.bin").write_bytes(data)
            variants[cid] = dict(lengths=list(map(len, records)), records=N, bytes_per_cycle=len(data), source=source)
            bank[cid] = records
            print(f"{cid} {len(data)} bytes per cycle", flush=True)
        save_json(stage / "manifest.json", dict(variants=variants))
        if ids is None:
            stage.rename(BANK)
    return rows, bank


def functional(rows, bank, folder):
    devices, summary = {}, []
    for cid, records in bank.items():
        row = rows[cid]
        rx = module(row).Receiver(row, records)
        devices[cid] = rx.details
        profile = rx.profile(folder / cid)
        save_json(folder / cid / "profile_summary.json", profile)
        rx.reset()
        for i in range(N):
            out = np.full((row["channels"], row["samples"]), np.nan, np.float32)
            count = rx.decode(i, out)
            if count != out.size or not np.isfinite(out).all() or not np.array_equal(out, rx.reference(i)):
                raise ValueError(f"{cid} PCM mismatch at slot {i}")
        summary.append(dict(condition_id=cid, requested=row["device"], actual="|".join(rx.details["execution_devices"]),
                            records=N, equal_and_finite=N, channels=row["channels"], samples=row["samples"],
                            wire_bytes_per_cycle=sum(map(len, records))))
        print(f"{cid} {N} PCM outputs matched", flush=True)
        del rx
    table(folder / "summary.csv", summary)
    return devices
