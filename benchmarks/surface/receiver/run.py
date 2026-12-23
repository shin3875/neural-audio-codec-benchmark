"""Prepare, measure and analyze compressed-record receiver runs."""
import argparse
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "prepare", "check", "functional", "sensor", "measure", "export"])
    parser.add_argument("--assets", type=Path, default=Path("../assets"))
    parser.add_argument("--work", type=Path, default=Path("../surface_work"))
    parser.add_argument("--out", type=Path, help="Output directory for export")
    parser.add_argument("--only", nargs="+", help="Condition IDs for functional checks")
    parser.add_argument("--session", choices=["L_fixed", "L_mono52"])
    args = parser.parse_args()
    if args.only and args.mode != "functional":
        parser.error("Use --only with functional")
    os.environ["CODEC_INPUTS"] = str(args.assets.resolve())
    os.environ["CODEC_WORK"] = str(args.work.resolve())
    from paths import HERE, OUT
    from report_d import SESSIONS, export, save_json, schedule, selected
    sessions = [args.session] if args.session else SESSIONS

    if args.mode == "plan":
        for phase in sessions:
            plan = schedule(phase)
            print(phase, dict(Counter(w["stage"] for w in plan)), len(selected(OUT / phase, plan)), "complete")
        return
    if args.mode == "export":
        if not args.out:
            parser.error("Set --out for export")
        return export(OUT, args.out)

    sys.path.insert(0, str(HERE.parent / "meter"))
    import energy_study as system
    if args.mode == "sensor":
        system.check_power()
        with system.open_meter() as meter:
            print(f"CPU Package {meter.idle(1):.3f} W")
        return

    import bank_d
    rows, bank = bank_d.prepare(args.only, create=args.mode != "check")
    print(len(bank), "banks of 32 records")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if args.mode == "functional":
        import long24
        dest = OUT / "checks" / stamp
        bank_d.functional(rows, bank, dest)
        long24.receivers(bank, dest / "long")
    if args.mode != "measure":
        return

    from acquire_d import measure
    system.check_power()
    system.priority()
    with system.open_meter() as meter:
        print(f"CPU Package {meter.idle(1):.3f} W")
        for phase in sessions:
            out = OUT / phase
            plan = schedule(phase)
            if len(selected(out, plan)) == len(plan):
                continue
            ids = {w["condition_id"] for w in plan}
            group = {c: records for c, records in bank.items() if c in ids}
            devices = bank_d.functional(rows, group, out / "diagnostics" / stamp)
            save_json(out / "devices.json", devices)
            measure(out, plan, rows, group, meter, stamp)


if __name__ == "__main__":
    main()
