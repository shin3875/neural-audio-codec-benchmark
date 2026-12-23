"""One measurement loop for regular and long receiver windows."""
from itertools import groupby
import math
import time
import numpy as np

import energy_study as system
from report_d import read_json, save_json, selected


def calls(decode, count, dest):
    samples = 0
    for i in range(count):
        samples += decode(i % 32, dest)
    return int(samples)


def probe(rx, decode, dest, limit):
    # Long windows retain both speed probes to set a common call budget.
    times = []
    if limit == 600:
        rx.reset()
        for i in range(300):
            rx.run_old(i % 32)
        begin = time.perf_counter()
        for i in range(100):
            rx.run_old(i % 32)
        times.append((time.perf_counter() - begin) / 100)
    rx.reset()
    calls(decode, 300, dest)
    begin = time.perf_counter()
    calls(decode, 100, dest)
    times.append((time.perf_counter() - begin) / 100)
    return math.ceil(max(3000, 1.10 * limit / min(times)) / 32)


def take(rx, decode, dest, cycles, meter):
    rx.reset()
    calls(decode, 300, dest)
    time.sleep(180)
    pre = meter.measure_baseline(180)
    count = 32 * cycles
    system.check_power()
    meter.start()
    begin = time.perf_counter()
    returned = calls(decode, count, dest)
    elapsed = time.perf_counter() - begin
    reading = meter.stop()
    post = meter.idle_verification(5)
    system.check_power()
    if returned != count * dest.size or not np.isfinite(dest).all():
        raise ValueError("Check PCM length and sample values")
    return dict(cycles=cycles, calls=count, returned_samples=returned, workload_s=elapsed,
                pre_idle_W=pre, post_idle_W=post["post_idle_watts"], sensor_s=reading["duration_sec"],
                gross_J=reading["total_energy_joules"])


def acquire(block, w, epoch, rx, row, nbytes, meter):
    limit = int(w["minimum_load_s"])
    long = w["stage"] == "long"
    decode = rx.run_common if long else rx.decode
    shape = row["samples"] if long else (row["channels"], row["samples"])
    dest = np.empty(shape, np.float32)
    folder = block / w["window_id"]
    attempts = sorted(folder.glob("attempt_*"))
    last = attempts[-1] / "result.json" if attempts else None
    prior = read_json(last) if last and last.exists() else {}
    cycles = prior.get("next_cycles") if prior.get("epoch") == epoch["id"] else None
    for retry in range(4):
        if not cycles:
            cycles = probe(rx, decode, dest, limit)
            time.sleep(20)
        elif not long:
            time.sleep(20)
        attempt = folder / f"attempt_{len(attempts)+1+retry:04}"
        print(w["window_id"], w["condition_id"], cycles, "cycles", flush=True)
        x = take(rx, decode, dest, cycles, meter)
        x.update(boot=epoch["boot"], epoch=epoch["id"], wire_bytes=nbytes * cycles,
                 accepted=x["sensor_s"] >= limit)
        if not x["accepted"]:
            cycles = max(cycles + 1, math.ceil(cycles * limit * 1.10 / x["sensor_s"]))
            x["next_cycles"] = cycles
        save_json(attempt / "result.json", x)
        if x["accepted"]:
            return x
    raise RuntimeError(f"Repeated short loads for {w['window_id']}")


def measure(out, plan, rows, bank, meter, invocation):
    import bank_d
    import long24

    chosen = selected(out, plan)
    boot = system.boot_time()
    long_rx = {}
    for name, items in groupby(plan, key=lambda w: w["block_id"]):
        group = list(items)
        if all(w["window_id"] in chosen for w in group):
            continue
        block = out / "raw" / name
        path = block / "epoch.json"
        epoch = read_json(path) if path.exists() else {}
        if epoch.get("boot") != boot:
            epoch = dict(id=invocation + "_" + name, boot=boot)
            save_json(path, epoch)
            for w in group:
                chosen.pop(w["window_id"], None)
        for w in group:
            cid, wid = w["condition_id"], w["window_id"]
            if wid in chosen:
                continue
            if w["stage"] == "long":
                if not long_rx:
                    long_rx = long24.receivers(bank, out / "diagnostics" / invocation / "long")
                rx = long_rx[cid]
            else:
                rx = bank_d.module(rows[cid]).Receiver(rows[cid], bank[cid])
            nbytes = sum(map(len, bank[cid]))
            chosen[wid] = acquire(block, w, epoch, rx, rows[cid], nbytes, meter)
            del rx
            print(f"{out.name} {len(chosen)}/{len(plan)} complete", flush=True)
