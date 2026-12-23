"""Keep the long-run speech decoders resident between blocks."""
from report_d import LONG, save_json


def profile(rx, folder):
    import neural
    graph = rx.core.read_model(str(neural.ROOT / rx.details["model"]))
    graph.reshape(rx.details["graph_inputs"])
    cfg = dict(rx.details["compile_config"], PERF_COUNT="YES")
    net = rx.core.compile_model(graph, "NPU", cfg)
    req = net.create_infer_request()
    for _ in range(2):
        req.infer(rx._tensor(rx.items[0]))
    nodes = [neural._profile_entry(i, "NPU") for i in req.profiling_info]
    save_json(folder / "SE24_profile.json", nodes)
    if not any(n["status"] == "EXECUTED" and n["placement"] == "NPU" and n["real_time_us"] > 0 for n in nodes):
        raise ValueError("Check NPU execution in SE24_profile.json")


def receivers(bank, folder):
    import long_aac, long_fixed
    result = {}
    for cid, route in LONG.items():
        if cid in bank:
            module = long_aac if route == "aac" else long_fixed
            rx = result[cid] = module.Receiver(route, bank[cid])
            rx.reset()
            checks = [rx.functional(i) for i in range(len(bank[cid]))]
            save_json(folder / f"{route}.json", dict(receiver=rx.details, slots=checks))
    if "SE24" in result:
        profile(result["SE24"], folder)
    return result
