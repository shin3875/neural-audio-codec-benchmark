"""Join the HILCodec dequantizers and decoder with their initial cache."""
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper


def prefixed(path, prefix):
    model = onnx.load(path)
    graph = model.graph
    for item in [*graph.input, *graph.output, *graph.value_info, *graph.initializer, *graph.node]:
        if item.name:
            item.name = prefix + item.name
    for node in graph.node:
        for names in (node.input, node.output):
            names[:] = [prefix + x if x else x for x in names]
    return model


def compose(folder, variant, books, path, session):
    decoder = folder / f"{variant}_dec.onnx"
    dec = prefixed(decoder, "dec/")
    with np.load(folder / f"{variant}_cache_dec.npz") as data:
        cache = dict(data)
    for value in dec.graph.input:
        key = value.name.removeprefix("dec/")
        if key in cache:
            dec.graph.initializer.append(numpy_helper.from_array(cache[key], value.name))

    # Compare the combined graph to the same codes passed through each separate stage.
    codes = np.random.default_rng(0).integers(1024, size=(1, books, 100), dtype=np.int64)
    nodes, weights, info = [], [], []
    latent = None
    for i in range(books):
        deq_path = folder / f"{variant}_deq{i}.onnx"
        deq = prefixed(deq_path, f"deq/{i}/").graph
        index = f"cb_index_{i}"
        weights.append(numpy_helper.from_array(np.asarray(i, dtype=np.int64), index))
        nodes.append(h.make_node("Gather", ["audio_codes", index], [deq.input[0].name],
                                 name=f"gather_cb{i}", axis=1))
        nodes.extend(deq.node)
        weights.extend(deq.initializer)
        info.extend(deq.value_info)
        contribution = session(deq_path).run(None, {"idx": codes[:, i, :]})[0]
        latent = contribution if i == 0 else latent + contribution

    previous = "deq/0/q"
    for i in range(1, books):
        target = "dec/q" if i == books - 1 else f"q_sum_{i}"
        nodes.append(h.make_node("Add", [previous, f"deq/{i}/q"], [target], name=f"q_add_{i}"))
        previous = target

    nodes.extend(dec.graph.node)
    nodes.append(h.make_node("Identity", [dec.graph.output[0].name], ["audio"], name="audio_out"))
    graph = h.make_graph(nodes, f"hilcodec_{variant}_decoder_{books}cb",
                         [h.make_tensor_value_info("audio_codes", T.INT64, ["batch", books, "time_steps"])],
                         [h.make_tensor_value_info("audio", T.FLOAT, ["batch", 1, "audio_samples"])],
                         [*weights, *dec.graph.initializer], value_info=[*info, *dec.graph.value_info])
    model = h.make_model(graph, opset_imports=dec.opset_import, producer_name="codecbench-hilcodec-composer")
    model.ir_version = dec.ir_version
    onnx.save(model, path)
    meta = dict(codec="hilcodec", codec_variant=variant, sample_rate=24000, hop_length=320,
                frame_rate_hz=75, codebook_size=1024, bits_per_codebook=10,
                n_codebooks=books, bitrate_kbps=0.75 * books)
    expected = session(decoder).run(None, {"q": latent, **cache})[0]
    return meta, {"audio_codes": codes}, expected
