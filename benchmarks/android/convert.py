"""Build the 15 Android receiver graphs from the shared FP32 decoder exports."""
import argparse
import csv
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper
from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed

INVENTORY = Path(__file__).resolve().parents[2] / "configs/models/decoders.csv"


def fix_shape(graph, books, steps, channels, samples):
    make_input_shape_fixed(graph, "audio_codes", [1, books, steps])
    if channels == 2:
        make_input_shape_fixed(graph, "audio_scales", [1])
    for dim, value in zip(graph.output[0].type.tensor_type.shape.dim, [1, channels, samples]):
        dim.dim_value = value


def snake_squares(graph):
    producers = {name: node for node in graph.node for name in node.output}
    for node in graph.node:
        if node.op_type == "Pow":
            sine, exponent = map(producers.get, node.input)
            if (sine and sine.op_type == "Sin" and exponent and exponent.op_type == "Constant"
                    and numpy_helper.to_array(exponent.attribute[0].t).item() == 2):
                node.op_type = "Mul"
                node.input[1] = node.input[0]


def music_encodec(model, books):
    """Run LSTM and normalization in single-step Scan bodies on the host."""
    graph = model.graph
    fix_shape(graph, books, 150, 2, 48000)
    host = {"LSTM", "InstanceNormalization"}
    # Probe one frame to resolve the symbolic tensor dimensions at each boundary.
    names = sorted({x for n in graph.node if n.op_type in host for x in [*n.input, *n.output] if x})
    graph.output.extend(h.make_tensor_value_info(x, T.FLOAT, None) for x in names)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    del graph.output[-len(names):]
    feed = {"audio_codes": np.zeros((1, books, 150), np.int64), "audio_scales": np.ones(1, np.float32)}
    shapes = {k: v.shape for k, v in zip(names, session.run(names, feed))}

    graph.initializer.append(h.make_tensor("scan_axis", T.INT64, [1], [0]))
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type not in host:
            nodes.append(node)
            continue
        tag = f"Host_{node.op_type}_{i}"
        sources, inputs, outputs = [], [], []
        dests = [f"{tag}_dest_{k}" for k in range(len(node.output))]
        for k, x in enumerate(node.input):
            if x:
                src = f"{tag}_source_{k}"
                nodes.append(h.make_node("Unsqueeze", [x, "scan_axis"], [src], name=src + "_addaxis"))
                sources.append(src)
                node.input[k] = f"x{k}"
                inputs.append(h.make_tensor_value_info(node.input[k], T.FLOAT, shapes[x]))
        targets = list(node.output)
        for k, y in enumerate(targets):
            node.output[k] = f"y{k}"
            outputs.append(h.make_tensor_value_info(node.output[k], T.FLOAT, shapes[y]))
        body = h.make_graph([node], tag + "_body", inputs, outputs)
        nodes.append(h.make_node("Scan", sources, dests, body=body, num_scan_inputs=len(sources), name=tag))
        for dest, y in zip(dests, targets):
            nodes.append(h.make_node("Squeeze", [dest, "scan_axis"], [y], name=dest + "_delaxis"))
    del graph.node[:]
    graph.node.extend(nodes)


def convert(model, condition, books):
    graph = model.graph
    if condition == "MSN4":
        fix_shape(graph, books, 128, 1, 49152)
    if condition.startswith(("SD", "MD", "MSN")):
        snake_squares(graph)
    elif condition.startswith("ME"):
        music_encodec(model, books)
    elif condition == "SE24":
        # An inactive clip selects CPU FP32 for the first LSTM with the measured QNN provider.
        first = next(n for n in graph.node if n.op_type == "LSTM")
        first.attribute.append(h.make_attribute("clip", float(2**60)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.assets / "android/models"
    out.mkdir(parents=True, exist_ok=True)
    with INVENTORY.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            condition = row["receiver_id"]
            if condition and row["precision"] == "fp32":
                model = onnx.load(args.assets / "models" / row["codec"] / row["filename"])
                convert(model, condition, int(row["codebooks"]))
                target = out / f"{condition}.onnx"
                onnx.save(model, target)
                print(target)


if __name__ == "__main__":
    main()
