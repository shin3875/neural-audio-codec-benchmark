"""Export decoder graphs for the selected benchmark scope."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

INVENTORY = Path(__file__).resolve().parents[2] / "configs/models/decoders.csv"


def selected(args):
    with INVENTORY.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["precision"] != "fp32" or args.family and args.family != row["codec"]:
                continue
            if args.scope == "surface" and not row["receiver_id"]:
                continue
            if args.scope == "smoke" and row["receiver_id"] not in ("SE6", "SD6", "SH3", "MSN4"):
                continue
            yield row


def session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def match_padding_constants(graph):
    """EnCodec computes padding with FP32 Cast → Div → Add even in FP16 graphs."""
    import numpy as np
    from onnx import TensorProto, numpy_helper

    fp32 = set()
    constants = {}
    for node in graph.node:
        if node.op_type == "Constant":
            constants[node.output[0]] = node.attribute[0].t
        elif node.op_type == "Cast" and node.attribute[0].i == TensorProto.FLOAT:
            fp32.add(node.output[0])
        elif node.op_type in ("Div", "Add") and node.input[0] in fp32:
            tensor = constants.get(node.input[1])
            if tensor and tensor.data_type == TensorProto.FLOAT16:
                data = numpy_helper.to_array(tensor).astype(np.float32)
                tensor.CopyFrom(numpy_helper.from_array(data, tensor.name or node.input[1]))
            fp32.add(node.output[0])


def finish(path, info, feed, expected):
    import numpy as np
    import onnx
    from onnxconverter_common.float16 import convert_float_to_float16

    model = onnx.load(path)
    metadata = {k: str(v) for k, v in info.items()}
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, path)
    audio = session(path).run(None, feed)[0]
    error = np.abs(audio - expected).max()
    if audio.shape != expected.shape or not np.isfinite(error) or error > 1e-2:
        raise ValueError(f"{path.name} max PCM error {error}")

    half = convert_float_to_float16(model, keep_io_types=False)
    if info["codec"] == "encodec":
        match_padding_constants(half.graph)
    del half.graph.value_info[:]
    onnx.helper.set_model_props(half, dict(metadata, model_precision="fp16"))
    target = path.with_name(path.stem + "_fp16.onnx")
    onnx.save(half, target)
    session(target)
    print(f"{path.stem} FP32 max PCM error {error:.3g}, FP16 ready", flush=True)


def export(args, codec, variant, rows):
    out = args.assets / "models" / codec
    out.mkdir(parents=True, exist_ok=True)
    if codec == "hilcodec":
        from compose_hil import compose
    else:
        import torch_decoders
        model, source = torch_decoders.load(codec, variant)
    for row in rows:
        books = int(row["codebooks"])
        path = out / row["filename"]
        if codec == "hilcodec":
            result = compose(args.hil_onnx_dir, variant, books, path, session)
        else:
            result = torch_decoders.trace(model, source, codec, books, int(row["opset"]), path)
        finish(path, *result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--hil-onnx-dir", type=Path, help="Official HILCodec ONNX directory")
    cli.add_argument("--scope", choices=("surface", "all", "smoke"), default="surface")
    cli.add_argument("--family", choices=("encodec", "dac", "snac", "hilcodec"))
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    if not args.dry_run and args.family in (None, "hilcodec") and not args.hil_onnx_dir:
        cli.error("--hil-onnx-dir is required for HILCodec")
    for (codec, variant), rows in groupby(selected(args), lambda r: (r["codec"], r["variant"])):
        if args.dry_run:
            for row in rows:
                print(codec, row["filename"], "FP32 + FP16")
        else:
            export(args, codec, variant, rows)


if __name__ == "__main__":
    main()
