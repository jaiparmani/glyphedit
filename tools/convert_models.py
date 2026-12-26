"""Convert PaddleOCR's models for ocr/engines/onnx.py, with weights stored at half precision.

    pip install paddle2onnx==2.1.0 paddlepaddle==3.3.1 onnx onnxruntime pyyaml
    python tools/convert_models.py models

Needs a Python that Paddle2ONNX has a build for (3.8 to 3.12), and the original models that
`sh run.sh` downloads to ~/.paddlex.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

SOURCE = Path.home() / ".paddlex" / "official_models"
NAMES = {"det": "PP-OCRv6_medium_det", "ori": "PP-LCNet_x1_0_textline_ori",
         "rec": "PP-OCRv6_medium_rec"}


def convert(folder, work, target):
    raw, tidy = work / "raw.onnx", work / "tidy.onnx"
    subprocess.run([Path(sys.executable).with_name("paddle2onnx"), "--model_dir", folder,
                    "--model_filename", "inference.json", "--params_filename",
                    "inference.pdiparams", "--save_file", raw, "--opset_version", "17",
                    "--optimize_tool", "None"], check=True)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(tidy)
    ort.InferenceSession(str(raw), options, providers=["CPUExecutionProvider"])
    model = onnx.load(tidy)
    graph = model.graph
    for weight in list(graph.initializer):
        values = numpy_helper.to_array(weight)
        if weight.data_type == TensorProto.FLOAT and values.size > 256:
            graph.initializer.remove(weight)
            graph.initializer.append(
                numpy_helper.from_array(values.astype(np.float16), weight.name + "_half"))
            graph.node.insert(0, helper.make_node("Cast", [weight.name + "_half"], [weight.name],
                                                  to=TensorProto.FLOAT))
    onnx.checker.check_model(model)
    onnx.save(model, target)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for short, name in NAMES.items():
        with tempfile.TemporaryDirectory() as work:
            convert(SOURCE / name, Path(work), out / f"{short}.onnx")
        print(short, (out / f"{short}.onnx").stat().st_size // 1000, "kB")
    settings = yaml.safe_load((SOURCE / NAMES["rec"] / "inference.yml").read_text("utf-8"))
    (out / "characters.txt").write_text("\n".join(settings["PostProcess"]["character_dict"]), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
