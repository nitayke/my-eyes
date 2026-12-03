"""Convert NudeNet v3 320n (ONNX) to a LiteRT FP16 model for the spike app.

Run with Python 3.10-3.12 (TensorFlow has no wheels for newer versions):

    py -3.12 -m venv .venv-convert
    .venv-convert\\Scripts\\python -m pip install cmake          (onnxsim builds from source)
    .venv-convert\\Scripts\\python -m pip install -r tools\\requirements-convert.txt
    .venv-convert\\Scripts\\python tools\\convert_nudenet.py

Output: app/src/spike/assets/nudenet_320n.tflite and nudenet_320n.json (box layout, see below)

Notes
- The NudeNet weights are AGPL-3.0 (they come from an Ultralytics YOLOv8n). Fine for an
  internal spike; see section 7.2.2 of the spec before any wider distribution.
- onnx2tf converts NCHW to NHWC, so the app expects input [1,320,320,3]. The app also
  handles [1,3,320,320] and both output layouts, in case another converter is used.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tools" / "build"
ASSET = ROOT / "app" / "src" / "spike" / "assets" / "nudenet_320n.tflite"


def find_onnx() -> Path:
    import nudenet  # noqa: F401  (ships 320n.onnx inside the package)

    path = Path(nudenet.__file__).parent / "320n.onnx"
    if not path.exists():
        sys.exit(f"320n.onnx not found next to {nudenet.__file__}")
    return path


def fix_shape(onnx_path: Path) -> Path:
    """The shipped model has dynamic batch/height/width; onnx2tf needs them fixed."""
    import onnx
    from onnxsim import simplify

    model = onnx.load(str(onnx_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for d, v in zip(dims, (1, 3, 320, 320)):
        d.ClearField("dim_param")
        d.dim_value = v
    model, ok = simplify(model)
    if not ok:
        sys.exit("onnxsim could not validate the simplified model")

    # onnx2tf mis-transposes one input of the head's final Concat (boxes [1,4,N] with
    # scores [1,18,N]). Drop that Concat and expose boxes and scores as two outputs.
    model = onnx.shape_inference.infer_shapes(model)
    g = model.graph
    final = next(n for n in g.node if g.output[0].name in n.output)
    if final.op_type != "Concat" or len(final.input) != 2:
        sys.exit(f"unexpected head: {final.op_type} with {len(final.input)} inputs")
    infos = {vi.name: vi for vi in g.value_info}
    new_outputs = [infos[name] for name in final.input]
    g.node.remove(final)
    del g.output[:]
    g.output.extend(new_outputs)
    for vi, name in zip(g.output, ("boxes", "scores")):
        print(f"output {name}: {vi.name} {[d.dim_value for d in vi.type.tensor_type.shape.dim]}")

    fixed = WORK / "320n_static.onnx"
    onnx.save(model, str(fixed))
    return fixed


def convert(onnx_path: Path) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    out_dir = WORK / "tflite"
    # For image-shaped inputs onnx2tf runs a dummy inference on sample data, which it
    # downloads (as a pickled .npy) unless a file of that name exists in the working
    # directory. Provide local random data instead; FP16 conversion needs no real images.
    sample = WORK / "calibration_image_sample_data_20x128x128x3_float32.npy"
    np.save(sample, np.random.default_rng(0).random((20, 128, 128, 3), dtype=np.float32))
    subprocess.run(
        [sys.executable, "-m", "onnx2tf", "-i", str(fix_shape(onnx_path)), "-o", str(out_dir), "-n"],
        check=True, cwd=WORK,
    )
    fp16 = next(out_dir.glob("*_float16.tflite"), None)
    if fp16 is None:
        sys.exit(f"onnx2tf produced no *_float16.tflite in {out_dir}")
    return fp16


def to_channels_first(a: np.ndarray, channels: int) -> np.ndarray:
    """[1,C,N] or [1,N,C] -> [1,C,N]."""
    return a if a.shape[1] == channels else a.transpose(0, 2, 1)


def verify(onnx_path: Path, tflite_path: Path) -> str:
    """Runs the original ONNX model and the LiteRT model on the same input and compares."""
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter

    # A smooth synthetic image (random noise gives near-zero scores everywhere).
    yy, xx = np.mgrid[0:320, 0:320] / 320.0
    img = np.stack([xx, yy, (xx + yy) / 2], axis=0)[None].astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = np.concatenate(sess.run(None, {sess.get_inputs()[0].name: img}), axis=1)  # [1,4+18,N]

    it = Interpreter(model_path=str(tflite_path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = it.get_output_details()
    x = img if tuple(inp["shape"]) == (1, 3, 320, 320) else img.transpose(0, 2, 3, 1)
    it.set_tensor(inp["index"], x)
    it.invoke()
    print(f"input {inp['shape']} " + " ".join(f"output {o['name']} {o['shape']}" for o in outs))
    got = [it.get_tensor(o["index"]) for o in outs]
    boxes = next(to_channels_first(a, 4) for a in got if 4 in a.shape[1:])
    scores = next(to_channels_first(a, 18) for a in got if 18 in a.shape[1:])

    score_diff = np.abs(scores - ref[:, 4:]).max()
    print(f"max |diff| scores {score_diff:.4f}")
    if score_diff > 0.01:
        sys.exit("scores do not match the ONNX model")

    # onnx2tf has been seen to scramble the box decode: [w/2, h/2, 2cx, 2cy] instead of
    # [cx, cy, w, h]. Detect which layout came out; the app reads it from the sidecar JSON.
    b = boxes
    layouts = {
        "cxcywh": b,
        "halfwh_doublec": np.concatenate([b[:, 2:4] / 2, b[:, 0:2] * 2], axis=1),
    }
    errors = {k: float(np.abs(v - ref[:, :4]).max()) for k, v in layouts.items()}
    print("box layout errors (px):", {k: round(v, 3) for k, v in errors.items()})
    layout = min(errors, key=errors.get)
    if errors[layout] > 2.0:
        sys.exit("no known box layout matches the ONNX model")
    return layout


def main() -> None:
    onnx_path = find_onnx()
    print(f"source: {onnx_path}")
    fp16 = convert(onnx_path)
    layout = verify(WORK / "320n_static.onnx", fp16)
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(fp16, ASSET)
    ASSET.with_suffix(".json").write_text(json.dumps({"boxLayout": layout}))
    print(f"wrote {ASSET} ({ASSET.stat().st_size / 1e6:.1f} MB), box layout {layout}")


if __name__ == "__main__":
    main()
