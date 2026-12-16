"""Export CellNet (ml/cellmap.py) to LiteRT FP32 for the phone, and speed variants for a width sweep.

Input: [1, 288, 136, 3] NHWC after onnx2tf = a Redmi 13 content area (1080 x 2288 px) sampled every 8th pixel,
padded to a multiple of 8. Output: [1, 36, 17... cells] logits (photo, avatar).

Step 1 (ml venv):       ml/.venv/Scripts/python ml/cellmap_export.py onnx <out_dir> [ckpt]
                        no ckpt = speed variants with random weights (widths in VARIANTS), MACs printed
Step 2 (convert venv):  apps/android-spike/.venv-convert/Scripts/python ml/cellmap_export.py tflite <out_dir>
Phone speed:            apps/android-spike/tools/bench_cellmap.sh <out_dir>/tflite_all [serial]
"""
import os
import subprocess
import sys

import numpy as np

SHAPE = (1, 3, 288, 136)
VARIANTS = {"w16_32_32": (16, 32, 32), "w16_32_40": (16, 32, 40), "w16_32_56": (16, 32, 56),
            "w24_48_64": (24, 48, 64), "w32_64_96": (32, 64, 96)}


def onnx_step(out, ckpt=None):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cellmap import CellNet, macs
    os.makedirs(out, exist_ok=True)
    nets = {}
    shape = SHAPE
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        down = ck.get("down", 8)
        shape = (1, 3, SHAPE[2] * (8 // down), SHAPE[3] * (8 // down))
        net = CellNet(tuple(ck.get("widths", (16, 32, 40))), down=down)
        net.load_state_dict(ck["model"])
        nets["cellmap"] = net
    else:
        for name, w in VARIANTS.items():
            nets[name] = CellNet(w)
    x = torch.rand(*shape)
    for name, net in nets.items():
        net.eval()
        with torch.no_grad():
            y = net(x).numpy()
        np.savez(f"{out}/{name}_check.npz", x=x.numpy(), y=y)
        torch.onnx.export(net, x, f"{out}/{name}.onnx", input_names=["screen"], output_names=["cells"],
                          opset_version=17, dynamo=False)
        print(f"{name}: params {sum(p.numel() for p in net.parameters())}, "
              f"MACs {macs(net, shape[2], shape[3]) / 1e6:.1f}M, output {tuple(y.shape)}", flush=True)


def tflite_step(out):
    import shutil
    import tensorflow as tf
    out = os.path.abspath(out)
    os.makedirs(f"{out}/tflite_all", exist_ok=True)
    np.save(f"{out}/calibration_image_sample_data_20x128x128x3_float32.npy",
            np.random.default_rng(0).random((20, 128, 128, 3), dtype=np.float32))
    for f in sorted(os.listdir(out)):
        if not f.endswith(".onnx"):
            continue
        name = f[:-5]
        subprocess.run([sys.executable, "-m", "onnx2tf", "-i", f"{out}/{f}", "-o", f"{out}/tf_{name}", "-n"],
                       check=True, cwd=out, capture_output=True)
        f32 = next(p for p in os.listdir(f"{out}/tf_{name}") if p.endswith("_float32.tflite"))
        it = tf.lite.Interpreter(model_path=f"{out}/tf_{name}/{f32}")
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        c = np.load(f"{out}/{name}_check.npz")
        x = c["x"] if i["shape"][1] == 3 else c["x"].transpose(0, 2, 3, 1)
        it.set_tensor(i["index"], x.astype(np.float32)); it.invoke()
        y = it.get_tensor(o["index"])
        y = y if y.shape == c["y"].shape else y.transpose(0, 3, 1, 2)
        err = float(np.abs(y - c["y"]).max())
        ops = sorted({d["op_name"] for d in it._get_ops_details()})
        print(f"{name}: input {list(i['shape'])} output {list(o['shape'])} max|tflite-torch| {err:.5f} ops {ops}",
              flush=True)
        if "RELU_0_TO_1" in ops or err > 1e-3:
            sys.exit(f"{name}: bad conversion")
        shutil.copy(f"{out}/tf_{name}/{f32}", f"{out}/tflite_all/{name}.tflite")


if __name__ == "__main__":
    if sys.argv[1] == "onnx":
        onnx_step(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        tflite_step(sys.argv[2])
