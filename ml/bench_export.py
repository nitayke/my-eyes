"""Model variants for the on-phone speed benchmark (tools/bench_phone.sh). Speed only: the INT8 and
224px variants are NOT accuracy-checked here; run the eval on a variant before shipping it.

Step 1 (ml venv):      ml/.venv/Scripts/python ml/bench_export.py onnx ml/out/student_v3/out/best.pt small
Step 2 (convert venv): apps/android-spike/.venv-convert/Scripts/python ml/bench_export.py tflite
Writes ml/out/bench/*.tflite:
  b{1,4,9}_320_f32   batch 1/4/9 at 320 (b1 = what the app ships; GPU runs it in FP16)
  b1_224_f32         same weights at 224 input (about half the compute)
  b1_320_int8        full-integer INT8, calibrated on training images (not test)
"""
import os
import shutil
import subprocess
import sys

import numpy as np

WORK = os.path.abspath(os.environ.get("BENCH_WORK", "ml/out/bench"))   # e.g. ml/out/bench_large


def relu6_acts(net):
    """Same math, GPU-friendly ops: hardsigmoid(x) = relu6(x + 3) / 6, hardswish(x) = x * that.
    onnx2tf turns torch's HardSigmoid into RELU_0_TO_1, which the GPU delegate does not support:
    only 18 of 118 ops ran on the GPU (Redmi 13, 5 Dec)."""
    import torch
    from torch import nn

    class HSig(nn.Module):
        def forward(self, x):
            return torch.nn.functional.relu6(x + 3) / 6

    class HSwish(HSig):
        def forward(self, x):
            return x * super().forward(x)

    for name, m in list(net.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Hardsigmoid):
                setattr(m, cn, HSig())
            elif isinstance(c, nn.Hardswish):
                setattr(m, cn, HSwish())
    return net


def onnx_step(ckpt, arch):
    import random
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dataset import build
    from train_student import letterbox, load_net, to_tensor
    from PIL import Image
    os.makedirs(WORK, exist_ok=True)
    net = load_net(ckpt, arch).eval()
    rows = [r for r in build() if os.path.exists(r["path"])]
    random.Random(0).shuffle(rows)
    calib = torch.stack([to_tensor(letterbox(Image.open(r["path"]).convert("RGB"))) for r in rows[:100]])
    np.save(f"{WORK}/calib_320_nhwc.npy", calib.permute(0, 2, 3, 1).numpy())
    # Fixed shapes, one file per (batch, size): onnx2tf's -b does not change a fixed batch dim.
    for b, s in ((1, 320), (4, 320), (9, 320), (1, 224)):
        torch.onnx.export(net, torch.rand(b, 3, s, s), f"{WORK}/modesty_b{b}_{s}.onnx", input_names=["image"],
                          output_names=["scores"], opset_version=17, dynamo=False)
    x = torch.rand(4, 3, 320, 320)
    with torch.no_grad():
        ref = net(x)
        r6 = relu6_acts(net)
        print("relu6 activations vs original, max diff", float((r6(x) - ref).abs().max()))
    for b, s in ((1, 320), (4, 320), (9, 320), (1, 224)):
        torch.onnx.export(r6, torch.rand(b, 3, s, s), f"{WORK}/modesty_b{b}_{s}_r6.onnx", input_names=["image"],
                          output_names=["scores"], opset_version=17, dynamo=False)
    print("onnx written, calibration images:", len(calib))


def convert(onnx, out_name, extra):
    tmp = f"{WORK}/tmp_{out_name}"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "onnx2tf", "-i", onnx, "-o", tmp, "-n", *extra], check=True, cwd=WORK)
    return tmp


def pick(tmp, suffix, name):
    f = next(p for p in os.listdir(tmp) if p.endswith(suffix))
    shutil.copy(f"{tmp}/{f}", f"{WORK}/{name}.tflite")
    shutil.rmtree(tmp, ignore_errors=True)


def tflite_step():
    # onnx2tf downloads a pickled .npy unless one exists in its cwd (CLAUDE.md "Hard-won facts").
    np.save(f"{WORK}/calibration_image_sample_data_20x128x128x3_float32.npy",
            np.random.default_rng(0).random((20, 128, 128, 3), dtype=np.float32))
    for b in (1, 4, 9):
        pick(convert(f"{WORK}/modesty_b{b}_320.onnx", f"b{b}", []), "_float32.tflite", f"b{b}_320_f32")
    pick(convert(f"{WORK}/modesty_b1_224.onnx", "s224", []), "_float32.tflite", "b1_224_f32")
    # The model normalizes inside, so its input is plain 0..1 RGB: mean 0, std 1.
    tmp = convert(f"{WORK}/modesty_b1_320.onnx", "int8",
                  ["-oiqt", "-qt", "per-channel", "-cind", "image", f"{WORK}/calib_320_nhwc.npy", "[[[[0,0,0]]]]", "[[[[1,1,1]]]]"])
    pick(tmp, "_full_integer_quant.tflite", "b1_320_int8")
    for b, sz in ((1, 320), (4, 320), (9, 320), (1, 224)):
        pick(convert(f"{WORK}/modesty_b{b}_{sz}_r6.onnx", f"r6_{b}_{sz}", []), "_float32.tflite", f"b{b}_{sz}_f32_r6")
    tmp = convert(f"{WORK}/modesty_b1_320_r6.onnx", "int8r6",
                  ["-oiqt", "-qt", "per-channel", "-cind", "image", f"{WORK}/calib_320_nhwc.npy", "[[[[0,0,0]]]]", "[[[[1,1,1]]]]"])
    pick(tmp, "_full_integer_quant.tflite", "b1_320_int8_r6")
    check()


def check():
    """Every batch variant must give the same scores per image as batch 1."""
    import tensorflow as tf
    x = np.random.default_rng(1).random((9, 320, 320, 3), dtype=np.float32)

    def run(name, xs):
        it = tf.lite.Interpreter(model_path=f"{WORK}/{name}.tflite")
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        it.set_tensor(i["index"], xs)
        it.invoke()
        return it.get_tensor(o["index"])

    ref = np.concatenate([run("b1_320_f32", x[k:k + 1]) for k in range(9)])
    for name, b in (("b4_320_f32", 4), ("b9_320_f32", 9), ("b1_320_f32_r6", 1), ("b9_320_f32_r6", 9)):
        err = np.abs(run(name, x[:b]) - ref[:b]).max()
        print(f"{name} vs b1_320_f32 max diff {err:.5f}")
        if err > 1e-3:
            sys.exit(f"{name} does not match b1_320_f32")
    for f in sorted(os.listdir(WORK)):
        if f.endswith(".tflite"):
            print(f, os.path.getsize(f"{WORK}/{f}") // 1024, "KB")


if __name__ == "__main__":
    if sys.argv[1] == "onnx":
        onnx_step(sys.argv[2], sys.argv[3])
    else:
        tflite_step()
