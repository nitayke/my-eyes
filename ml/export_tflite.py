"""Export the student to LiteRT FP16 and verify it against PyTorch.

Step 1 (ml venv, needs onnx):      ml/.venv/Scripts/python ml/export_tflite.py onnx ml/out/student_small/best.pt small
Step 2 (convert venv, has onnx2tf): apps/android-spike/.venv-convert/Scripts/python ml/export_tflite.py tflite
The FP16-weight model lands in apps/android-spike/app/src/main/assets/modesty_320.tflite, or in the file named after `tflite` (half the FP32 size; the
GPU computes in FP16 anyway; scores identical to FP32 on 1,199 test images, ml/RESULTS.md "Post-training quantization").
onnx2tf converts NCHW to NHWC, so the app's input is [1,320,320,3]; Modesty.kt handles both.
Hardsigmoid/hardswish are rewritten with ReLU6 before export (same scores): otherwise onnx2tf emits
RELU_0_TO_1, the GPU delegate runs 18 of 118 ops, and a region costs 35 ms instead of 11 (Redmi 13).
"""
import os
import subprocess
import sys

import numpy as np

WORK = os.path.abspath("ml/out/export")
ASSET = os.path.abspath(sys.argv[2] if sys.argv[1:2] == ["tflite"] and len(sys.argv) > 2 else "apps/android-spike/app/src/main/assets/modesty_320.tflite")


def relu6_acts(net):
    """Same math, GPU-friendly ops: hardsigmoid(x) = relu6(x + 3) / 6, hardswish(x) = x * that.
    torch's HardSigmoid becomes RELU_0_TO_1 in onnx2tf, which the GPU delegate does not support."""
    import torch
    from torch import nn

    class HSig(nn.Module):
        def forward(self, x):
            return torch.nn.functional.relu6(x + 3) / 6

    class HSwish(HSig):
        def forward(self, x):
            return x * super().forward(x)

    for m in list(net.modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, nn.Hardsigmoid):
                setattr(m, cn, HSig())
            elif isinstance(c, nn.Hardswish):
                setattr(m, cn, HSwish())
    return net


def onnx_step(ckpt, arch):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dataset import feed_test
    from train_student import letterbox, load_net, to_tensor
    from PIL import Image
    os.makedirs(WORK, exist_ok=True)
    net = load_net(ckpt, arch)
    net.eval()
    x = torch.stack([to_tensor(letterbox(Image.open(r["path"]).convert("RGB"))) for r in feed_test()[:16]])
    with torch.no_grad():
        y = net(x).numpy()          # reference = the original activations
        net = relu6_acts(net)
    np.savez(f"{WORK}/check.npz", x=x.numpy(), y=y)
    torch.onnx.export(net, x[:1], f"{WORK}/modesty.onnx", input_names=["image"], output_names=["scores"],
                      opset_version=17, dynamo=False)
    print("onnx written; torch outputs saved for", len(y), "images")


def tflite_step():
    sample = f"{WORK}/calibration_image_sample_data_20x128x128x3_float32.npy"
    np.save(sample, np.random.default_rng(0).random((20, 128, 128, 3), dtype=np.float32))
    subprocess.run([sys.executable, "-m", "onnx2tf", "-i", f"{WORK}/modesty.onnx", "-o", f"{WORK}/tflite", "-n"],
                   check=True, cwd=WORK)
    fp16 = next(p for p in os.listdir(f"{WORK}/tflite") if p.endswith("_float16.tflite"))
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=f"{WORK}/tflite/{fp16}")
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    c = np.load(f"{WORK}/check.npz")
    err = 0.0
    for x, y in zip(c["x"], c["y"]):
        inp = x[None] if i["shape"][1] == 3 else x.transpose(1, 2, 0)[None]
        it.set_tensor(i["index"], inp.astype(np.float32))
        it.invoke()
        err = max(err, float(np.abs(it.get_tensor(o["index"])[0] - y).max()))
    print("input", i["shape"], "output", o["shape"], "max |tflite - torch| =", round(err, 4))
    ops = {d["op_name"] for d in it._get_ops_details()}
    if "RELU_0_TO_1" in ops:
        sys.exit("RELU_0_TO_1 in the model: the GPU delegate would run only part of it (see relu6_acts)")
    if err > 0.01:
        sys.exit("tflite does not match torch")
    os.makedirs(os.path.dirname(ASSET), exist_ok=True)
    import shutil
    shutil.copy(f"{WORK}/tflite/{fp16}", ASSET)
    print("copied to", ASSET, os.path.getsize(ASSET) // 1024, "KB")


if __name__ == "__main__":
    if sys.argv[1] == "onnx":
        onnx_step(sys.argv[2], sys.argv[3])
    else:
        tflite_step()
