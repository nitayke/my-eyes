"""Phone-speed export of an UNTRAINED backbone with the student's v7 head (15 outputs), for tools/bench_phone.sh.
Speed only: random weights, no accuracy. Used to screen a candidate backbone before any training run
(RESULTS.md "Backbone probe": "phone speed comes next, then a real training run").

Step 1 (ml venv):       ml/.venv/Scripts/python ml/bench_arch.py onnx mv4s=mobilenetv4_conv_small hgnetv2_b0=hgnetv2_b0
Step 2 (convert venv):  apps/android-spike/.venv-convert/Scripts/python ml/bench_arch.py tflite
Writes ml/out/bench_arch/<name>_b{1,9}_<size>.{onnx,tflite}  (FP32, Hardsigmoid/Hardswish as ReLU6).
Step 3: BENCH_MODELS=ml/out/bench_arch apps/android-spike/tools/bench_phone.sh  (or the benchmark_model calls by hand)
"""
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.abspath("ml/out/bench_arch")
SHAPES = ((1, 320), (9, 320))


def make(timm_name):
    import timm
    import torch
    from torch import nn
    from export_tflite import relu6_acts

    class N(nn.Module):  # same pooling + head as train_student.Net (v7 head)
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(timm_name, pretrained=False, num_classes=0, global_pool="")
            c = self.backbone.num_features
            self.head = nn.Sequential(nn.Linear(2 * c, 256), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(256, 15))

        def forward(self, x):
            f = self.backbone.forward_features(x)
            return torch.sigmoid(self.head(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)))

    net = N().eval()
    for m in net.modules():
        if hasattr(m, "fused_attn"):
            m.fused_attn = False  # legacy ONNX export of SDPA emits 4D Mul that onnx2tf transposes wrongly; same math
    if os.environ.get("GELU_APPROX"):   # exact GELU exports as FlexErf (not in the app's LiteRT); x*sigmoid(1.702x) is a builtin
        class SigGELU(nn.Module):
            def forward(self, x):
                return x * torch.sigmoid(1.702 * x)
        for m in list(net.modules()):
            for cn, c in list(m.named_children()):
                if isinstance(c, nn.GELU):
                    setattr(m, cn, SigGELU())
    # timm HGNetV2's stem uses F.pad(x, (0, 1, 0, 1)); the legacy ONNX export of it breaks onnx2tf (Concat shape
    # mismatch). The same zero padding written as cat with zeros (static shapes) converts fine.
    try:
        import timm.models.hgnet as hg

        class _F:
            def __getattr__(self, k):
                return getattr(torch.nn.functional, k)

            @staticmethod
            def pad(x, pad, *a, **k):
                if tuple(pad) != (0, 1, 0, 1):
                    return torch.nn.functional.pad(x, pad, *a, **k)
                x = torch.cat([x, x.new_zeros(int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), 1)], 3)
                return torch.cat([x, x.new_zeros(int(x.shape[0]), int(x.shape[1]), 1, int(x.shape[3]))], 2)

        hg.F = _F()
    except ImportError:
        pass
    n = sum(p.numel() for p in net.backbone.parameters())
    return relu6_acts(net), n


def onnx_step(specs):
    import torch
    os.makedirs(WORK, exist_ok=True)
    for spec in specs:
        name, timm_name = spec.split("=")
        net, n = make(timm_name)
        print(name, timm_name, "backbone params", n)
        for b, s in SHAPES:
            torch.onnx.export(net, torch.rand(b, 3, s, s), f"{WORK}/{name}_b{b}_{s}.onnx", input_names=["image"],
                              output_names=["scores"], opset_version=17, dynamo=False)


def tflite_step():
    np.save(f"{WORK}/calibration_image_sample_data_20x128x128x3_float32.npy",
            np.random.default_rng(0).random((20, 128, 128, 3), dtype=np.float32))
    for f in sorted(os.listdir(WORK)):
        if not f.endswith(".onnx"):
            continue
        base = f[:-5]
        if os.path.exists(f"{WORK}/{base}.tflite"):
            continue
        tmp = f"{WORK}/{base}_work"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "onnx2tf", "-i", f"{WORK}/{f}", "-o", tmp, "-n"], check=True, cwd=WORK)
        src = next(p for p in os.listdir(tmp) if p.endswith("_float32.tflite"))
        shutil.copy(f"{tmp}/{src}", f"{WORK}/{base}.tflite")
        import tensorflow as tf
        it = tf.lite.Interpreter(model_path=f"{WORK}/{base}.tflite")
        ops = sorted({d["op_name"] for d in it._get_ops_details()})
        print(base, os.path.getsize(f"{WORK}/{base}.tflite") // 1024, "KB; ops:", ops)
        if "RELU_0_TO_1" in ops:
            print("  WARNING: RELU_0_TO_1 present (GPU delegate would not run all ops)")


if __name__ == "__main__":
    if sys.argv[1] == "onnx":
        onnx_step(sys.argv[2:])
    else:
        tflite_step()
