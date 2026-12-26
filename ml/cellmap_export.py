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


def phone_mapnet(net):
    """A MapNet that the app can resize (CellMap.kt gives the interpreter each content size, padded to 32): doubling by nearest neighbour becomes a constant size in TFLite, so the 1x1 convolution before it
    makes its channels four times and DEPTH_TO_SPACE lays them out, which is the same picture. No cuts to size either: with a side of a multiple of 32 there is nothing to cut."""
    import torch

    class Double(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):  # as TensorFlow's depth_to_space: the four copies follow each other as whole blocks of channels
            n, c, h, w = x.shape
            return x.view(n, 2, 2, c // 4, h, w).permute(0, 3, 4, 1, 5, 2).reshape(n, c // 4, 2 * h, 2 * w)

        @staticmethod
        def symbolic(g, x):
            return g.op("DepthToSpace", x, blocksize_i=2, mode_s="DCR")

    def four(conv):
        q = torch.nn.Conv2d(conv.in_channels, 4 * conv.out_channels, 1)
        with torch.no_grad():
            q.weight.copy_(conv.weight.repeat(4, 1, 1, 1))
            q.bias.copy_(conv.bias.repeat(4))
        return q

    class Phone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.l32, self.l16 = net, four(net.l32), four(net.l16)

        def forward(self, x):
            m = self.net
            a = m.s8(m.stem(x))
            b = m.s16(a)
            c = m.s32(b)
            c = c + m.all(c.mean((2, 3), keepdim=True))
            b = m.u16(b + Double.apply(self.l32(c)))
            return m.head(m.u8(a + Double.apply(self.l16(b))))
    return Phone().eval()


def onnx_step(out, ckpt=None):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cellmap import CellNet, MapNet, from_ck, macs
    os.makedirs(out, exist_ok=True)
    nets = {}
    shape = SHAPE
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        down = ck.get("down", 8)
        shape = (1, 3, SHAPE[2] * (8 // down), SHAPE[3] * (8 // down))
        net = from_ck(ck)
        if isinstance(net, MapNet):  # its sidecar needs "pad": 32
            shape = (1, 3, -(-shape[2] // 32) * 32, -(-shape[3] // 32) * 32)
            x, plain = torch.rand(*shape), net
            net = phone_mapnet(plain)
            with torch.no_grad():
                print("the phone's version against the trained one:", float((net(x) - plain(x)).abs().max()))
        nets["cellmap"] = net
    else:
        for name, w in VARIANTS.items():
            nets[name] = CellNet(w)
    x = torch.rand(*shape)
    for name, net in nets.items():
        net.eval()
        x2 = torch.rand(1, 3, shape[2] - 96, shape[3] - 32)
        with torch.no_grad():
            y, y2 = net(x).numpy(), net(x2).numpy()
        np.savez(f"{out}/{name}_check.npz", x=x.numpy(), y=y, x2=x2.numpy(), y2=y2)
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
        err = 0.0
        for k in ("", "2"):  # the size it was made with, and another one: the app resizes the input to every screen
            if "x" + k not in c:
                continue
            x = c["x" + k].transpose(0, 2, 3, 1)
            it.resize_tensor_input(i["index"], x.shape); it.allocate_tensors()
            it.set_tensor(i["index"], x.astype(np.float32)); it.invoke()
            y = it.get_tensor(o["index"]).transpose(0, 3, 1, 2)
            if y.shape != c["y" + k].shape:
                sys.exit(f"{name}: resized to {x.shape} it gives {y.shape}, not {c['y' + k].shape}")
            err = max(err, float(np.abs(y - c["y" + k]).max()))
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
