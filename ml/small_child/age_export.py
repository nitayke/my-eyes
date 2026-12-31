"""The age model as LiteRT with FP16 weights, checked against PyTorch.   python age_export.py WEIGHTS.pt CUTS_DIR OUT.tflite"""
import glob
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from age_train import Cuts, Net

ckpt, cuts, out = sys.argv[1:4]
net = Net()
net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
net.eval()
x, y = np.load(f"{cuts}/val_x.npy", mmap_mode="r"), np.load(f"{cuts}/val_y.npy")
pics = torch.stack([Cuts(x, y, np.arange(200), False)[k][0] for k in range(200)])
with torch.inference_mode():
    want = net(pics).numpy()[:, 0]
with tempfile.TemporaryDirectory() as d:
    torch.onnx.export(net, pics[:1], f"{d}/net.onnx", input_names=["face"], output_names=["child"], opset_version=17, dynamo=False)
    subprocess.run(["onnx2tf", "-i", f"{d}/net.onnx", "-o", f"{d}/tf", "-n", "-tb", "tf_converter"], check=True, stdout=subprocess.DEVNULL)
    shutil.copy(glob.glob(f"{d}/tf/*float16.tflite")[0], out)
from ai_edge_litert.interpreter import Interpreter  # noqa: E402
i = Interpreter(out); i.allocate_tensors()
a, b = i.get_input_details()[0], i.get_output_details()[0]
print("input", a["shape"], a["dtype"], "output", b["shape"])
got = []
for p in pics.numpy():
    i.set_tensor(a["index"], p.transpose(1, 2, 0)[None]); i.invoke(); got.append(i.get_tensor(b["index"])[0, 0])
print("largest difference from PyTorch on 200 faces:", float(np.abs(np.array(got) - want).max()))
