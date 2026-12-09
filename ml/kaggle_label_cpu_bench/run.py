"""Kaggle CPU-only speed test: how fast do the fine-tuned teachers (ft3, ft7) label images without a GPU?

Takes 500 Open Images photos (first oi-fetch shard), scores them with each teacher on the CPU in four modes:
fp32 whole image, fp32 whole + 4 corner tiles (the label recipe in ml/kaggle_label), and the same two with
dynamic INT8 Linear layers (agreement with fp32 reported). Prints images/second per mode and the hours
needed for 100k images, so we can plan the teacher-labeling run inside the free CPU sessions (12 h each).
"""
import glob
import json
import os
import tarfile
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

N = 500
BS = 16
OUT = "/kaggle/working"
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
torch.set_num_threads(os.cpu_count())
print("cpus", os.cpu_count(), "torch", torch.__version__, flush=True)


class Net(torch.nn.Module):
    def __init__(self, n_out):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
        self.head = torch.nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


def images():
    tars = sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True))
    assert tars, "no oi shard"
    out = []
    with tarfile.open(tars[0]) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".jpg"):
                out.append(Image.open(tf.extractfile(m)).convert("RGB"))
                if len(out) == N:
                    break
    print("images", len(out), "from", tars[0], flush=True)
    return out


def batches(ims, tiles):
    for k in range(0, len(ims), BS):
        xs = []
        for im in ims[k:k + BS]:
            W, H = im.size
            w, h = int(W * .6), int(H * .6)
            crops = [im] + ([im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)] if tiles else [])
            xs += [TF(c) for c in crops]
        yield torch.stack(xs)


def run(net, ims, tiles):
    t0 = time.time()
    outs = []
    with torch.inference_mode():
        for x in batches(ims, tiles):
            outs.append(torch.sigmoid(net(x)).numpy())
    dt = time.time() - t0
    return len(ims) / dt, np.concatenate(outs)


def main():
    ims = images()
    res = {}
    for name in ("modesty-teacher-ft3", "modesty-teacher-ft7"):
        p = next(q for q in glob.glob("/kaggle/input/**/ft_last.pt", recursive=True) if f"/{name}/" in q)
        sd = torch.load(p, map_location="cpu")
        net = Net(sd["head.weight"].shape[0])
        net.load_state_dict(sd)
        net.eval()
        q8 = torch.ao.quantization.quantize_dynamic(net, {torch.nn.Linear}, dtype=torch.qint8).eval()
        run(net, ims[:BS], False)  # warm-up
        for tiles in (False, True):
            ips, ref = run(net, ims, tiles)
            ips8, p8 = run(q8, ims, tiles)
            diff = np.abs(ref - p8)
            key = f"{name} {'whole+4tiles' if tiles else 'whole'}"
            res[key] = dict(fp32_img_s=round(ips, 2), int8_img_s=round(ips8, 2),
                            fp32_h_per_100k=round(1e5 / ips / 3600, 1), int8_h_per_100k=round(1e5 / ips8 / 3600, 1),
                            int8_max_abs_diff=round(float(diff.max()), 4), int8_p99_abs_diff=round(float(np.quantile(diff, .99)), 4))
            print(key, json.dumps(res[key]), flush=True)
    json.dump(res, open(f"{OUT}/cpu_bench.json", "w"), indent=1)
    print("DONE", flush=True)


main()
