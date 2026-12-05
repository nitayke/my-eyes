"""Re-score the photo regions of phone dumps (apps/android-spike/tools/build/phone_test/<app>/<n>/) with
other models, to see whether a newer student or the fine-tuned teacher fixes what the phone got wrong.
The dumps are the user's screen: they stay on this PC (never packed, uploaded or sent to an API).

    ml/.venv/Scripts/python ml/phone_eval.py apps/android-spike/tools/build/phone_test [--sheet out.jpg]
Writes <root>/phone_scores.json {"<app>/<n>/<i>": {"region": [...], "phone": {...}, "<model>": [5]}}.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_student import letterbox, load_net, to_tensor  # noqa: E402

NAMES = ["w", "c", "r", "m", "n", "s"]


def teacher(ckpt):
    import torchvision.transforms as T
    from transformers import SiglipVisionModel

    class Net(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("model", sd)
    net = Net(sd["head.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    def score(im):  # max over the whole region and 4 corner tiles (60%), as in ml/kaggle_ft
        W, H = im.size
        w, h = int(W * .6), int(H * .6)
        crops = [im] + [im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)]
        with torch.no_grad():
            p = torch.sigmoid(net(torch.stack([tf(c) for c in crops]))).numpy()
        return p.max(0).round(3).tolist()
    return score


def student(ckpt):
    # path[@large][@224][@tiles]: an input size other than the trained 320; tiles = max(whole, 4 corner tiles 60%)
    ckpt, *opt = ckpt.split("@")
    size = next((int(o) for o in opt if o.isdigit()), None)
    tiles = "tiles" in opt
    arch = next((o for o in opt if not o.isdigit() and o != "tiles"), "small")
    net = load_net(ckpt, arch)
    net.eval()

    def one(im):
        with torch.no_grad():
            x = letterbox(im, size) if size else letterbox(im)
            return net(to_tensor(x)[None])[0].numpy()

    def score(im):
        p = one(im)
        if tiles:
            W, H = im.size
            w, h = int(W * .6), int(H * .6)
            for x in (0, W - w):
                for y in (0, H - h):
                    p = np.maximum(p, one(im.crop((x, y, x + w, y + h))))
        return p.round(3).tolist()
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--student", action="append", default=["v2=ml/out/kaggle_v2/out/best.pt"])
    ap.add_argument("--teacher", action="append", default=["ft1=ml/out/ft1/ft_last.pt"])
    ap.add_argument("--sheet")
    ap.add_argument("--only", help="score only this app folder")
    ap.add_argument("--screen-h", type=int, default=2460, help="long side of the phone screen (Redmi 13: 2460)")
    a = ap.parse_args()
    models = {k: student(v) for k, v in (s.split("=", 1) for s in a.student)}
    models.update({k: teacher(v) for k, v in (s.split("=", 1) for s in a.teacher)})
    out, crops = {}, []
    for scan in sorted(glob.glob(os.path.join(a.root, a.only or "*", "*", "scan.json"))):
        d = os.path.dirname(scan)
        s = json.load(open(scan, encoding="utf-8"))
        screen = Image.open(os.path.join(d, "screen.jpg")).convert("RGB")
        # the dump stores a downscaled screen; regions are in screen pixels (portrait or landscape)
        k = max(screen.size) / a.screen_h
        for i, m in enumerate(s.get("modesty", [])):
            x0, y0, x1, y1 = m["region"]
            if (x1 - x0) * (y1 - y0) < 200 * 200:
                continue
            im = screen.crop((round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)))
            key = os.path.relpath(d, a.root).replace("\\", "/") + f"/{i}"
            row = {"region": m["region"], "phone": {k: round(m[k], 3) for k in ("woman", "casual", "reveal", "man", "nude")}}
            for name, f in models.items():
                row[name] = f(im)
            out[key] = row
            crops.append((key, im, row))
            print(key, " | ".join(f"{n} " + " ".join(f"{NAMES[j]}{v:.2f}" for j, v in enumerate(row[n])) for n in models),
                  flush=True)
    prev = os.path.join(a.root, "phone_scores.json")
    if os.path.exists(prev):
        out = {**json.load(open(prev, encoding="utf-8")), **out}
    json.dump(out, open(prev, "w", newline="\n"), indent=1)
    if a.sheet:
        W, H = 300, 340
        sheet = Image.new("RGB", (W * 6, (H + 14 * (len(models) + 2)) * ((len(crops) + 5) // 6)), (20, 20, 20))
        for k, (key, im, row) in enumerate(crops):
            im = im.copy()
            im.thumbnail((W, H))
            x, y = (k % 6) * W, (k // 6) * (H + 14 * (len(models) + 2))
            sheet.paste(im, (x, y))
            dr = ImageDraw.Draw(sheet)
            p = row["phone"]
            lines = [key, f"phone r{p['reveal']:.2f} w{p['woman']:.2f}"] + [
                f"{n} r{row[n][2]:.2f} w{row[n][0]:.2f} c{row[n][1]:.2f} n{row[n][4]:.2f}" for n in models]
            for j, t in enumerate(lines):
                dr.text((x + 2, y + H + 14 * j), t, fill=(255, 255, 0))
        sheet.save(a.sheet, quality=85)


if __name__ == "__main__":
    main()
