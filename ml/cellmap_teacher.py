"""Teacher for the photo-cell map (23 Dec 2026): a pretrained MobileNetV4-medium with a small FPN, trained on the same
labeled screens as CellNet (ml/cellmap.py), then used to soft-label the unlabeled real phone screens we already have
(scan dumps of collect_v4.sh). CellNet then trains on them with `cellmap.py train --pseudo`. Same idea that worked for
the classifier (f19): the small model lacks real phone screens, not capacity. Runs on the PC only: whole phone
screens never leave it. Never shipped to the phone.

    ml/.venv/Scripts/python ml/cellmap_teacher.py train ml/out/cellmap_teacher1 [--epochs 10] [--n 2400]
    ml/.venv/Scripts/python ml/cellmap_teacher.py regions ml/out/cellmap_teacher1 --part test --thr 0.3
    ml/.venv/Scripts/python ml/cellmap_teacher.py label ml/out/cellmap_teacher1 <name>_imgs.npy <dump root> [<dump root> ...]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.abspath("ml"))
import cellmap as cm  # noqa: E402

BACKBONE = "mobilenetv4_conv_medium.e500_r256_in1k"


class Teacher(nn.Module):
    """Input: the 1/4-scale screen, RGB 0-1. Output: 2 logits (photo, avatar) per 32 screen px cell (stride 8)."""

    def __init__(self, pretrained=True, c=96):
        super().__init__()
        import timm
        self.enc = timm.create_model(BACKBONE, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        self.lat = nn.ModuleList(nn.Conv2d(k, c, 1) for k in self.enc.feature_info.channels())
        self.mix = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
                                 nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True))
        self.head = nn.Conv2d(c, 2, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h, w = -(-x.shape[2] // 8), -(-x.shape[3] // 8)
        f = self.enc((x - self.mean) / self.std)
        y = F.adaptive_avg_pool2d(self.lat[0](f[0]), (h, w)) + self.lat[1](f[1])[:, :, :h, :w]
        for l, z in zip(self.lat[2:], f[2:]):
            y = y + F.interpolate(l(z), size=(h, w), mode="bilinear", align_corners=False)
        return self.head(self.mix(y))


def load(path):
    m = Teacher(pretrained=False)
    m.load_state_dict(torch.load(path if path.endswith(".pt") else f"{path}/best.pt", map_location="cpu")["model"])
    return m.eval()


def prob(model, img):
    """Flip-averaged cell probabilities (2 x h x w) of one 1/4-scale uint8 screen."""
    x = cm._pad8(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()[None] / 255)
    w = x.shape[-1]
    if w % 8:
        raise SystemExit("width must be a multiple of 8")
    with torch.no_grad():
        p = torch.sigmoid(model(torch.cat([x, x.flip(-1)])))
    return ((p[0] + p[1].flip(-1)) / 2).numpy()


def train(out, epochs, n, synth_glob, lr, seed=0):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    trows, tdata = cm.load_split("train")
    drows, ddata = cm.load_split("dev")
    synth = cm.load_synth(synth_glob)
    if synth is None:
        raise SystemExit("no synthetic screens")
    ds = cm.TrainSet([(d[0], d[1]) for d in tdata], crop=(384, 256), n=n, seed=seed, synth=synth, synth_p=0.4)
    dl = torch.utils.data.DataLoader(ds, batch_size=12, shuffle=True, num_workers=0, drop_last=True)
    model = Teacher()
    enc = list(model.enc.parameters()); ids = {id(p) for p in enc}
    opt = torch.optim.AdamW([{"params": enc}, {"params": [p for p in model.parameters() if id(p) not in ids]}],
                            lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr / 4, lr], total_steps=epochs * len(dl), pct_start=0.1)
    best, log = 9, []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0
        for i, (x, t) in enumerate(dl):
            loss = cm.masked_loss(model(x), t)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item()
            if ep == 0 and i % 40 == 0:
                print(f"  it {i}/{len(dl)} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        model.eval()
        arrs = cm.cell_eval_arrays(drows, ddata, lambda r, img, m, wh: prob(model, img).max(0))
        thr = cm.thr_for_recall(arrs, 0.97); m = cm._metrics(arrs, thr)
        auc = cm._auc(np.concatenate([a[0] for a in arrs]), np.concatenate([a[1] for a in arrs]))
        print(f"ep {ep:2d} loss {tot / len(dl):.4f}  dev AUC {auc:.4f}  fp@97 {m['fp_rate']:.4f} thr {thr:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        log.append({"ep": ep, "auc": auc, "fp97": m["fp_rate"], "thr97": thr})
        json.dump(log, open(f"{out}/log.json", "w", newline="\n"), indent=1)
        ck = {"model": model.state_dict(), "ep": ep, "thr97": thr, "kind": "teacher"}
        torch.save(ck, f"{out}/last.pt")
        if m["fp_rate"] < best:
            best = m["fp_rate"]; torch.save(ck, f"{out}/best.pt")


def label(model_dir, out, roots, ens=None):
    """Soft photo / avatar masks (uint8 0-255, per cell) of every scan dump (540 x 1230 JPEG -> 1/4 scale).
    ens: a CellNet run dir whose probabilities are averaged in (the teacher alone misses more web photos)."""
    models = [load(model_dir)]
    if ens:
        ck = torch.load(f"{ens}/best.pt", map_location="cpu")
        m = cm.CellNet(tuple(ck["widths"]), down=4); m.load_state_dict(ck["model"]); models.append(m.eval())
    files = []
    for f in sorted(f for r in roots for f in glob.glob(f"{r}/*/*/screen.jpg")):
        try:
            if Image.open(f).size == (540, 1230):
                files.append(f.replace("\\", "/"))
        except OSError:  # still being pulled from the phone
            pass
    out = out.replace("_imgs.npy", "")  # memory-mapped by cellmap.load_synth
    imgs = np.lib.format.open_memmap(f"{out}_imgs.npy", "w+", np.uint8, (len(files), 616, 272, 3))
    probs = np.lib.format.open_memmap(f"{out}_masks.npy", "w+", np.uint8, (len(files), 2, 77, 34))
    t0 = time.time()
    for i, f in enumerate(files):
        a = np.asarray(Image.open(f).convert("RGB"))[::2, ::2]  # 1080 / 4 = 270 wide
        a = np.pad(a, ((0, 616 - a.shape[0]), (0, 272 - a.shape[1]), (0, 0)), mode="edge")
        imgs[i] = a
        probs[i] = (sum(prob(m, a) for m in models) / len(models) * 255).round().astype(np.uint8)
        if i % 300 == 0:
            print(f"  {i}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    imgs.flush(); probs.flush()
    json.dump(files, open(f"{out}_names.json", "w", newline="\n"))
    p = np.asarray(probs).max(1) / 255
    print(f"wrote {out}: {len(files)} screens; cells >0.5 {(p > .5).mean():.2f}, unsure 0.2-0.8 {((p > .2) & (p < .8)).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "label", "regions"]); ap.add_argument("out"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--synth", default="ml/out/cellmap_synth_d4/half_imgs.npy")
    ap.add_argument("--part", default="dev"); ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--ens", default=None, help="label: CellNet run dir to average with the teacher")
    a = ap.parse_args()
    cm.set_down(4); torch.set_num_threads(a.threads)
    if a.cmd == "train":
        train(a.out, a.epochs, a.n, a.synth, a.lr)
    elif a.cmd == "label":
        label(a.out, a.rest[0], a.rest[1:], a.ens)
    else:  # same table as regions_phone_bench.py, masks from the teacher
        import regions_phone_bench as b
        model = load(a.out)

        def masks(_, thr, rows):
            r = {}
            for row in rows:
                full = np.asarray(Image.open(row[0]).convert("RGB"))
                l, t, rr, bb = cm.content_of(full.shape[1], full.shape[0])
                sub = np.ascontiguousarray(full[t:bb:4, l:rr:4][: (bb - t) // 4, : (rr - l) // 4])
                r[row[0]] = prob(model, sub).max(0)[: sub.shape[0] // 8, : sub.shape[1] // 8] >= thr
            return r
        b.model_masks = masks
        sys.argv = ["x", "--part", a.part, "--only", "model", "--thr", str(a.thr)]
        b.main()


if __name__ == "__main__":
    main()
