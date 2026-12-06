"""Train the phone model: MobileNetV3 at 320px, one sigmoid output per dataset.TARGETS (6 from v4).

Loss per target: hard label when known (trusted Gemini labels, human positives), otherwise the
SigLIP teacher's soft label (ml/teacher.py fit -> ml/out/soft_labels.jsonl) at lower weight.
Preprocessing matches the app: keep aspect, pad right/bottom with black, RGB 0..1, ImageNet norm
(folded into the exported model). Fake-screenshot augmentation is applied with a fixed
probability that does not depend on the label, so the model cannot learn "UI => label".

    ml/.venv/Scripts/python ml/train_student.py --arch small --epochs 8 --out ml/out/student_small
"""
import argparse
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS as BASE_TARGETS, ZONE_TARGETS, _in_part, feed_test  # noqa: E402
# OUTPUTS=zones (guide v4, from v6): one more sigmoid per body zone after the 6 level outputs; the app
# derives levels from the zones. Old checkpoints keep their 5/6 outputs (load_net reads the width).
TARGETS = BASE_TARGETS + (ZONE_TARGETS if os.environ.get("OUTPUTS") == "zones" else [])
from exp0_eval import auc  # noqa: E402

SIZE = 320
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
except OSError:
    FONT = ImageFont.load_default()
HEB = "אבגדהוזחטיכלמנסעפצקרשת "


def letterbox(im, size=SIZE):
    im = im.copy()
    im.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size))
    canvas.paste(im, (0, 0))
    return canvas


def fake_screen(im, rng):
    """Paste the photo into a feed-like frame: bars, text lines, avatar dots. Label-independent."""
    w, h = im.size
    bg = (250, 250, 250) if rng.random() < 0.6 else (18, 18, 18)
    fg = (30, 30, 30) if bg[0] > 128 else (230, 230, 230)
    top, bot = int(h * rng.uniform(0.05, 0.25)), int(h * rng.uniform(0.05, 0.3))
    side = int(w * rng.uniform(0, 0.08))
    c = Image.new("RGB", (w + 2 * side, h + top + bot), bg)
    c.paste(im, (side, top))
    d = ImageDraw.Draw(c)
    r = max(6, top // 3)
    d.ellipse((8, top // 2 - r, 8 + 2 * r, top // 2 + r), fill=tuple(rng.randrange(256) for _ in range(3)))
    for y in range(top + h + 6, c.size[1] - 10, 28):
        d.text((10, y), "".join(rng.choice(HEB) for _ in range(rng.randrange(8, 40))), fill=fg, font=FONT)
    return c


LAYOUT_MARKERS = ("phone_synth", "ext_nude_synth", "web_train", "ext_web")


def is_layout_row(r):
    p = r.get("path", "").replace("\\", "/")
    return any(m in p for m in LAYOUT_MARKERS)


def augment(im, rng, is_layout=False):
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    # Avoid cropping out small subjects on pre-composed phone layouts (teacher labels are max over tiles).
    if not is_layout and rng.random() < 0.5:  # tile-like crop
        w, h = im.size
        s = rng.uniform(0.6, 1.0)
        cw, ch = int(w * s), int(h * rng.uniform(0.6, 1.0))
        x, y = rng.randrange(w - cw + 1), rng.randrange(h - ch + 1)
        im = im.crop((x, y, x + cw, y + ch))
    if not is_layout and rng.random() < 0.3:
        im = fake_screen(im, rng)
    if rng.random() < 0.3:  # downscale-upscale
        w, h = im.size
        f = rng.uniform(0.3, 0.7)
        im = im.resize((max(8, int(w * f)), max(8, int(h * f)))).resize((w, h))
    if rng.random() < 0.4:  # JPEG
        b = io.BytesIO()
        im.save(b, "JPEG", quality=rng.randrange(30, 85))
        im = Image.open(b).convert("RGB")
    if rng.random() < 0.1:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    return im


def deep_zoom(im, rng):
    """Deep-zoom crop (2%-25% area, matching kaggle_ft ZOOM_P) to cure face/hand/texture false covers."""
    w, h = im.size
    area = w * h * rng.uniform(0.02, 0.25)
    aspect = rng.uniform(0.6, 1.6)
    cw = max(16, min(w, int((area * aspect) ** 0.5)))
    ch = max(16, min(h, int((area / aspect) ** 0.5)))
    x = rng.randrange(max(1, w - cw + 1))
    y = rng.randrange(max(1, h - ch + 1))
    im = im.crop((x, y, x + cw, y + ch))
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im


def to_tensor(im):
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)
    return x


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, train, zoom_p=0.15):
        self.rows, self.train, self.zoom_p = rows, train, zoom_p

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = random.Random()
        im = Image.open(r["path"]).convert("RGB")
        y = torch.tensor([r[t] if r.get(t) is not None else r.get("soft_" + t, 0.5) for t in TARGETS],
                         dtype=torch.float32)
        # 1 = hard label, 0 = teacher soft label, -1 = neither (no loss). Until 4 Dec a target with neither
        # (t_strong on most rows: the ft teachers have 5 outputs) was trained toward 0.5.
        hard = torch.tensor([1.0 if r.get(t) is not None else 0.0 if r.get("soft_" + t) is not None else -1.0
                             for t in TARGETS])
        if self.train:
            layout = is_layout_row(r)
            # Deep zoom on photos with clear negative targets: a crop cannot add skin or people,
            # so confident 0 labels stay 0 while positive/uncertain targets are masked (-1).
            has_neg = ((hard == 1.0) & (y == 0.0)).any() or ((hard == 0.0) & (y < 0.05)).any()
            if not layout and self.zoom_p > 0 and has_neg and rng.random() < self.zoom_p:
                im = deep_zoom(im, rng)
                keep_neg = ((hard == 1.0) & (y == 0.0)) | ((hard == 0.0) & (y < 0.05))
                hard = torch.where(keep_neg, hard, torch.full_like(hard, -1.0))
            else:
                im = augment(im, rng, is_layout=layout)
            from torchvision.transforms import ColorJitter
            im = ColorJitter(0.3, 0.3, 0.3, 0.03)(im)
        x = to_tensor(letterbox(im))
        return x, y, hard


class Net(nn.Module):
    """Backbone + head; input RGB 0..1 (NCHW), normalization inside, sigmoid outputs."""

    def __init__(self, arch, n_out=None, attn_pool=False):
        super().__init__()
        from torchvision import models
        if arch == "small":
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        self.features = m.features
        c = m.classifier[0].in_features
        self.attn = nn.Sequential(nn.Conv2d(c, c // 4, 1), nn.Hardswish(), nn.Conv2d(c // 4, 1, 1)) if attn_pool else None
        in_dim = 3 * c if attn_pool else 2 * c
        self.head = nn.Sequential(nn.Linear(in_dim, 256), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(256, n_out or len(TARGETS)))
        self.register_buffer("mean", MEAN.view(1, 3, 1, 1))
        self.register_buffer("std", STD.view(1, 3, 1, 1))

    def forward(self, x, logits=False):
        f = self.features((x - self.mean) / self.std)
        pooled = [f.mean((2, 3)), f.amax((2, 3))]
        if self.attn is not None:
            a = torch.softmax(self.attn(f).flatten(2), dim=-1)   # [B, 1, H*W]
            pooled.append((f.flatten(2) * a).sum(-1))            # [B, C]
        z = self.head(torch.cat(pooled, 1))
        return z if logits else torch.sigmoid(z)


def load_net(ckpt, arch="small"):
    """A checkpoint with however many outputs it was trained with (v3: 5, v4: 6 incl. t_strong)."""
    sd = torch.load(ckpt, map_location="cpu")
    net = Net(arch, n_out=sd["head.3.weight"].shape[0], attn_pool="attn.0.weight" in sd)
    net.load_state_dict(sd)
    return net


def evaluate(net, rows, bs=64):
    net.eval()
    ps = []
    with torch.no_grad():
        for k in range(0, len(rows), bs):
            x = torch.stack([to_tensor(letterbox(Image.open(r["path"]).convert("RGB"))) for r in rows[k:k + bs]])
            ps.append(net(x.to(DEV)).cpu().numpy())
    p = np.concatenate(ps)
    if p.shape[1] < len(TARGETS):  # older model without the last targets: NaN columns
        p = np.concatenate([p, np.full((len(p), len(TARGETS) - p.shape[1]), np.nan)], 1)
    out = {}
    for j, t in enumerate(TARGETS):
        if np.isnan(p[:, j]).all():
            continue
        m = np.array([r.get(t) is not None for r in rows])
        y = np.array([r[t] for r in rows if r.get(t) is not None], dtype=float)
        out[t] = auc(p[m, j], y)
    return out, p


def human_crops():
    """The developer's own 23 labeled body crops (binary revealing) from stage 0. Test only."""
    lab = "ml/out/exp0/labels_binary_v1.json"
    res = "ml/out/exp0/siglip-base-patch16-224/results.json"
    if not (os.path.exists(lab) and os.path.exists(res)):
        return []
    L = json.load(open(lab, encoding="utf-8"))
    out = []
    for r in json.load(open(res)):
        if r["kind"] == "person" and L.get(r["id"]) in ("modest", "revealing"):
            out.append(dict(path="ml/out/exp0/crops/" + r["file"], t_reveal=int(L[r["id"]] == "revealing")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="small", choices=["small", "large"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--soft-weight", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=2.0,
                    help="temperature for soft-label distillation on logits (1.0 = plain BCE)")
    ap.add_argument("--zoom-p", type=float, default=0.15,
                    help="deep-zoom probability on non-layout photos (cures face/hand false covers)")
    ap.add_argument("--attn-pool", action="store_true",
                    help="add a lightweight spatial gated attention pooling head alongside mean+max")
    ap.add_argument("--pos-weight", default="1,1.5,3,2,4,3",
                    help="extra loss weight on positives per target (recall first: missing a revealing photo is worse)")
    ap.add_argument("--init", default="", help="start from this checkpoint")
    ap.add_argument("--max-per-epoch", type=int, default=0, help="subsample each epoch (pilots)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="ml/out/soft_labels.jsonl", help=".jsonl or .json list of rows")
    ap.add_argument("--test-json", default="", help="test rows as json (remote runs); default: dataset.feed_test()")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(8)
    os.makedirs(args.out, exist_ok=True)
    rows = (json.load(open(args.labels)) if args.labels.endswith(".json")
            else [json.loads(l) for l in open(args.labels)])
    test = json.load(open(args.test_json)) if args.test_json else feed_test(part="all")
    # The checkpoint is picked on the dev part only; the locked test part is logged, never used to choose.
    dev, test = _in_part(list(test), "dev"), _in_part(list(test), "test")
    crops = human_crops()
    # Rebalance: oversample rare positives and phone-layout nudity/hard negatives.
    w = np.ones(len(rows))
    for i, r in enumerate(rows):
        if r.get("t_reveal") == 1 or r.get("soft_t_reveal", 0) > 0.7:
            w[i] = max(w[i], 2.0)
        if r.get("t_manpart") == 1 or r.get("soft_t_manpart", 0) > 0.7:
            w[i] = max(w[i], 3.0)
        if r.get("t_nude") == 1 or r.get("soft_t_nude", 0) > 0.7:
            w[i] = max(w[i], 6.0 if is_layout_row(r) else 5.0)
        elif "ext_nude_synth" in r.get("path", "").replace("\\", "/"):
            w[i] = max(w[i], 3.0)   # nude-vs-bikini hard negatives in phone layouts
        pth = r.get("path", "").replace("\\", "/")
        if "synth_misalign/" in pth or "ext_web4/" in pth or "zones_claude2/" in pth:
            w[i] = max(w[i], 2.0)   # what the app really classifies: cut / misaligned / phone-layout crops (v7)
        elif "synth_neg/" in pth:
            w[i] = max(w[i], 1.5)   # screen furniture: flat, placeholders, chat, link cards
    n = args.max_per_epoch or len(rows)
    sampler = torch.utils.data.WeightedRandomSampler(w, n, replacement=True)
    dl = torch.utils.data.DataLoader(DS(rows, True, zoom_p=args.zoom_p), batch_size=args.bs, sampler=sampler,
                                     num_workers=args.workers, persistent_workers=True, drop_last=True)
    net = Net(args.arch, attn_pool=args.attn_pool).to(DEV)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu"))
    pw = [float(v) for v in args.pos_weight.split(",")]
    pw += [2.0] * (len(TARGETS) - len(pw))  # zone outputs (OUTPUTS=zones): rarer positives, weight 2
    pw = torch.tensor(pw[:len(TARGETS)]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl), pct_start=0.15)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    T = max(1.0, float(args.distill_temp))
    best, log = -1, []
    for ep in range(args.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for x, y, hard in dl:
            x, y, hard = x.to(DEV), y.to(DEV), hard.to(DEV)
            z = net(x, logits=True)
            is_hard = (hard > 0.5)
            is_soft = (hard >= -0.5) & ~is_hard
            # Hard labels: standard recall-weighted BCE.
            l_hard = bce(z, y) * (1 + (pw - 1) * y)
            # Soft labels: temperature-scaled distillation on logits preserves dark knowledge
            # (e.g. 0.001 modest vs 0.05 bikini) without pos_weight distortion.
            if T > 1.0:
                yt = torch.sigmoid(torch.logit(y.clamp(1e-5, 1.0 - 1e-5)) / T)
                l_soft = bce(z / T, yt) * (T * T)
            else:
                l_soft = bce(z, y)
            w_mask = torch.where(is_hard, torch.ones_like(hard),
                                 torch.where(is_soft, torch.full_like(hard, args.soft_weight), torch.zeros_like(hard)))
            l = torch.where(is_hard, l_hard, l_soft) * w_mask
            loss = l.sum() / w_mask.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        res, _ = evaluate(net, dev)
        res_test, _ = evaluate(net, test)
        line = dict(epoch=ep, loss=round(tot / len(dl), 4), sec=int(time.time() - t0),
                    **{k: round(v, 3) for k, v in res.items()},
                    **{"test_" + k: round(v, 3) for k, v in res_test.items()})
        if crops:
            line["crops_reveal"] = round(auc(evaluate_one(net, crops), np.array([c["t_reveal"] for c in crops], float)), 3)
        print(json.dumps(line), flush=True)
        log.append(line)
        score = np.nanmean([res["t_casual"], res["t_reveal"], res.get("t_nude", np.nan)])
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(args.out, "last.pt"))
        if score > best:
            best = score
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(args.out, "best.pt"))
    json.dump(dict(args=vars(args), log=log), open(os.path.join(args.out, "log.json"), "w"), indent=1)


def evaluate_one(net, rows):
    net.eval()
    with torch.no_grad():
        x = torch.stack([to_tensor(letterbox(Image.open(r["path"]).convert("RGB"))) for r in rows])
        return net(x.to(DEV)).cpu().numpy()[:, TARGETS.index("t_reveal")]


if __name__ == "__main__":
    main()
