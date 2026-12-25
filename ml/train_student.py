"""Train the phone model: MobileNetV3 at 320px, one sigmoid output per dataset.TARGETS (6 from v4).

Loss per target: hard label when known (trusted Gemini labels, human positives), otherwise the
SigLIP teacher's soft label (ml/teacher.py fit -> ml/out/soft_labels.jsonl) at lower weight.
Preprocessing matches the app: keep aspect, pad right/bottom with black, RGB 0..1, ImageNet norm
(folded into the exported model). Fake-screenshot augmentation is applied with a fixed
probability that does not depend on the label, so the model cannot learn "UI => label".

    ml/.venv/Scripts/python ml/train_student.py --arch small --epochs 8 --out ml/out/student_small
"""
import argparse
import collections
import copy
import io
import json
import os
import queue
import random
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS as BASE_TARGETS, ZONE_TARGETS, _in_part, feed_test  # noqa: E402
# OUTPUTS=zones (guide v4, from v6): one more sigmoid per body zone after the 6 level outputs; the app
# derives levels from the zones. Old checkpoints keep their 5/6 outputs (load_net reads the width).
TARGETS = BASE_TARGETS + (ZONE_TARGETS if os.environ.get("OUTPUTS") == "zones" else [])
from exp0_eval import auc  # noqa: E402

SIZE = int(os.environ.get("SIZE", "320"))  # env SIZE: evaluate a 320-trained net at another input size
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
except OSError:
    FONT = ImageFont.load_default()
HEB = "אבגדהוזחטיכלמנסעפצקרשת "


# LETTERBOX=stretch scales every image so its long side is exactly `size` (up or down), like the app
# (Modesty.fillTile). Default "pad" only shrinks: a smaller image sits at its own size in the black canvas.
LETTERBOX = os.environ.get("LETTERBOX", "pad")


# CANVAS_SHAPE=L (with LETTERBOX=stretch): a wide or tall photo is squeezed until its long side is at most L times its short side; 1 = it always fills the whole input, as the
# teachers see it. A 16:9 photo in a letterbox gets 180 of 320 rows, and f30a scored wide regions far too low (24 Dec 2026).
SHAPE = float(os.environ.get("CANVAS_SHAPE", "99"))


def fit(w, h, size):
    """Width and height of a photo on the canvas."""
    if LETTERBOX != "stretch":
        f = min(1.0, size / max(w, h))
        return max(1, round(w * f)), max(1, round(h * f))
    if w >= h:
        return size, max(1, round(size / min(w / h, SHAPE)))
    return max(1, round(size / min(h / w, SHAPE))), size


def letterbox(im, size=None):
    size = size or SIZE  # read at call time, so a caller can change train_student.SIZE
    im = im.copy()
    if LETTERBOX == "stretch" and im.size != fit(*im.size, size):
        im = im.resize(fit(*im.size, size), Image.BILINEAR)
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


def fake_ui_positive(im, rng):
    """Paste a real photo into UI-like frames (dark side bars, circular avatar + text, link card)
    so the student stops over-generalizing 'UI-looking => 0' from synth_neg (v7 feed-slice fix)."""
    w, h = im.size
    mode = rng.randrange(3)
    if mode == 0:  # dark side bars (vertical photo/video pillarboxed)
        bar = max(16, int(w * rng.uniform(0.15, 0.35)))
        c = Image.new("RGB", (w + 2 * bar, h), (rng.randrange(25), rng.randrange(25), rng.randrange(25)))
        c.paste(im, (bar, 0))
        return c
    bg = (248, 248, 248) if rng.random() < 0.6 else (24, 24, 24)
    fg = (30, 30, 30) if bg[0] > 128 else (230, 230, 230)
    if mode == 1:  # story/chat circular avatar + label below
        sz = rng.randrange(96, 180)
        sq = im.resize((sz, sz))
        mask = Image.new("L", (sz, sz), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, sz - 1, sz - 1), fill=255)
        pad = 14
        c = Image.new("RGB", (sz + 2 * pad, sz + 2 * pad + 32), bg)
        c.paste(sq, (pad, pad), mask)
        ImageDraw.Draw(c).text((pad, sz + pad + 4), "".join(rng.choice(HEB) for _ in range(rng.randrange(4, 12))), fill=fg, font=FONT)
        return c
    # link card: thumbnail on right/left + headline text
    tw = rng.randrange(120, 200)
    th = max(90, int(tw * h / max(w, 1)))
    th = min(th, 220)
    thumb = im.resize((tw, th))
    cw = tw + rng.randrange(140, 240)
    c = Image.new("RGB", (cw, th + 20), bg)
    right = rng.random() < 0.5
    c.paste(thumb, (cw - tw - 10 if right else 10, 10))
    tx = 12 if right else tw + 20
    d = ImageDraw.Draw(c)
    for y in range(16, th, 28):
        d.text((tx, y), "".join(rng.choice(HEB) for _ in range(rng.randrange(6, 18))), fill=fg, font=FONT)
    return c


def augment(im, rng, is_layout=False, info=None, looks=None):
    """looks = (share, other photos): that share of the images becomes a region of a phone screen (ml/phone_look.py), and nothing gets the old grey frames."""
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if info is not None:
        info["clean"] = im  # the teacher's view when no crop follows (--mix)
    look = looks is not None and rng.random() < looks[0]
    if look:
        import phone_look
        try:
            im = phone_look.look(im, rng, looks[1])
        except Exception as e:  # noqa: BLE001  one odd image must not end a training of many hours
            print("phone_look failed:", im.size, repr(e)[:200], flush=True)
        info["clean"], info["cropped"], info["look"] = im, True, True  # the teachers score the finished region
    # Avoid cropping out small subjects on pre-composed phone layouts (older teacher labels were max over corner tiles).
    if not is_layout and not look and rng.random() < 0.5:  # tile-like crop
        w, h = im.size
        s = rng.uniform(0.6, 1.0)
        cw, ch = int(w * s), int(h * rng.uniform(0.6, 1.0))
        x, y = rng.randrange(w - cw + 1), rng.randrange(h - ch + 1)
        im = im.crop((x, y, x + cw, y + ch))
        if info is not None:
            info["cropped"] = True
            info["clean"] = im  # the crop before the label-preserving degradations (teacher view, crops-only mode)
    if not is_layout and looks is None:
        u = rng.random()
        if u < 0.25:
            im = fake_screen(im, rng)
        elif u < 0.37:
            im = fake_ui_positive(im, rng)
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


def to_u8(im):
    return torch.from_numpy(np.array(im, dtype=np.uint8)).permute(2, 0, 1)


JITTER = (0.3, 0.3, 0.3, 0.03)  # brightness, contrast, saturation, hue: the ColorJitter of every run so far


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]


def _hue(x, d):
    """Shift the hue of RGB 0..1 images [B,3,H,W] by d [B,1,1,1] turns (through HSV, as PIL)."""
    mx, i = x.max(1)
    c = mx - x.min(1).values
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    cc = torch.where(c == 0, torch.ones_like(c), c)
    h = torch.where(i == 0, ((g - b) / cc) % 6, torch.where(i == 1, (b - r) / cc + 2, (r - g) / cc + 4)) / 6
    h = ((torch.where(c == 0, torch.zeros_like(h), h) + d[:, 0]) % 1.0) * 6
    k = (torch.tensor([5.0, 3.0, 1.0], device=x.device).view(1, 3, 1, 1) + h[:, None]) % 6
    return mx[:, None] - c[:, None] * torch.minimum(k, 4 - k).clamp(0, 1)


def color_ops(x, f, order, mask):
    """x RGB 0..1; f [B,4] = brightness, contrast, saturation factors and hue shift; mask [B,1,H,W] = 1 on the photo."""
    f = f.view(len(x), 4, 1, 1)
    for op in order:
        if op == 0:
            x = x * f[:, 0:1]
        elif op == 1:
            m = (_gray(x) * mask).sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True).clamp(min=1)
            x = m + (x - m) * f[:, 1:2]
        elif op == 2:
            g = _gray(x)
            x = g + (x - g) * f[:, 2:3]
        else:
            x = _hue(x, f[:, 3:4])
        x = x.clamp(0, 1)
    return x * mask


def gpu_jitter(x, wh, groups=6, orders=None):
    """ColorJitter(*JITTER) for a uint8 letterboxed batch, on its device (--fast-data). In PIL it took half of the worker
    time, and the 4 Kaggle CPUs were the bottleneck of every run. Factors are per image; the random order of the four
    operations is per group of images (`orders` = fixed ones, one per group). wh = photo size inside the black canvas, so the padding stays black."""
    orders = orders or [torch.randperm(4).tolist() for _ in range(groups)]
    groups = len(orders)
    x = x.float() / 255
    ax = torch.arange(x.shape[-1], device=x.device)
    mask = ((ax[None, None, :] < wh[:, 0, None, None]) & (ax[None, :, None] < wh[:, 1, None, None]))[:, None].float()
    span = torch.tensor(JITTER, device=x.device)
    f = (torch.rand(len(x), 4, device=x.device) * 2 - 1) * span + torch.tensor([1.0, 1.0, 1.0, 0.0], device=x.device)
    return torch.cat([color_ops(a, b, o, c)
                      for a, b, c, o in zip(x.chunk(groups), f.chunk(groups), mask.chunk(groups), orders)])


def blend(x, xt, wh, share):
    """--mix: about `share` of the batch is blended in pairs, weight 0.5-1.0, with the same partner and weight in the student's views x and in the
    teacher's clean views xt (both float, changed in place). Partners have a similar shape, so the photos lie on each other in both views alike.
    A blend is never seen twice, so there is nothing to memorize. Returns the mask of the blended samples; only the teacher can label them."""
    pairs = torch.argsort(wh[:, 0] / wh[:, 1])[:len(x) // 2 * 2].view(-1, 2)
    i, j = pairs[torch.rand(len(pairs)) < share].T
    mixed = torch.zeros(len(x), dtype=torch.bool)
    if len(i):
        weights = 0.5 + 0.5 * torch.rand(2, len(i), 1, 1, 1)
        for v in (x, xt):
            (la, lb), m, n = weights.to(v.device), i.to(v.device), j.to(v.device)
            a, b = v[m], v[n]
            v[m], v[n] = la * a + (1 - la) * b, lb * b + (1 - lb) * a
        mixed[i] = mixed[j] = True
    return mixed


class Ahead:
    """Prepares the next batches with fn in a background thread (--fast-data), so jitter and teacher run while the student trains."""

    def __init__(self, it, fn, n=3):
        self.q, self.stop = queue.Queue(n), threading.Event()

        def put(v):
            while not self.stop.is_set():
                try:
                    return self.q.put(v, timeout=1)
                except queue.Full:
                    pass

        def work():
            try:
                for b in it:
                    if self.stop.is_set():
                        return
                    put(fn(b))
                put(None)
            except BaseException as e:  # noqa: BLE001 - raised again in the training loop
                put(e)
        self.th = threading.Thread(target=work, daemon=True)
        self.th.start()

    def __iter__(self):
        try:
            while (b := self.q.get()) is not None:
                if isinstance(b, BaseException):
                    raise b
                yield b
        finally:
            self.stop.set()


def teacher_targets(teacher, tdev, xt, y, hard, use_t):
    """--fast-data: the teacher (maybe on a second GPU) scores the views (uint8, or float 0..1) flagged in use_t; trusted labels win.
    Same rule as the crops-only branch of the training loop. Returns y, pure_t on y's device."""
    k = use_t % 2 > 0.5
    use, dev = k.to(y.device), y.device
    if k.any():
        v = xt[k.to(xt.device)].to(tdev, non_blocking=True)
        v = ((v.float() / 255 if v.dtype == torch.uint8 else v) - 0.5) / 0.5
        with torch.amp.autocast("cuda", enabled=tdev != "cpu"):
            p = torch.sigmoid(teacher(v).float())
        y_t = y.clone()
        y_t[use] = p.to(dev)
        y = torch.where((hard > 0.5) | ~use[:, None], y, y_t)
    return y, (use_t > 1.5).to(dev)


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, train, zoom_p=0.15, emb=None, online=False, online_crops=False, fast=False, clean_all=False, looks=0.0):
        self.rows, self.train, self.zoom_p, self.emb, self.online = rows, train, zoom_p, emb, online
        # online_crops: the teacher labels only views whose CONTENT changed (tile crop, deep zoom), and sees the
        # crop before fake screen/UI, downscale, JPEG, blur and jitter: ft7 misses ~2x the positives on those
        # degraded views (ml/teacher_aug_check.py). Other views keep the precomputed clean-image labels.
        self.online_crops = online_crops
        self.emb_dim = emb.shape[1] if emb is not None else 0
        self.fast = fast  # --fast-data: uint8 views; colour jitter and normalisation run on the GPU
        self.clean_all = clean_all  # --mix: a blend needs the teacher's view of every image, not only of the cropped ones
        self.looks = looks  # share of the public photos that are put into an imitated phone screen (real phone regions stay as they are)
        self.recent = collections.deque(maxlen=12)  # the last public photos of this worker: the cards next to the photo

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
        zoomed = False
        info = {}
        if self.train:
            layout = is_layout_row(r)
            # Deep zoom on photos with clear negative targets: a crop cannot add skin or people,
            # so confident 0 labels stay 0 while positive/uncertain targets are masked (-1).
            has_neg = ((hard == 1.0) & (y == 0.0)).any() or ((hard == 0.0) & (y < 0.05)).any()
            if not layout and self.zoom_p > 0 and has_neg and rng.random() < self.zoom_p:
                im = deep_zoom(im, rng)
                zoomed = True
                info["clean"] = im
                keep_neg = ((hard == 1.0) & (y == 0.0)) | ((hard == 0.0) & (y < 0.05))
                hard = torch.where(keep_neg, hard, torch.full_like(hard, -1.0))
            else:
                looks = None
                if self.looks > 0:
                    public = not layout and "/phone_train/" not in r["path"].replace("\\", "/")
                    looks = (self.looks if public else 0.0, list(self.recent))
                    if public:
                        near = im.copy()
                        near.thumbnail((360, 360))
                        self.recent.append(near)
                im = augment(im, rng, is_layout=layout, info=info, looks=looks)
            if not self.fast:
                from torchvision.transforms import ColorJitter
                im = ColorJitter(*JITTER)(im)
        extra = ()
        if self.fast:
            box = letterbox(im)
            f = min(1.0, SIZE / max(im.size))  # photo size inside the canvas
            extra = (torch.tensor([max(1, round(im.width * f)), max(1, round(im.height * f))]),)
            x = to_u8(box)
        else:
            x = to_tensor(letterbox(im))
        if self.online and self.online_crops:
            # use_t: 1 = the online teacher scores this view; +2 = `pure_teacher` row (f15 pack): no TA blending
            pure = 2.0 if r.get("pure_teacher") else 0.0
            if not (zoomed or info.get("cropped")):  # content unchanged: precomputed labels, no teacher
                empty = torch.zeros(3, 224, 224, dtype=torch.uint8 if self.fast else torch.float32)
                if self.clean_all:
                    empty = to_u8(info["clean"].resize((224, 224), Image.BICUBIC))
                return (x, y, hard, empty, torch.tensor(pure)) + extra
            orig_hard = torch.tensor([1.0 if r.get(t) is not None else 0.0 for t in TARGETS])
            hard = torch.where((orig_hard == 1.0) & (y == 0.0), torch.ones_like(hard), torch.zeros_like(hard))
            if info.get("look"):  # the cards around it may show what the photo does not
                hard = torch.zeros_like(hard)
            xt = info["clean"].resize((224, 224), Image.BICUBIC)
            xt = to_u8(xt) if self.fast else (to_tensor(xt) - 0.5) / 0.5
            return (x, y, hard, xt, torch.tensor(1.0 + pure)) + extra
        if self.online:
            # Consistent teacher: the teacher scores exactly this view (after crop, fake screen, JPEG, jitter),
            # resized to 224 as it was trained (kaggle_ft EVAL_TF). Every target without a trusted hard label
            # gets the teacher's score; on a cropped view a hard POSITIVE may be cut away, so it goes to the
            # teacher too (hard negatives stay: a crop cannot add skin or people).
            orig_hard = torch.tensor([1.0 if r.get(t) is not None else 0.0 for t in TARGETS])
            if zoomed or info.get("cropped"):
                keep = (orig_hard == 1.0) & (y == 0.0)
            else:
                keep = orig_hard == 1.0
            hard = torch.where(keep, torch.ones_like(hard), torch.zeros_like(hard))
            xt = (to_tensor(im.resize((224, 224), Image.BICUBIC)) - 0.5) / 0.5
            return x, y, hard, xt, torch.tensor(1.0)
        if self.emb is not None:
            eidx = r.get("emb_idx")
            if eidx is not None and not zoomed and 0 <= eidx < len(self.emb):
                t_emb = torch.from_numpy(np.array(self.emb[eidx], dtype=np.float32))
                emb_ok = torch.tensor(1.0, dtype=torch.float32)
            else:
                t_emb = torch.zeros(self.emb_dim, dtype=torch.float32)
                emb_ok = torch.tensor(0.0, dtype=torch.float32)
            return x, y, hard, t_emb, emb_ok
        return x, y, hard


MV4_V7HEAD = {"mv4s": "mobilenetv4_conv_small", "mv4m": "mobilenetv4_conv_medium"}


class Net(nn.Module):
    """Backbone + head; input RGB 0..1 (NCHW), normalization inside, sigmoid outputs."""

    def __init__(self, arch, n_out=None, attn_pool=False, feat_dim=0, pretrained=True, timm_tag=""):
        super().__init__()
        self.arch = arch
        self.backbone = None
        self.features = None
        self.attn = None
        if arch in MV4_V7HEAD:
            # MobileNetV4 backbone with v7's head (mean + max pool over the last feature map + MLP), not v8's
            # single Linear on timm's pooled 1280-d vector (v8 lost nudity; the head was one suspect).
            import timm
            name = MV4_V7HEAD[arch] + (f".{timm_tag}" if timm_tag else "")  # tag = which pretrained weights
            self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
            c = self.backbone.num_features
            self.attn = nn.Sequential(nn.Conv2d(c, c // 4, 1), nn.Hardswish(), nn.Conv2d(c // 4, 1, 1)) if attn_pool else None
            in_dim = 3 * c if attn_pool else 2 * c
            self.head = nn.Sequential(nn.Linear(in_dim, 256), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(256, n_out or len(TARGETS)))
        elif arch == "mv4_small":
            import timm
            self.backbone = timm.create_model("mobilenetv4_conv_small", pretrained=pretrained, num_classes=0)
            in_dim = 1280
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_dim, n_out or len(TARGETS)))
        else:
            from torchvision import models
            if arch == "small":
                m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            else:
                m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
            self.features = m.features
            c = m.classifier[0].in_features
            self.attn = nn.Sequential(nn.Conv2d(c, c // 4, 1), nn.Hardswish(), nn.Conv2d(c // 4, 1, 1)) if attn_pool else None
            in_dim = 3 * c if attn_pool else 2 * c
            self.head = nn.Sequential(nn.Linear(in_dim, 256), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(256, n_out or len(TARGETS)))
        self.feat_proj = nn.Linear(in_dim, feat_dim) if feat_dim > 0 else None
        self.register_buffer("mean", MEAN.view(1, 3, 1, 1))
        self.register_buffer("std", STD.view(1, 3, 1, 1))

    def forward(self, x, logits=False, return_feat=False):
        xn = (x - self.mean) / self.std
        if self.backbone is not None and self.arch == "mv4_small":
            h = self.backbone.forward_head(self.backbone.forward_features(xn), pre_logits=True)
        else:
            f = self.backbone.forward_features(xn) if self.backbone is not None else self.features(xn)
            pooled = [f.mean((2, 3)), f.amax((2, 3))]
            if self.attn is not None:
                a = torch.softmax(self.attn(f).flatten(2), dim=-1)   # [B, 1, H*W]
                pooled.append((f.flatten(2) * a).sum(-1))            # [B, C]
            h = torch.cat(pooled, 1)
        z = self.head(h)
        out = z if logits else torch.sigmoid(z)
        return (out, h) if return_feat else out


class Preserve(nn.Module):
    """Keeps the ImageNet object knowledge while the student learns modesty (f22). The target is the frozen start backbone's
    mean + max pooled features, standardized per channel, so the loss is the share of their variance that a linear map of
    the student's pooled features cannot predict. The student may add features; it may not erase these."""

    def __init__(self, net):
        super().__init__()
        if net.backbone is None or net.arch not in MV4_V7HEAD:
            raise SystemExit("--preserve supports the mv4s / mv4m archs only")
        self.ref = copy.deepcopy(net.backbone).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", net.mean.clone())
        self.register_buffer("std", net.std.clone())
        self.dim = 2 * net.backbone.num_features
        self.norm_t = nn.BatchNorm1d(self.dim, affine=False)
        self.proj = nn.Linear(net.head[0].in_features, self.dim)

    def train(self, mode=True):
        super().train(mode)
        self.ref.eval()  # the reference never updates its batch-norm statistics
        return self

    def forward(self, x, h):
        with torch.no_grad():
            f = self.ref.forward_features((x - self.mean) / self.std).float()
            t = self.norm_t(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))
        with torch.amp.autocast(x.device.type, enabled=False):
            return F.mse_loss(self.proj(h.float()), t)


def load_teacher(ckpt):
    """Fine-tuned SigLIP-base teacher (ml/kaggle_ft Net): 15 outputs in TARGETS order with OUTPUTS=zones. `.size` = its input size, read from its table of positions (ft15: 320)."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    class Teacher(nn.Module):
        def __init__(self, n, size):
            super().__init__()
            cfg = SiglipVisionConfig.from_pretrained("google/siglip-base-patch16-224")
            cfg.image_size = self.size = size
            self.enc = SiglipVisionModel(cfg)
            self.head = nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    class OnDirection(nn.Module):
        """The last layer of a teacher that was never fine-tuned (ml/probe_teacher.py): it reads the direction of the vector, scaled to one length."""

        def __init__(self, head, length):
            super().__init__()
            self.head, self.length = head, length

        def forward(self, v):
            return self.head(v / v.float().norm(dim=-1, keepdim=True).to(v.dtype) * self.length)

    sd = torch.load(ckpt, map_location="cpu")
    sd = dict(sd.get("model", sd))
    unit = sd.pop("unit", None)
    if sd["head.weight"].shape[0] != len(TARGETS):
        raise SystemExit(f"teacher has {sd['head.weight'].shape[0]} outputs, student targets {len(TARGETS)} (OUTPUTS=zones?)")
    table = next(v for k, v in sd.items() if k.endswith("position_embedding.weight"))
    net = Teacher(sd["head.weight"].shape[0], round(len(table) ** 0.5) * 16)
    net.load_state_dict(sd)
    if unit is not None:
        net.head = OnDirection(net.head, float(unit))
    return net.eval()


class MeanTeacher(nn.Module):
    """Average (mean of the logits) of several teachers. w = per teacher [weight, weight for t_casual and t_reveal]: ft8 learned the old level 3, where
    sleeves counted, so it gets less there. `devs` spreads the teachers over the GPUs; calls are asynchronous, so the GPUs work at the same time."""

    def __init__(self, nets, w, devs):
        super().__init__()
        if not len(nets) == len(w) == len(devs):
            raise SystemExit(f"{len(nets)} teachers, {len(w)} weights, {len(devs)} devices")
        w = torch.tensor([[b if t in ("t_casual", "t_reveal") else a for t in TARGETS] for a, b in w], dtype=torch.float32)
        self.w, self.devs = (w / w.sum(0)).to(devs[0]), devs
        self.nets = nn.ModuleList(n.to(d) for n, d in zip(nets, devs))

    def forward(self, x):
        z = [n(x.to(d, non_blocking=True)).float().clamp(-7.6, 7.6) for n, d in zip(self.nets, self.devs)]
        return sum(w * v.to(self.w.device) for w, v in zip(self.w, z))


def load_teachers(paths, weights, tdev, dev):
    """--teacher a.pt,b.pt,c.pt with --teacher-w 1:1,1:2,1:2. With a second GPU (tdev) the student's own GPU takes the smaller half."""
    paths = paths.split(",")
    if len(paths) == 1:
        return load_teacher(paths[0]).to(tdev)
    w = [[float(v) for v in t.split(":")] for t in weights.split(",")] if weights else [[1.0, 1.0]] * len(paths)
    k = len(paths) // 2 if tdev != dev else 0
    return MeanTeacher([load_teacher(q) for q in paths], w, [tdev] * (len(paths) - k) + [dev] * k).eval()


def load_net(ckpt, arch="small"):
    """A checkpoint with however many outputs it was trained with (v3: 5, v4: 6, v6+: 15)."""
    sd = torch.load(ckpt, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("feat_proj.")}
    if any(k.startswith("backbone.") for k in sd):
        if "head.3.weight" not in sd:
            arch = "mv4_small"   # v8: single Linear head
        else:                    # v7 head: conv-small has ~2.5M backbone params, conv-medium ~8.4M
            arch = "mv4m" if sum(v.numel() for k, v in sd.items() if k.startswith("backbone.")) > 5e6 else "mv4s"
    n_out = sd["head.1.weight"].shape[0] if "head.1.weight" in sd else sd["head.3.weight"].shape[0]
    net = Net(arch, n_out=n_out, attn_pool="attn.0.weight" in sd, pretrained=False)
    net.load_state_dict(sd, strict=True)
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


def pick_score(res, p, rows):
    """Checkpoint score (20 Dec 2026): mean AUC of (a) the app's L2 rule nude | (woman & strong), as
    max(nude, min(woman, strong)), against the L2 label (t_reveal or t_nude), (b) t_woman, (c) t_nude.
    The dev rows have no t_strong labels, hence the rule-vs-L2 AUC. The old score (mean of t_casual, t_reveal,
    t_nude) ignored t_woman and t_strong, the outputs the app's rule is built on. Returns (score, rule_auc)."""
    col = {t: i for i, t in enumerate(TARGETS)}

    def c(t, fallback=None):
        v = p[:, col[t]] if t in col else None
        if v is None or np.isnan(v).all():
            return c(fallback) if fallback else np.zeros(len(p))
        return v
    rule = np.maximum(c("t_nude"), np.minimum(c("t_woman"), c("t_strong", "t_reveal")))
    y = [1 if (r.get("t_reveal") == 1 or r.get("t_nude") == 1) else 0 if r.get("t_reveal") == 0 else None
         for r in rows]
    m = np.array([v is not None for v in y])
    rule_auc = auc(rule[m], np.array([v for v in y if v is not None], dtype=float)) if m.any() else np.nan
    return float(np.nanmean([rule_auc, res.get("t_woman", np.nan), res.get("t_nude", np.nan)])), rule_auc


def old_score(res):
    return float(np.nanmean([res.get("t_casual", np.nan), res.get("t_reveal", np.nan), res.get("t_nude", np.nan)]))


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


def sample_weights(rows, boost_ids="", boost=5.0):
    # Rebalance: oversample rare positives and phone-layout nudity.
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
            w[i] = max(w[i], 2.0)   # what the app really classifies: cut / misaligned / phone-layout crops
        elif "synth_neg/" in pth:
            w[i] = max(w[i], 1.0)   # v8: lowered from 1.5 to prevent over-learning "UI => 0"
        if r.get("sample_w"):
            w[i] = max(w[i], float(r["sample_w"]))   # per-row weight set by a pack (f15 disagreement pack)
        # (v7_err hard-example re-weighting removed 20 Dec 2026: soft_labels_ft8.json has no v7_err, so it was dead code)
    if boost_ids:  # hard-case packs (15 Dec 2026), matched by file name so Kaggle paths need not match the PC's
        ids = set(json.load(open(boost_ids)))
        hit = [i for i, r in enumerate(rows)
               if r.get("trusted") and os.path.basename(r.get("path", "").replace("\\", "/")) in ids]
        for i in hit:
            w[i] = max(w[i], boost)
        print(f"boost: {len(hit)} trusted rows x{boost} ({len(ids)} ids)", flush=True)
    return w


def loss_weights(pos_weight, zone_weight, dev):
    """Per output: extra weight on hard positives, and the weight of its loss (zone outputs: --zone-weight)."""
    pw = [float(v) for v in pos_weight.split(",")]
    pw += [2.0] * (len(TARGETS) - len(pw))  # zone outputs (OUTPUTS=zones): rarer positives, weight 2
    # Per-output loss weight: the 6 level outputs 1.0, zone outputs --zone-weight (the app reads only the first 6).
    out_w = torch.ones(len(TARGETS))
    out_w[len(BASE_TARGETS):] = zone_weight
    return torch.tensor(pw[:len(TARGETS)]).to(dev), out_w.to(dev)


def distill_loss(z, y, hard, pw, out_w, T=2.0, soft_weight=1.0):
    """z logits, y targets, hard: 1 = trusted label, 0 = teacher's soft label, -1 = no loss."""
    bce = F.binary_cross_entropy_with_logits
    is_hard = (hard > 0.5)
    is_soft = (hard >= -0.5) & ~is_hard
    # Hard labels: standard recall-weighted BCE.
    l_hard = bce(z, y, reduction="none") * (1 + (pw - 1) * y)
    # Soft labels: temperature-scaled distillation on logits preserves dark knowledge
    # (e.g. 0.001 modest vs 0.05 bikini) without pos_weight distortion.
    if T > 1.0:
        yt = torch.sigmoid(torch.logit(y.clamp(1e-5, 1.0 - 1e-5)) / T)
        l_soft = bce(z / T, yt, reduction="none") * (T * T)
    else:
        l_soft = bce(z, y, reduction="none")
    w_mask = torch.where(is_hard, torch.ones_like(hard),
                         torch.where(is_soft, torch.full_like(hard, soft_weight), torch.zeros_like(hard)))
    w_mask = w_mask * out_w
    l = torch.where(is_hard, l_hard, l_soft) * w_mask
    return l.sum() / w_mask.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="small", choices=["small", "large", "mv4_small", "mv4s", "mv4m"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--soft-weight", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=2.0,
                    help="temperature for soft-label distillation on logits (1.0 = plain BCE)")
    ap.add_argument("--feat-emb", default="", help="optional teacher_emb.npy for Feature Distillation")
    ap.add_argument("--feat-weight", type=float, default=0.5, help="cosine loss weight for Feature Distillation")
    ap.add_argument("--ta-ckpt", default="", help="optional CNN teacher-assistant checkpoint (e.g. mv4m f11_ema) for soft-label blending + online feature distillation")
    ap.add_argument("--ta-alpha", type=float, default=0.5, help="blend weight of TA soft probs with teacher soft labels (0..1)")
    ap.add_argument("--ta-feat-weight", type=float, default=0.5, help="cosine feature distillation weight against TA pooled features (0 = disabled)")
    ap.add_argument("--preserve", type=float, default=0.0, help="f22: weight of the feature-preservation loss. A linear map of the "
                    "student's pooled features must predict those of a frozen ImageNet copy of its backbone on the same view (0 = off)")
    ap.add_argument("--ema", type=float, default=0.998, help="EMA decay (0 = disabled)")
    ap.add_argument("--zoom-p", type=float, default=0.15,
                    help="deep-zoom probability on non-layout photos (cures face/hand false covers)")
    ap.add_argument("--attn-pool", action="store_true",
                    help="add a lightweight spatial gated attention pooling head alongside mean+max")
    ap.add_argument("--pos-weight", default="1,1.5,3,2,4,3",
                    help="extra loss weight on positives per target (recall first: missing a revealing photo is worse)")
    ap.add_argument("--zone-weight", type=float, default=1.0,
                    help="loss weight of the zone outputs (OUTPUTS=zones), which the app does not read; "
                         "1.0 = old recipe (all 15 outputs equal), e.g. 0.2 = zones as a light auxiliary task")
    ap.add_argument("--init", default="", help="start from this checkpoint")
    ap.add_argument("--teacher", default="", help="ft_last.pt: run the teacher online on each augmented view "
                    "(consistent distillation); the label file's soft_* values then only steer the sampler")
    ap.add_argument("--online-crops-only", action="store_true", help="with --teacher: teacher labels only "
                    "cropped/zoomed views (seen before the degradations); other views keep the label file's labels")
    ap.add_argument("--size", type=int, default=0, help="train at this input size instead of 320")
    ap.add_argument("--boost-ids", default="",
                    help="json list of image file names (dataset.boost_map) to oversample; trusted rows only")
    ap.add_argument("--boost", type=float, default=5.0, help="sampling factor for --boost-ids")
    ap.add_argument("--max-per-epoch", type=int, default=0, help="subsample each epoch (pilots)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop each epoch after N batches (dry runs)")
    ap.add_argument("--stop-epoch", type=int, default=0, help="stop after N epochs but keep the --epochs LR schedule "
                    "(short runs comparable to the first epochs of a full run)")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0, help="backbone LR = lr x this (head keeps lr)")
    ap.add_argument("--timm-tag", default="", help="MobileNetV4 pretrained weights tag, e.g. e250_r384_in12k_ft_in1k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="ml/out/soft_labels.jsonl", help=".jsonl or .json list of rows")
    ap.add_argument("--test-json", default="", help="test rows as json (remote runs); default: dataset.feed_test()")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1, help="score dev and save checkpoints every N epochs (and at the end)")
    ap.add_argument("--teacher-w", default="", help="several teachers in --teacher (a.pt,b.pt): weight:weight of level 3 for each, e.g. 1:1,1:2")
    ap.add_argument("--mix", type=float, default=0.0, help="image mixing: this share of the samples is blended in pairs and labeled by the "
                    "teacher on the same blend (needs --fast-data)")
    ap.add_argument("--mix-off", type=int, default=1, help="no blending in the last N epochs")
    ap.add_argument("--teacher-all", action="store_true", help="the online teacher labels every view without a trusted label, so the label "
                    "file's soft_* values only steer the sampler (needs --fast-data)")
    ap.add_argument("--fast-data", action="store_true", help="colour jitter, normalisation and float conversion on the GPU, "
                    "channels_last, batched EMA: same views and labels, less CPU per image. Needs --teacher --online-crops-only")
    ap.add_argument("--drop", default="", help="ml/data_prune.py list (data_drop.json): training rows whose path ends with "
                    "a listed ml/data/... path are removed (21 Dec 2026, ~18% fewer rows, nothing measurable lost on dev)")
    args = ap.parse_args()
    if args.size:  # input size other than 320 (letterbox reads the global at call time; workers fork after this)
        global SIZE
        SIZE = args.size
        os.environ["SIZE"] = str(SIZE)  # spawned (non-fork) DataLoader workers re-import the module
        print("input size", SIZE, flush=True)
    if (args.mix > 0 or args.teacher_all) and not args.fast_data:
        raise SystemExit("--mix and --teacher-all need --fast-data")
    if args.fast_data and not (args.teacher and args.online_crops_only):
        raise SystemExit("--fast-data supports only --teacher with --online-crops-only")
    torch.set_num_threads(8)
    os.makedirs(args.out, exist_ok=True)
    rows = (json.load(open(args.labels)) if args.labels.endswith(".json")
            else [json.loads(l) for l in open(args.labels)])
    if args.drop:  # match on the "ml/data/..." tail so Kaggle/Modal mount points do not matter
        if args.feat_emb:
            raise SystemExit("--drop and --feat-emb together are not supported (row indexes would shift)")
        gone = set(json.load(open(args.drop))["paths"])
        tail = lambda p: p.replace("\\", "/")[p.replace("\\", "/").find("ml/data/"):]  # noqa: E731
        before = len(rows)
        rows = [r for r in rows if tail(r.get("path", "")) not in gone]
        print(f"drop list {args.drop}: removed {before - len(rows)} of {before} rows", flush=True)
    emb = np.load(args.feat_emb, mmap_mode="r") if args.feat_emb and os.path.exists(args.feat_emb) else None
    if emb is not None:
        print(f"feature distillation: {args.feat_emb} {emb.shape} weight={args.feat_weight}", flush=True)
    test = json.load(open(args.test_json)) if args.test_json else feed_test(part="all")
    # The checkpoint is picked on the dev part only; the locked test part is logged, never used to choose.
    dev, test = _in_part(list(test), "dev"), _in_part(list(test), "test")
    crops = human_crops()
    w = sample_weights(rows, args.boost_ids, args.boost)
    n = args.max_per_epoch or len(rows)
    sampler = torch.utils.data.WeightedRandomSampler(w, n, replacement=True)
    teacher = None
    tdev = "cuda:1" if args.fast_data and torch.cuda.device_count() > 1 else DEV  # Kaggle's T4 x2: the second GPU sat idle
    if args.teacher:
        if emb is not None:
            raise SystemExit("--teacher and --feat-emb together are not supported")
        teacher = load_teachers(args.teacher, args.teacher_w, tdev, DEV)
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        print("online teacher:", args.teacher, "on", tdev, flush=True)
    ta_net = None
    ta_feat_dim = 0
    if args.ta_ckpt:
        if emb is not None:
            raise SystemExit("--ta-ckpt and --feat-emb together are not supported")
        ta_net = load_net(args.ta_ckpt).to(DEV).eval()
        for p_ in ta_net.parameters():
            p_.requires_grad_(False)
        with torch.no_grad():
            _z_ta, _h_ta = ta_net(torch.zeros(1, 3, SIZE, SIZE, device=DEV), logits=True, return_feat=True)
            if _z_ta.shape[1] != len(TARGETS):
                raise SystemExit(f"TA has {_z_ta.shape[1]} outputs, student targets {len(TARGETS)}")
            ta_feat_dim = int(_h_ta.shape[1])
        print(f"teacher-assistant: {args.ta_ckpt} (arch={ta_net.arch}, feat_dim={ta_feat_dim}, "
              f"alpha={args.ta_alpha}, feat_weight={args.ta_feat_weight})", flush=True)
    dl = torch.utils.data.DataLoader(DS(rows, True, zoom_p=args.zoom_p, emb=emb, online=teacher is not None,
                                        online_crops=args.online_crops_only, fast=args.fast_data, clean_all=args.mix > 0 or args.teacher_all),
                                     batch_size=args.bs, sampler=sampler,
                                     num_workers=args.workers, persistent_workers=args.workers > 0, drop_last=True,
                                     pin_memory=args.fast_data and DEV == "cuda")
    feat_dim = ta_feat_dim if (ta_net is not None and args.ta_feat_weight > 0) else (int(emb.shape[1]) if emb is not None else 0)
    net = Net(args.arch, attn_pool=args.attn_pool, feat_dim=feat_dim, timm_tag=args.timm_tag).to(DEV)
    keep = Preserve(net).to(DEV) if args.preserve > 0 else None  # before --init: the reference is the ImageNet start
    if keep is not None:
        print(f"feature preservation: frozen ImageNet {args.arch}, {keep.dim} features, weight {args.preserve}", flush=True)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu"), strict=False)
    if args.fast_data:
        net = net.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True

    share = [0.0]  # of blended samples in the current epoch

    @torch.no_grad()
    def prepare(batch):
        x, y, hard, xt, use_t, wh = batch
        x = gpu_jitter(x.to(DEV, non_blocking=True), wh.to(DEV))
        if share[0] > 0:
            xt = xt.to(tdev, non_blocking=True).float() / 255
            mixed = blend(x, xt, wh, share[0])
            hard[mixed], use_t[mixed] = 0.0, 1.0
        if args.teacher_all:
            use_t += (use_t % 2 < 0.5).float()
            hard.clamp_(min=0.0)
        x = x.contiguous(memory_format=torch.channels_last)
        y, hard = y.to(DEV), hard.to(DEV)
        y, pure_t = teacher_targets(teacher, tdev, xt, y, hard, use_t)
        return x, y, hard, pure_t
    ema_net = copy.deepcopy(net).eval() if args.ema > 0 else None
    pw, out_w = loss_weights(args.pos_weight, args.zone_weight, DEV)
    if len(TARGETS) > len(BASE_TARGETS):
        print(f"zone outputs: {len(TARGETS) - len(BASE_TARGETS)}, loss weight {args.zone_weight}", flush=True)
    bb = net.backbone if net.backbone is not None else net.features
    bb_ids = {id(p) for p in bb.parameters()}
    groups = [dict(params=list(bb.parameters()), lr=args.lr * args.backbone_lr_mult),
              dict(params=[p for p in net.parameters() if id(p) not in bb_ids], lr=args.lr)]
    if keep is not None:
        groups[1]["params"] += list(keep.proj.parameters())
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups],
                                                total_steps=args.epochs * len(dl), pct_start=0.1)
    use_amp = (DEV == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    T = max(1.0, float(args.distill_temp))
    best, best_raw, best_ema, log = -1, -1, -1, []

    def clean_sd(model):
        return {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("feat_proj.")}

    for ep in range(args.epochs):
        net.train()
        t0, tot, tot_f, tot_k = time.time(), 0.0, 0.0, 0.0
        t_teach, nb = 0.0, 0
        # data_wait: seconds the loop sat waiting for the DataLoader (decode/crop on CPU workers). loss.item()
        # below syncs the GPU every step, so the rest of the epoch time is GPU compute + teacher.
        t_data, t_mark = 0.0, time.time()
        share[0] = args.mix if ep < args.epochs - args.mix_off else 0.0
        for batch in (Ahead(dl, prepare) if args.fast_data else dl):
            t_data += time.time() - t_mark
            if args.fast_data:
                x, y, hard, pure_t = batch
                t_emb = emb_ok = None
            elif teacher is not None:
                x, y, hard, xt, use_t = batch
                t1 = time.time()
                use_t = use_t.to(DEV)
                pure_t = use_t > 1.5            # rows whose target stays the teacher's (no TA blend)
                use_t = torch.remainder(use_t, 2.0) > 0.5
                y = y.to(DEV)
                if use_t.any():  # crops-only mode: the teacher scores only the flagged (cropped/zoomed) views
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEV == "cuda")):
                        p_t = torch.sigmoid(teacher(xt[use_t.cpu()].to(DEV)).float())
                    y_t = y.clone()
                    y_t[use_t] = p_t
                    y = torch.where((hard.to(DEV) > 0.5) | ~use_t[:, None], y, y_t)
                t_teach += time.time() - t1
                t_emb = emb_ok = None
            elif emb is not None:
                x, y, hard, t_emb, emb_ok = batch
                t_emb, emb_ok = t_emb.to(DEV), emb_ok.to(DEV)
                pure_t = None
            else:
                x, y, hard = batch
                t_emb = emb_ok = None
                pure_t = None
            x, y, hard = x.to(DEV), y.to(DEV), hard.to(DEV)
            if ta_net is not None:
                t_ta = time.time()
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    z_ta, h_ta = ta_net(x, logits=True, return_feat=True)
                    p_ta = torch.sigmoid(z_ta.float())
                if args.ta_alpha > 0:
                    keep_y = hard > 0.5
                    if pure_t is not None:
                        keep_y = keep_y | pure_t[:, None]
                    y = torch.where(keep_y, y, (1.0 - args.ta_alpha) * y + args.ta_alpha * p_ta)
                if args.ta_feat_weight > 0:
                    t_emb = F.normalize(h_ta.float(), dim=-1)
                    emb_ok = torch.ones(x.shape[0], device=DEV, dtype=torch.float32)
                t_teach += time.time() - t_ta
            with torch.amp.autocast("cuda", enabled=use_amp):
                z, h = net(x, logits=True, return_feat=True)
                loss = distill_loss(z, y, hard, pw, out_w, T, args.soft_weight)
                fw = args.ta_feat_weight if ta_net is not None else args.feat_weight
                if net.feat_proj is not None and t_emb is not None and emb_ok.sum() > 0 and fw > 0:
                    p_emb = F.normalize(net.feat_proj(h).float(), dim=-1)
                    l_feat = ((1.0 - (p_emb * t_emb).sum(-1)) * emb_ok).sum() / emb_ok.sum().clamp(min=1.0)
                    loss = loss + fw * l_feat
                    tot_f += l_feat.item()
                if keep is not None:
                    l_keep = keep(x, h)
                    loss = loss + args.preserve * l_keep
                    tot_k += l_keep.item()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema_net is not None:
                with torch.no_grad():
                    d = args.ema
                    if args.fast_data:
                        pe = list(ema_net.parameters())
                        torch._foreach_mul_(pe, d)
                        torch._foreach_add_(pe, list(net.parameters()), alpha=1.0 - d)
                    else:
                        for ep_p, p in zip(ema_net.parameters(), net.parameters()):
                            ep_p.mul_(d).add_(p, alpha=1.0 - d)
                    for ep_b, b in zip(ema_net.buffers(), net.buffers()):
                        ep_b.copy_(b)
            tot += loss.item()
            nb += 1
            if ep == 0 and nb in (20, 100):
                print(f"speed: {nb} batches in {time.time() - t0:.0f} s, teacher {t_teach:.1f} s, "
                      f"data wait {t_data:.1f} s", flush=True)
            if args.max_steps and nb >= args.max_steps:
                break
            t_mark = time.time()
        t_train = time.time() - t0
        if (ep + 1) % args.eval_every and ep + 1 < args.epochs and ep + 1 != args.stop_epoch:
            line = dict(epoch=ep, loss=round(tot / len(dl), 4), sec=int(t_train), train_sec=int(t_train), data_wait=int(t_data))
            print(json.dumps(line), flush=True)
            log.append(line)
            continue
        res, p_dev = evaluate(net, dev)
        score_raw, rule_raw = pick_score(res, p_dev, dev)
        score = score_raw
        pick_net, pick_res, pick_tag, pick_rule = net, res, "raw", rule_raw
        score_ema = None
        if ema_net is not None:
            res_ema, p_dev_ema = evaluate(ema_net, dev)
            score_ema, rule_ema = pick_score(res_ema, p_dev_ema, dev)
            if score_ema >= score:
                pick_net, pick_res, score, pick_tag, pick_rule = ema_net, res_ema, score_ema, "ema", rule_ema
        res_test, _ = evaluate(pick_net, test)
        line = dict(epoch=ep, pick=pick_tag, loss=round(tot / len(dl), 4), feat=round(tot_f / len(dl), 4),
                    sec=int(time.time() - t0), train_sec=int(t_train), data_wait=int(t_data),
                    teacher_sec=int(t_teach), score=round(score, 4), l2_rule=round(pick_rule, 3),
                    old_score=round(old_score(pick_res), 4),
                    **{k: round(v, 3) for k, v in pick_res.items()},
                    **{"test_" + k: round(v, 3) for k, v in res_test.items()})
        if keep is not None:
            line["preserve"] = round(tot_k / max(nb, 1), 4)  # 1 = the ImageNet features are gone, 0 = fully predictable
        if ema_net is not None:
            line["raw_score"] = round(score_raw, 4)
            line["ema_score"] = round(score_ema, 4)
        if crops:
            line["crops_reveal"] = round(auc(evaluate_one(pick_net, crops), np.array([c["t_reveal"] for c in crops], float)), 3)
        print(json.dumps(line), flush=True)
        log.append(line)
        torch.save(clean_sd(pick_net), os.path.join(args.out, "last.pt"))
        if score > best:
            best = score
            torch.save(clean_sd(pick_net), os.path.join(args.out, "best.pt"))
        if ema_net is not None:
            torch.save(clean_sd(net), os.path.join(args.out, "last_raw.pt"))
            torch.save(clean_sd(ema_net), os.path.join(args.out, "last_ema.pt"))
            if score_raw > best_raw:
                best_raw = score_raw
                torch.save(clean_sd(net), os.path.join(args.out, "best_raw.pt"))
            if score_ema > best_ema:
                best_ema = score_ema
                torch.save(clean_sd(ema_net), os.path.join(args.out, "best_ema.pt"))
        if args.stop_epoch and ep + 1 >= args.stop_epoch:
            break
    json.dump(dict(args=vars(args), log=log), open(os.path.join(args.out, "log.json"), "w"), indent=1)


def evaluate_one(net, rows):
    net.eval()
    with torch.no_grad():
        x = torch.stack([to_tensor(letterbox(Image.open(r["path"]).convert("RGB"))) for r in rows])
        return net(x.to(DEV)).cpu().numpy()[:, TARGETS.index("t_reveal")]


if __name__ == "__main__":
    main()
