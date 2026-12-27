"""Photo-cell map: a tiny fully convolutional model that says, for every 32x32 screen-px cell, "photo" or not
(spec 3.3.3.2, docs/cell-model-labeling.md). It is meant to replace the hand-tuned colour rules of
PhotoRegions.isPhotoCell; the region building and splitting stay in PhotoRegions.

Input: every 8th screen pixel (nearest, exactly the samples PhotoRegions already reads: 1080 x 2460 -> 135 x 308),
RGB 0-1. Output stride 4 on that input = one logit per 32 screen px cell, 2 channels: photo, avatar.
Phone budget: < 10 ms per screen (user, 7 Dec 2026), so the model is kept near 25M MACs (`macs`).

Data (all local, gitignored):
  train  apps/android-spike/tools/build/app_bench/cells/<app>/labels.jsonl  (minus DEV_APPS)
         ml/data/region_bench_web2 (DOM labels, minus dev URLs)
  dev    DEV_APPS + ~15% of web2 URLs        -> epoch / threshold choice
  test   app_bench/cells_test (YouTube, Netflix, Temu, Telegram: apps never in train)
         ml/data/region_bench (older web set, no URL overlap with web2)
  phonetest  held-out recollected phone screens (app_bench/cells_phone2, split.json "test"); "train" ones join train
  mvtest 300 MobileViews screens, boxes checked/drawn by Antigravity (ml/out/gemini_cells_mv/labels_checked.jsonl,
         13 Dec 2026). TEST ONLY: --extra never trains on them (MV_TEST). cellmap_mv trained on their automatic
         boxes before that, so only models without MobileViews in train (v2) are clean there.

    ml/.venv/Scripts/python ml/cellmap.py train ml/out/cellmap_v1 [--epochs 40]
    ml/.venv/Scripts/python ml/cellmap.py eval ml/out/cellmap_v1 [--part test|mvtest] [--draw]

Eval metrics are per cell (cells >= 50% inside a photo box = positive, cells touching no box = negative,
partial and ignore cells skipped), with a 95% bootstrap interval over screens, against PhotoRegions'
regions rasterized to the same cells.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

APP_BENCH = "apps/android-spike/tools/build/app_bench"
WEB_TRAIN = "ml/data/region_bench_web2"
WEB_TEST = "ml/data/region_bench"
EXTRA_TRAIN = []  # --extra: dirs added to train only: labels.jsonl (Gemini, cell_labels format) if present, else
                  # rects.jsonl {"file", "photos", "ignore"} (automatic boxes, ml/fetch_mobileviews.py)
NO_APPS = []  # --no-apps: train without the REBUILT app_bench/cells screens (dev keeps DEV_APPS for epoch choice)
PHONE2 = f"{APP_BENCH}/cells_phone2"  # recollected phone screens (13 Dec 2026): labels.jsonl + split.json
PHONE3 = f"{APP_BENCH}/cells_phone3/whatsapp"  # private WhatsApp chats (14 Dec 2026), boxes from the view tree
# checked by eye (never Gemini: other people's chats). Whole chats (both themes) are held out as watest.
PHONE3_TEST = ("wa_g666_", "wa_kaveret_", "wa_ruach_", "wa_minhelet_")
MV_TEST = "ml/out/gemini_cells_mv"  # labels_checked.jsonl + the PNG screens (test only)
DEV_APPS = {"instagram", "tubi", "ebay", "whatsapp", "google_news", "ynet"}
DOWN = 8          # screen px per input px (nearest sampling, as PhotoRegions.SAMPLE)
STRIDE = 4        # input px per output cell  -> 32 screen px cells
CELL = DOWN * STRIDE


def set_down(d):
    global DOWN, STRIDE
    DOWN = d
    STRIDE = CELL // d
PHONE_BARS = (104, 68)  # Redmi 13 status / nav bar heights (1080 x 2460 screens)


# ---------------------------------------------------------------- data

def _web_dev(url):
    return int(hashlib.md5(url.encode()).hexdigest(), 16) % 100 < 15


def black_bottom(path):
    """Height of the pure-black band under the nav bar of a MobileViews screen (273 of the 300 test screens have
    one, median 420 px). The phone never shows it, so evaluation ignores it."""
    a = np.asarray(Image.open(path).convert("L"))[::4, ::8].max(1)
    y = len(a)
    while y > 0 and a[y - 1] <= 8:
        y -= 1
    return (len(a) - y) * 4


def mv_test_names():
    """Base names (no extension) of the MobileViews test screens: never train on them."""
    lab = f"{MV_TEST}/labels_checked.jsonl"
    if not os.path.exists(lab):
        return set()
    return {json.loads(l)["file"].rsplit(".", 1)[0] for l in open(lab, encoding="utf8") if l.strip()}


def phone2_rows(split):
    """Recollected phone screens of one split ("train" / "test"; "gap" screens are never labeled)."""
    sp = f"{PHONE2}/split.json"
    labs = [p for p in (f"{PHONE2}/labels.jsonl", f"{PHONE2}/labels_r2.jsonl") if os.path.exists(p)]
    if not (labs and os.path.exists(sp)):
        return []
    which = json.load(open(sp, encoding="utf8"))
    rows = []
    for line in (l for p in labs for l in open(p, encoding="utf8") if l.strip()):
        r = json.loads(line)
        if which.get(r["file"]) == split and r.get("checked") != "could not open":
            rows.append((f"{PHONE2}/{r['file']}", r["photos"], r["avatars"], r["ignore"], "phone:" + r["app"], True))
    return rows


def phone3_rows(split):
    lab = f"{PHONE3}/labels_auto.jsonl"
    if not os.path.exists(lab):
        return []
    rows = []
    for line in open(lab, encoding="utf8"):
        r = json.loads(line)
        if r["file"].startswith(PHONE3_TEST) == (split == "test"):
            rows.append((f"{PHONE3}/{r['file']}", r["photos"], r["avatars"], r["ignore"], "phone:whatsapp_chat", True))
    return rows


def list_rows(part):
    """(image path, photos, avatars, ignore, group, is_phone) rows of one split."""
    rows = []
    if part == "watest":
        return phone3_rows("test")
    if part == "phonetest":
        return phone2_rows("test")
    if part == "mvtest":
        for line in open(f"{MV_TEST}/labels_checked.jsonl", encoding="utf8"):
            r = json.loads(line)
            if r["checked"] != "could not open":
                path = f"{MV_TEST}/{r['file']}"
                band = black_bottom(path)
                W, H = Image.open(path).size
                ign = list(r["ignore"]) + ([[0, H - band, W, H]] if band > 0 else [])
                rows.append((path, r["photos"], r["avatars"], ign, "mv", False))
        return rows
    if part in ("train", "dev"):
        for app in sorted(os.listdir(f"{APP_BENCH}/cells")):
            lab = f"{APP_BENCH}/cells/{app}/labels.jsonl"
            if not os.path.exists(lab) or (app in DEV_APPS) != (part == "dev") or (part == "train" and NO_APPS):
                continue
            for line in open(lab, encoding="utf8"):
                r = json.loads(line)
                if not os.path.exists(f"{APP_BENCH}/cells/{app}/{r['file']}"):
                    continue  # rebuilt screens deleted 13 Dec 2026; only recollected PNGs remain
                rows.append((f"{APP_BENCH}/cells/{app}/{r['file']}", r["photos"], r["avatars"], r["ignore"],
                             "app:" + app, False))
        for line in open(f"{WEB_TRAIN}/rects.jsonl", encoding="utf8"):
            r = json.loads(line)
            if _web_dev(r["url"]) == (part == "dev"):
                rows.append((f"{WEB_TRAIN}/{r['file']}", r["photos"], [], [], "web", False))
        if part == "train":
            rows += phone2_rows("train") + phone3_rows("train")
            held = mv_test_names()
            for d in EXTRA_TRAIN:
                lab = f"{d}/labels.jsonl" if os.path.exists(f"{d}/labels.jsonl") else f"{d}/rects.jsonl"
                for line in open(lab, encoding="utf8"):
                    r = json.loads(line)
                    if r["file"].rsplit(".", 1)[0] in held:
                        continue
                    rows.append((f"{d}/{r['file']}", r["photos"], r.get("avatars", []), r.get("ignore", []),
                                 "extra:" + os.path.basename(d.rstrip("/")), False))
    else:
        for app in sorted(os.listdir(f"{APP_BENCH}/cells_test")):
            lab = f"{APP_BENCH}/cells_test/{app}/labels.jsonl"
            if not os.path.exists(lab):
                continue
            for line in open(lab, encoding="utf8"):
                r = json.loads(line)
                if not os.path.exists(f"{APP_BENCH}/cells_test/{app}/{r['file']}"):
                    continue  # rebuilt screens deleted 13 Dec 2026
                rows.append((f"{APP_BENCH}/cells_test/{app}/{r['file']}", r["photos"], r["avatars"], r["ignore"],
                             "app:" + app, False))
        for line in open(f"{WEB_TEST}/rects.jsonl", encoding="utf8"):
            r = json.loads(line)
            rows.append((f"{WEB_TEST}/{r['file']}", r["photos"], [], [], "web", False))
    return rows


def _raster(boxes, h, w, scale):
    m = np.zeros((h, w), np.float32)
    for l, t, r, b in boxes:
        l, t = int(math.floor(l / scale)), int(math.floor(t / scale))
        r, b = int(math.ceil(r / scale)), int(math.ceil(b / scale))
        m[max(t, 0):max(b, 0), max(l, 0):max(r, 0)] = 1
    return m


def _empty_box(gray, b):
    """A DOM photo rect that shows no image: not loaded yet (lazy loading) or plain colour. Luma range <= 24
    over the whole box, or >= 97% of its 8 px blocks flat."""
    l, t, r, bt = [int(v) for v in b]
    a = gray[max(t, 0):bt, max(l, 0):r]
    if a.size == 0 or int(a.max()) - int(a.min()) <= 24:
        return True
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    if not h or not w:
        return False
    blk = a[:h, :w].reshape(h // 8, 8, w // 8, 8)
    return float(((blk.max((1, 3)) - blk.min((1, 3))) <= 8).mean()) >= 0.97


def load_screen(row):
    """Screen at 1/DOWN scale (uint8 HxWx3) and its masks (photo, avatar, ignore) at the same scale.
    Web rows (DOM labels): empty photo rects (images not loaded) become ignore (labeling brief 5.1)."""
    path, photos, avatars, ignore = row[:4]
    im = Image.open(path).convert("RGB")
    W, H = im.size
    if row[4] == "web":
        gray = np.asarray(im.convert("L"), dtype=np.int16)
        empty = [b for b in photos if _empty_box(gray, b)]
        photos = [b for b in photos if b not in empty]
        ignore = list(ignore) + empty
    small = np.ascontiguousarray(np.asarray(im)[::DOWN, ::DOWN])
    h, w = small.shape[:2]
    sx = DOWN
    masks = np.stack([_raster(photos, h, w, sx), _raster(avatars, h, w, sx), _raster(ignore, h, w, sx)])
    return small, masks, (W, H)


def cell_targets(masks):
    """Per-cell coverage of each mask (C x h/8 x w/8), input padded to a multiple of STRIDE."""
    t = torch.from_numpy(masks)[None]
    return F.avg_pool2d(_pad8(t), STRIDE)[0]


def _pad8(x):
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % STRIDE, 0, (-h) % STRIDE))


class TrainSet(torch.utils.data.Dataset):
    """Random crops of labeled screens. synth: (imgs, masks) arrays from ml/cellmap_synth.py, drawn with
    probability synth_p. dark_p: light real screens get their UI turned to dark mode (photos untouched).
    emoji: a sheet of 32 px emojis (ml/out/map_inputs/emoji.webp), pasted on every third screen: they are never a photo (today's map takes a third of them for one, 27 Dec 2026)."""

    def __init__(self, screens, crop=(192, 128), n=4000, seed=0, synth=None, synth_p=0.5, dark_p=0.5,
                 pseudo=None, pseudo_p=0.5, emoji=None):
        self.s, self.crop, self.n = screens, crop, n
        self.emoji = None
        if emoji:
            e = torch.from_numpy(np.array(Image.open(emoji).convert("RGBA"))).permute(2, 0, 1).float() / 255
            self.emoji = e.unfold(1, 32, 32).unfold(2, 32, 32).permute(1, 2, 0, 3, 4).reshape(-1, 4, 32, 32)
        self.synth, self.synth_p, self.dark_p = synth, synth_p, dark_p
        self.pseudo, self.pseudo_p = pseudo, pseudo_p
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.rng.integers(1 << 31), i))
        real = self.synth is None or rng.random() >= self.synth_p
        if real:
            if self.pseudo is not None and rng.random() < self.pseudo_p:  # teacher-labeled phone screens
                k = rng.integers(len(self.pseudo[0]))
                img, masks = self.pseudo[0][k], self.pseudo[1][k].astype(np.float32) / 255
                masks = np.where(masks < 0.05, 0, masks).astype(np.float32)
                masks = np.repeat(np.repeat(masks, STRIDE, 1), STRIDE, 2)[:, : img.shape[0], : img.shape[1]]
                masks = np.concatenate([masks, np.zeros_like(masks[:1])])
            else:
                img, masks = self.s[rng.integers(len(self.s))]
                masks = masks.astype(np.float32)
        else:
            k = rng.integers(len(self.synth[0]))
            img, masks = self.synth[0][k], self.synth[1][k].astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
        m = torch.from_numpy(np.ascontiguousarray(masks))
        if real:
            ui = m.sum(0) == 0
            if ui.any():
                lum = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
                if lum[ui].mean() > 0.6 and rng.random() < self.dark_p:
                    # dark mode: luma L -> 1 - L, chroma kept (white page -> black, dark text -> light text);
                    # a small lift gives dark grey themes too
                    d = (1 - 2 * lum) + rng.uniform(0, 0.12)
                    x = torch.where(ui[None], x + d[None], x)
                photo = (m[0] + m[1]) > 0
                if photo.any() and rng.random() < 0.15:  # night photo: dark must not mean "not a photo"
                    x = torch.where(photo[None], x * rng.uniform(0.15, 0.5), x)
            x = x.clamp(0, 1)
        if self.emoji is not None and rng.random() < 0.33:
            x = x.clone()
            for _ in range(5):
                q = int(rng.integers(10, 58) * 4 // DOWN)  # 40-230 px of the phone
                if rng.random() < 0.6 and q < min(x.shape[1:]):
                    e = F.interpolate(self.emoji[rng.integers(len(self.emoji))][None], size=(q, q), mode="bilinear", align_corners=False, antialias=q < 32)[0].clamp(0, 1)
                    y0, x0 = rng.integers(x.shape[1] - q), rng.integers(x.shape[2] - q)
                    x[:, y0:y0 + q, x0:x0 + q] = x[:, y0:y0 + q, x0:x0 + q] * (1 - e[3:]) + e[:3] * e[3:]
        sc = rng.uniform(0.8, 1.25)  # zoom: other densities / font sizes
        if abs(sc - 1) > 0.02:
            size = (max(int(x.shape[1] * sc), 16), max(int(x.shape[2] * sc), 16))
            x = F.interpolate(x[None], size=size, mode="bilinear", align_corners=False, antialias=sc < 1)[0]
            m = F.interpolate(m[None], size=size, mode="nearest")[0]
        ch, cw = self.crop
        H, W = x.shape[1:]
        if H < ch or W < cw:  # pad with a UI-like flat colour; padded cells are ignored
            fill = float(rng.choice([0.0, 1.0, rng.uniform()]))
            px, py = max(cw - W, 0), max(ch - H, 0)
            x = F.pad(x, (0, px, 0, py), value=fill)
            m = F.pad(m, (0, px, 0, py))
            m[2, H:, :] = 1
            m[2, :, W:] = 1
            H, W = x.shape[1:]
        y0, x0 = rng.integers(H - ch + 1), rng.integers(W - cw + 1)
        x, m = x[:, y0:y0 + ch, x0:x0 + cw], m[:, y0:y0 + ch, x0:x0 + cw]
        if rng.random() < 0.5:
            x, m = x.flip(-1), m.flip(-1)
        # photo content (measured before jitter / blur): luma range over 3x3 samples (~24 screen px) > 8/255,
        # the same test region_bench.content_blocks uses for "content". Channel 3 of the target = photo content
        # coverage of the cell; --flatw drops cells whose photo part is mostly flat from the loss.
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None, None]
        rngl = (F.max_pool2d(lum, 3, 1, 1) + F.max_pool2d(-lum, 3, 1, 1))[0, 0]
        content = ((rngl > 8 / 255) & ((m[0] + m[1]) > 0)).float()
        m = torch.cat([m, content[None]])
        # photometric jitter (whole crop: UI and photos alike)
        x = x * rng.uniform(0.7, 1.3) + rng.uniform(-0.12, 0.12)
        g = x.mean(0, keepdim=True)
        x = g + (x - g) * rng.uniform(0.6, 1.4)
        if rng.random() < 0.1:
            x = g.expand_as(x)
        if rng.random() < 0.3:  # JPEG-ish / downscale blur
            x = F.interpolate(F.interpolate(x[None], scale_factor=0.5, mode="bilinear", antialias=True),
                              size=x.shape[1:], mode="bilinear")[0]
        x = x.clamp(0, 1)
        return x, F.avg_pool2d(m[None], STRIDE)[0]


# ---------------------------------------------------------------- model

def _dw(cin, cout, stride=1, dil=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, padding=dil, dilation=dil, groups=cin, bias=False), nn.BatchNorm2d(cin),
        nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


class Res(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.b = _dw(c, c, 1, dil)

    def forward(self, x):
        return x + self.b(x)


class CellNet(nn.Module):
    """Stride 4 on 1/8 screen (or stride 8 on 1/4 screen): always one logit per 32x32 screen-px cell.
    Dilated blocks give context of ~1000 screen px. ReLU6 only (GPU delegate friendly)."""

    def __init__(self, w=(16, 32, 40), down=8):
        super().__init__()
        self.down = down
        if down == 4:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 12, 3, 2, 1, bias=False), nn.BatchNorm2d(12), nn.ReLU6(True),
                _dw(12, w[0], 2))
        else:
            self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU6(True))
        self.body = nn.Sequential(
            _dw(w[0], w[1], 2), Res(w[1], 1), _dw(w[1], w[2]),
            Res(w[2], 2), Res(w[2], 4), Res(w[2], 8), Res(w[2], 1))
        self.head = nn.Conv2d(w[2], 2, 1)

    def forward(self, x):
        return self.head(self.body(self.stem(x)))


class MapNet(nn.Module):
    """CellNet's job with a small U shape (27 Dec 2026): two more halvings give a view of the whole screen for few MACs, then back up to one logit per 32x32 screen-px cell.
    Input 1/4 screen only. Widths = channels at strides 2, 4, 8, 16, 32 of that input. Trained by ml/cellmap_big.py."""

    def __init__(self, w=(16, 24, 48, 96, 128)):
        super().__init__()
        self.down = 4
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU6(True), _dw(w[0], w[1], 2))
        self.s8 = nn.Sequential(_dw(w[1], w[2], 2), Res(w[2], 1), Res(w[2], 2))
        self.s16 = nn.Sequential(_dw(w[2], w[3], 2), Res(w[3], 1), Res(w[3], 2), Res(w[3], 1))
        self.s32 = nn.Sequential(_dw(w[3], w[4], 2), Res(w[4], 1), Res(w[4], 2), Res(w[4], 1))
        self.all = nn.Conv2d(w[4], w[4], 1)
        self.l32, self.l16 = nn.Conv2d(w[4], w[3], 1), nn.Conv2d(w[3], w[2], 1)
        self.u16, self.u8 = Res(w[3], 1), nn.Sequential(Res(w[2], 1), Res(w[2], 1))
        self.head = nn.Conv2d(w[2], 2, 1)

    def forward(self, x):
        a = self.s8(self.stem(x))
        b = self.s16(a)
        c = self.s32(b)
        c = c + self.all(c.mean((2, 3), keepdim=True))
        b = self.u16(b + F.interpolate(self.l32(c), scale_factor=2, mode="nearest")[:, :, :b.shape[2], :b.shape[3]])
        return self.head(self.u8(a + F.interpolate(self.l16(b), scale_factor=2, mode="nearest")[:, :, :a.shape[2], :a.shape[3]]))


def from_ck(ck):
    """The net of a checkpoint, with its weights: CellNet, or MapNet when "kind" says so."""
    m = MapNet(tuple(ck["widths"])) if ck.get("kind") == "mapnet" else CellNet(tuple(ck.get("widths", (16, 32, 40))), down=ck.get("down", 8))
    m.load_state_dict(ck["model"])
    return m.eval()


# ---------------------------------------------------------------- train / eval

def macs(model, h=None, w=None):
    """Multiply-accumulates for one phone screen (1080 x 2460 sampled every DOWN px)."""
    if h is None:
        h = (2460 // DOWN + STRIDE - 1) // STRIDE * STRIDE
    if w is None:
        w = (1080 // DOWN + STRIDE - 1) // STRIDE * STRIDE
    total = [0]

    def hook(m, i, o):
        total[0] += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, h, w))
    for x in hs:
        x.remove()
    return total[0]


def masked_loss(logits, t, hardneg=0.0, flatw=False):
    """BCE on soft coverage targets for photo and avatar; ignore cells (any ignore coverage) weigh 0.
    Positives weigh 2x (recall first). hardneg > 0: a non-photo cell also weighs up to (1 + hardneg) by how
    sure the model is that it is a photo (online hard negatives: wallpapers, avatar+text rows, headers)."""
    tgt, ign = t[:, :2], (t[:, 2:3] > 0).float()
    pos = tgt.amax(1, keepdim=True)
    w = (1 - ign) * (1 + pos)
    if flatw and t.shape[1] > 3:
        # a cell whose photo part is mostly flat (white product background, sky, padding) is neither "must be
        # photo" nor "not photo": weight 0, so flat UI is not pulled up with it (RESULTS.md, extra-area analysis)
        flat = (pos > 0) & (t[:, 3:4] < 0.25 * t[:, :2].sum(1, keepdim=True).clamp(max=1))
        w = w * (~flat).float()
    if hardneg:
        p = torch.sigmoid(logits.detach()).amax(1, keepdim=True)
        w = w * (1 + hardneg * p * (pos < 0.05).float())
    l = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * w
    return l.sum() / w.sum().clamp(min=1) / 2


def predict(model, img):
    """As the app feeds a screen: padded with black on the right and below, a MapNet to its full stride of 32 (CellMap.kt, "pad" of the sidecar)."""
    x = torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        if not isinstance(model, MapNet):
            return torch.sigmoid(model(_pad8(x)))[0].numpy()
        h, w = x.shape[-2:]
        y = torch.sigmoid(model(F.pad(x, (0, -w % 32, 0, -h % 32))))[0].numpy()
        return y[:, :-(-h // STRIDE), :-(-w // STRIDE)]


def load_split(part):
    rows = list_rows(part)
    t0 = time.time()
    data = [load_screen(r) for r in rows]
    if part == "train":  # 0/1 masks: bytes are enough (4x less memory)
        data = [(d[0], d[1].astype(np.uint8), d[2]) for d in data]
    print(f"{part}: {len(rows)} screens loaded in {time.time() - t0:.0f}s", flush=True)
    return rows, data


def cell_eval_arrays(rows, data, scorer):
    """Per screen: (scores, labels) of the evaluated cells (photo or avatar union)."""
    out = []
    for row, (img, masks, (W, H)) in zip(rows, data):
        cov = cell_targets(masks).numpy()
        pos = np.maximum(cov[0], cov[1])
        sc = scorer(row, img, masks, (W, H))[: pos.shape[0], : pos.shape[1]]
        keep = ((pos >= 0.5) | (pos == 0)) & (cov[2] == 0)
        if H == 2460 and W == 1080:  # phone status / nav bars hold no photo
            ys = np.arange(pos.shape[0]) * CELL
            keep &= ((ys + CELL > PHONE_BARS[0]) & (ys < H - PHONE_BARS[1]))[:, None]
        # per true photo / avatar (>= 128 px both sides): scores of the cells whose centre lies inside it
        boxes = []
        for b in row[1] + row[2]:
            l, t, r, bt = b
            if r - l < 128 or bt - t < 128:
                continue
            ys, xs = slice(int(t // DOWN), int(bt // DOWN)), slice(int(l // DOWN), int(r // DOWN))
            if masks[2][ys, xs].mean() > 0.9:  # moved to ignore (empty web rect) or labelled ignore
                continue
            cx = (np.arange(sc.shape[1]) + 0.5) * CELL; cy = (np.arange(sc.shape[0]) + 0.5) * CELL
            inx = (cx >= l) & (cx < r); iny = (cy >= t) & (cy < bt)
            if inx.any() and iny.any():
                boxes.append((os.path.basename(row[0]), b, sc[np.ix_(iny, inx)].ravel()))
        out.append((sc[keep], (pos[keep] >= 0.5).astype(np.int8), row[4], boxes))
    return out


def photo_metrics(arrs, thr):
    """Per true photo: share of its cells found. found = >= 50% (a solid region), missed = < 10% (all but
    invisible to region building). Misses are listed so they can be looked at."""
    fr, miss = [], []
    for a in arrs:
        for name, b, s in a[3]:
            f = float((s >= thr).mean())
            fr.append(f)
            if f < 0.1:
                miss.append((name, b, round(f, 2)))
    fr = np.array(fr)
    return {"photos": len(fr), "found50": float((fr >= 0.5).mean()) if len(fr) else float("nan"),
            "missed": int((fr < 0.1).sum()), "miss_list": miss}


def _metrics(arrs, thr):
    s = np.concatenate([a[0] for a in arrs]); y = np.concatenate([a[1] for a in arrs])
    p = s >= thr
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    return {"recall": tp / max(tp + fn, 1), "fp_rate": fp / max((y == 0).sum(), 1),
            "precision": tp / max(tp + fp, 1), "pos": int(y.sum()), "neg": int((y == 0).sum())}


def _auc(s, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if not npos or not nneg:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)  # average ranks of ties
    csum = np.cumsum(cnt); ranks = (csum - (cnt - 1) / 2)[inv]
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


_AUC_CACHE = {}


def _auc_ci(arrs, boots=100):
    """AUC and its bootstrap CI over screens; independent of the threshold, so computed once per set."""
    key = (id(arrs[0]), len(arrs))
    if key not in _AUC_CACHE:
        s = np.concatenate([a[0] for a in arrs]); y = np.concatenate([a[1] for a in arrs])
        rng = np.random.default_rng(1); v = []
        for _ in range(boots):
            sub = [arrs[i] for i in rng.integers(len(arrs), size=len(arrs))]
            v.append(_auc(np.concatenate([a[0] for a in sub]), np.concatenate([a[1] for a in sub])))
        _AUC_CACHE[key] = (_auc(s, y), (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)))
    return _AUC_CACHE[key]


def report(arrs, thr, name, boots=300):
    m = _metrics(arrs, thr)
    m["auc"], auc_ci = _auc_ci(arrs)
    rng = np.random.default_rng(0)
    bs = {"recall": [], "fp_rate": []}
    for _ in range(boots):
        sub = [arrs[i] for i in rng.integers(len(arrs), size=len(arrs))]
        mm = _metrics(sub, thr)
        bs["recall"].append(mm["recall"]); bs["fp_rate"].append(mm["fp_rate"])
    ci = {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in bs.items()}
    ci["auc"] = auc_ci
    print(f"  {name:<28} recall {m['recall']:.3f} [{ci['recall'][0]:.3f}-{ci['recall'][1]:.3f}]  "
          f"false-cell rate {m['fp_rate']:.3f} [{ci['fp_rate'][0]:.3f}-{ci['fp_rate'][1]:.3f}]  "
          f"precision {m['precision']:.3f}  AUC {m['auc']:.3f} [{ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}]  "
          f"(pos {m['pos']}, neg {m['neg']}, screens {len(arrs)})", flush=True)
    pm = photo_metrics(arrs, thr)
    print(f"  {'':<28} photos {pm['photos']}: >= 50% of cells found {pm['found50']:.3f}, "
          f"missed (< 10% of cells) {pm['missed']}", flush=True)
    for x in pm["miss_list"][:15]:
        print(f"  {'':<30} missed {x}", flush=True)
    m.update(pm)
    return m


def thr_for_recall(arrs, target):
    s = np.concatenate([a[0] for a in arrs]); y = np.concatenate([a[1] for a in arrs])
    pos = np.sort(s[y == 1])
    return float(pos[int((1 - target) * len(pos))]) if len(pos) else 0.5


def model_scorer(model):
    def f(row, img, masks, wh):
        p = predict(model, img)
        return np.maximum(p[0], p[1])
    return f


def baseline_scorer():
    sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
    from photo_regions import find_regions

    def f(row, img, masks, wh):
        W, H = wh
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        content = (0, PHONE_BARS[0], W, H - PHONE_BARS[1]) if (W, H) == (1080, 2460) else (0, 0, W, H)
        regs = find_regions(full, content)
        m = _raster(regs, masks.shape[1], masks.shape[2], W / masks.shape[2])
        return cell_targets(m[None])[0].numpy()  # region coverage of each cell; >= 0.5 = covered
    return f


def load_synth(pattern):
    import glob
    if pattern.endswith("_imgs.npy"):  # memory-mapped (this PC has 7.4 GB of RAM): <name>_imgs.npy + <name>_masks.npy
        imgs, masks = np.load(pattern, mmap_mode="r"), np.load(pattern.replace("_imgs.npy", "_masks.npy"), mmap_mode="r")
        print(f"synthetic screens: {len(imgs)} (memory-mapped)", flush=True)
        return imgs, masks
    imgs, masks = [], []
    for f in sorted({f for pt in pattern.split(",") for f in glob.glob(pt)}):  # comma-separated globs
        z = np.load(f)
        imgs.append(z["imgs"]); masks.append(z["masks"])
    if not imgs:
        return None
    imgs, masks = np.concatenate(imgs), np.concatenate(masks)
    print(f"synthetic screens: {len(imgs)}", flush=True)
    return imgs, masks


def train(out, epochs, seed, synth_glob=None, n_per_epoch=2400, widths=(16, 32, 40), hardneg=0.0, flatw=False,
          init=None, lr=3e-3, pseudo=None, pseudo_p=0.5, emoji=None):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    trows, tdata = load_split("train")
    drows, ddata = load_split("dev")
    synth = load_synth(synth_glob) if synth_glob else None
    crop = (192 * (8 // DOWN), 128 * (8 // DOWN))
    ds = TrainSet([(d[0], d[1]) for d in tdata], crop=crop, n=n_per_epoch, seed=seed, synth=synth,
                  dark_p=0.5 if synth_glob else 0.0, pseudo=load_synth(pseudo) if pseudo else None, pseudo_p=pseudo_p, emoji=emoji)
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
    model, kind = CellNet(widths, down=DOWN), {}
    if init:  # fine-tune from a checkpoint (e.g. v2, whose training screens are lost): its widths win
        ck0 = torch.load(init, map_location="cpu")
        widths = tuple(ck0.get("widths", widths))
        kind = {k: ck0[k] for k in ("kind",) if k in ck0}
        if ck0.get("down", 8) == DOWN:
            model = from_ck(ck0)
        else:
            model = CellNet(widths, down=DOWN)
            sd = {k: v for k, v in ck0["model"].items() if not k.startswith("stem.")}
            model.load_state_dict(sd, strict=False)
            print(f"init body+head from {init} (down {ck0.get('down', 8)} -> {DOWN}, ep {ck0.get('ep')}), lr {lr}", flush=True)
        if ck0.get("down", 8) == DOWN:
            print(f"init from {init} (ep {ck0.get('ep')}), lr {lr}", flush=True)
    print("params", sum(p.numel() for p in model.parameters()), "MACs/screen %.1fM" % (macs(model) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, log = -1, []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, t in dl:
            loss = masked_loss(model(x), t, hardneg, flatw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        model.eval()
        arrs = cell_eval_arrays(drows, ddata, model_scorer(model))
        thr = thr_for_recall(arrs, 0.97)
        m = _metrics(arrs, thr)
        s = np.concatenate([a[0] for a in arrs]); y = np.concatenate([a[1] for a in arrs])
        auc = _auc(s, y)
        # pick by false-cell rate at 97% dev recall (recall first, then fewer wasted / wrong cells)
        score = -m["fp_rate"]
        print(f"ep {ep:2d} loss {tot / len(dl):.4f}  dev AUC {auc:.4f}  fp@97 {m['fp_rate']:.4f} thr {thr:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        log.append({"ep": ep, "loss": tot / len(dl), "auc": auc, "fp97": m["fp_rate"], "thr97": thr})
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "ep": ep, "thr97": thr, "widths": list(widths), "down": DOWN, **kind}, f"{out}/best.pt")
    torch.save({"model": model.state_dict(), "ep": epochs - 1, "thr97": thr, "widths": list(widths), "down": DOWN, **kind},
               f"{out}/last.pt")
    json.dump(log, open(f"{out}/log.json", "w", newline="\n"), indent=1)


def evaluate(out, part, draw):
    ck = torch.load(f"{out}/best.pt", map_location="cpu")
    set_down(ck.get("down", 8))
    model = from_ck(ck)
    # thresholds come from dev only
    drows, ddata = load_split("dev")
    darrs = cell_eval_arrays(drows, ddata, model_scorer(model))
    thrs = {r: thr_for_recall(darrs, r) for r in (0.95, 0.97, 0.99)}
    # the highest threshold that misses no dev photo (no photo with < 10% of its cells found)
    cand = sorted({round(float(v), 3) for v in np.linspace(0.001, 0.9, 300)}, reverse=True)
    thrs["no-miss"] = next((t for t in cand if photo_metrics(darrs, t)["missed"] == 0), cand[-1])
    print(f"checkpoint ep {ck['ep']}; dev thresholds " + ", ".join(f"{r}: {t:.3f}" for r, t in thrs.items()))
    rows, data = (drows, ddata) if part == "dev" else load_split(part)
    arrs = darrs if part == "dev" else cell_eval_arrays(rows, data, model_scorer(model))
    t0 = time.time()
    barrs = cell_eval_arrays(rows, data, baseline_scorer())
    print(f"baseline PhotoRegions ran in {time.time() - t0:.0f}s")
    groups = sorted({a[2] for a in arrs})
    sel = {"all": lambda g: True, "apps": lambda g: g.startswith("app:"), "web": lambda g: g == "web",
           "mv": lambda g: g == "mv",
           "phone": lambda g: g.startswith("phone:")}
    sel.update({g: (lambda gg: (lambda g: g == gg))(g) for g in groups if g.startswith("app:")})
    res = {}
    for name, f in sel.items():
        a = [x for x in arrs if f(x[2])]; b = [x for x in barrs if f(x[2])]
        if not a:
            continue
        print(f"== {part} / {name}")
        res[name] = {"baseline": report(b, 0.5, "PhotoRegions (regions)")}
        for r, t in thrs.items():
            res[name][f"model@dev{r}"] = report(a, t, f"model thr {t:.3f} (dev rec {r})")
    json.dump(res, open(f"{out}/eval_{part}.json", "w", newline="\n"), indent=1, default=float)
    if draw:
        d = f"{out}/draw_{part}"; os.makedirs(d, exist_ok=True)
        from PIL import ImageDraw
        t = thrs[0.97]
        for row, (img, masks, wh) in zip(rows, data):
            p = predict(model, img); p = np.maximum(p[0], p[1])
            im = Image.fromarray(img).convert("RGBA")
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
            for cy, cx in zip(*np.nonzero(p >= t)):
                dr.rectangle([cx * STRIDE, cy * STRIDE, cx * STRIDE + STRIDE - 1, cy * STRIDE + STRIDE - 1],
                             fill=(255, 0, 0, 70))
            sx = wh[0] / img.shape[1]
            for l, tp, r, b in row[1] + row[2]:
                dr.rectangle([l / sx, tp / sx, r / sx, b / sx], outline=(0, 200, 0, 255), width=1)
            name = row[4].replace("app:", "") + "_" + os.path.basename(row[0]).rsplit(".", 1)[0]
            Image.alpha_composite(im, ov).convert("RGB").save(f"{d}/{name}.jpg", quality=85)


def content_of(W, H):
    return (0, PHONE_BARS[0], W, H - PHONE_BARS[1]) if (W, H) == (1080, 2460) else (0, 0, W, H)


def model_cell_mask(model, full, content, thr):
    """Model mask on PhotoRegions' own cell grid: samples every 8th px from the content's top-left corner."""
    l, t, r, b = content
    sub = np.ascontiguousarray(full[t:b:DOWN, l:r:DOWN][: (b - t) // DOWN, : (r - l) // DOWN])
    p = predict(model, sub)
    gh, gw = sub.shape[0] // STRIDE, sub.shape[1] // STRIDE
    return np.maximum(p[0], p[1])[:gh, :gw] >= thr


def oracle_cell_mask(full, content, boxes):
    """Perfect cell mask from the true boxes (cell centre inside a photo/avatar box) on PhotoRegions' grid:
    what PhotoRegions makes of a flawless map, so its own merges/splits show apart from the map's errors."""
    l, t, r, b = content
    c = DOWN * STRIDE
    gh, gw = ((b - t) // DOWN) // STRIDE, ((r - l) // DOWN) // STRIDE
    ys = t + np.arange(gh) * c + c // 2; xs = l + np.arange(gw) * c + c // 2
    m = np.zeros((gh, gw), bool)
    for x0, y0, x1, y1 in boxes:
        m[np.ix_((ys >= y0) & (ys < y1), (xs >= x0) & (xs < x1))] = True
    return m


def region_eval(out, part, thr_names, draw):
    """Whole PhotoRegions (boxes, growing, splitting) fed by the colour rules vs by the model's cell mask,
    scored with ml/region_bench.py's per-photo metrics. Thresholds come from dev (as in `eval`)."""
    sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
    sys.path.insert(0, os.path.abspath("ml"))
    from photo_regions import find_regions
    import region_bench as rb
    ck = torch.load(f"{out}/best.pt")
    model = CellNet(tuple(ck.get("widths", (16, 32, 40)))); model.load_state_dict(ck["model"]); model.eval()
    drows, ddata = load_split("dev")
    darrs = cell_eval_arrays(drows, ddata, model_scorer(model))
    cand = sorted({round(float(v), 3) for v in np.linspace(0.001, 0.9, 300)}, reverse=True)
    allthr = {"dev95": thr_for_recall(darrs, 0.95), "dev97": thr_for_recall(darrs, 0.97),
              "dev99": thr_for_recall(darrs, 0.99),
              "nomiss": next((t for t in cand if photo_metrics(darrs, t)["missed"] == 0), cand[-1])}
    thrs = {k: allthr[k] if k in allthr else float(k) for k in thr_names}  # names or plain numbers (app: 0.2)
    print("thresholds", {k: round(v, 3) for k, v in thrs.items()}, flush=True)
    rows = list_rows(part)
    finders = {"PhotoRegions": None, "oracle_map": "oracle", **{f"model@{k}": v for k, v in thrs.items()}}
    recs = {k: [] for k in finders}; screens = {k: [] for k in finders}
    t0 = time.time()
    for n, row in enumerate(rows):
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = content_of(W, H)
        if row[4] == "mv":
            content = (content[0], content[1], content[2], H - black_bottom(row[0]))
        gray = np.asarray(Image.fromarray(full).convert("L"), dtype=np.int16)
        boxes = [b for b in row[1] + row[2] if b[2] - b[0] >= 128 and b[3] - b[1] >= 128]
        ign = list(row[3])
        if row[4] == "web":
            empty = [b for b in boxes if _empty_box(gray, b)]
            ign += empty
            boxes = [b for b in rb._dedupe(boxes) if b not in empty and rb.photographic(full, b)]
        group = "apps" if row[4].startswith("app:") else ("phone" if row[4].startswith("phone:") else row[4])
        for k, thr in finders.items():
            ts = time.perf_counter()
            if thr is None:
                regs = find_regions(full, content)
            elif thr == "oracle":
                regs = find_regions(full, content, oracle_cell_mask(full, content, boxes))
            else:
                regs = find_regions(full, content, model_cell_mask(model, full, content, thr))
            ms = (time.perf_counter() - ts) * 1000
            sr = rb.score_screen(boxes, regs, full)
            for r in sr:
                r.update(file=os.path.basename(row[0]), group=group, app=row[4])
            recs[k] += sr
            screens[k].append({"file": os.path.basename(row[0]), "group": group, "regions": len(regs), "ms": ms,
                               "regs": regs, "extra": rb.extra_area(boxes + ign, regs, H, W)})
            if draw and k == f"model@{thr_names[0]}":
                from PIL import ImageDraw
                d = f"{out}/regions_{part}"; os.makedirs(d, exist_ok=True)
                im = Image.fromarray(full); dr = ImageDraw.Draw(im)
                for p in boxes:
                    dr.rectangle(p, outline=(0, 90, 255), width=4)
                for r in regs:
                    dr.rectangle(r, outline=(0, 200, 0), width=8)
                im.thumbnail((540, 1230))
                im.save(f"{d}/{row[4].replace('app:', '')}_{os.path.basename(row[0]).rsplit('.', 1)[0]}.jpg", quality=80)
        if n % 100 == 99:
            print(f"  {n + 1}/{len(rows)} screens ({time.time() - t0:.0f}s)", flush=True)
    keys = ["photos", "iou>=0.7", "merged", "split", "area_covered", "missed(<50%)", "content_covered",
            "content_miss", "extra_area", "regions_per_screen"]
    res = {}
    for g in ("apps", "web", "mv", "phone"):
        if not any(s["group"] == g for s in screens["PhotoRegions"]):
            continue
        print(f"== {part} / {g}")
        print(f"  {'':22s}" + "".join(f"{x[:12]:>13s}" for x in keys))
        for k in finders:
            rr = [r for r in recs[k] if r["group"] == g]; ss = [s for s in screens[k] if s["group"] == g]
            m = rb.aggregate(rr, ss)
            res[f"{g}/{k}"] = m
            print(f"  {k:22s}" + "".join(f"{m[x]:13.3f}" if isinstance(m[x], float) else f"{m[x]:13d}" for x in keys))
            miss = [(r["app"], r["file"], r["photo"], round(r["ccov"], 2)) for r in rr if r["ccov"] < 0.5]
            for x in miss[:12]:
                print(f"  {'':24s}content < 50% covered: {x}")
            if len(miss) > 12:
                print(f"  {'':24s}... {len(miss) - 12} more")
    json.dump(res, open(f"{out}/regions_{part}.json", "w", newline="\n"), indent=1, default=float)


def kinds_eval(outs, synth_glob, thrs):
    """Recall per photo KIND on held-out synthetic screens (ml/cellmap_synth.py --part test, which records an
    instance map and kind tags). Per photo: its cells = cells >= 50% covered by its visible pixels (or every
    touched cell when none is); found = share of them scoring >= thr; missed = < 10% found (the photo_metrics
    rule). Several checkpoints side by side, each at the given thresholds."""
    import glob
    files = sorted(glob.glob(synth_glob))
    data = []
    for f in files:
        z = np.load(f)
        for img, ins, tg in zip(z["imgs"], z["inst"], z["tags"]):
            data.append((img, ins, json.loads(str(tg))))
    print(f"{len(data)} synthetic test screens from {len(files)} files", flush=True)
    models = {}
    for o in outs:
        ck = torch.load(o if o.endswith(".pt") else f"{o}/best.pt")
        m = CellNet(tuple(ck.get("widths", (16, 32, 40)))); m.load_state_dict(ck["model"]); m.eval()
        models[o] = m
    stats = {}  # (model, thr) -> tag -> [found shares]
    for img, ins, tags in data:
        h, w = ins.shape
        ids = [i for i in range(1, len(tags) + 1)]
        covs = {}
        for i in ids:
            m = torch.from_numpy((ins == i).astype(np.float32))[None, None]
            if not m.any():
                continue  # fully hidden (popup, bars)
            c = F.avg_pool2d(_pad8(m), STRIDE)[0, 0].numpy()
            sel = c >= 0.5
            covs[i] = sel if sel.any() else c > 0
        for o, model in models.items():
            p = predict(model, img); p = np.maximum(p[0], p[1])
            for i, sel in covs.items():
                sc = p[: sel.shape[0], : sel.shape[1]][sel[: p.shape[0], : p.shape[1]]]
                for t in thrs:
                    f = float((sc >= t).mean()) if sc.size else 0.0
                    d = stats.setdefault((o, t), {})
                    for tag in tags[i - 1] + ["all"]:
                        d.setdefault(tag, []).append(f)
    tags_all = sorted({t for d in stats.values() for t in d}, key=lambda t: (t != "all", t))
    res = {}
    print(f"{'kind':<16}{'n':>6} " + " ".join(f"{os.path.basename(o.rstrip('/'))[:14] + '@' + str(t):>24}"
                                          for (o, t) in stats))
    for tag in tags_all:
        n = max(len(d.get(tag, [])) for d in stats.values())
        cells = []
        for k, d in stats.items():
            v = np.array(d.get(tag, []))
            miss = int((v < 0.1).sum()); f50 = float((v >= 0.5).mean()) if len(v) else float("nan")
            cells.append(f"miss {miss:4d} ({miss / max(len(v), 1):5.1%}) f50 {f50:.2f}")
            res.setdefault(f"{k[0]}@{k[1]}", {})[tag] = {"n": len(v), "missed": miss, "found50": f50}
        print(f"{tag:<16}{n:>6} " + " ".join(f"{c:>24}" for c in cells))
    return res


WEB_KINDS = "ml/data/region_bench_kinds"  # test only (ml/region_bench_kinds.py, DOM labels + DOM kinds)


def real_kinds_eval(outs, thrs):
    """Recall per photo kind on REAL test screens: cells_test apps, region_bench web and region_bench_kinds.
    Kinds = pixel kinds (ml/cellmap_types.py) + DOM kinds (circle, rounded, shaped, rotated, png) where known.
    Same per-photo rule as photo_metrics (cells whose centre is inside the box; missed = < 10% found)."""
    sys.path.insert(0, os.path.abspath("ml"))
    sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
    import cellmap_types as ct
    import region_bench as rb
    rows = list_rows("test")
    dom = {}
    if os.path.exists(f"{WEB_KINDS}/rects.jsonl"):
        for l in open(f"{WEB_KINDS}/rects.jsonl", encoding="utf8"):
            r = json.loads(l)
            rows.append((f"{WEB_KINDS}/{r['file']}", r["photos"], [], [], "web", False))
            dom[f"{WEB_KINDS}/{r['file']}"] = {tuple(b): k for b, k in zip(r["photos"], r["kinds"])}
    models = {}
    for o in outs:
        ck = torch.load(o if o.endswith(".pt") else f"{o}/best.pt")
        m = CellNet(tuple(ck.get("widths", (16, 32, 40)))); m.load_state_dict(ck["model"]); m.eval()
        models[o] = m
    stats, misses = {}, {}
    t0 = time.time()
    for n, row in enumerate(rows):
        img, masks, (W, H) = load_screen(row)
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        if row[4] == "web":
            g = np.asarray(Image.fromarray(full).convert("L"), dtype=np.int16)
            # as region_eval: no empty rects (not loaded), only photo-like images (no logos / flat graphics)
            photos = [b for b in row[1] if not _empty_box(g, b) and rb.photographic(full, b)]
        else:
            photos = list(row[1])
        boxes = photos + list(row[2])
        src = "webk" if row[0].startswith(WEB_KINDS) else ("app" if row[4].startswith("app:") else "web")
        items = []
        for i, b in enumerate(boxes):
            l, t, r, bt = b
            if r - l < 128 or bt - t < 128:
                continue
            tg = ct.tags_of(full, b, boxes, i >= len(photos), H, W)
            if tg is None:
                continue
            tg |= set(dom.get(row[0], {}).get(tuple(b), [])) | {"src:" + src, "all"}
            # content cells: >= 50% of the cell's 8 px blocks inside the photo hold content (luma range > 8),
            # so white studio backgrounds and padding inside a box are not counted as missed
            cb = rb.content_blocks(full, [int(v) for v in b])
            items.append((b, tg, cb))
        for o, model in models.items():
            p = predict(model, img); p = np.maximum(p[0], p[1])
            cx = (np.arange(p.shape[1]) + 0.5) * CELL; cy = (np.arange(p.shape[0]) + 0.5) * CELL
            for b, tg, cb in items:
                l, t, r, bt = [int(v) for v in b]
                inx = np.nonzero((cx >= l) & (cx < r))[0]; iny = np.nonzero((cy >= t) & (cy < bt))[0]
                if not (len(inx) and len(iny)):
                    continue
                keep = []
                for yi in iny:
                    for xi in inx:
                        by0, bx0 = (yi * CELL - t) // 8, (xi * CELL - l) // 8
                        blk = cb[max(by0, 0):max(by0 + 4, 0), max(bx0, 0):max(bx0 + 4, 0)]
                        if blk.size and blk.mean() >= 0.5:
                            keep.append(p[yi, xi])
                if not keep:
                    continue  # no content cell at all (flat image): nothing to find
                sc = np.array(keep)
                for th in thrs:
                    f = float((sc >= th).mean())
                    d = stats.setdefault((o, th), {})
                    for k in tg:
                        d.setdefault(k, []).append(f)
                    if f < 0.1:
                        misses.setdefault((o, th), []).append((os.path.basename(row[0]), b, sorted(tg - {"all"})))
        if n % 200 == 199:
            print(f"  {n + 1}/{len(rows)} screens ({time.time() - t0:.0f}s)", flush=True)
    order = ["all", "src:app", "src:web", "src:webk"] + ct.KEYS + ["shaped", "rotated", "png"]
    keys = order + sorted({k for d in stats.values() for k in d} - set(order))
    print(f"{'kind':<12}{'n':>6} " + " ".join(f"{os.path.basename(o.rstrip('/'))[:14] + '@' + str(t):>24}"
                                          for (o, t) in stats))
    res = {}
    for k in keys:
        n = max(len(d.get(k, [])) for d in stats.values())
        if not n:
            continue
        cells = []
        for key, d in stats.items():
            v = np.array(d.get(k, []))
            miss = int((v < 0.1).sum()); f50 = float((v >= 0.5).mean()) if len(v) else float("nan")
            cells.append(f"miss {miss:4d} ({miss / max(len(v), 1):5.1%}) f50 {f50:.2f}")
            res.setdefault(f"{key[0]}@{key[1]}", {})[k] = {"n": len(v), "missed": miss, "found50": f50}
        print(f"{k:<12}{n:>6} " + " ".join(f"{c:>24}" for c in cells))
    for key, ms in misses.items():
        print(f"misses {key[0]}@{key[1]}: {len(ms)}")
        for x in ms[:40]:
            print("   ", x)
    res["misses"] = {f"{k[0]}@{k[1]}": v for k, v in misses.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "regions", "kinds"])
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synth", default=None, help="train: glob of cellmap_synth.py .npz files (+ dark-mode aug)")
    ap.add_argument("--n-per-epoch", type=int, default=2400)
    ap.add_argument("--widths", default="16,32,40", help="train: CellNet channel widths (phone speed: RESULTS.md)")
    ap.add_argument("--hardneg", type=float, default=0.0, help="train: extra weight on confident non-photo cells")
    ap.add_argument("--flatw", action="store_true", help="train: flat cells inside photos weigh 0")
    ap.add_argument("--extra", default="", help="train: comma-separated extra screen dirs (rects.jsonl), train only")
    ap.add_argument("--init", default=None, help="train: start from this checkpoint (fine-tune)")
    ap.add_argument("--lr", type=float, default=3e-3, help="train: peak learning rate (fine-tune: ~3e-4)")
    ap.add_argument("--pseudo", default=None, help="train: <name>_imgs.npy of teacher-labeled phone screens "
                    "(ml/cellmap_teacher.py label)")
    ap.add_argument("--pseudo-p", type=float, default=0.5, help="train: their share among the non-synthetic draws")
    ap.add_argument("--emoji", default=None, help="train: a sheet of 32 px emojis to paste on every third screen (ml/out/map_inputs/emoji.webp)")
    ap.add_argument("--no-apps", action="store_true", help="train: drop the rebuilt app_bench/cells screens")
    ap.add_argument("--down", type=int, default=8, choices=[4, 8], help="train: screen px per input px (4 or 8)")
    ap.add_argument("--part", default="dev", choices=["dev", "test", "mvtest", "phonetest", "watest"])
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--thr", default="dev95,dev97,nomiss", help="regions: dev thresholds to compare; "
                    "kinds: plain numbers, e.g. 0.1,0.2")
    ap.add_argument("--models", default=None, help="kinds: comma-separated run dirs or .pt files (default: out)")
    a = ap.parse_args()
    set_down(a.down)
    EXTRA_TRAIN.extend(d for d in a.extra.split(",") if d)
    if a.no_apps:
        NO_APPS.append(True)
    if a.cmd == "train":
        train(a.out, a.epochs, a.seed, a.synth, a.n_per_epoch, tuple(int(v) for v in a.widths.split(",")),
              a.hardneg, a.flatw, a.init, a.lr, pseudo=a.pseudo, pseudo_p=a.pseudo_p, emoji=a.emoji)
    elif a.cmd == "kinds":
        ms, th = (a.models or a.out).split(","), [float(v) for v in a.thr.split(",")]
        res = kinds_eval(ms, a.synth, th) if a.synth else real_kinds_eval(ms, th)
        tag = "kinds_synth" if a.synth else "kinds_real"
        json.dump(res, open(f"{a.out.rstrip('/')}_{tag}.json" if a.out.endswith(".pt") else f"{a.out}/{tag}.json",
                            "w", newline="\n"), indent=1)
    elif a.cmd == "regions":
        region_eval(a.out, a.part, a.thr.split(","), a.draw)
    else:
        evaluate(a.out, a.part, a.draw)


if __name__ == "__main__":
    main()
