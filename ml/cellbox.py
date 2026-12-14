"""Photo-cell map with a box head (experiment, 14 Dec 2026): every photo cell also predicts the distances to the
four edges of the photo it belongs to (FCOS-style), so the model itself says where each photo starts and ends and
PhotoRegions' hand rules (connected components, grow, XY-cut) are not needed to cut the mask into rectangles.

Why: on phone screens PhotoRegions doubles the map's own extra area (mask 11% -> rectangles 21%, RESULTS.md).

Same backbone as CellNet (13k params) + one small head (a depthwise block and a 1x1 conv to 4 numbers per cell).
Distances are in input px (1/8 screen), predicted as exp(raw) * STRIDE.

Splits: a few whole phone scroll sessions (PHONE_DEV) are held out of training as dev; phonetest stays the test.
The baseline is the same recipe with the box loss off (--boxw 0): the cell map alone + PhotoRegions.

    python ml/cellbox.py train ml/out/cellbox_b01 --boxw 0.1
    python ml/cellbox.py eval --models ml/out/cellbox_b0,ml/out/cellbox_b01 [--part dev|test]
"""
import argparse
import glob
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath("ml"))
sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
import cellmap as cm  # noqa: E402
from cellmap import DOWN, STRIDE  # noqa: E402

# whole phone scroll sessions held out of training: the dev set of this experiment (84 screens, 8 apps;
# ali_dark and tg_dark added for the affinity run: PhotoRegions merges there)
PHONE_DEV = {"ali_light", "ali_dark", "tg_dark", "fb2_dark", "play_search", "tg2_kan_dark", "tt_travel", "wa_ch_light", "web_walla",
             "yt_d2_home"}


def group_of(path):
    return re.sub(r"_?\d+\.png$", "", os.path.basename(path))


def rows_of(part):
    if part == "test":
        return cm.phone2_rows("test")
    ph = cm.phone2_rows("train")
    if part == "dev":
        return [r for r in ph if group_of(r[0]) in PHONE_DEV]
    held = {r[0] for r in ph if group_of(r[0]) in PHONE_DEV}
    return [r for r in cm.list_rows("train") if r[0] not in held]


# ---------------------------------------------------------------- data

def load_inst(row):
    """cm.load_screen + an instance map at the same 1/DOWN scale (box id, smaller boxes on top)."""
    small, masks, wh = cm.load_screen(row)
    h, w = small.shape[:2]
    inst = np.zeros((h, w), np.uint16)
    boxes = []
    for b in row[1] + row[2]:
        l, t = int(np.floor(b[0] / DOWN)), int(np.floor(b[1] / DOWN))
        r, bt = int(np.ceil(b[2] / DOWN)), int(np.ceil(b[3] / DOWN))
        l, t, r, bt = max(l, 0), max(t, 0), min(r, w), min(bt, h)
        if r <= l or bt <= t:
            continue
        if row[4] == "web" and masks[0][t:bt, l:r].mean() < 0.5:  # empty web rect, moved to ignore
            continue
        boxes.append((l, t, r, bt))
    for i, (l, t, r, bt) in enumerate(sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))):
        inst[t:bt, l:r] = i + 1
    return small, masks, inst


def load_synth_inst(pattern):
    imgs, masks, inst = [], [], []
    for f in sorted({f for pt in pattern.split(",") for f in glob.glob(pt)}):
        z = np.load(f)
        imgs.append(z["imgs"]); masks.append(z["masks"]); inst.append(z["inst"])
    if not imgs:
        raise SystemExit(f"no synthetic screens in {pattern}")
    imgs, masks, inst = np.concatenate(imgs), np.concatenate(masks), np.concatenate(inst)
    print(f"synthetic screens: {len(imgs)}", flush=True)
    return imgs, masks, inst


def box_targets(inst):
    """Per output cell: distances (input px) from the cell centre to the left, top, right, bottom edge of the
    box whose id sits at the centre, and a positive flag. Boxes are the id's extent inside the crop (a crop edge
    acts like a screen edge)."""
    h, w = inst.shape
    gh, gw = h // STRIDE, w // STRIDE
    c = STRIDE // 2
    cid = inst[c::STRIDE, c::STRIDE][:gh, :gw]
    CY = (torch.arange(gh, dtype=torch.float32) * STRIDE + c)[:, None].expand(gh, gw)
    CX = (torch.arange(gw, dtype=torch.float32) * STRIDE + c)[None, :].expand(gh, gw)
    t = torch.zeros(6, gh, gw)
    t[5] = cid
    for i in cid.unique().tolist():
        if i == 0:
            continue
        ys, xs = torch.nonzero(inst == i, as_tuple=True)
        y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
        s = cid == i
        t[0][s] = (CX - x0)[s]; t[1][s] = (CY - y0)[s]; t[2][s] = (x1 - CX)[s]; t[3][s] = (y1 - CY)[s]
        t[4][s] = 1
    return t


class BoxSet(cm.TrainSet):
    """cm.TrainSet's augmentations with the instance map carried along (channel 3 during augmentation)."""

    def __getitem__(self, i):
        rng = np.random.default_rng((self.rng.integers(1 << 31), i))
        real = self.synth is None or rng.random() >= self.synth_p
        if real:
            img, masks, inst = self.s[rng.integers(len(self.s))]
        else:
            k = rng.integers(len(self.synth[0]))
            img, masks, inst = self.synth[0][k], self.synth[1][k], self.synth[2][k]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
        m = torch.cat([torch.from_numpy(np.ascontiguousarray(masks)).float(),
                       torch.from_numpy(inst.astype(np.float32))[None]])
        if real:
            ui = m[:2].sum(0) + m[2] == 0
            if ui.any():
                lum = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
                if lum[ui].mean() > 0.6 and rng.random() < self.dark_p:
                    d = (1 - 2 * lum) + rng.uniform(0, 0.12)
                    x = torch.where(ui[None], x + d[None], x)
                photo = (m[0] + m[1]) > 0
                if photo.any() and rng.random() < 0.15:
                    x = torch.where(photo[None], x * rng.uniform(0.15, 0.5), x)
            x = x.clamp(0, 1)
        sc = rng.uniform(0.8, 1.25)
        if abs(sc - 1) > 0.02:
            size = (max(int(x.shape[1] * sc), 16), max(int(x.shape[2] * sc), 16))
            x = F.interpolate(x[None], size=size, mode="bilinear", align_corners=False, antialias=sc < 1)[0]
            m = F.interpolate(m[None], size=size, mode="nearest")[0]
        ch, cw = self.crop
        H, W = x.shape[1:]
        if H < ch or W < cw:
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
        inst, m = m[3], m[:3]
        lum = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None, None]
        rngl = (F.max_pool2d(lum, 3, 1, 1) + F.max_pool2d(-lum, 3, 1, 1))[0, 0]
        content = ((rngl > 8 / 255) & ((m[0] + m[1]) > 0)).float()
        m = torch.cat([m, content[None]])
        x = x * rng.uniform(0.7, 1.3) + rng.uniform(-0.12, 0.12)
        g = x.mean(0, keepdim=True)
        x = g + (x - g) * rng.uniform(0.6, 1.4)
        if rng.random() < 0.1:
            x = g.expand_as(x)
        if rng.random() < 0.3:
            x = F.interpolate(F.interpolate(x[None], scale_factor=0.5, mode="bilinear", antialias=True),
                              size=x.shape[1:], mode="bilinear")[0]
        x = x.clamp(0, 1)
        return x, F.avg_pool2d(m[None], STRIDE)[0], box_targets(inst)


# ---------------------------------------------------------------- model

class BoxNet(cm.CellNet):
    """mode "box": 4 edge distances per cell. mode "aff": 2 link logits per cell, "the cell to my right / below
    belongs to the same photo as me" (affinities: the model itself says where one photo ends and the next starts)."""

    def __init__(self, w=(16, 32, 40), mode="box"):
        super().__init__(w)
        self.mode = mode
        self.box = nn.Sequential(cm._dw(w[2], w[2]), nn.Conv2d(w[2], 4 if mode == "box" else 2, 1))
        if mode == "box":
            nn.init.constant_(self.box[1].bias, float(np.log(8.0)))  # start at 8 cells = 256 screen px per side

    def forward(self, x):
        f = self.body(self.stem(x))
        return self.head(f), self.box(f)


def dists(raw):
    return torch.exp(raw.clamp(-4, 6)) * STRIDE


def iou_loss(raw, tgt):
    """-log IoU (FCOS) of the predicted and true box of every positive cell; both contain the cell centre."""
    pos = tgt[:, 4] > 0
    if not pos.any():
        return raw.sum() * 0
    p = dists(raw).permute(0, 2, 3, 1)[pos]
    g = tgt[:, :4].permute(0, 2, 3, 1)[pos].clamp(min=0.5)
    pa = (p[:, 0] + p[:, 2]) * (p[:, 1] + p[:, 3]); ga = (g[:, 0] + g[:, 2]) * (g[:, 1] + g[:, 3])
    inter = (torch.min(p[:, 0], g[:, 0]) + torch.min(p[:, 2], g[:, 2])) * \
            (torch.min(p[:, 1], g[:, 1]) + torch.min(p[:, 3], g[:, 3]))
    return -torch.log((inter / (pa + ga - inter)).clamp(min=1e-6)).mean()


def aff_loss(raw, bt, t):
    """Link BCE on neighbour pairs where at least one cell is a photo (centre inside a box) and neither touches
    ignore: target 1 = same photo, 0 = another photo or not a photo. Positive and negative pairs weigh the same
    in total (a missed cut merges two photos; a false cut splits one)."""
    cid, ok = bt[:, 5], t[:, 2] == 0
    terms = []
    for k, (a, b, oa, ob, lo) in enumerate([
            (cid[:, :, :-1], cid[:, :, 1:], ok[:, :, :-1], ok[:, :, 1:], raw[:, 0, :, :-1]),
            (cid[:, :-1, :], cid[:, 1:, :], ok[:, :-1, :], ok[:, 1:, :], raw[:, 1, :-1, :])]):
        v = ((a > 0) | (b > 0)) & oa & ob
        y = ((a == b) & (a > 0)).float()
        terms.append((lo[v], y[v]))
    lo = torch.cat([x[0] for x in terms]); y = torch.cat([x[1] for x in terms])
    if not len(y):
        return raw.sum() * 0
    l = F.binary_cross_entropy_with_logits(lo, y, reduction="none")
    pos, neg = y > 0.5, y < 0.5
    return (l[pos].mean() if pos.any() else 0) + (l[neg].mean() if neg.any() else 0)


def load_model(d, which="last.pt"):
    ck = torch.load(f"{d}/{which}")
    m = BoxNet(tuple(ck.get("widths", (16, 32, 40))), ck.get("mode", "box")); m.load_state_dict(ck["model"])
    m.eval()
    return m


def predict(model, img):
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        lo, raw = model(cm._pad8(x))
    s = torch.sigmoid(lo)[0].amax(0).numpy()
    return s, (dists(raw) if model.mode == "box" else torch.sigmoid(raw))[0].numpy()


# ---------------------------------------------------------------- train

def train(a):
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); torch.set_num_threads(4)
    t0 = time.time()
    trows = rows_of("train")
    tdata = [load_inst(r) for r in trows]
    print(f"train: {len(trows)} screens ({sum(r[4].startswith('phone:') for r in trows)} phone) loaded in "
          f"{time.time() - t0:.0f}s", flush=True)
    synth = load_synth_inst(a.synth)
    ds = BoxSet(tdata, n=a.n_per_epoch, seed=a.seed, synth=synth, dark_p=0.5)
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
    model = BoxNet(mode=a.mode)
    ck0 = torch.load(a.init)
    miss = model.load_state_dict(ck0["model"], strict=False)
    print(f"init from {a.init} (ep {ck0.get('ep')}); new: {miss.missing_keys[:2]}..., box weight {a.boxw}", flush=True)
    head = [p for n, p in model.named_parameters() if n.startswith("box.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("box.")]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": head, "lr": a.lr * 6}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 6], total_steps=a.epochs * len(dl),
                                                pct_start=0.1)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tc = tb = 0
        for x, t, bt in dl:
            lo, raw = model(x)
            lc = cm.masked_loss(lo, t)
            lb = iou_loss(raw, bt) if a.mode == "box" else aff_loss(raw, bt, t)
            loss = lc + a.boxw * lb
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tc += lc.item(); tb += lb.item()
        print(f"ep {ep:2d} cls {tc / len(dl):.4f} {a.mode} {tb / len(dl):.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        torch.save({"model": model.state_dict(), "ep": ep, "widths": [16, 32, 40], "boxw": a.boxw, "mode": a.mode},
                   f"{a.out}/last.pt")


# ---------------------------------------------------------------- decode

def _iou(bx, B):
    iw = np.clip(np.minimum(bx[:, 2], B[2]) - np.maximum(bx[:, 0], B[0]), 0, None)
    ih = np.clip(np.minimum(bx[:, 3], B[3]) - np.maximum(bx[:, 1], B[1]), 0, None)
    inter = iw * ih
    return inter / ((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) + (B[2] - B[0]) * (B[3] - B[1]) - inter)


def _refine(bx, d, q):
    """Each edge from the cells nearest to it (their own distance to it in the lowest q share)."""
    out = []
    for k in range(4):
        sel = d[k] <= np.quantile(d[k], q)
        out.append(float(np.median(bx[sel, k])))
    return np.array(out)


def decode(score, dist, content, thr, min_cells=3, grp_iou=0.5, q=0.3, min_side=96, net=True):
    """Greedy grouping: the best unassigned cell's box gathers the free cells whose centre is inside it and whose
    own box agrees (IoU >= grp_iou); the group's box is refined edge by edge (twice). Groups of < min_cells cells
    are dropped. net: cells above thr left outside every box form components; those of >= 10 cells add their
    bounding box (the cover-anyway safety net). Returns screen px boxes."""
    l0, t0, r0, b0 = content
    gh, gw = min(score.shape[0], (b0 - t0) // DOWN // STRIDE), min(score.shape[1], (r0 - l0) // DOWN // STRIDE)
    score, dist = score[:gh, :gw], dist[:, :gh, :gw]
    ys, xs = np.nonzero(score >= thr)
    boxes = []
    covered = np.zeros((gh, gw), bool)
    if len(ys):
        s = score[ys, xs]
        cx = xs * STRIDE + STRIDE / 2; cy = ys * STRIDE + STRIDE / 2
        d = dist[:, ys, xs]
        bx = np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], 1)
        free = np.ones(len(s), bool)
        for i in np.argsort(-s):
            if not free[i]:
                continue
            B, g = bx[i], None
            for _ in range(2):
                gg = free & (cx >= B[0]) & (cx < B[2]) & (cy >= B[1]) & (cy < B[3]) & (_iou(bx, B) >= grp_iou)
                gg[i] = True
                g = gg
                B = _refine(bx[g], d[:, g], q)
            free[g] = False; free[i] = False
            if g.sum() >= min_cells:
                boxes.append((int(g.sum()), B))
                covered[ys[g], xs[g]] = True
    # NMS: a box that mostly repeats a better-supported one (IoU >= 0.5, or >= 80% of it inside) is dropped
    keep = []
    for n_, B in sorted(boxes, key=lambda x: -x[0]):
        if not keep:
            keep.append(B); continue
        K = np.array(keep)
        iw = np.clip(np.minimum(K[:, 2], B[2]) - np.maximum(K[:, 0], B[0]), 0, None)
        ih = np.clip(np.minimum(K[:, 3], B[3]) - np.maximum(K[:, 1], B[1]), 0, None)
        inter = iw * ih; ab = (B[2] - B[0]) * (B[3] - B[1])
        if (_iou(K, B) >= 0.5).any() or (inter >= 0.8 * ab).any():
            continue
        keep.append(B)
    boxes = keep
    out = []
    for B in boxes:
        x0, y0, x1, y1 = B * DOWN + np.array([l0, t0, l0, t0])
        x0, y0, x1, y1 = max(x0, l0), max(y0, t0), min(x1, r0), min(y1, b0)
        if x1 - x0 >= min_side and y1 - y0 >= min_side:
            out.append([int(x0), int(y0), int(x1), int(y1)])
    if net:
        cell = DOWN * STRIDE
        rest = ((score >= thr) & ~covered).astype(np.uint8)
        for bb in out:  # cells inside a kept box are covered too
            rest[max(0, (bb[1] - t0) // cell):(bb[3] - t0) // cell, max(0, (bb[0] - l0) // cell):(bb[2] - l0) // cell] = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if a >= 10 and w >= 4 and h >= 4:
                out.append([l0 + x * cell, t0 + y * cell, min(r0, l0 + (x + w) * cell), min(b0, t0 + (y + h) * cell)])
    return out


def decode_aff(score, aff, content, thr, tau=0.5, full=None, pr=False):
    """Cells >= thr joined to their right / lower neighbour when the model's link >= tau (union-find).
    A component of >= 10 cells spanning >= 4 x 4 cells (PhotoRegions' own size rule) is one photo: its cell
    bounding box, or with pr=True PhotoRegions run on that component alone (pixel edges, its own splits).
    Smaller pieces join the big component they touch most; isolated ones go through plain 4-connectivity as a
    safety net (cover anyway)."""
    from photo_regions import find_regions
    l0, t0, r0, b0 = content
    gh, gw = (b0 - t0) // DOWN // STRIDE, (r0 - l0) // DOWN // STRIDE
    m = score[:gh, :gw] >= thr
    a = aff[:, :gh, :gw]
    parent = np.arange(gh * gw)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for y, x in zip(*np.nonzero(m)):
        i = y * gw + x
        if x + 1 < gw and m[y, x + 1] and a[0, y, x] >= tau:
            parent[find(i)] = find(i + 1)
        if y + 1 < gh and m[y + 1, x] and a[1, y, x] >= tau:
            parent[find(i)] = find(i + gw)
    lab = np.full((gh, gw), -1)
    for y, x in zip(*np.nonzero(m)):
        lab[y, x] = find(y * gw + x)
    cell = DOWN * STRIDE
    big, small = [], []
    for c in np.unique(lab[lab >= 0]):
        comp = lab == c
        ys, xs = np.nonzero(comp)
        ok = len(ys) >= 10 and xs.max() - xs.min() + 1 >= 4 and ys.max() - ys.min() + 1 >= 4
        (big if ok else small).append(comp)
    # a small piece touching big components joins the one it shares the longest border with (a fragment cut off
    # a photo); only isolated small pieces go to the safety net (re-joining them all merged separate photos)
    bl = np.full((gh, gw), -1)
    for k, comp in enumerate(big):
        bl[comp] = k
    rest = np.zeros((gh, gw), bool)
    for comp in small:
        ring = cv2.dilate(comp.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
        nb = bl[ring & ~comp]
        nb = nb[nb >= 0]
        if len(nb):
            big[np.bincount(nb).argmax()] |= comp
        else:
            rest |= comp
    out = []
    for comp in big:
        ys, xs = np.nonzero(comp)
        if pr:
            out += find_regions(full, content, comp)
        else:
            out.append([l0 + xs.min() * cell, t0 + ys.min() * cell, min(r0, l0 + (xs.max() + 1) * cell),
                        min(b0, t0 + (ys.max() + 1) * cell)])
    if rest.any():
        if pr:
            out += find_regions(full, content, rest)
        else:
            n, _, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=4)
            for k in range(1, n):
                x, y, w, h, ar = st[k]
                if ar >= 10 and w >= 4 and h >= 4:
                    out.append([l0 + x * cell, t0 + y * cell, min(r0, l0 + (x + w) * cell), min(b0, t0 + (y + h) * cell)])
    return out


# ---------------------------------------------------------------- eval

def evaluate(a):
    import region_bench as rb
    from photo_regions import find_regions
    rows = rows_of(a.part)
    thrs = [float(t) for t in a.thr.split(",")]
    models = {os.path.basename(d.rstrip("/")): load_model(d) for d in a.models.split(",")}
    preds = {}
    for row in rows:
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = cm.content_of(W, H)
        l, t, r, b = content
        sub = np.ascontiguousarray(full[t:b:DOWN, l:r:DOWN][: (b - t) // DOWN, : (r - l) // DOWN])
        preds[row[0]] = {k: predict(m, sub) for k, m in models.items()}
    finders = []
    for k, md in models.items():
        for thr in thrs:
            finders.append((f"{k} PR @{thr}", k, thr, "pr"))
            if md.mode == "box":
                finders.append((f"{k} box @{thr}", k, thr, "box"))
            else:
                for tau in [float(v) for v in a.tau.split(",")]:
                    finders.append((f"{k} aff{tau} @{thr}", k, thr, ("aff", tau)))
                    finders.append((f"{k} aff{tau}+PR @{thr}", k, thr, ("affpr", tau)))
    recs = {f[0]: [] for f in finders}; screens = {f[0]: [] for f in finders}
    for row in rows:
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = cm.content_of(W, H)
        l, t, r, b = content
        boxes = [bb for bb in row[1] + row[2] if bb[2] - bb[0] >= 128 and bb[3] - bb[1] >= 128]
        ign = list(row[3]) + [bb for bb in row[1] + row[2] if bb not in boxes]
        app = row[4].replace("phone:", "")
        for name, k, thr, kind in finders:
            s, d = preds[row[0]][k]
            gh, gw = (b - t) // DOWN // STRIDE, (r - l) // DOWN // STRIDE
            if kind == "pr":
                regs = find_regions(full, content, s[:gh, :gw] >= thr)
            elif isinstance(kind, tuple):
                regs = decode_aff(s, d, content, thr, kind[1], full, kind[0] == "affpr")
            else:
                regs = decode(s, d, content, thr, a.min_cells, a.grp_iou, a.q, a.min_side, net=kind == "box")
            sr = rb.score_screen(boxes, regs, full)
            for x in sr:
                x.update(file=row[0], app=app)
            recs[name] += sr
            screens[name].append({"file": row[0], "app": app, "regions": len(regs), "ms": 0, "regs": regs,
                                  "extra": rb.extra_area(boxes + ign, regs, H, W)})
            if a.draw and name == a.draw_finder:
                dd = f"{a.draw}"; os.makedirs(dd, exist_ok=True)
                im = Image.fromarray(full); dr = ImageDraw.Draw(im)
                for p in boxes:
                    dr.rectangle(p, outline=(0, 90, 255), width=6)
                for rr in regs:
                    dr.rectangle(rr, outline=(0, 220, 0), width=10)
                im.thumbnail((540, 1230))
                im.save(f"{dd}/{app}_{os.path.basename(row[0]).rsplit('.', 1)[0]}.jpg", quality=80)
    print(f"{a.part}: {len(rows)} screens, {len(recs[finders[0][0]])} photos >= 128 px "
          f"(min_cells {a.min_cells}, grp_iou {a.grp_iou}, q {a.q}, min_side {a.min_side})")
    keys = ["iou>=0.7", "merged", "split", "missed(<50%)", "content_miss", "extra_area", "regions_per_screen"]
    print(f"  {'':30s}" + "".join(f"{x[:12]:>13s}" for x in keys))
    for name, *_ in finders:
        m = rb.aggregate(recs[name], screens[name])
        m["missed(<50%)"] = sum(x["cov"] < 0.5 for x in recs[name])
        print(f"  {name[:30]:30s}" + "".join(
            f"{m[x]:13.3f}" if isinstance(m[x], float) else f"{m[x]:13d}" for x in keys), flush=True)
        if a.apps:
            for ap_ in sorted({s["app"] for s in screens[name]}):
                rr = [x for x in recs[name] if x["app"] == ap_]; ss = [s for s in screens[name] if s["app"] == ap_]
                mm = rb.aggregate(rr, ss); mm["missed(<50%)"] = sum(x["cov"] < 0.5 for x in rr)
                print(f"    {ap_[:28]:28s}" + "".join(
                    f"{mm[x]:13.3f}" if isinstance(mm[x], float) else f"{mm[x]:13d}" for x in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--boxw", type=float, default=0.1, help="weight of the box / affinity loss")
    ap.add_argument("--mode", default="box", choices=["box", "aff"])
    ap.add_argument("--tau", default="0.5", help="eval: affinity link thresholds")
    ap.add_argument("--init", default="ml/out/cellmap_v2/best.pt")
    ap.add_argument("--synth", default="ml/out/cellmap_synth/synth_*.npz")
    ap.add_argument("--n-per-epoch", type=int, default=2400)
    ap.add_argument("--models", default="")
    ap.add_argument("--part", default="dev", choices=["dev", "test"])
    ap.add_argument("--thr", default="0.1,0.15,0.2,0.3")
    ap.add_argument("--min-cells", type=int, default=3)
    ap.add_argument("--grp-iou", type=float, default=0.5)
    ap.add_argument("--q", type=float, default=0.3)
    ap.add_argument("--min-side", type=int, default=96)
    ap.add_argument("--apps", action="store_true")
    ap.add_argument("--draw", default="")
    ap.add_argument("--draw-finder", default="")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
