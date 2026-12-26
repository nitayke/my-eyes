"""Long training of the photo map (ml/cellmap.py) on tens of thousands of public screens, 27 Dec 2026. Runs in ml/kaggle_map_train (two T4s, ~1.7 hours); private phone screens are never there.
The map had learned from 652 labeled screens in 29,000 views. Screens: ml/kaggle_map_data (web pages with exact boxes, app screens with a view tree or nothing), and the made-up ones of ml/cellmap_synth.py.

    prep               all screens into one array (every 4th pixel, 616 x 272), boxes, 4% of the sites and apps held out
    teach NAME --gpu   first the old big map (cellmap_teacher1) looks at everything: what an app's tree says and it strongly denies is ignored. Then a big map learns: "med" goes on from the old one, "conv" is a ConvNeXt-tiny.
                       At the end it says what it sees on every screen.
    study SET --gpu    phone-size nets, several on the same views. Target of a cell = mean of box and teachers where there are trusted boxes, the teachers alone elsewhere
    report             cells of the held-out screens: false cells at 97% recall, for every net
Views are made on the GPU: zoom .8-1.25, shift, mirror, dark mode, dark photos, colours, blur, half of them with the hard pixels that the phone's sampling gives, emojis pasted on every third screen.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from multiprocessing import Pool
from queue import Queue

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cellmap as cm  # noqa: E402
import cellmap_teacher as ct  # noqa: E402

cm.set_down(4)
H, W, GH, GW = 616, 272, 77, 34
ROOT, TMP, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_TMP", "/tmp") + "/map", os.environ.get("HP_OUT", "/kaggle/working")
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{name}", recursive=True)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def _decode(job):
    f, rows = job
    a = np.load(f"{TMP}/imgs.npy", mmap_mode="r+")
    out = []
    files = {}
    for i, (path, off, n) in rows:
        if path not in files:
            files[path] = open(path, "rb")
        files[path].seek(off)
        x = np.asarray(Image.open(io.BytesIO(files[path].read(n))).convert("RGB"))[:H, :W]
        a[i] = np.pad(x, ((0, H - x.shape[0]), (0, W - x.shape[1]), (0, 0)), mode="edge")
        out.append((i, x.shape[0]))
    return out


def prep(cap):
    os.makedirs(TMP, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/**/rows_map_*.json", recursive=True)):
        part = json.load(open(f))
        d = os.path.dirname(f)
        for r in part:
            r["img"][0] = f"{d}/{r['img'][0]}"
        say(os.path.basename(f), len(part), "screens,", sum(bool(r["photos"]) for r in part), "with photos,", sum(r["photos"] is None for r in part), "without boxes")
        rows += part
    random.Random(1).shuffle(rows)
    left = {("web", 1): .45, ("web", 0): .06, ("apps", 1): .28, ("apps", 0): .07, ("apps", None): .14}  # at most so much of the room for each: web pages and apps with photos, without, and apps that nobody marked
    left, keep = {k: int(v * cap) for k, v in left.items()}, []
    for r in rows:
        k = r["src"], None if r["photos"] is None else int(bool(r["photos"]))
        if left[k] > 0:
            left[k] -= 1
            keep.append(r)
    rows = keep
    say("kept", len(rows), "| room left", {f"{a} {b}": v for (a, b), v in left.items()})
    synth = [np.load(f) for f in sorted(glob.glob(f"{ROOT}/**/synth_*.shard", recursive=True))]
    synth = [(z["imgs"], z["masks"]) for z in synth]
    n, m = len(rows), sum(len(a) for a, _ in synth)
    a = np.lib.format.open_memmap(f"{TMP}/imgs.npy", "w+", np.uint8, (n + m, H, W, 3))
    masks = np.zeros((m, 3, H, W), np.uint8)
    masks[:, 2] = 1  # beyond the screen: ignored
    k = 0
    for x, y in synth:
        h, w = x.shape[1:3]
        a[n + k:n + k + len(x), :h, :w] = x
        masks[k:k + len(x), :, :h, :w] = y
        k += len(x)
    a.flush()
    np.save(f"{TMP}/masks.npy", masks)
    high = np.full(n + m, synth[0][0].shape[1] if synth else H)
    jobs = [("", [(i, tuple(rows[i]["img"])) for i in range(q, min(n, q + 100))]) for q in range(0, n, 100)]
    with Pool(os.cpu_count()) as pool:
        for got in pool.imap_unordered(_decode, jobs):
            for i, h in got:
                high[i] = h
    B = np.zeros((n, 2, 40, 4), np.float32)  # photos and ignored boxes, in px of the map's input
    for i, r in enumerate(rows):
        for q, k in enumerate(("photos", "ignore")):
            b = sorted(r[k] or [], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:40]
            if b:
                b = np.array(b, np.float32) / 4
                B[i, q, :len(b)] = np.concatenate([np.floor(b[:, :2]), np.ceil(b[:, 2:])], 1)
    held = np.array([int(hashlib.md5(r["name"].encode()).hexdigest(), 16) % 100 < 4 for r in rows] + [False] * m)
    kind = np.array([0 if r["src"] == "web" else 1 if r["photos"] is not None else 2 for r in rows] + [3] * m)  # web, app with boxes, app without, made up
    pos = np.array([bool(r["photos"]) for r in rows] + [True] * m)
    np.savez(f"{TMP}/meta.npz", B=B, high=high, held=held, kind=kind, pos=pos, n=n)
    say("ready:", n, "screens +", m, "made up;", dict(zip("web app without synth".split(), np.bincount(kind, minlength=4).tolist())), "| held out", int(held.sum()))


class Data:
    """Batches of whole screens on the GPU, and the views made of them."""

    def __init__(self, dev, share=(.36, .30, .12, .22)):
        z = np.load(f"{TMP}/meta.npz")
        self.imgs, self.masks = np.load(f"{TMP}/imgs.npy", mmap_mode="r"), np.load(f"{TMP}/masks.npy", mmap_mode="r")
        self.B, self.high, self.held, self.kind, self.pos, self.n = z["B"], z["high"], z["held"], z["kind"], z["pos"], int(z["n"])
        self.dev, self.q, self.first = dev, None, None
        self.emoji = None
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emoji.webp")  # 32 x 20 emojis of 32 px (ml/emoji_regions.py)
        if os.path.exists(p):
            e = torch.from_numpy(np.array(Image.open(p).convert("RGBA"))).to(dev).permute(2, 0, 1).float() / 255
            self.emoji = e.unfold(1, 32, 32).unfold(2, 32, 32).permute(1, 2, 0, 3, 4).reshape(-1, 4, 32, 32)
            say("emojis", len(self.emoji))
        self.pools = []
        for k, p in enumerate(share):
            for has, w in ((True, .8 if k < 2 else 1), (False, .2 if k < 2 else 0)):  # four of five screens show photos
                i = np.flatnonzero((self.kind == k) & ~self.held & ((self.pos == has) if k < 2 else has))
                if len(i) and w:
                    self.pools.append((i, p * w))

    def raw(self, idx):
        idx = np.sort(np.asarray(idx))
        s = idx >= self.n  # made-up screens have masks, the others boxes
        b = np.zeros((len(idx), 2, 40, 4), np.float32)
        b[~s] = self.B[idx[~s]]
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory() if self.dev != "cpu" else torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
        return dict(x=t(self.imgs[idx]), m=t(self.masks[idx[s] - self.n]), s=t(np.flatnonzero(s)), b=t(b), kind=t(self.kind[idx]), high=t(self.high[idx].astype(np.int64)),
                    q=None if self.q is None else t(self.q[idx]), first=None if self.first is None else t(self.first[idx]))

    def stream(self, bs, steps, seed):
        rng, q = np.random.default_rng(seed), Queue(8)
        w = np.array([p for _, p in self.pools])

        def run():
            for _ in range(steps):
                c = rng.choice(len(w), bs, p=w / w.sum())
                q.put(self.raw([self.pools[k][0][rng.integers(len(self.pools[k][0]))] for k in c]))
        threading.Thread(target=run, daemon=True).start()
        for _ in range(steps):
            yield self.gpu(q.get())

    def gpu(self, r):
        """floats: picture, masks (photo, small round one, ignored), teachers' answers per cell"""
        r = {k: v.to(self.dev, non_blocking=True) if v is not None else None for k, v in r.items()}
        ys, xs = torch.arange(H, device=self.dev).view(1, 1, 1, H), torch.arange(W, device=self.dev).view(1, 1, 1, W)
        b = r["b"].unsqueeze(3)
        Y, X = ((ys >= b[..., 1]) & (ys < b[..., 3])).float(), ((xs >= b[..., 0]) & (xs < b[..., 2])).float()
        box = torch.einsum("bkny,bknx->bkyx", Y, X).clamp(max=1)
        m = torch.zeros(len(box), 3, H, W, device=self.dev)
        if len(r["s"]):
            m[r["s"]] = r["m"].float()
        m[:, 0], m[:, 2] = torch.maximum(m[:, 0], box[:, 0]), torch.maximum(m[:, 2], box[:, 1] * (1 - box[:, 0]))
        r["out"] = (torch.arange(H, device=self.dev).view(1, 1, H, 1) >= r["high"].view(-1, 1, 1, 1)).float().expand(-1, 1, H, W).clone()
        r["out"][:, :, :, 270:] = 1
        r["m"], r["x"] = m, r["x"].permute(0, 3, 1, 2).float() / 255
        for k in ("q", "first"):
            if r[k] is not None:
                r[k] = r[k].float() / 255
        return r

    def view(self, r):
        """One random view of every screen: picture, cells (photo, round, ignored, outside), teachers' cells"""
        x, m, n, dev = r["x"], r["m"], len(r["x"]), self.dev
        u = lambda a=0., b=1., s=(1, 1, 1): torch.rand(n, *s, device=dev) * (b - a) + a  # noqa: E731
        lum = lambda x: (x * torch.tensor([.299, .587, .114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)  # noqa: E731
        q = r["q"] if r["q"] is not None else r["first"]
        pic = m.amax(1, keepdim=True)
        if q is not None:
            pic = torch.maximum(pic, (F.interpolate(q.amax(1, keepdim=True), size=(H, W)) > .15).float())
        ui, L = (1 - pic) * (1 - r["out"]), lum(x)
        light = (L * ui).sum((1, 2, 3)) / ui.sum((1, 2, 3)).clamp(min=1) > .6
        dark = (light & (r["kind"] < 3) & (torch.rand(n, device=dev) < .45)).view(-1, 1, 1, 1).float()
        x = x + dark * ui * ((1 - 2 * L) + u(0, .12))
        night = (torch.rand(n, device=dev) < .15).view(-1, 1, 1, 1).float() * m[:, :1]
        x = (x * (1 - night) + x * night * u(.15, .5)).clamp(0, 1)
        if self.emoji is not None:  # emojis of 40-190 px of the phone anywhere on every third screen: they are never a photo (the map cut them out of chats and the model saw skin in the hands)
            some = torch.rand(n, device=dev) < .33
            for _ in range(5):
                e, s = self.emoji[torch.randint(len(self.emoji), (n,), device=dev)], u(10, 48, ())
                on = (some & (torch.rand(n, device=dev) < .6)).float().view(-1, 1, 1, 1)
                gx = ((torch.arange(W, device=dev).view(1, -1) + .5 - u(0, 270, ()).view(-1, 1)) / s.view(-1, 1) * 2 - 1).view(n, 1, W).expand(n, H, W)
                gy = ((torch.arange(H, device=dev).view(1, -1) + .5 - (u(0, 1, ()) * r["high"].float()).view(-1, 1)) / s.view(-1, 1) * 2 - 1).view(n, H, 1).expand(n, H, W)
                e = F.grid_sample(torch.cat([e[:, :3] * e[:, 3:], e[:, 3:]], 1), torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False) * on
                x = x * (1 - e[:, 3:]) + e[:, :3]
        z = torch.where(torch.rand(n, device=dev) < .8, u(.8, 1.25, ()), torch.ones(n, device=dev))
        high = r["high"].float()
        free_y, free_x = high - H / z, 270 - W / z  # how far the window can go; negative = the screen is smaller than the window
        y0 = torch.where(torch.rand(n, device=dev) < .4, torch.zeros(n, device=dev), free_y * u(s=()))
        x0 = free_x * u(s=())
        to = lambda k, step, size, o: ((k + .5) * step / z.view(-1, 1) + o.view(-1, 1)) * 2 / size - 1  # noqa: E731
        grid = lambda a, b, s: torch.stack([to(torch.arange(b, device=dev).view(1, -1), s, W, x0).view(n, 1, b).expand(n, a, b), to(torch.arange(a, device=dev).view(1, -1), s, H, y0).view(n, a, 1).expand(n, a, b)], -1)  # noqa: E731
        g = grid(H, W, 1)
        inside = F.grid_sample(1 - r["out"], g, mode="nearest", align_corners=False)
        x = F.grid_sample(x, g, mode="nearest" if random.random() < .5 else "bilinear", padding_mode="border", align_corners=False)
        x = x * inside + (1 - inside) * torch.where(torch.rand(n, 1, 1, 1, device=dev) < .5, torch.round(u()), u())
        cells = F.avg_pool2d(torch.cat([F.grid_sample(m, g, mode="nearest", align_corners=False) * inside, 1 - inside], 1), 8)
        gc = grid(GH, GW, 8)
        q, first = (F.grid_sample(r[k], gc, mode="bilinear", padding_mode="border", align_corners=False) if r[k] is not None else None for k in ("q", "first"))
        if random.random() < .5:
            x, cells, q, first = (v.flip(-1) if v is not None else None for v in (x, cells, q, first))
        x = x * u(.7, 1.3) + u(-.12, .12)
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * u(.6, 1.4) * (torch.rand(n, 1, 1, 1, device=dev) > .1)
        blur = torch.rand(n, 1, 1, 1, device=dev) < .25
        x = torch.where(blur, F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="bilinear"), x)
        return x.clamp(0, 1), cells, q, first


class Big(nn.Module):
    """As cellmap_teacher.Teacher, on another trunk with strides 4, 8, 16, 32."""

    def __init__(self, name, pretrained=True, c=128):
        super().__init__()
        import timm
        self.enc = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        self.lat = nn.ModuleList(nn.Conv2d(k, c, 1) for k in self.enc.feature_info.channels())
        self.mix = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True))
        self.head = nn.Conv2d(c, 2, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h, w = -(-x.shape[2] // 8), -(-x.shape[3] // 8)
        y = 0
        for l, f in zip(self.lat, self.enc((x - self.mean) / self.std)):
            f = l(f)
            y = y + (F.adaptive_avg_pool2d(f, (h, w)) if f.shape[2] > h else F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False))
        return self.head(self.mix(y))


def answers(net, data, dev, bs=48):
    """uint8 probabilities (n, 2, 77, 34) of every real screen and of the made-up ones, mean of the picture and its mirror"""
    out, amp = np.zeros((len(data.imgs), 2, GH, GW), np.uint8), dev != "cpu"
    net.eval()
    with torch.no_grad():
        for k in range(0, len(out), bs):
            x = torch.from_numpy(np.ascontiguousarray(data.imgs[k:k + bs])).to(dev).permute(0, 3, 1, 2).float() / 255
            with torch.autocast("cuda", torch.float16, enabled=amp):
                p = (torch.sigmoid(net(x)) + torch.sigmoid(net(x.flip(-1))).flip(-1)) / 2
            out[k:k + bs] = (p.float() * 255).round().byte().cpu().numpy()
    return out


def bce(z, t, w):
    return (F.binary_cross_entropy_with_logits(z, t, reduction="none") * w).sum() / w.sum().clamp(min=1) / z.shape[1]


def fit(nets, data, loss, views, bs, lr, seed, dev, name):
    """Several nets on the same views, each with its own optimizer"""
    steps = max(4, views // bs)
    opts, amp = [], dev != "cpu"
    for n, l in zip(nets.values(), lr):
        ps = [{"params": n.enc.parameters(), "lr": l / 4}, {"params": [p for k, p in n.named_parameters() if not k.startswith("enc.")], "lr": l}] if hasattr(n, "enc") else [{"params": n.parameters(), "lr": l}]
        o = torch.optim.AdamW(ps, weight_decay=.02 if hasattr(n, "enc") else 1e-4)
        opts.append((o, torch.optim.lr_scheduler.OneCycleLR(o, max_lr=[p["lr"] for p in ps], total_steps=steps, pct_start=.1), torch.amp.GradScaler("cuda", enabled=amp)))
    live = {k: [b.detach() for b in n.state_dict().values() if b.dtype.is_floating_point] for k, n in nets.items()}
    ema = {k: [b.clone() for b in v] for k, v in live.items()}
    tot, t0, taken = np.zeros(len(nets)), time.time(), 0
    for i, r in enumerate(data.stream(bs, steps, seed)):
        with torch.no_grad():
            v = data.view(r)
        for j, (n, (o, s, g)) in enumerate(zip(nets.values(), opts)):
            n.train()
            with torch.autocast("cuda", torch.float16, enabled=amp):
                z = n(v[0].to(memory_format=torch.channels_last))
            L = loss(z.float(), v, r)
            o.zero_grad(set_to_none=True)
            g.scale(L).backward()
            g.unscale_(o)
            nn.utils.clip_grad_norm_(n.parameters(), 1.)
            was = g.get_scale()
            g.step(o)
            g.update()
            taken += g.get_scale() >= was
            s.step()
            if i % 20 == 0:
                tot[j] = tot[j] * .8 + float(L) * .2 if i else float(L)
        d = min(.999, (i + 1) / (i + 30))
        for k in nets:
            torch._foreach_lerp_(ema[k], live[k], 1 - d)
        if i % max(1, steps // 20) == 0:
            say(name, f"{(i + 1) * bs} of {steps * bs} views, {(i + 1) * bs / (time.time() - t0):.0f} a second | loss", " ".join(f"{k} {v:.4f}" for k, v in zip(nets, tot)), f"| steps taken {taken / (i + 1) / len(nets):.1%}")
    for k in nets:
        torch._foreach_copy_(live[k], ema[k])
    return nets


def held_cells(data, q):
    """(score, truth) of the cells of held-out screens with boxes: web, app"""
    out = {}
    for k, name in ((0, "web"), (1, "app")):
        S, Y = [], []
        for i in np.flatnonzero(data.held & (data.kind == k)):
            r = data.gpu(data.raw([i]))
            c = F.avg_pool2d(torch.cat([r["m"], r["out"]], 1), 8)[0].cpu().numpy()
            ok = (c[2] == 0) & (c[3] == 0) & ((c[0] >= .5) | (c[0] == 0))
            if k and data.q is not None:  # boxes of an app's tree that the teachers deny, or photos it does not know, are no truth
                t = data.q[i].max(0) / 255
                ok &= ~((c[0] >= .5) & (t < .1)) & ~((c[0] == 0) & (t > .5))
            S.append(q[i].max(0)[ok] / 255)
            Y.append(c[0][ok] >= .5)
        out[name] = (np.concatenate(S), np.concatenate(Y)) if S else (np.zeros(1), np.zeros(1, bool))
    return out


def score(data, q):
    s = []
    for name, (p, y) in held_cells(data, q).items():
        if y.any():
            t = np.sort(p[y])[int(.03 * y.sum())]
            s.append(f"{name}: false cells at 97% {np.mean(p[~y] >= t):.1%} (thr {t:.2f}); at .25: found {np.mean(p[y] >= .25):.1%}, false {np.mean(p[~y] >= .25):.1%}")
    return " | ".join(s)


def teach(name, dev, views, bs):
    data = Data(dev)
    old = ct.load(one("teacher1.pt")).to(dev)
    first = f"{TMP}/first.npy"
    if name == "med":
        np.save(first + ".tmp.npy", answers(old, data, dev))
        os.replace(first + ".tmp.npy", first)
    while not os.path.exists(first):
        time.sleep(3)
    data.first = np.load(first)
    say("the old big map:", score(data, data.first))
    net = old if name == "med" else Big("convnext_tiny.in12k_ft_in1k").to(dev)

    def loss(z, v, r):
        c, f, k = v[1], v[3].amax(1), r["kind"].view(-1, 1, 1)
        photo, bad = c[:, 0], (c[:, 2] + c[:, 3]) > 0
        deny = (k == 1) & (((photo < .05) & (f > .4)) | ((photo > .95) & (f < .03))) | (k == 0) & (photo < .05) & (f > .9)
        w = (~bad & ~deny).float() * (1 + torch.maximum(photo, c[:, 1]))
        t = c[:, :2].clone()
        alone = (k == 2).float()  # nobody marked these: the old map's word, with half the weight
        w = w * (1 - alone) + alone * .5 * (c[:, 3] == 0).float()
        t = t * (1 - alone.unsqueeze(1)) + v[3] * alone.unsqueeze(1)
        t[:, 1] = torch.where(k == 3, t[:, 1], v[3][:, 1])  # only the made-up screens mark small round pictures
        return bce(z, t, w.unsqueeze(1).expand(-1, 2, -1, -1))
    fit({name: net}, data, loss, views, bs, [2e-3 if name == "med" else 1.6e-3], 11 if name == "med" else 12, dev, name)
    q = answers(net, data, dev)
    np.save(f"{TMP}/q_{name}.tmp.npy", q)
    os.replace(f"{TMP}/q_{name}.tmp.npy", f"{TMP}/q_{name}.npy")
    torch.save({"model": {k: v.half() if v.dtype == torch.float32 else v for k, v in net.state_dict().items()}, "kind": "teacher", "trunk": name}, f"{OUT}/teacher_{name}.pt")
    say(name, "knows:", score(data, q))


SETS = {"a": {"w24": None, "map100": (16, 24, 48, 96, 128)}, "b": {"map55": (12, 16, 32, 64, 96), "map180": (24, 32, 64, 128, 192)}}


def study(which, dev, views, bs):
    data = Data(dev)
    q = [np.load(f"{TMP}/q_{n}.npy") for n in ("med", "conv")]
    data.q = ((q[0].astype(np.uint16) + q[1]) // 2).astype(np.uint8)
    say("both teachers:", score(data, data.q))
    nets = {}
    for k, w in SETS[which].items():
        nets[k] = (cm.from_ck(torch.load(one("ph5.pt"), map_location="cpu")) if w is None else cm.MapNet(w)).to(dev).to(memory_format=torch.channels_last)
        say(k, f"{cm.macs(nets[k].cpu()) / 1e6:.0f}M")
        nets[k].to(dev)
    if which == "a":
        say("the phone's map before:", score(data, answers(nets["w24"], data, dev)))

    def loss(z, v, r):
        c, t, k = v[1], v[2], r["kind"].view(-1, 1, 1)
        photo, f, bad, out = c[:, 0], t[:, 0], c[:, 2] > 0, c[:, 3] > 0
        far = (photo - f).abs()
        trust = (k == 0) & (far < .7) | (k == 1) & (far < .5)
        y = torch.where(trust & ~bad, (photo + f) / 2, f)
        y = torch.where(k == 3, photo, y)
        w = torch.where(trust & ~bad, 1., .5)
        w = torch.where(k == 3, (~bad).float(), w) * (~out).float()
        y = torch.where(y < .04, 0., y)
        a = torch.where(k == 3, c[:, 1], torch.where(t[:, 1] < .05, 0., t[:, 1]))
        w = w * (1 + torch.maximum(y, a))
        return bce(z, torch.stack([y, a], 1), w.unsqueeze(1).expand(-1, 2, -1, -1))
    fit(nets, data, loss, views, bs, [2e-3 if w is None else 4e-3 for w in SETS[which].values()], 21, dev, which)
    for k, n in nets.items():
        w = SETS[which][k]
        torch.save({"model": {a: b.cpu() for a, b in n.state_dict().items()}, "widths": list(w or (24, 48, 64)), "down": 4, "ep": 0, "thr97": .25, **({"kind": "mapnet"} if w else {})}, f"{OUT}/{k}.pt")
        say(k, "after:", score(data, answers(n, data, dev)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "teach", "study"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--views", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--cap", type=int, default=40000)
    a = ap.parse_args()
    torch.manual_seed(a.gpu)
    random.seed(a.gpu)
    torch.backends.cudnn.benchmark = True
    d = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
    prep(a.cap) if a.cmd == "prep" else teach(a.name, d, a.views, a.bs) if a.cmd == "teach" else study(a.name, d, a.views, a.bs)
