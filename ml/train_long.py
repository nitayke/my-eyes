"""Long distillation of the phone model on one fast GPU (ml/modal_long.py; also a Kaggle T4). As ml/train_tpu.py (every view is scored by the averaged teachers,
their pooled features are learned too), but a view is used several times:

- The teachers cost ~3 times more than a training step of the student. So a fresh view is scored once and goes into a buffer on the GPU (--buffer views); every
  step draws its batch from the buffer, with a new colour jitter and a new mirror. On average a view is used --reuse times.
- --prio > 0: views on which the student is far from the teachers are drawn more often. The targets are the teachers' answers to exactly this view, so a
  large loss is something to learn, not a wrong label.
- --trust 0: only the teachers teach; 1: trusted labels win over them, as in every run until f29.
- --held: rows that are never trained on; their distance from the teachers (KL, 1/1000 nat, six main outputs) is measured on the GPU at every save.

    python train_long.py --rows rows.json --packs dir --teacher a.pt,b.pt --teacher-w 1:1,1:2 --init s.pt --steps 900 --out out
"""
import argparse
import collections
import copy
import io
import json
import math
import os
import random
import re
import time

os.environ.setdefault("OUTPUTS", "zones")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402
from train_tpu import ORDERS, Features, cpu_state, kl, lr_at  # noqa: E402

NT = len(ts.TARGETS)
STRONG, NUDE, WOMAN, CASUAL, REVEAL = (ts.TARGETS.index(t) for t in ("t_strong", "t_nude", "t_woman", "t_casual", "t_reveal"))


class Views(torch.utils.data.Dataset):
    """Training views as train_student.DS (fast, online teachers for every view). The rows are kept in arrays: 400,000 dictionaries would be copied into every worker."""

    def __init__(self, rows, packs, zoom_p, looks, trust, seed=None, same=False, phone_min=0):
        self.packs, self.zoom_p, self.looks, self.trust, self.seed, self.same, self.phone_min = packs, zoom_p, looks, trust, seed, same, phone_min
        self.files = sorted({r["img"][0] for r in rows}) if packs else [r["path"] for r in rows]
        at = {f: k for k, f in enumerate(self.files)}
        self.loc = np.array([[at[r["img"][0]], r["img"][1], r["img"][2]] for r in rows], np.int64) if packs else np.arange(len(rows))[:, None]
        val = lambda r, t: r[t] if r.get(t) is not None else r.get("soft_" + t, 0.5)  # noqa: E731
        self.y = np.array([[val(r, t) for t in ts.TARGETS] for r in rows], np.float32)
        self.hard = np.array([[r.get(t) is not None for t in ts.TARGETS] for r in rows], bool)
        self.layout = np.array([ts.is_layout_row(r) for r in rows], bool)
        self.phone = np.array(["/phone_train/" in r["path"].replace("\\", "/") for r in rows], bool)
        self.phone_at = np.where(self.phone)[0]
        self.app = np.array(["/app_screens/" in r["path"] for r in rows], bool)  # regions of public app screens (ml/kaggle_app_screens), full size
        self.sure = np.array([bool(r.get("nobody")) for r in rows], bool)  # pictures of nobody, whatever the teachers see in them (emojis, ml/emoji_regions.py): their labels always count
        self.maps, self.recent = {}, collections.deque(maxlen=12)

    def __len__(self):
        return len(self.loc)

    view = 224  # side of the picture that the teachers get; Teachers.view

    def open(self, i):
        if not self.packs:
            return Image.open(self.files[i]).convert("RGB")
        f, off, n = self.loc[i]
        if f not in self.maps:
            self.maps[f] = np.memmap(os.path.join(self.packs, self.files[f]), np.uint8, "r")
        return Image.open(io.BytesIO(self.maps[f][off:off + n].tobytes())).convert("RGB")

    def __getitem__(self, i):
        rng = random.Random() if self.seed is None else random.Random(self.seed * 1_000_003 + i)
        im = self.open(i)
        for _ in range(5):  # our phone images come from half-size screens: the tiny ones are far more blurred than what the phone sees
            if not self.phone[i] or max(im.size) >= self.phone_min:
                break
            i = int(self.phone_at[rng.randrange(len(self.phone_at))])
            im = self.open(i)
        layout, phone = bool(self.layout[i]), bool(self.phone[i])
        y, hard, info = self.y[i], self.hard[i], {}
        if not layout and rng.random() < self.zoom_p:
            im = ts.deep_zoom(im, rng)
            info = dict(clean=im, cropped=True)
        else:
            looks = None
            if self.looks > 0:
                public = not layout and not phone and not self.app[i]
                looks = (self.looks if public else 0.0, list(self.recent))
                if public:
                    near = im.copy()
                    near.thumbnail((360, 360))
                    self.recent.append(near)
            im = ts.augment(im, rng, is_layout=layout, info=info, looks=looks)
        if self.sure[i]:
            pass
        elif not self.trust or info.get("look"):  # the cards around the photo may show what the photo does not
            hard = np.zeros(NT, bool)
        elif info.get("cropped"):  # a crop cannot add skin or people, but it can cut them away
            hard = hard & (y == 0)
        clean = im if self.same else info["clean"]
        wh = torch.tensor(ts.fit(im.width, im.height, ts.SIZE))
        return ts.to_u8(ts.letterbox(im)), torch.from_numpy(y), torch.from_numpy(hard.astype(np.float32)), ts.to_u8(clean.resize((self.view, self.view), Image.BICUBIC)), wh


class Draw(torch.utils.data.Sampler):
    """Rows by weight, for ever; parts = [(mask, share)]: that share of the views comes from these rows (real phone regions, app screens)."""

    def __init__(self, w, parts, seed):
        self.w, self.g = torch.as_tensor(w, dtype=torch.double).clone(), torch.Generator()
        parts = [(torch.as_tensor(m), v) for m, v in parts if v > 0 and m.any() and not m.all()]
        rest = ~torch.stack([m for m, _ in parts]).any(0) if parts else None
        for m, v in parts:
            self.w[m] *= v / (1 - sum(q for _, q in parts)) * float(self.w[rest].sum() / self.w[m].sum())
        self.g.manual_seed(seed)

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.w, 20000, True, generator=self.g).tolist()


class Buffer:
    """The last `n` scored views, on the GPU. draw(): a batch without repeats. strata = shares of the batch for views the teachers cover (strong or nude > .5) and for the
    unsure ones (strong > .1 or nude > .02), whatever their share of the buffer; a third share is for the other women about whom level 3 has something to say (reveal or casual > .05).
    prio > 0: inside that, by (their last loss) ** prio, a new view first.
    far: the pictures stay in the computer's memory and the batches are drawn there: 12,000 of them are 3.7 GB, and a T4 has 15 for them and a step of 512 views (10.4)."""

    def __init__(self, n, dim, prio, dev, strata=None, tokens=0, far=False):
        self.n, self.prio, self.full, self.at, self.dev, self.far = n, prio, 0, 0, dev, far
        home, self.pin = torch.device("cpu") if far else dev, far and dev.type == "cuda"
        self.strata = torch.tensor([1 - sum(strata), strata[1], strata[0], *strata[2:]], device=home) if strata else None
        self.tok = torch.empty(n, tokens, 768, dtype=torch.float16, device=dev) if tokens else None
        self.kind = torch.zeros(n, dtype=torch.long, device=home)
        self.x = torch.empty((n, 3, ts.SIZE, ts.SIZE), dtype=torch.uint8, device=home, pin_memory=self.pin)
        self.p, self.hard = torch.empty(n, NT, device=dev), torch.empty(n, NT, device=dev)
        self.seen = torch.empty(n, dim, dtype=torch.float16, device=dev)
        self.wh, self.loss = torch.empty(n, 2, dtype=torch.long, device=dev), torch.empty(n, device=dev)
        self.used = torch.zeros(n, device=dev)

    def add(self, x, p, hard, seen, wh, tok=None):
        """New views replace the oldest ones."""
        i = torch.arange(self.at, self.at + len(x), device=self.x.device) % self.n
        k = i.to(self.dev, non_blocking=True)
        strong, nude = p[:, STRONG], p[:, NUDE]
        kind = torch.where((strong > 0.5) | (nude > 0.5), 2, torch.where((strong > 0.1) | (nude > 0.02), 1, 0))
        if self.strata is not None and len(self.strata) > 3:  # f32: at level 3 the phone models are further from their teachers than at levels 1 and 2
            kind = torch.where((kind == 0) & (p[:, WOMAN] > 0.3) & (p[:, [CASUAL, REVEAL]].amax(1) > 0.05), 3, kind)
        self.kind[i] = kind.to(self.kind.device)
        self.x[i] = x
        for a, b in ((self.p, p), (self.hard, hard), (self.seen, seen), (self.wh, wh)) + (((self.tok, tok),) if tok is not None else ()):
            a[k] = b.to(self.dev, non_blocking=True).to(a.dtype)
        self.loss[k], self.used[k] = float("inf"), 0.0
        self.at, self.full = (self.at + len(x)) % self.n, min(self.n, self.full + len(x))

    def pictures(self, i):
        """The pictures of a drawn batch, on the student's GPU."""
        if not self.far:
            return self.x[i]
        out = torch.empty((len(i),) + self.x.shape[1:], dtype=torch.uint8, pin_memory=self.pin)  # torch gives this block to somebody else only after the copy
        return torch.index_select(self.x, 0, i, out=out).to(self.dev, non_blocking=True)

    def draw(self, bs):
        """Places of a batch, on the device of the pictures."""
        if self.prio <= 0 and self.strata is None:
            return torch.randperm(self.full, device=self.x.device)[:bs]
        v = self.loss[:self.full]
        key = torch.zeros(self.full, device=self.kind.device)
        if self.prio > 0:
            known = torch.isfinite(v)
            mean = v[known].mean() if known.any() else torch.ones((), device=v.device)
            key = torch.where(known, self.prio * torch.log(v.clamp(min=0) + 0.1 * mean), torch.log(mean.clamp(min=1e-6)) * self.prio + 1.5)
        if self.strata is not None:
            kind = self.kind[:self.full]
            size = torch.bincount(kind, minlength=len(self.strata)).clamp(min=1)
            key = key + torch.log(self.strata / size)[kind]
        return (key - torch.log(-torch.log(torch.rand_like(key).clamp(1e-9, 1 - 1e-7)))).topk(bs).indices

    def note(self, k, loss):
        self.loss[k] = loss
        self.used[k] += 1


def mirror(x, wh, p=0.5):
    """Mirrors the photo inside its letterbox (it lies in the upper left corner)."""
    ax = torch.arange(x.shape[-1], device=x.device)[None]
    w = wh[:, :1]
    turned = torch.rand(len(x), 1, device=x.device) < p
    idx = torch.where(turned & (ax < w), w - 1 - ax, ax)
    return x.gather(3, idx[:, None, None, :].expand_as(x)), turned[:, 0]


def at_photo(f, wh, n=7):
    """The student's last feature map [B,C,10,10], read at n x n places spread over the photo's part of the canvas: [B,n*n,C]."""
    c = (torch.arange(n, device=f.device) + 0.5) / n
    gx, gy = (2 * c[None] * wh[:, k:k + 1] / ts.SIZE - 1 for k in (0, 1))
    grid = torch.stack([gx[:, None, :].expand(-1, n, -1), gy[:, :, None].expand(-1, -1, n)], -1)
    return torch.nn.functional.grid_sample(f.float(), grid, mode="bilinear", align_corners=False, padding_mode="border").flatten(2).transpose(1, 2)


class Student(torch.nn.Module):
    """ts.Net with all that a training step needs: logits, pooled features, and the map at the places of the teachers' patches."""

    def __init__(self, net, patch, black=0.0):
        super().__init__()
        self.net, self.patch, self.black = net, patch, black

    def forward(self, x, wh):
        """black: every view's normalized colours are moved by up to this much. Without it the padding is one exact constant, and f30a learned the value to which bfloat16 rounds it:
        in float32 (this PC, the phone) black is .005 away from that, and the model scored wide photos 1-2 logits too low (24 Dec 2026, ml/RESULTS.md)."""
        n = self.net
        x = (x - n.mean) / n.std
        if self.black:
            x = x + (torch.rand(len(x), 3, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * self.black
        f = n.backbone.forward_features(x)
        # The largest value by pooling, not by f.amax: compiled in float16, the gradient of amax looks for the places that equal a value which was rounded meanwhile, finds none and
        # divides by 0. Every step of f31 was skipped for that (26 Dec 2026, ml/kaggle_long/probe.py).
        h = torch.cat([f.mean((2, 3)), torch.nn.functional.max_pool2d(f, f.shape[-2:]).flatten(1)], 1)
        return n.head(h), h, at_photo(f, wh) if self.patch else None


# About where the app decides (thresholds of the balanced setting). --center 1 moves the steep part of the soft loss there: with the plain loss an error on
# nudity between .01 and .1, which decides about a cover, weighs less than one between .3 and .7, which decides nothing.
CENTER = dict(t_woman=0.35, t_casual=0.5, t_reveal=0.4, t_manpart=0.3, t_nude=0.05, t_strong=0.27)


def same_jitter(x, xt, wh, span):
    """--same-jitter: the student's and the teachers' picture of a view get the same colour changes (uint8 in, uint8 out)."""
    span = torch.tensor(span, device=x.device)
    f = (torch.rand(len(x), 4, device=x.device) * 2 - 1) * span + torch.tensor([1.0, 1.0, 1.0, 0.0], device=x.device)
    ax, n = torch.arange(x.shape[-1], device=x.device), len(ORDERS)
    mask = ((ax[None, None, :] < wh[:, 0, None, None]) & (ax[None, :, None] < wh[:, 1, None, None]))[:, None].float()
    out = []
    for v, m in ((x, mask), (xt, torch.ones_like(xt[:, :1], dtype=torch.float32))):
        out.append(torch.cat([ts.color_ops(a.float() / 255, b, o, c) for a, b, c, o in zip(v.chunk(n), f.chunk(n), m.chunk(n), ORDERS)]).mul_(255).round_().to(torch.uint8))
    return out


def per_view(z, y, hard, pw, T, c, sw):
    """train_student.distill_loss before the mean over the batch: [views, outputs]. y = the teachers' answer, or the trusted label where hard = 1. c: centres (logits). sw: weight of the
    soft loss where the teachers say yes (1 where they say no); it depends on the target only, so the best answer stays the teachers'."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    soft = bce((z - c) / T, torch.sigmoid((torch.logit(y.clamp(1e-5, 1 - 1e-5)) - c) / T), reduction="none") * (T * T) * (1 + (sw - 1) * y)
    return torch.where(hard > 0.5, bce(z, y, reduction="none") * (1 + (pw - 1) * y), soft)


def settle(m, views, n):
    """Batch-norm statistics of the averaged weights, measured with n batches of training views. While the learning rate is high, those of the running weights do not fit
    them: f30a's first checkpoint looked three times worse than its start and was better than it (24 Dec 2026)."""
    layers = [b for b in m.modules() if isinstance(b, torch.nn.BatchNorm2d)]
    old = [b.momentum for b in layers]
    m.eval()
    for b in layers:
        b.reset_running_stats()
        b.momentum = None  # the plain mean over all batches
        b.train()
    with torch.no_grad():
        for _ in range(n):
            m(views())
    for b, v in zip(layers, old):
        b.momentum = v
    m.eval()


def needless(z, p):
    """The question that counts, with the teachers as judges: % of what they clearly leave alone that the student covers when it keeps 93-99% of what they clearly
    cover (mean over these recalls; it chooses its own thresholds). strong = level 2, nude = level 1 (96-99.5%), third = casual or reveal, level 3 (85-95%), which stands beside them since f32."""
    z, p = (torch.cat([v, v[:, [CASUAL, REVEAL]].amax(1, keepdim=True)], 1) for v in (z, p))
    out = {}
    for name, j, hi, lo, rec in (("strong", 5, 0.5, 0.15, torch.linspace(0.93, 0.99, 13)), ("nude", 4, 0.5, 0.05, torch.linspace(0.96, 0.995, 8)), ("third", NT, 0.5, 0.15, torch.linspace(0.85, 0.95, 11))):
        a, b = z[p[:, j] >= hi, j], z[p[:, j] < lo, j]
        if len(a) >= 30 and len(b):
            out[name] = round(100 * float((b[None] >= torch.quantile(a, 1 - rec)[:, None]).float().mean()), 2)
    return out


class Teachers:
    """Average of the logits and all the pooled features; half precision on a GPU."""

    def __init__(self, paths, weights, dev, fast, patch=(), nude_mix=0.0, strong_heads=""):
        self.mix = nude_mix
        self.ask = None
        if strong_heads:  # guide v10: `strong` = the highest of swimwear, breast skin, and two answers that the teachers never had: most of the belly, thigh to the hip
            q = np.load(strong_heads)
            names = [re.sub(r"^teacher_|\.pt$", "", os.path.basename(p)) for p in paths]
            if sorted(names) != sorted(str(v) for v in q["teachers"]):
                raise SystemExit(f"{strong_heads} belongs to the teachers {q['teachers'].tolist()}, not to {names}")
            t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=dev)  # noqa: E731
            self.ask = float(q["scale"]), [(t(q[k + "_cal"]), [(t(q[f"{k}_{n}_w"]), t(q[f"{k}_{n}_b"])) for n in names]) for k in ("belly", "thigh")]
        w = [[float(v) for v in t.split(":")] for t in weights.split(",")] if weights else [[1.0, 1.0]] * len(paths)
        w = torch.tensor([[b if t in ("t_casual", "t_reveal") else a for t in ts.TARGETS] for a, b in w])
        self.w, self.dtype = (w / w.sum(0)).to(dev), torch.float16 if dev.type == "cuda" else torch.float32
        self.patch = patch  # teachers of the same starting weights: the mean of their patch tokens, 14 x 14 pooled to 7 x 7
        self.nets = [ts.load_teacher(p).to(dev, self.dtype).requires_grad_(False) for p in paths]
        self.enc = [torch.compile(n.enc) if fast else n.enc for n in self.nets]
        self.view = max(n.size for n in self.nets)  # the picture is made at the largest input size; the others get it reduced
        if any(self.nets[k].size != 224 for k in patch):
            raise SystemExit("--patch needs teachers with a 224 input")

    @torch.no_grad()
    def __call__(self, xt, plain=False):
        x = {self.view: (xt.to(self.dtype) / 255 - 0.5) / 0.5}
        for s in {n.size for n in self.nets} - {self.view}:
            x[s] = torch.nn.functional.interpolate(x[self.view].float(), (s, s), mode="bicubic", antialias=True, align_corners=False).clamp(-1, 1).to(self.dtype)
        o = [m(pixel_values=x[n.size]) for n, m in zip(self.nets, [n.enc for n in self.nets] if plain else self.enc)]
        e, tok = [v.pooler_output for v in o], None
        if self.patch and not plain:
            tok = sum(o[k].last_hidden_state.float() for k in self.patch) / len(self.patch)
            tok = torch.nn.functional.avg_pool2d(tok.transpose(1, 2).reshape(len(xt), -1, 14, 14), 2).flatten(2).transpose(1, 2).half()
        z = [n.head(v).float().clamp(-7.6, 7.6) for n, v in zip(self.nets, e)]
        z = sum(k * v for k, v in zip(self.w, z))
        if self.mix:  # nudity also asks whether anything is exposed at all: fewer needless covers at the same recall (ml/mix_head.py)
            r = ts.TARGETS.index("t_reveal")
            z[:, NUDE] = (z[:, NUDE] + self.mix * z[:, r]) / (1 + self.mix)
        if self.ask:
            unit = [torch.nn.functional.normalize(v.float(), dim=1) * self.ask[0] for v in e]
            v = [cal[0] * sum(u @ w + b for u, (w, b) in zip(unit, heads)) / len(heads) + cal[1] for cal, heads in self.ask[1]]
            z[:, ts.TARGETS.index("t_strong")] = torch.stack([z[:, ts.TARGETS.index("z_swim")], z[:, ts.TARGETS.index("z_breast")], *v]).amax(0).clamp(-7.6, 7.6)
        return torch.sigmoid(z), torch.cat([v.float() for v in e], 1), tok


def main(a):
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu = dev.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2 if gpu else os.cpu_count())
    os.makedirs(a.out, exist_ok=True)
    os.environ.update({"LOOK_FONTS": a.fonts} if a.fonts else {})

    def say(*v):
        print(f"[{(time.time() - t0) / 60:5.1f} min]", *v, flush=True)
    rows = []
    for f in a.rows.split(","):
        rows += json.load(open(f, encoding="utf-8"))
    # held out: the phone regions of whole searches, and public photos
    name = {r["path"]: re.sub(r"(_\d+)+\.\w+$", "", os.path.basename(r["path"].replace("\\", "/"))) for r in rows if "/phone_train/" in r["path"].replace("\\", "/")}
    out_q = set(random.Random(27).sample(sorted(set(name.values())), min(a.held, len(set(name.values())))))
    public = [r for r in rows if r["path"] not in name and not ts.is_layout_row(r) and (not a.held_from or any(k in r["img"][0] for k in a.held_from.split(",")))]
    held = {"phone": [r for r in rows if name.get(r["path"]) in out_q], "public": random.Random(28).sample(public, min(a.held_public, len(public) // 5))}
    app = {r["path"]: r["path"].split("/")[3] for r in rows if "/app_screens/" in r["path"]}
    if app:
        out_a = set(random.Random(31).sample(sorted(set(app.values())), min(300, len(set(app.values())) // 10)))
        mine = [r for r in rows if app.get(r["path"]) in out_a]
        held["apps"] = random.Random(32).sample(mine, min(1500, len(mine)))
        rows = [r for r in rows if app.get(r["path"]) not in out_a]
    for f in a.exam_rows.split(",") if a.exam_rows else []:  # pictures that no training may use, only to measure with (ml/kaggle_social)
        held[re.sub(r"^rows_|\.json$", "", os.path.basename(f))] = json.load(open(f, encoding="utf-8"))
    gone = {r["path"] for v in held.values() for r in v}
    if a.drop:  # near-copies of test pictures, and photos that are held out or may show a minor (ml/build_hard.py: file names without a folder). After the choice of the held-out
        # photos: one more name on a list would exchange four fifths of them for photos that were trained on
        out = {q for f in a.drop.split(",") for q in json.load(open(f, encoding="utf-8"))}
        fine = lambda r: r["path"] not in out and os.path.basename(r["path"].replace("\\", "/")) not in out  # noqa: E731
        n = len(rows)
        rows, public, held = [r for r in rows if fine(r)], [r for r in public if fine(r)], {k: [r for r in v if fine(r)] for k, v in held.items()}
        say(f"{n - len(rows)} rows are on the drop lists ({len(out)} names)")
    if a.exam_on_train:  # the same kinds of pictures out of the training rows: how much better does it know what it was trained on?
        left = {"phone": [r for r in rows if r["path"] in name and r["path"] not in gone], "public": [r for r in public if r["path"] not in gone]}
        held = {k: random.Random(29).sample(v, min(len(v), len(held[k]))) for k, v in left.items()}
    if a.exam_cut:
        held = {k: random.Random(30).sample(v, min(len(v), a.exam_cut)) for k, v in held.items()}
    boost = set(json.load(open(a.boost_ids))) if a.boost_ids else set()
    rows = [r for r in rows if r["path"] not in gone]
    w = ts.sample_weights(rows)
    hit = [i for i, r in enumerate(rows) if r.get("trusted") and os.path.basename(r["path"].replace("\\", "/")) in boost]
    w[hit] = np.maximum(w[hit], a.boost)
    if a.more:  # pictures that should be seen more often, whoever labels them (the hard ones of ml/kaggle_hard_people)
        more = json.load(open(a.more, encoding="utf-8"))
        f = np.array([more.get(os.path.basename(r["path"].replace("\\", "/")), 1.0) for r in rows])
        w = w * f
        say(f"{int((f != 1).sum())} rows of {len(more)} on the list are seen {f[f != 1].mean() if (f != 1).any() else 1:.1f} times as often")
    data = Views(rows, a.packs, a.zoom_p, a.looks, a.trust, same=bool(a.same_view), phone_min=a.phone_min)
    state = os.path.join(a.out, "state.pt")  # a machine can be taken away, and a session ends: the next one goes on from the last save
    st = next((torch.load(f, map_location="cpu", weights_only=False) for f in (state, a.state) if a.resume and f and os.path.exists(f)), None)
    kinds = [(np.array([k in r["path"] for r in rows], bool), float(v)) for k, v in (p.split("=") for p in a.shares.split(",") if p)]
    for k, (m, v) in zip(a.shares.split(","), kinds):
        say(f"{int(m.sum())} rows of {k.split('=')[0]} get {v:.1%} of the views")
    draw = Draw(w, [(data.phone, a.phone_share), (data.app, a.app_share)] + kinds, 77 + a.seed + (st["step"] if st else 0))
    say(f"{len(rows)} rows, {int(data.phone.sum())} real phone regions = {float(draw.w[torch.as_tensor(data.phone)].sum() / draw.w.sum()):.0%} of the views, {int(data.app.sum())} regions of app screens = {float(draw.w[torch.as_tensor(data.app)].sum() / draw.w.sum()):.0%}; {len(hit)} boosted; held out:",
        {k: len(v) for k, v in held.items()}, "searches", sorted(out_q)[:4], "...")
    held = {k: v for k, v in held.items() if not a.exam_sets or k in a.exam_sets.split(",")}
    sets = {k: (Views(v, a.packs, 0.0, 0.0, 0), v) for k, v in held.items() if v}
    if held.get("public"):
        sets["look"] = (Views(held["public"], a.packs, 0.0, 1.0, 0, seed=5, same=True), held["public"])
    del rows
    dl = torch.utils.data.DataLoader(data, batch_size=a.fresh_bs, sampler=draw, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0,
                                     prefetch_factor=2 if a.workers else None, pin_memory=gpu, timeout=600 if a.workers else 0)
    paths = a.teacher.split(",")
    tdev = torch.device("cuda:1") if gpu and torch.cuda.device_count() > 1 and a.two else dev
    patch = [int(v) for v in a.patch_from.split(",")] if a.patch > 0 else ()
    teachers = Teachers(paths, a.teacher_w, tdev, a.compile, patch, a.nude_mix, a.strong_heads)
    for d in [data] + [d for d, _ in sets.values()]:
        d.view = teachers.view
    torch.manual_seed(7 + a.seed)
    net = ts.Net("mv4s", pretrained=a.init == "imagenet")
    if a.init != "imagenet":
        say("init:", a.init, net.load_state_dict(torch.load(a.init, map_location="cpu"), strict=False))
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = a.dropout
    dim = 768 * len(paths)
    feat = Features(net.head[0].in_features, dim).to(dev)
    net = net.to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    run_net = Student(net, a.patch > 0, a.black)
    run_net = torch.compile(run_net) if a.compile else run_net
    tokens = Features(net.head[0].in_features // 2, 768).to(dev) if a.patch > 0 else None
    def compile_rules():
        """The teachers' thread sets them too: newer versions of torch keep them for each thread."""
        c = torch._dynamo.config
        if hasattr(c, "error_on_nested_fx_trace"):
            c.error_on_nested_fx_trace = False  # there is one "is tracing" flag for all threads: while one of them compiles, a compiled function of the other runs as it is instead of raising
        if a.compile > 1:
            c.cache_size_limit, c.suppress_errors = 64, True  # what does not compile runs as it is
    if a.compile:
        compile_rules()
    if a.compile > 1:  # the colour changes too: 8 orders of the operations, two batch sizes
        ts.color_ops = torch.compile(ts.color_ops)
    pw, out_w = ts.loss_weights(a.pos_weight, a.zone_weight, dev)
    if a.out_weight:
        out_w[:6] = torch.tensor([float(v) for v in a.out_weight.split(",")], device=dev)
    sw = [float(v) for v in a.soft_pos.split(",")] if a.soft_pos else [1.0] * 6
    sw = torch.tensor((sw + [1.0] * NT)[:NT], device=dev)
    mid = torch.logit(torch.tensor([CENTER.get(t, 0.5) if a.center else 0.5 for t in ts.TARGETS])).to(dev)
    bb, base, groups = {id(p) for p in net.backbone.parameters()}, [a.lr * a.backbone_lr_mult, a.lr], []
    for lr, inside in zip(base, (True, False)):
        mine = [p for p in net.parameters() if (id(p) in bb) == inside]
        groups += [dict(params=[p for p in mine if p.dim() > 1], lr=lr, weight_decay=a.wd), dict(params=[p for p in mine if p.dim() <= 1], lr=lr, weight_decay=0.0)]
    groups.append(dict(params=list(feat.proj.parameters()) + (list(tokens.proj.parameters()) if tokens else []), lr=a.lr, weight_decay=a.wd))
    opt = torch.optim.AdamW(groups, fused=gpu)
    peak = [g["lr"] for g in groups]
    native = gpu and torch.cuda.is_bf16_supported(including_emulation=False)  # a T4 only imitates bfloat16, slowly
    amp = dict(device_type=dev.type, dtype=torch.bfloat16 if native or not gpu else torch.float16, enabled=gpu)
    scaler = torch.amp.GradScaler(enabled=gpu and not native)
    e_p, n_p = list(ema.parameters()), list(net.parameters())

    def views_of(ds, n):
        """The held-out set as the app feeds it: the clean letterboxed photo (or its fixed imitated screen) and the teachers' answers."""
        xs, ps, idx = [], [], range(n)
        if ds.looks:
            got = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=min(16, a.workers), shuffle=False)
            for x, _, _, xt, _ in got:
                xs.append(x)
                ps.append(teachers(xt.to(tdev), True)[0].cpu())
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(16) as ex:
                for k in range(0, n, 256):
                    ims = [im for im in ex.map(ds.open, idx[k:k + 256]) if max(im.size) >= (a.phone_min if ds.phone.all() else 0)]
                    xs.append(torch.stack([ts.to_u8(ts.letterbox(im)) for im in ims]))
                    ps.append(teachers(torch.stack([ts.to_u8(im.resize((teachers.view,) * 2, Image.BICUBIC)) for im in ims]).to(tdev), True)[0].cpu())
        return torch.cat(xs), torch.cat(ps)
    kept = os.path.join(a.tmp, f"exam_{abs(hash((a.rows, a.teacher, a.teacher_w, a.held, a.held_public, a.held_from, a.phone_min, ts.LETTERBOX, ts.SHAPE, a.exam_on_train, a.exam_cut, a.exam_sets, a.nude_mix, a.strong_heads))):x}.pt") if a.tmp else ""  # PYTHONHASHSEED=0
    if kept and os.path.exists(kept):
        exam = torch.load(kept)
    else:
        exam = {k: views_of(ds, len(v)) for k, (ds, v) in sets.items()}
        if kept:
            torch.save(exam, kept)
    if a.save_exam:
        torch.save(exam, a.save_exam)

    def answers(m):
        m.eval()
        with torch.inference_mode():  # in float32, like the PC and the phone: half precision hid f30a's trouble with black
            return {k: torch.cat([m((x[i:i + 512].to(dev).float() / 255).to(memory_format=torch.channels_last), logits=True).float().cpu() for i in range(0, len(x), 512)]) for k, (x, _) in exam.items()}

    def examine(m):
        z = answers(m)
        return {k: dict(kl=round(kl(z[k], p), 1), **needless(z[k], p)) for k, (_, p) in exam.items()}
    say("distance of the start weights from the teachers on the held-out sets:", examine(ema))
    if a.exam_only:
        each = lambda z, p: torch.tensor([kl(z[i:i + 1], p[i:i + 1]) for i in range(len(p))])  # noqa: E731
        first = {k: each(z, exam[k][1]) for k, z in answers(ema).items()}
        for f in a.exam_only.split(","):
            sd = torch.load(f, map_location="cpu")
            ema.load_state_dict(sd, strict=False)
            say("exam", f, json.dumps(examine(ema)))
            for k, z in answers(ema).items():  # the same pictures before and after: far less noise than two means
                d = each(z, exam[k][1]) - first[k]
                say(f"  {k}: {len(d)} pictures, distance {float(first[k].mean()):.1f} -> {float(first[k].mean() + d.mean()):.1f}, change {float(d.mean()):+.1f} +- {1.96 * float(d.std()) / len(d) ** 0.5:.1f}")
        return
    ema.eval()
    net.train()
    two = tdev != dev or a.two > 1  # the teachers work in a thread of their own
    buf = Buffer(a.buffer, dim, a.prio, dev, [float(v) for v in a.strata.split(",")] if a.strata else None, 49 if a.patch > 0 else 0, far=two and a.prio <= 0)
    need = min(a.buffer, 6 * a.bs)  # views before the first step
    total, step, fresh, log, t_mark, wait, t_cal, s_cal = a.steps, 0, 0, [], time.time(), 0.0, None, 0
    run, owed, probe, t_teach = torch.zeros(6, device=dev), 0.0, gpu, 0.0
    strong = tuple(v * a.jitter for v in ts.JITTER)
    ts.JITTER = tuple(v * 0.3 for v in strong) if a.same_jitter else strong  # what every use of a view adds
    saves = [round(total * k / a.saves) for k in range(1, a.saves + 1)] if total else []
    names = dict(teachers=[os.path.basename(os.path.dirname(p)).replace("teacher-", "") for p in paths], patch=list(patch))
    scale, alone = True, 0  # scale: the teachers' features still have to be measured; alone: steps in which the maps to these features learn without moving the network
    if st:
        maps = ((feat, "feat"),) + (((tokens, "tokens"),) if tokens else ())
        scale = {k: st.get(k, v) for k, v in names.items()} != names or any(st[k] is None or st[k]["mu"].shape != m.mu.shape for m, k in maps)
        if scale:  # other teachers from here on: what was learned about the features of the old ones is worth nothing, all the rest goes on
            own = st["opt"]["param_groups"][-1]["params"]
            st["opt"]["state"] = {k: v for k, v in st["opt"]["state"].items() if k not in set(own)}
            st["opt"]["param_groups"][-1]["params"] = opt.state_dict()["param_groups"][-1]["params"]
            maps, alone = (), a.alone
            say("other teachers than before:", st.get("teachers"), "->", names["teachers"])
        for m, k in ((net, "net"), (ema, "ema"), (opt, "opt")) + maps:
            m.load_state_dict(st[k])
        step, total, fresh, log, saves = (st[k] for k in ("step", "total", "fresh", "log", "saves"))
        if a.steps and a.steps != total:
            say(f"the curve ends at step {a.steps} instead of {total} from here on")
            total = a.steps
            saves = [round(total * k / a.saves) for k in range(1, a.saves + 1)]
        say(f"goes on from step {step} of {total}")
        need = a.buffer  # the learning rate is high at once: not on a handful of views
        del st
    paused = False
    counted = lambda: max([int(v["step"]) for v in opt.state.values() if "step" in v] or [0])  # noqa: E731  steps that the optimizer really took
    naming, taken, seen_at, began = 25 if scaler.is_enabled() else 0, counted(), step, step

    def hand_over(v):
        """From the teachers' GPU to the computer's memory. A copy from GPU to GPU makes each one wait for everything that the other was given before it: the student would stand still during every batch of the teachers."""
        out = [torch.empty(t.shape, dtype=t.dtype, pin_memory=t.is_cuda).copy_(t, non_blocking=True) for t in v]
        if tdev.type == "cuda":
            torch.cuda.synchronize(tdev)
        return out

    def scored(batch):
        """A batch of the image workers with the teachers' answers, ready for the buffer."""
        nonlocal probe, t_teach
        if two and a.compile:
            compile_rules()
        x, y, hard, xt, wh = (v.to(tdev, non_blocking=True) for v in batch)
        if a.mix > 0 and (not total or step < total * (1 - a.mix_off)):  # blended before the teachers see it (train_student.blend's pairs: similar shapes)
            pairs = torch.argsort(wh[:, 0] / wh[:, 1])[:len(x) // 2 * 2].view(-1, 2)
            i, j = pairs[torch.rand(len(pairs), device=tdev) < a.mix].T
            la, lb = (0.5 + 0.5 * torch.rand(2, len(i), 1, 1, 1, device=tdev))
            for v in (x, xt):
                p, q = v[i].float(), v[j].float()
                v[i], v[j] = (la * p + (1 - la) * q).round().to(torch.uint8), (lb * q + (1 - lb) * p).round().to(torch.uint8)
            hard[i] = hard[j] = 0.0
            wh[i] = wh[j] = torch.maximum(wh[i], wh[j])
        if a.same_jitter:
            x, xt = same_jitter(x, xt, wh, strong)
        timed, t = probe, time.time()  # looked at once: the student's thread asks for a measurement at every log, also between two looks. f31 died of that at step 38,000 (26 Dec 2026)
        if timed:
            torch.cuda.synchronize(tdev)
            t = time.time()
        p, seen, tok = teachers(xt)
        if timed:
            torch.cuda.synchronize(tdev)
            t_teach, probe = 1000 * (time.time() - t), False
        done = (x, torch.where(hard > 0.5, y, p), hard, seen.half(), wh) + ((tok,) if tok is not None else ())
        return hand_over(done) if two else [v.to(dev, non_blocking=True) for v in done]
    # A second GPU belongs to the teachers: a thread feeds the buffer and the student never waits (--reuse has no say then, the log shows the fresh views)
    if two and a.compile:  # an empty batch, so that this thread compiles the teachers before the other one starts
        blank = lambda *s, t=torch.uint8: torch.zeros((a.fresh_bs,) + s, dtype=t)  # noqa: E731
        scored([blank(3, ts.SIZE, ts.SIZE), blank(NT, t=torch.float32), blank(NT, t=torch.float32), blank(3, teachers.view, teachers.view), blank(2, t=torch.long) + ts.SIZE])
        say("the teachers are compiled")
    ahead = ts.Ahead(dl, scored, n=3) if two else None
    it = None if ahead else iter(dl)
    while not total or step < total:
        t = time.time()
        if ahead:
            new = []
            while not new or not ahead.q.empty():
                if not new and buf.full >= need and ahead.q.empty():
                    break
                new.append(ahead.q.get())
                if isinstance(new[-1], BaseException):
                    raise new[-1]
        else:
            new = [scored(next(it))]
        wait += time.time() - t
        for v in new:
            buf.add(*v)
            fresh += len(v[0])
        if buf.full < need:
            continue
        owed = 1.0 if ahead else owed + a.reuse * len(new[0][0]) / a.bs
        while owed >= 1:
            owed -= 1
            f = lr_at(step, total or 10 ** 9, a.warm)
            for g, b in zip(opt.param_groups, peak):
                g["lr"] = b * f
            if scale:  # the scale of the teachers' features, once from many views instead of from 0 and 1
                scale = False
                for m, v in ((feat, buf.seen), (tokens, buf.tok)):
                    if m is not None:
                        v = v[:min(buf.full, 2048)].float().flatten(0, -2)
                        m.mu.copy_(v.mean(0))
                        m.var.copy_(v.var(0))
            i = buf.draw(a.bs)
            k = i.to(dev, non_blocking=True)
            wh_k, p_k, h_k = buf.wh[k], buf.p[k], buf.hard[k]
            with torch.no_grad():
                x_k, turned = mirror(ts.gpu_jitter(buf.pictures(i), wh_k, orders=ORDERS), wh_k)
                x_k = x_k.to(memory_format=torch.channels_last)
            with torch.autocast(**amp):
                z, h, f_map = run_net(x_k, wh_k)
            if alone:
                h, f_map, alone = h.detach(), None if f_map is None else f_map.detach(), alone - 1
            each = per_view(z.float(), p_k, h_k, pw, a.distill_temp, mid, sw) * out_w
            l_out = each.sum() / (out_w.sum() * len(k))
            l_feat = feat(h, buf.seen[k].float())
            hint = a.feat * l_feat
            if tokens is not None:
                t_k = buf.tok[k].float().view(len(k), 7, 7, -1)
                hint = hint + a.patch * tokens(f_map.flatten(0, 1), torch.where(turned[:, None, None, None], t_k.flip(2), t_k).flatten(0, 2))
            hint = hint * (a.feat_end + (1 - a.feat_end) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / (total or 10 ** 9)))))
            scaler.scale(l_out + hint).backward()
            scaler.step(opt)
            scaler.update()
            if naming:  # half precision: a step with a value that is not finite is skipped in silence. f31 lost 6 hours of two T4s that way on 26 Dec 2026: not one of 26,000 steps was taken
                bad = [n for m, q in ((net, "net."), (feat, "feat."), (tokens, "tokens.")) if m is not None for n, v in ((q + n, v) for n, v in m.named_parameters()) if v.grad is not None and not torch.isfinite(v.grad).all()]
                naming -= 1
                if bad:
                    say(f"step {step}: {len(bad)} gradients are not finite (scale {scaler.get_scale():g}):", *bad[:3], "...", *bad[-3:])
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                torch._foreach_lerp_(e_p, n_p, 1 - min(a.ema, (step + 1) / (step + 10)))
                floor = per_view(torch.logit(p_k.clamp(1e-5, 1 - 1e-5)), p_k, h_k, pw, a.distill_temp, mid, sw) * out_w
                gap = ((each.detach() - floor) * (h_k < 0.5))[:, :6].mean(1)  # what a perfect copy of the teachers would not lose
                new_k = (buf.used[k] == 0).float()  # the first use of a view: later uses flatter while the learning rate is high (f30a)
                buf.note(k, gap)
                run += torch.stack([l_out.detach(), gap.mean(), l_feat.detach(), torch.ones((), device=dev), (gap * new_k).sum(), new_k.sum()])
            step += 1
            if not total and step == a.warm // 2:
                gpu and torch.cuda.synchronize()
                t_cal, s_cal = time.time(), step
            if not total and step == a.warm:
                gpu and torch.cuda.synchronize()
                sec = (time.time() - t_cal) / (step - s_cal)
                total = step + max(1, int((a.minutes * 60 - (time.time() - t0)) / sec))
                saves = [round(total * n / a.saves) for n in range(1, a.saves + 1)]
                say(f"{1000 * sec:.0f} ms a step = {a.bs / sec:.0f} views per s; {total} steps = {total * a.bs / 1e6:.1f}M views fit in {a.minutes:.0f} min")
            if total and a.minutes and step % 20 == 0 and time.time() - t0 > a.minutes * 60 * 1.1:
                total = step  # slower than measured: stop in time
            paused = bool(a.pause and step < total and step % 20 == 0 and time.time() - t0 > a.pause * 60)
            if step % a.log_every == 0 or step in saves or step == total or paused:
                gpu and torch.cuda.synchronize()
                n = float(run[3])
                l1, l2, l3 = (run[:3] / n).tolist()
                line = dict(step=step, views=step * a.bs, fresh=fresh, loss=round(l1, 4), gap=round(l2, 4), gap_new=round(float(run[4] / run[5].clamp(min=1)), 4), feat=round(l3, 4), lr=round(base[1] * f, 6), ms=round(1000 * (time.time() - t_mark) / n, 1),
                            wait=round(1000 * wait / n, 1), teach=round(t_teach), minutes=round((time.time() - t0) / 60, 1))
                now = counted()
                line["skipped"], taken, seen_at = step - seen_at - (now - taken), now, step
                if line["skipped"] > 0.5 * n and step - began > 60:  # the first dozen may be: the scale starts high
                    raise SystemExit(f"{line['skipped']} of the last {n:.0f} steps were skipped: the gradients are not finite, nothing is learned. {json.dumps(line)}")
                if buf.strata is not None:  # of the views that come in: nothing special, unsure, covered (, level 3); their shares of a batch are --strata
                    line["kinds"] = [round(v, 3) for v in (torch.bincount(buf.kind[:buf.full], minlength=len(buf.strata)) / buf.full).tolist()]
                if gpu:
                    line["gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
                if step in saves or step == total or paused:
                    def some():
                        i = buf.draw(a.bs)
                        wh_i = buf.wh[i.to(dev)]
                        return mirror(ts.gpu_jitter(buf.pictures(i), wh_i, orders=ORDERS), wh_i)[0].to(memory_format=torch.channels_last)
                    settle(ema, some, a.settle)  # float32, as it will be used
                    sd = cpu_state(ema)
                    file = os.path.join(a.out, "last_ema.pt" if step == total else f"ema_{step}.pt")
                    torch.save(sd, file + ".tmp")
                    os.replace(file + ".tmp", file)
                    torch.save({n: v.half() if v.is_floating_point() else v for n, v in sd.items()}, file.replace(".pt", "_fp16.pt"))  # half the size, for a slow line
                    line["held"] = examine(ema)
                    net.train()
                    if a.resume and step < total:
                        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), feat=feat.state_dict(), opt=opt.state_dict(), tokens=tokens.state_dict() if tokens else None, **names, step=step, total=total, fresh=fresh, log=log, saves=saves), state + ".tmp")
                        os.replace(state + ".tmp", state)
                        if os.environ.get("LONG_STOP"):  # test: the machine is taken away here
                            say("stopped by the test at step", step)
                            os._exit(3)
                run, t_mark, wait, probe = torch.zeros(6, device=dev), time.time(), 0.0, gpu
                log.append(line)
                say(json.dumps(line))
                with open(os.path.join(a.out, "log.tmp"), "w") as f_log:
                    json.dump(dict(args=vars(a), log=log, total=total), f_log, indent=1)
                os.replace(os.path.join(a.out, "log.tmp"), os.path.join(a.out, "log.json"))
            if paused or total and step >= total:
                break
        if paused:
            say(f"paused at step {step} of {total}: {state} goes on from here (--resume 1 --state)")
            break
    if ahead:
        ahead.stop.set()
        ahead.th.join(60)
    if os.path.exists(state) and not paused:
        os.remove(state)
    say("uses of a view: mean", round(float(buf.used[:buf.full].mean()), 2), "never used", f"{float((buf.used[:buf.full] == 0).float().mean()):.0%}", "done")


def parser():
    """All options; defaults are those of the first trials, not of f30a (its settings: ml/RUNS.md)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="a.json,b.json of ml/modal_long.py::pack")
    ap.add_argument("--packs", default="", help="folder of the big image files (empty: the rows' own files)")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-w", default="")
    ap.add_argument("--init", default="imagenet")
    ap.add_argument("--out", default="out")
    ap.add_argument("--fonts", default="")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="time budget from the start of the process, instead of --steps")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--buffer", type=int, default=40960)
    ap.add_argument("--fresh-bs", type=int, default=256, help="views that the image workers send at a time")
    ap.add_argument("--reuse", type=float, default=3)
    ap.add_argument("--prio", type=float, default=0.0)
    ap.add_argument("--trust", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--settle", type=int, default=40, help="batches that measure the batch-norm statistics of the averaged weights at every save")
    ap.add_argument("--saves", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--mix", type=float, default=0.0)
    ap.add_argument("--mix-off", type=float, default=0.12)
    ap.add_argument("--phone-share", type=float, default=0.3)
    ap.add_argument("--feat", type=float, default=10.0)
    ap.add_argument("--looks", type=float, default=0.6)
    ap.add_argument("--zoom-p", type=float, default=0.15)
    ap.add_argument("--pos-weight", default="1,1.5,3,2,4,3")
    ap.add_argument("--zone-weight", type=float, default=1.0)
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--boost-ids", default="")
    ap.add_argument("--boost", type=float, default=3.0)
    ap.add_argument("--nude-mix", type=float, default=0.0, help="the teachers' nudity = (nude + this * reveal) / (1 + this), in log-odds")
    ap.add_argument("--more", default="", help="a.json: {file name: how many times as often it is drawn}")
    ap.add_argument("--held", type=int, default=20, help="searches of phone regions that are kept out")
    ap.add_argument("--held-public", type=int, default=6000, help="public photos that are kept out (scored as they are, and once more inside imitated screens)")
    ap.add_argument("--tmp", default="", help="folder that keeps the held-out views and answers for the next run")
    ap.add_argument("--save-exam", default="")
    ap.add_argument("--resume", type=int, default=0, help="1: state.pt at every save, and go on from it")
    ap.add_argument("--state", default="", help="the state.pt of an earlier job, when --out has none")
    ap.add_argument("--pause", type=float, default=0, help="save the state and stop after this many minutes; one learning-rate curve (--steps) can so span two sessions")
    ap.add_argument("--center", type=int, default=0)
    ap.add_argument("--feat-end", type=float, default=1.0, help="the features' weight falls to this part of --feat at the end")
    ap.add_argument("--jitter", type=float, default=1.0)
    ap.add_argument("--black", type=float, default=0.05, help="moves the normalized colours of every view by up to this much, so that no exact value of black is learned")
    ap.add_argument("--same-jitter", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--strong-heads", default="", help="npz with the last layers for 'most of the belly' and 'thigh to the hip' on the teachers' features: `strong` by guide v10")
    ap.add_argument("--same-view", type=int, default=0, help="1: the teachers see the student's picture with all its damage (blur, JPEG, small size), not the clean one")
    ap.add_argument("--phone-min", type=int, default=0, help="real phone regions with a shorter long side (in our half-size files) are not used")
    ap.add_argument("--strata", default="", help="shares of a batch: views the teachers cover, unsure ones; e.g. 0.35,0.2; a third one = women about whom level 3 has something to say")
    ap.add_argument("--out-weight", default="", help="weight of the loss of the six main outputs; the app decides by strong, nude and woman")
    ap.add_argument("--soft-pos", default="", help="weight of the soft loss where the teachers say yes, for the six main outputs")
    ap.add_argument("--patch", type=float, default=0.0, help="weight of the teachers' patch tokens (7 x 7), learned by the student's last map")
    ap.add_argument("--patch-from", default="0", help="places of the teachers whose tokens are averaged (same starting weights, input 224)")
    ap.add_argument("--held-from", default="", help="the public photos of the exam come from these files only, e.g. those that the start weights never saw")
    ap.add_argument("--app-share", type=float, default=0.0, help="share of the views that come from app screens (rows with /app_screens/ in their path)")
    ap.add_argument("--drop", default="", help="a.json,b.json: lists of paths, or of file names, that must not be used")
    ap.add_argument("--shares", default="", help="/social/=0.35,/phone_synth_emoji/=0.01: these shares of the views come from the rows whose path holds this")
    ap.add_argument("--exam-rows", default="", help="rows.json,...: more pictures to measure with, each file a set of its own; their pictures are in --packs too")
    ap.add_argument("--exam-only", default="", help="a.pt,b.pt: only measure these weights")
    ap.add_argument("--exam-on-train", type=int, default=0, help="1: examine rows that are trained on, of the same kinds and as many")
    ap.add_argument("--exam-sets", default="", help="only these sets, of phone,public,apps (public brings `look`, the same photos in imitated screens)")
    ap.add_argument("--exam-cut", type=int, default=0, help="examine only this many rows of each set (for a CPU)")
    ap.add_argument("--alone", type=int, default=1000, help="after a change of teachers (--state of a run with others): steps in which only the maps to their features learn from the features")
    ap.add_argument("--two", type=int, default=1, help="1: with a second GPU the teachers work there, in a thread of their own; 2: that thread also without a second GPU (tests)")
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    return ap


if __name__ == "__main__":
    main(parser().parse_args())
