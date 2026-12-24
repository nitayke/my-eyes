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


class Views(torch.utils.data.Dataset):
    """Training views as train_student.DS (fast, online teachers for every view). The rows are kept in arrays: 400,000 dictionaries would be copied into every worker."""

    def __init__(self, rows, packs, zoom_p, looks, trust, seed=None):
        self.packs, self.zoom_p, self.looks, self.trust, self.seed = packs, zoom_p, looks, trust, seed
        self.files = sorted({r["img"][0] for r in rows}) if packs else [r["path"] for r in rows]
        at = {f: k for k, f in enumerate(self.files)}
        self.loc = np.array([[at[r["img"][0]], r["img"][1], r["img"][2]] for r in rows], np.int64) if packs else np.arange(len(rows))[:, None]
        val = lambda r, t: r[t] if r.get(t) is not None else r.get("soft_" + t, 0.5)  # noqa: E731
        self.y = np.array([[val(r, t) for t in ts.TARGETS] for r in rows], np.float32)
        self.hard = np.array([[r.get(t) is not None for t in ts.TARGETS] for r in rows], bool)
        self.layout = np.array([ts.is_layout_row(r) for r in rows], bool)
        self.phone = np.array(["/phone_train/" in r["path"].replace("\\", "/") for r in rows], bool)
        self.maps, self.recent = {}, collections.deque(maxlen=12)

    def __len__(self):
        return len(self.loc)

    def open(self, i):
        if not self.packs:
            return Image.open(self.files[i]).convert("RGB")
        f, off, n = self.loc[i]
        if f not in self.maps:
            self.maps[f] = np.memmap(os.path.join(self.packs, self.files[f]), np.uint8, "r")
        return Image.open(io.BytesIO(self.maps[f][off:off + n].tobytes())).convert("RGB")

    def __getitem__(self, i):
        rng = random.Random() if self.seed is None else random.Random(self.seed * 1_000_003 + i)
        im, layout, phone = self.open(i), bool(self.layout[i]), bool(self.phone[i])
        y, hard, info = self.y[i], self.hard[i], {}
        if not layout and rng.random() < self.zoom_p:
            im = ts.deep_zoom(im, rng)
            info = dict(clean=im, cropped=True)
        else:
            looks = None
            if self.looks > 0:
                public = not layout and not phone
                looks = (self.looks if public else 0.0, list(self.recent))
                if public:
                    near = im.copy()
                    near.thumbnail((360, 360))
                    self.recent.append(near)
            im = ts.augment(im, rng, is_layout=layout, info=info, looks=looks)
        if not self.trust or info.get("look"):  # the cards around the photo may show what the photo does not
            hard = np.zeros(NT, bool)
        elif info.get("cropped"):  # a crop cannot add skin or people, but it can cut them away
            hard = hard & (y == 0)
        f = min(1.0, ts.SIZE / max(im.size))
        wh = torch.tensor([max(1, round(im.width * f)), max(1, round(im.height * f))])
        return ts.to_u8(ts.letterbox(im)), torch.from_numpy(y), torch.from_numpy(hard.astype(np.float32)), ts.to_u8(info["clean"].resize((224, 224), Image.BICUBIC)), wh


class Draw(torch.utils.data.Sampler):
    """Rows by weight, for ever; `share` of them are real phone regions."""

    def __init__(self, w, phone, share, seed):
        self.w, self.g = torch.as_tensor(w, dtype=torch.double).clone(), torch.Generator()
        phone = torch.as_tensor(phone)
        if share > 0 and phone.any() and not phone.all():
            self.w[phone] *= share / (1 - share) * float(self.w[~phone].sum() / self.w[phone].sum())
        self.g.manual_seed(seed)

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.w, 20000, True, generator=self.g).tolist()


class Buffer:
    """The last `n` scored views, on the GPU. draw(): a batch without repeats; prio = 0 all views alike, else by (their last loss) ** prio; a new view comes first."""

    def __init__(self, n, dim, prio, dev):
        self.n, self.prio, self.full, self.at = n, prio, 0, 0
        self.x = torch.empty(n, 3, ts.SIZE, ts.SIZE, dtype=torch.uint8, device=dev)
        self.p, self.hard = torch.empty(n, NT, device=dev), torch.empty(n, NT, device=dev)
        self.seen = torch.empty(n, dim, dtype=torch.float16, device=dev)
        self.wh, self.loss = torch.empty(n, 2, dtype=torch.long, device=dev), torch.empty(n, device=dev)
        self.used = torch.zeros(n, device=dev)

    def add(self, x, p, hard, seen, wh):
        k = torch.arange(self.at, self.at + len(x), device=self.x.device) % self.n
        for a, b in ((self.x, x), (self.p, p), (self.hard, hard), (self.seen, seen), (self.wh, wh)):
            a[k] = b.to(a.dtype)
        self.loss[k], self.used[k] = float("inf"), 0.0
        self.at, self.full = (self.at + len(x)) % self.n, min(self.n, self.full + len(x))

    def draw(self, bs):
        if self.prio <= 0:
            return torch.randperm(self.full, device=self.x.device)[:bs]
        v = self.loss[:self.full]
        known = torch.isfinite(v)
        mean = v[known].mean() if known.any() else torch.ones((), device=v.device)
        key = torch.where(known, self.prio * torch.log(v.clamp(min=0) + 0.1 * mean), torch.log(mean.clamp(min=1e-6)) * self.prio + 1.5)
        return (key - torch.log(-torch.log(torch.rand_like(key).clamp(1e-9, 1 - 1e-7)))).topk(bs).indices

    def note(self, k, loss):
        self.loss[k] = loss
        self.used[k] += 1


def mirror(x, wh, p=0.5):
    """Mirrors the photo inside its letterbox (it lies in the upper left corner)."""
    ax = torch.arange(x.shape[-1], device=x.device)[None]
    w = wh[:, :1]
    idx = torch.where((torch.rand(len(x), 1, device=x.device) < p) & (ax < w), w - 1 - ax, ax)
    return x.gather(3, idx[:, None, None, :].expand_as(x))


# About where the app decides (thresholds of the balanced setting). --center 1 moves the steep part of the soft loss there: with the plain loss an error on
# nudity between .01 and .1, which decides about a cover, weighs less than one between .3 and .7, which decides nothing.
CENTER = dict(t_woman=0.35, t_casual=0.5, t_reveal=0.4, t_manpart=0.3, t_nude=0.05, t_strong=0.27)


def same_jitter(x, xt, wh):
    """--same-jitter: the student's and the teachers' picture of a view get the same colour changes (uint8 in, uint8 out)."""
    span = torch.tensor(ts.JITTER, device=x.device)
    f = (torch.rand(len(x), 4, device=x.device) * 2 - 1) * span + torch.tensor([1.0, 1.0, 1.0, 0.0], device=x.device)
    ax, n = torch.arange(x.shape[-1], device=x.device), len(ORDERS)
    mask = ((ax[None, None, :] < wh[:, 0, None, None]) & (ax[None, :, None] < wh[:, 1, None, None]))[:, None].float()
    out = []
    for v, m in ((x, mask), (xt, torch.ones_like(xt[:, :1], dtype=torch.float32))):
        out.append(torch.cat([ts.color_ops(a.float() / 255, b, o, c) for a, b, c, o in zip(v.chunk(n), f.chunk(n), m.chunk(n), ORDERS)]).mul_(255).round_().to(torch.uint8))
    return out


def per_view(z, y, hard, pw, T, c):
    """train_student.distill_loss before the mean over the batch: [views, outputs]. y = the teachers' answer, or the trusted label where hard = 1. c: centres (logits)."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    soft = bce((z - c) / T, torch.sigmoid((torch.logit(y.clamp(1e-5, 1 - 1e-5)) - c) / T), reduction="none") * (T * T)
    return torch.where(hard > 0.5, bce(z, y, reduction="none") * (1 + (pw - 1) * y), soft)


def needless(z, p):
    """The question that counts, with the teachers as judges: % of what they clearly leave alone that the student covers when it keeps 93-99% of what they clearly
    cover (mean over these recalls; it chooses its own thresholds). strong = level 2, nude = level 1 (96-99.5%)."""
    out = {}
    for name, j, hi, lo, rec in (("strong", 5, 0.5, 0.15, torch.linspace(0.93, 0.99, 13)), ("nude", 4, 0.5, 0.05, torch.linspace(0.96, 0.995, 8))):
        a, b = z[p[:, j] >= hi, j], z[p[:, j] < lo, j]
        if len(a) >= 30 and len(b):
            out[name] = round(100 * float((b[None] >= torch.quantile(a, 1 - rec)[:, None]).float().mean()), 2)
    return out


class Teachers:
    """Average of the logits and all the pooled features; half precision on a GPU."""

    def __init__(self, paths, weights, dev, fast):
        w = [[float(v) for v in t.split(":")] for t in weights.split(",")] if weights else [[1.0, 1.0]] * len(paths)
        w = torch.tensor([[b if t in ("t_casual", "t_reveal") else a for t in ts.TARGETS] for a, b in w])
        self.w, self.dtype = (w / w.sum(0)).to(dev), torch.float16 if dev.type == "cuda" else torch.float32
        self.nets = [ts.load_teacher(p).to(dev, self.dtype).requires_grad_(False) for p in paths]
        self.enc = [torch.compile(n.enc) if fast else n.enc for n in self.nets]

    @torch.no_grad()
    def __call__(self, xt, plain=False):
        x = ((xt.to(self.dtype) / 255 - 0.5) / 0.5)
        e = [m(pixel_values=x).pooler_output for m in ([n.enc for n in self.nets] if plain else self.enc)]
        z = [n.head(v).float().clamp(-7.6, 7.6) for n, v in zip(self.nets, e)]
        return torch.sigmoid(sum(k * v for k, v in zip(self.w, z))), torch.cat([v.float() for v in e], 1)


def main(a):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = dev.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)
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
    public = [r for r in rows if r["path"] not in name and not ts.is_layout_row(r)]
    held = {"phone": [r for r in rows if name.get(r["path"]) in out_q], "public": random.Random(28).sample(public, min(a.held_public, len(public) // 5))}
    gone = {r["path"] for v in held.values() for r in v}
    boost = set(json.load(open(a.boost_ids))) if a.boost_ids else set()
    rows = [r for r in rows if r["path"] not in gone]
    w = ts.sample_weights(rows)
    hit = [i for i, r in enumerate(rows) if r.get("trusted") and os.path.basename(r["path"].replace("\\", "/")) in boost]
    w[hit] = np.maximum(w[hit], a.boost)
    data = Views(rows, a.packs, a.zoom_p, a.looks, a.trust)
    draw = Draw(w, data.phone, a.phone_share, 77 + a.seed)
    say(f"{len(rows)} rows, {int(data.phone.sum())} real phone regions = {float(draw.w[torch.as_tensor(data.phone)].sum() / draw.w.sum()):.0%} of the views; {len(hit)} boosted; held out:",
        {k: len(v) for k, v in held.items()}, "searches", sorted(out_q)[:4], "...")
    sets = {k: (Views(v, a.packs, 0.0, 0.0, 0), v) for k, v in held.items() if v}
    if held["public"]:
        sets["look"] = (Views(held["public"], a.packs, 0.0, 1.0, 0, seed=5), held["public"])
    del rows
    dl = torch.utils.data.DataLoader(data, batch_size=a.fresh_bs, sampler=draw, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0,
                                     prefetch_factor=2 if a.workers else None, pin_memory=gpu)
    paths = a.teacher.split(",")
    teachers = Teachers(paths, a.teacher_w, dev, a.compile)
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
    run_net = torch.compile(net) if a.compile else net
    pw, out_w = ts.loss_weights(a.pos_weight, a.zone_weight, dev)
    mid = torch.logit(torch.tensor([CENTER.get(t, 0.5) if a.center else 0.5 for t in ts.TARGETS])).to(dev)
    bb, base, groups = {id(p) for p in net.backbone.parameters()}, [a.lr * a.backbone_lr_mult, a.lr], []
    for lr, inside in zip(base, (True, False)):
        mine = [p for p in net.parameters() if (id(p) in bb) == inside]
        groups += [dict(params=[p for p in mine if p.dim() > 1], lr=lr, weight_decay=a.wd), dict(params=[p for p in mine if p.dim() <= 1], lr=lr, weight_decay=0.0)]
    groups.append(dict(params=list(feat.proj.parameters()), lr=a.lr, weight_decay=a.wd))
    opt = torch.optim.AdamW(groups, fused=gpu)
    peak = [g["lr"] for g in groups]
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=gpu and torch.cuda.is_bf16_supported())
    e_p, n_p = list(ema.parameters()), list(net.parameters())

    def views_of(ds, n):
        """The held-out set as the app feeds it: the clean letterboxed photo (or its fixed imitated screen) and the teachers' answers."""
        xs, ps, idx = [], [], range(n)
        if ds.looks:
            got = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=min(16, a.workers), shuffle=False)
            for x, _, _, xt, _ in got:
                xs.append(x)
                ps.append(teachers(xt.to(dev), True)[0].cpu())
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(16) as ex:
                for k in range(0, n, 256):
                    ims = list(ex.map(ds.open, idx[k:k + 256]))
                    xs.append(torch.stack([ts.to_u8(ts.letterbox(im)) for im in ims]))
                    ps.append(teachers(torch.stack([ts.to_u8(im.resize((224, 224), Image.BICUBIC)) for im in ims]).to(dev), True)[0].cpu())
        return torch.cat(xs), torch.cat(ps)
    kept = os.path.join(a.tmp, f"exam_{abs(hash((a.rows, a.teacher, a.teacher_w, a.held, a.held_public))):x}.pt") if a.tmp else ""  # PYTHONHASHSEED=0
    if kept and os.path.exists(kept):
        exam = torch.load(kept)
    else:
        exam = {k: views_of(ds, len(v)) for k, (ds, v) in sets.items()}
        if kept:
            torch.save(exam, kept)
    if a.save_exam:
        torch.save(exam, a.save_exam)

    def examine(m):
        m.eval()
        with torch.inference_mode(), torch.autocast(**amp):
            z = {k: torch.cat([m((x[i:i + 512].to(dev).float() / 255).to(memory_format=torch.channels_last), logits=True).float().cpu() for i in range(0, len(x), 512)]) for k, (x, _) in exam.items()}
        return {k: dict(kl=round(kl(z[k], p), 1), **needless(z[k], p)) for k, (_, p) in exam.items()}
    say("distance of the start weights from the teachers on the held-out sets:", examine(ema))
    ema.eval()
    net.train()
    buf = Buffer(a.buffer, dim, a.prio, dev)
    total, step, fresh, log, t_mark, wait, t_cal, s_cal = a.steps, 0, 0, [], time.time(), 0.0, None, 0
    run, owed, probe, t_teach = torch.zeros(4, device=dev), 0.0, gpu, 0.0
    STRONG = ts.JITTER = tuple(v * a.jitter for v in ts.JITTER)
    saves = [round(total * k / a.saves) for k in range(1, a.saves + 1)] if total else []
    state = os.path.join(a.out, "state.pt")  # a cloud machine can be taken away: the next one goes on from the last save
    if a.resume and os.path.exists(state):
        st = torch.load(state, map_location="cpu", weights_only=False)
        for m, k in ((net, "net"), (ema, "ema"), (feat, "feat"), (opt, "opt")):
            m.load_state_dict(st[k])
        step, total, fresh, log, saves = (st[k] for k in ("step", "total", "fresh", "log", "saves"))
        say(f"goes on from step {step} of {total}")
    it = iter(dl)
    while not total or step < total:
        t = time.time()
        x, y, hard, xt, wh = (v.to(dev, non_blocking=True) for v in next(it))
        wait += time.time() - t
        if a.mix > 0 and (not total or step < total * (1 - a.mix_off)):  # blended before the teachers see it (train_student.blend's pairs: similar shapes)
            pairs = torch.argsort(wh[:, 0] / wh[:, 1])[:len(x) // 2 * 2].view(-1, 2)
            i, j = pairs[torch.rand(len(pairs), device=dev) < a.mix].T
            la, lb = (0.5 + 0.5 * torch.rand(2, len(i), 1, 1, 1, device=dev))
            for v in (x, xt):
                p, q = v[i].float(), v[j].float()
                v[i], v[j] = (la * p + (1 - la) * q).round().to(torch.uint8), (lb * q + (1 - lb) * p).round().to(torch.uint8)
            hard[i] = hard[j] = 0.0
            wh[i] = wh[j] = torch.maximum(wh[i], wh[j])
        if a.same_jitter:
            ts.JITTER = STRONG
            x, xt = same_jitter(x, xt, wh)
            ts.JITTER = tuple(v * 0.3 for v in STRONG)
        if probe:
            torch.cuda.synchronize()
            t = time.time()
        p, seen = teachers(xt)
        if probe:
            torch.cuda.synchronize()
            t_teach, probe = 1000 * (time.time() - t), False
        buf.add(x, torch.where(hard > 0.5, y, p), hard, seen, wh)
        fresh += len(x)
        if buf.full < min(a.buffer, 6 * a.bs):
            continue
        owed += a.reuse * len(x) / a.bs
        while owed >= 1:
            owed -= 1
            f = lr_at(step, total or 10 ** 9, a.warm)
            for g, b in zip(opt.param_groups, peak):
                g["lr"] = b * f
            k = buf.draw(a.bs)
            wh_k, p_k, h_k = buf.wh[k], buf.p[k], buf.hard[k]
            with torch.no_grad():
                x_k = mirror(ts.gpu_jitter(buf.x[k], wh_k, orders=ORDERS), wh_k).to(memory_format=torch.channels_last)
            with torch.autocast(**amp):
                z, h = run_net(x_k, logits=True, return_feat=True)
            each = per_view(z.float(), p_k, h_k, pw, a.distill_temp, mid) * out_w
            l_out = each.sum() / (out_w.sum() * len(k))
            l_feat = feat(h, buf.seen[k].float())
            (l_out + a.feat * (a.feat_end + (1 - a.feat_end) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / (total or 10 ** 9))))) * l_feat).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                torch._foreach_lerp_(e_p, n_p, 1 - min(a.ema, (step + 1) / (step + 10)))
                floor = per_view(torch.logit(p_k.clamp(1e-5, 1 - 1e-5)), p_k, h_k, pw, a.distill_temp, mid) * out_w
                gap = (each.detach() - floor)[:, :6].mean(1)  # what a perfect copy of the teachers would not lose
                buf.note(k, gap)
                run += torch.stack([l_out.detach(), gap.mean(), l_feat.detach(), torch.ones((), device=dev)])
            step += 1
            if not total and step == a.warm // 2:
                gpu and torch.cuda.synchronize()
                t_cal, s_cal = time.time(), step
            if not total and step == a.warm:
                gpu and torch.cuda.synchronize()
                sec = (time.time() - t_cal) / (step - s_cal)
                total = step + int((a.minutes * 60 - (time.time() - t0)) / sec)
                saves = [round(total * n / a.saves) for n in range(1, a.saves + 1)]
                say(f"{1000 * sec:.0f} ms a step = {a.bs / sec:.0f} views per s; {total} steps = {total * a.bs / 1e6:.1f}M views fit in {a.minutes:.0f} min")
            if total and a.minutes and step % 20 == 0 and time.time() - t0 > a.minutes * 60 * 1.1:
                total = step  # slower than measured: stop in time
            if step % a.log_every == 0 or step in saves or step == total:
                gpu and torch.cuda.synchronize()
                n = float(run[3])
                l1, l2, l3 = (run[:3] / n).tolist()
                line = dict(step=step, views=step * a.bs, fresh=fresh, loss=round(l1, 4), gap=round(l2, 4), feat=round(l3, 4), lr=round(base[1] * f, 6), ms=round(1000 * (time.time() - t_mark) / n, 1),
                            wait=round(1000 * wait / n, 1), teach=round(t_teach), minutes=round((time.time() - t0) / 60, 1))
                if gpu:
                    line["gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
                if step in saves or step == total:
                    sd, names = cpu_state(net), {n for n, _ in ema.named_parameters()}
                    sd.update({n: v for n, v in cpu_state(ema).items() if n in names})
                    file = os.path.join(a.out, "last_ema.pt" if step == total else f"ema_{step}.pt")
                    torch.save(sd, file + ".tmp")
                    os.replace(file + ".tmp", file)
                    ema.load_state_dict(sd)
                    line["held"] = examine(ema)
                    net.train()
                    if a.resume and step < total:
                        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), feat=feat.state_dict(), opt=opt.state_dict(), step=step, total=total, fresh=fresh, log=log, saves=saves), state + ".tmp")
                        os.replace(state + ".tmp", state)
                run, t_mark, wait, probe = torch.zeros(4, device=dev), time.time(), 0.0, gpu
                log.append(line)
                say(json.dumps(line))
                with open(os.path.join(a.out, "log.tmp"), "w") as f_log:
                    json.dump(dict(args=vars(a), log=log, total=total), f_log, indent=1)
                os.replace(os.path.join(a.out, "log.tmp"), os.path.join(a.out, "log.json"))
            if total and step >= total:
                break
    if os.path.exists(state):
        os.remove(state)
    say("uses of a view: mean", round(float(buf.used[:buf.full].mean()), 2), "never used", f"{float((buf.used[:buf.full] == 0).float().mean()):.0%}", "done")


def parser():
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
    ap.add_argument("--held", type=int, default=20, help="searches of phone regions that are kept out")
    ap.add_argument("--held-public", type=int, default=6000, help="public photos that are kept out (scored as they are, and once more inside imitated screens)")
    ap.add_argument("--tmp", default="", help="folder that keeps the held-out views and answers for the next run")
    ap.add_argument("--save-exam", default="")
    ap.add_argument("--resume", type=int, default=0, help="1: state.pt at every save, and go on from it")
    ap.add_argument("--center", type=int, default=0)
    ap.add_argument("--feat-end", type=float, default=1.0, help="the features' weight falls to this part of --feat at the end")
    ap.add_argument("--jitter", type=float, default=1.0)
    ap.add_argument("--same-jitter", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    return ap


if __name__ == "__main__":
    main(parser().parse_args())
