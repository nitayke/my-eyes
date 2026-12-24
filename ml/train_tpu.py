"""Long distillation of the phone model on Kaggle's free TPU (v5e-8: 8 chips; 20 h a week, separate from the 30 GPU hours).

Views, labels, sampling weights and loss are those of train_student.py --fast-data. What the TPU needs or allows:
- one process per chip, gradients averaged over the chips, batch-norm statistics averaged before every save;
- the teachers score EVERY view (trusted labels still win), so the label file's soft_* values only steer the sampler;
- a constant graph: every batch has the same shapes and operations (fixed orders of the colour operations per slice of the
  batch; a sample that is not blended is "blended" with weight 1), otherwise XLA compiles again and again;
- the length comes from a time budget: the speed is measured after the compilation, then the cosine schedule is fixed.
Every saved checkpoint is scored by a separate CPU process (--score), so the chips never wait.

    python train_tpu.py --labels l.json --test-json t.json --teacher a.pt,b.pt --teacher-w 1:1,1:2 --init s.pt --minutes 120 --out out
"""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("OUTPUTS", "zones")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_student as ts  # noqa: E402

# 8 of the 24 orders of brightness (0), contrast (1), saturation (2), hue (3); each operation comes first twice and last twice
ORDERS = [[0, 1, 2, 3], [0, 3, 2, 1], [1, 2, 3, 0], [1, 0, 3, 2], [2, 3, 0, 1], [2, 1, 0, 3], [3, 0, 1, 2], [3, 2, 1, 0]]


class Plain:
    """One ordinary device: a GPU (ml/kaggle_f29), or the checks on the PC. With a second GPU half of the teachers work there at the same time."""
    rank, world = 0, 1

    def __init__(self):
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tdev = torch.device("cuda:1") if torch.cuda.device_count() > 1 else self.dev

    def loader(self, feed):
        for batch in feed:
            yield [v.to(self.dev, non_blocking=True) for v in batch]

    def step(self, opt):
        opt.step()

    def sync(self):
        pass

    def average(self, tensors):
        pass

    def least(self, v):
        return v

    def compiled(self):
        return 0

    def drift(self, net):
        return 0.0


class Tpu:
    def __init__(self):
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl
        import torch_xla.runtime as xr
        self.xm, self.pl, self.dev, self.rank, self.world = xm, pl, xm.xla_device(), xr.global_ordinal(), xr.world_size()
        self.tdev = self.dev
        xm.set_rng_state(1000 + self.rank)  # the chips must not draw the same colour jitter

    def loader(self, feed):  # moves the batches ahead of time and closes the graph of every step
        return iter(self.pl.MpDeviceLoader(feed, self.dev, loader_prefetch_size=8, device_prefetch_size=4))

    def step(self, opt):
        self.xm.optimizer_step(opt)  # averages the gradients over the chips

    def sync(self):
        self.xm.mark_step()
        self.xm.wait_device_ops()

    def average(self, tensors):
        self.xm.all_reduce("sum", tensors, scale=1.0 / self.world)

    def least(self, v):
        return self.xm.mesh_reduce("least", v, min)

    def compiled(self):
        """How many graphs were compiled so far: must stop growing after the first steps."""
        import torch_xla.debug.metrics as met
        d = met.metric_data("CompileTime")
        return d[0] if d else 0

    def drift(self, net):
        """Relative difference between the weights of the chips: must be 0."""
        v = float(torch.stack([p.detach().float().abs().sum() for p in net.parameters()]).sum())
        lo, hi = self.least(v), -self.least(-v)
        return (hi - lo) / hi


class Endless(torch.utils.data.Sampler):
    """Rows by weight, for ever. `share` of the samples are real phone regions."""

    def __init__(self, rows, w, share, seed):
        self.phone = torch.tensor(["/phone_train/" in r["path"].replace("\\", "/") for r in rows])
        self.w, self.share = torch.as_tensor(w, dtype=torch.double), share
        self.g = torch.Generator()
        self.g.manual_seed(seed)

    def weights(self):
        w = self.w.clone()
        if self.share > 0 and self.phone.any() and not self.phone.all():
            w[self.phone] *= self.share / (1 - self.share) * float(w[~self.phone].sum() / w[self.phone].sum())
        return w

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.weights(), 20000, True, generator=self.g).tolist()


def timed(it, t):
    """The same items; t[0] adds up the seconds spent waiting for them (near the whole step time = the image workers are the limit)."""
    it = iter(it)
    while True:
        t0 = time.time()
        try:
            v = next(it)
        except StopIteration:
            return
        t[0] += time.time() - t0
        yield v


class Feed:
    """Adds to every batch who is blended with whom: x = lam * x + (1 - lam) * x[partner]. Partners have a similar shape (ts.blend's rule);
    a sample that is not blended has weight 1. Blended samples are labeled by the teachers only."""

    def __init__(self, dl, share):
        self.dl, self.share = dl, share

    def __iter__(self):
        for x, y, hard, xt, use_t, wh in self.dl:
            n = len(x)
            partner, lam = torch.arange(n), torch.ones(n)
            pairs = torch.argsort(wh[:, 0] / wh[:, 1])[:n // 2 * 2].view(-1, 2)
            i, j = pairs[torch.rand(len(pairs)) < self.share].T
            partner[i], partner[j] = j, i
            lam[i], lam[j] = 0.5 + 0.5 * torch.rand(len(i)), 0.5 + 0.5 * torch.rand(len(j))
            hard[i], hard[j] = 0.0, 0.0
            yield x, y, hard, xt, wh, partner, lam


def views(x, xt, wh, partner, lam):
    """On the device: colour jitter of the student's view, then the same blend in the student's and in the teachers' clean view."""
    x = ts.gpu_jitter(x, wh, orders=ORDERS)
    xt = xt.float() / 255
    k = lam.view(-1, 1, 1, 1)
    return k * x + (1 - k) * x[partner], k * xt + (1 - k) * xt[partner]


class Features(torch.nn.Module):
    """--feat: a linear map of the student's pooled features must also predict what every teacher sees in the same view, its 768 pooled numbers
    (standardized with running statistics; the mean over them is a weak pull: at weight ~20 it equals that of the outputs). 15 outputs say little about a picture, and the teachers' generalization comes from their representation.
    Only for the training: it is not saved."""

    def __init__(self, dim_in, dim, momentum=0.99):
        super().__init__()
        self.proj, self.m = torch.nn.Linear(dim_in, dim), momentum
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))

    def forward(self, h, t):
        with torch.no_grad():
            self.mu.mul_(self.m).add_(t.mean(0), alpha=1 - self.m)
            self.var.mul_(self.m).add_((t - self.mu).pow(2).mean(0), alpha=1 - self.m)
            t = (t - self.mu) / self.var.clamp(min=1e-6).sqrt()
        return torch.nn.functional.mse_loss(self.proj(h.float()), t)


def teach(teacher, x):
    """Averaged logits of the teachers (as ts.MeanTeacher) and their pooled features side by side."""
    nets, w = (teacher.nets, teacher.w) if hasattr(teacher, "nets") else ([teacher], torch.ones(1, len(ts.TARGETS), device=x.device))
    e = [n.enc(pixel_values=x.to(n.head.weight.device, non_blocking=True)).pooler_output for n in nets]  # with two GPUs all of them start before the first one ends
    z = [n.head(v).float().clamp(-7.6, 7.6) for n, v in zip(nets, e)]
    return sum(k.to(x.device) * v.to(x.device) for k, v in zip(w, z)), torch.cat([v.float().to(x.device) for v in e], 1)


def lr_at(step, total, warm):
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if not k.startswith("feat_proj.")}


def work(index, a):
    t_start = time.time()
    hw = Plain() if a.plain else Tpu()
    master = hw.rank == 0

    def say(*v):
        if master:
            print(f"[{(time.time() - t_start) / 60:5.1f} min]", *v, flush=True)
    torch.manual_seed(1000 + hw.rank)
    torch.set_num_threads(2)
    rows = json.load(open(a.labels, encoding="utf-8"))
    sampler = Endless(rows, ts.sample_weights(rows, a.boost_ids, a.boost), a.phone_share, 77 + hw.rank)
    w = sampler.weights()
    say(f"{hw.world} chips, {len(rows)} rows, {int(sampler.phone.sum())} real phone regions = {float(w[sampler.phone].sum() / w.sum()):.0%} of the samples")
    ds = ts.DS(rows, True, zoom_p=a.zoom_p, online=True, online_crops=True, fast=True, clean_all=True, looks=a.looks)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None, pin_memory=hw.dev.type == "cuda")
    feed = Feed(dl, a.mix)
    dev = hw.dev
    teacher = ts.load_teachers(a.teacher, a.teacher_w, hw.tdev, dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    torch.manual_seed(7)  # the same new layers on every chip: only the gradients are averaged, never the weights
    net = ts.Net("mv4s", pretrained=a.init == "imagenet")
    feat = Features(net.head[0].in_features, 768 * len(a.teacher.split(","))) if a.feat > 0 else None
    torch.manual_seed(1000 + hw.rank)
    if a.init != "imagenet":
        say("init:", a.init, net.load_state_dict(torch.load(a.init, map_location="cpu"), strict=False))
    net = net.to(dev)
    if feat is not None:
        feat = feat.to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    pw, out_w = ts.loss_weights(a.pos_weight, 1.0, dev)
    bb = {id(p) for p in net.backbone.parameters()}
    base = [a.lr * a.backbone_lr_mult, a.lr]
    groups = []  # backbone and head, each split into weights and (batch norm, bias) without weight decay
    for lr, inside in zip(base, (True, False)):
        mine = [p for p in net.parameters() if (id(p) in bb) == inside]
        groups += [dict(params=[p for p in mine if p.dim() > 1], lr=lr, weight_decay=a.wd), dict(params=[p for p in mine if p.dim() <= 1], lr=lr, weight_decay=0.0)]
    if feat is not None:
        groups.append(dict(params=list(feat.proj.parameters()), lr=a.lr, weight_decay=a.wd))
    opt = torch.optim.AdamW(groups)
    peak = [g["lr"] for g in groups]
    pairs = list(zip(ema.parameters(), net.parameters()))
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=not a.plain)
    amp_t = dict(device_type=dev.type, dtype=torch.float16, enabled=True) if dev.type == "cuda" else amp  # a GPU: the teachers in half precision, the student in full
    total, saves, scorers, log = a.steps or 10 ** 9, [], [], []
    t_cal, t_mark, run, late, waited = None, time.time(), torch.zeros(3, device=dev), 0, [0.0]
    net.train()

    def save(name, step):
        """EMA weights with the batch-norm statistics averaged over the chips; scored by a CPU process next to the training."""
        hw.average([b for b in net.buffers() if b.dtype.is_floating_point and b.dim()])
        hw.sync()
        if not master:
            return
        sd, names = cpu_state(net), {k for k, _ in ema.named_parameters()}
        sd.update({k: v for k, v in cpu_state(ema).items() if k in names})
        path = os.path.join(a.out, name)
        torch.save(sd, path)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TPU_", "XLA_", "PJRT_"))}
        scorers.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--score", path, "--test-json", a.test_json, "--step", str(step), "--held", a.held], env=env))

    for step, (x, y, hard, xt, wh, partner, lam) in enumerate(timed(hw.loader(feed), waited)):
        f = lr_at(step, total, a.warm)
        for g, b in zip(opt.param_groups, peak):
            g["lr"] = b * f
        with torch.no_grad():
            x, xt = views(x, xt, wh, partner, lam)
            with torch.autocast(**amp_t):
                z, seen = (teacher((xt - 0.5) / 0.5), None) if feat is None else teach(teacher, (xt - 0.5) / 0.5)
                p = torch.sigmoid(z.float().to(dev))
            y = torch.where(hard > 0.5, y, p)
        with torch.autocast(**amp):
            z, h = net(x, logits=True, return_feat=True)
        l_out = ts.distill_loss(z.float(), y, (hard > 0.5).float(), pw, out_w, a.distill_temp)
        l_feat = torch.zeros((), device=dev) if feat is None else feat(h, seen)
        loss = l_out + a.feat * l_feat
        opt.zero_grad()
        loss.backward()
        hw.step(opt)
        with torch.no_grad():
            for e, q in pairs:
                e.mul_(a.ema).add_(q, alpha=1 - a.ema)
            # the loss of a perfect copy of the teachers: what is above it is the student's distance from them
            floor = ts.distill_loss(torch.logit(y.clamp(1e-5, 1 - 1e-5)), y, (hard > 0.5).float(), pw, out_w, a.distill_temp)
            run = run + torch.stack([l_out.detach(), floor, l_feat.detach()])
        done = step + 1
        if done == a.warm // 4 and not a.steps:  # compiled long ago: measure the speed from here to a.warm
            hw.sync()
            t_cal = time.time()
        if done == a.warm and not a.steps:
            hw.sync()
            per_step = (time.time() - t_cal) / (a.warm - a.warm // 4)
            total = done + int(hw.least((a.minutes * 60 - (time.time() - t_start)) / per_step))
            say(f"{1000 * per_step:.0f} ms a step = {a.bs * hw.world / per_step:.0f} views per s; {total} steps = {total * a.bs * hw.world / 1e6:.1f}M views fit in {a.minutes} min")
            if total < a.min_steps:
                raise SystemExit(f"fewer than {a.min_steps} steps fit: too slow, stopping to save the quota")
        if total < 10 ** 9:
            if not saves:
                saves = [round(total * k / a.saves) for k in range(1, a.saves + 1)]
            if done >= total * (1 - a.mix_off):
                feed.share = 0.0
        if done % a.log_every == 0 or done == total:
            hw.sync()
            n_run = done % a.log_every or a.log_every
            mean, low, mean_feat = (run / n_run).tolist()
            line = dict(step=done, loss=round(mean, 4), gap=round(mean - low, 4), feat=round(mean_feat, 4), lr=round(base[1] * f, 6), ms=round(1000 * (time.time() - t_mark) / n_run, 1),
                        wait=round(1000 * waited[0] / n_run, 1),
                        minutes=round((time.time() - t_start) / 60, 1), mix=feed.share, compiled=hw.compiled())
            if done in saves or len(log) < 2:
                line["drift"] = hw.drift(net)
            run, t_mark, waited[0] = torch.zeros(3, device=dev), time.time(), 0.0
            log.append(line)
            say(json.dumps(line))
            late = -hw.least(-int(time.time() - t_start > (a.minutes + a.grace) * 60))  # the chips must stop at the same step
        if done in saves:
            save("last_ema.pt" if done == total else f"ema_{done}.pt", done)
        if done >= total:
            break
        if late:
            say("time limit reached before the end of the schedule")
            save("cut_ema.pt", done)
            break
    if master:
        for s in scorers:
            s.wait(900)
        with open(os.path.join(a.out, "log.tmp"), "w") as f:
            json.dump(dict(args=vars(a), log=log, total=total), f, indent=1)
        os.replace(os.path.join(a.out, "log.tmp"), os.path.join(a.out, "log.json"))
        say("done")
    if not a.plain:
        # The endless image workers and the loader threads would keep the process alive, so it leaves the hard way. The first process that does
        # makes the pool stop all the others: nobody leaves before the master wrote log.json, which marks success (not the exit code).
        t = time.time()
        while not os.path.exists(os.path.join(a.out, "log.json")) and time.time() - t < 1200:
            time.sleep(1)
        time.sleep(3)
        sys.stdout.flush()
        os._exit(0)


def logits_of(nets, rows, dev):
    """Logits of several teachers on the clean images of the rows: [teachers, rows, outputs]."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    def load(r):
        return ts.to_tensor(Image.open(r["path"]).convert("RGB").resize((224, 224), Image.BICUBIC))
    out = []
    with torch.inference_mode(), ThreadPoolExecutor(8) as ex, torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
        for k in range(0, len(rows), 64):
            x = (torch.stack(list(ex.map(load, rows[k:k + 64]))).to(dev) - 0.5) / 0.5
            out.append(torch.stack([n(x).float().clamp(-7.6, 7.6).cpu() for n in nets]))
    return torch.cat(out, 1)


def kl(z, p):
    """Distance of the logits z from the probabilities p, 1/1000 nat; mean over the six main outputs."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    p = p.clamp(1e-6, 1 - 1e-6)
    v = 1000 * (bce(z, p, reduction="none") - bce(torch.logit(p), p, reduction="none"))
    return float(v[:, :6].mean())


def fit_scale(z, p, steps=30):
    """a, b for every output, so that sigmoid(a z + b) is close to p (Newton steps, held a little near 1 and 0)."""
    a, b = torch.ones(z.shape[1], dtype=torch.float64), torch.zeros(z.shape[1], dtype=torch.float64)
    z, p, ridge = z.double(), p.double(), 1e-3 * len(z)
    for _ in range(steps):
        q = torch.sigmoid(a * z + b)
        w = (q * (1 - q)).clamp(min=1e-6)
        ga, gb = ((q - p) * z).sum(0) + ridge * (a - 1), (q - p).sum(0) + ridge * b
        haa, hbb, hab = (w * z * z).sum(0) + ridge, w.sum(0) + ridge, (w * z).sum(0)
        det = haa * hbb - hab * hab
        a, b = a - (hbb * ga - hab * gb) / det, b - (haa * gb - hab * ga) / det
    return a.float(), b.float()


def teach_held(a):
    """Once before the trainings. 1. What the averaged teachers say about the rows of --held (phone regions of searches that no training sees).
    2. --brew "0+1+3,2+4": teachers fine-tuned from the same weights become one network, the average of their WEIGHTS: as good as the average of their outputs, for
    the price of one (ml/RESULTS.md, 24 Dec). Its last layer is scaled to the average of all the teachers on the rows of --calib. Written to --out/soup<k>.pt."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count())
    t0, rows, paths = time.time(), json.load(open(a.held, encoding="utf-8")), a.teacher.split(",")
    w = torch.tensor([[float(v) for v in t.split(":")] for t in a.teacher_w.split(",")] if a.teacher_w else [[1.0, 1.0]] * len(paths))
    w = torch.stack([w[:, 1] if t in ("t_casual", "t_reveal") else w[:, 0] for t in ts.TARGETS], 1)
    w = (w / w.sum(0))[:, None]
    nets = [ts.load_teacher(q).to(dev) for q in paths]
    z = logits_of(nets, rows, dev)
    mean = (w * z).sum(0)
    for r, v in zip(rows, mean.tolist()):
        r["teach"] = [round(x, 4) for x in v]
    json.dump(rows, open(a.held, "w", encoding="utf-8"))
    print(f"{len(rows)} held-out phone regions scored by the teachers, {time.time() - t0:.0f} s; distance of every teacher from their average:", [round(kl(v, torch.sigmoid(mean)), 1) for v in z], flush=True)
    if not a.brew:
        return
    calib = json.load(open(a.calib, encoding="utf-8"))
    target, seen = torch.sigmoid((w * logits_of(nets, calib, dev)).sum(0)), []
    for k, group in enumerate(a.brew.split(",")):
        sds = [nets[int(i)].state_dict() for i in group.split("+")]
        soup = ts.load_teacher(paths[int(group.split("+")[0])]).to(dev)
        soup.load_state_dict({n: sum(sd[n].float() for sd in sds) / len(sds) if v.is_floating_point() else v for n, v in sds[0].items()})
        raw = kl(logits_of([soup], rows, dev)[0], torch.sigmoid(mean))
        sa, sb = fit_scale(logits_of([soup], calib, dev)[0], target)
        with torch.no_grad():
            soup.head.weight.mul_(sa.to(dev)[:, None])
            soup.head.bias.mul_(sa.to(dev)).add_(sb.to(dev))
        seen.append(logits_of([soup], rows, dev)[0])
        torch.save({n: v.cpu() for n, v in soup.state_dict().items()}, os.path.join(a.out, f"soup{k + 1}.pt"))
        print(f"soup{k + 1} = {[os.path.basename(os.path.dirname(paths[int(i)])) for i in group.split('+')]}: distance {raw:.1f}, scaled {kl(seen[-1], torch.sigmoid(mean)):.1f}; scale {[round(v, 2) for v in sa[:6].tolist()]}", flush=True)
    far = kl(sum(seen) / len(seen), torch.sigmoid(mean))
    print(f"average of the {len(seen)} networks: distance {far:.1f}, {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(distance=far), open(os.path.join(a.out, "soup.json"), "w"))


def held_distance(net, rows):
    """Distance from the teachers on phone regions the training never saw, as ml/teacher_distance.py: KL, 1/1000 nat, mean over the six main outputs."""
    from PIL import Image
    with torch.inference_mode():
        z = torch.cat([net(torch.stack([ts.to_tensor(ts.letterbox(Image.open(r["path"]).convert("RGB"))) for r in rows[k:k + 64]]), logits=True) for k in range(0, len(rows), 64)])
    return kl(z.float(), torch.sigmoid(torch.tensor([r["teach"] for r in rows])))


def score(a):
    """CPU process: the dev and test lines of train_student.py for one checkpoint, and its distance from the teachers on --held. Written next to the checkpoint too."""
    ts.DEV = "cpu"
    torch.set_num_threads(8)
    rows = json.load(open(a.test_json, encoding="utf-8"))
    net = ts.load_net(a.score)
    line = dict(ckpt=os.path.basename(a.score), step=a.step)
    for part in ("dev", "test"):
        part_rows = ts._in_part(list(rows), part)
        res, p = ts.evaluate(net, part_rows)
        s, rule = ts.pick_score(res, p, part_rows)
        line[part] = dict(score=round(s, 4), l2_rule=round(float(rule), 4), **{k: round(float(res[k]), 4) for k in ("t_woman", "t_reveal", "t_nude", "t_casual") if k in res})
    if a.held:
        line["held"] = round(held_distance(net.eval(), json.load(open(a.held, encoding="utf-8"))), 2)
    json.dump(line, open(a.score + ".json", "w"))
    print(json.dumps(line), flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="rows as in train_student.py")
    ap.add_argument("--test-json")
    ap.add_argument("--teacher", help="a.pt,b.pt")
    ap.add_argument("--teacher-w", default="", help="weight:weight of level 3 for each teacher, e.g. 1:1,1:2")
    ap.add_argument("--init", default="imagenet", help="checkpoint to start from, or `imagenet` (timm's MobileNetV4 weights)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--bs", type=int, default=128, help="views per chip and step")
    ap.add_argument("--workers", type=int, default=20, help="image workers per chip")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--warm", type=int, default=800, help="steps of LR warm-up; the speed is measured in their last three quarters")
    ap.add_argument("--minutes", type=float, default=60, help="time budget of the training, from the start of the process")
    ap.add_argument("--grace", type=float, default=10, help="stop at the latest this many minutes after the budget")
    ap.add_argument("--steps", type=int, default=0, help="fixed length instead of a time budget")
    ap.add_argument("--min-steps", type=int, default=3000)
    ap.add_argument("--saves", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--mix", type=float, default=0.5, help="share of the samples that are blended in pairs")
    ap.add_argument("--mix-off", type=float, default=0.12, help="no blending in this last part of the steps")
    ap.add_argument("--phone-share", type=float, default=0.0, help="share of real phone regions among the samples (0 = by the weights)")
    ap.add_argument("--feat", type=float, default=0.0, help="weight of the loss on the teachers' pooled features (0 = off)")
    ap.add_argument("--looks", type=float, default=0.0, help="share of the public photos that are put into an imitated phone screen, ml/phone_look.py (0 = the old grey frames)")
    ap.add_argument("--zoom-p", type=float, default=0.15)
    ap.add_argument("--pos-weight", default="1,1.5,3,2,4,3")
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--boost-ids", default="")
    ap.add_argument("--boost", type=float, default=3.0)
    ap.add_argument("--plain", action="store_true", help="one ordinary device instead of the TPU (a GPU, or the checks on the PC)")
    ap.add_argument("--score", default="", help="score this checkpoint on the CPU and exit")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--held", default="", help="rows that are not in --labels, for the distance from the teachers after every save")
    ap.add_argument("--teach-held", action="store_true", help="let the teachers score the rows of --held and exit")
    ap.add_argument("--brew", default="", help="with --teach-held: which teachers (0, 1, ...) are averaged into one network, e.g. 0+1+3,2+4")
    ap.add_argument("--calib", default="", help="with --brew: rows for the scale of the averaged networks' outputs")
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    if args.teach_held:
        teach_held(args)
    elif args.score:
        score(args)
    else:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(os.path.join(args.out, "log.json")):
            os.remove(os.path.join(args.out, "log.json"))
        if args.plain:
            work(0, args)
        else:
            import torch_xla.distributed.xla_multiprocessing as xmp
            xmp.spawn(work, args=(args,))
