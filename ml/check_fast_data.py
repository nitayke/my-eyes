"""Self-check of train_student.py --fast-data on the PC (~40 s, CPU): it must give the same training views as the old path.

1. The batched colour operations against torchvision's PIL ones, same factors and same order.
2. Whole samples from both paths with the same random crops: photo, teacher view, labels, masks.
3. Worker time per view, old and fast.
4. Two training steps of main() with a tiny stand-in teacher (the real one needs ~1 GB of RAM).
5. Image mixing (--mix): same partner and weight in the student's and the teacher's view, everything else untouched, labels only from the teacher.
6. Several teachers (--teacher a,b --teacher-w 1:1,1:2): the weighted mean of the logits; and the loop with --mix, clean last epoch.
7.-8. train_tpu.py on an ordinary device: its blend against the reference, trusted labels on clean views only, a few steps, a checkpoint that loads.

    ml/.venv/Scripts/python ml/check_fast_data.py
"""
import json
import os
import random
import sys
import tempfile
import types
import time

os.environ["OUTPUTS"] = "zones"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

import train_student as ts  # noqa: E402

torch.set_num_threads(2)
allrows = json.load(open("ml/data/phone_train/pack_r2.json", encoding="utf-8"))
rows = [r for r in random.Random(3).sample(allrows, 60) if os.path.exists(r["path"])][:48]
for i, r in enumerate(rows):  # some rows with trusted labels, as in the real label file
    if i % 4 == 0:
        r.update(trusted=True, t_nude=0, t_strong=0)

# 1. colour operations
rng = random.Random(0)
worst = 0.0
for r in rows[:16]:
    im = Image.open(r["path"]).convert("RGB")
    im.thumbnail((320, 320))
    fac = [rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.3), rng.uniform(-0.03, 0.03)]
    order = rng.sample(range(4), 4)
    ref = im
    for op in order:
        ref = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)[op](ref, fac[op])
    canvas = ts.to_u8(ts.letterbox(im))[None].float() / 255
    mask = torch.zeros(1, 1, 320, 320)
    mask[..., :im.height, :im.width] = 1
    got = ts.color_ops(canvas, torch.tensor([fac]), order, mask)[0]
    d = (got * 255 - ts.to_u8(ts.letterbox(ref)).float()).abs()
    worst = max(worst, float(d.mean()))
    assert float(got[:, im.height:].abs().sum() + got[:, :, im.width:].abs().sum()) == 0, "padding must stay black"
print(f"1. colour operations: worst mean difference {worst:.2f} of 255")
assert worst < 2.0

# 2. whole samples, jitter off, same random numbers in both paths
real, jit = random.Random, ts.JITTER
ts.JITTER = (0, 0, 0, 0)
seed = [0]
ts.random.Random = lambda *a: real(seed[0])
old, fast = (ts.DS(rows, True, online=True, online_crops=True, fast=f) for f in (False, True))
nt, dx, dt = 0, 0.0, 0.0
for i in range(len(rows)):
    seed[0] = i
    a, b = old[i], fast[i]
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]) and torch.equal(a[4], b[4]), "labels differ"
    dx = max(dx, float((a[0] * 255 - b[0]).abs().max()))
    w, h = b[5].tolist()
    assert float(b[0][:, h:].float().sum() + b[0][:, :, w:].float().sum()) == 0, (i, w, h)
    if float(a[4]) % 2 > 0.5:
        nt += 1
        dt = max(dt, float((a[3] - (b[3].float() / 255 - 0.5) / 0.5).abs().max()))
ts.random.Random, ts.JITTER = real, jit
print(f"2. samples: {len(rows)} equal labels and masks, {nt} teacher views; largest pixel difference {dx:.3f} of 255, teacher {dt:.6f}")
assert dx < 0.51 and dt < 1e-5 and 0 < nt < len(rows)

# 2b. targets: the fast path against the old loop's rule, and batches arrive in order
torch.manual_seed(0)
B = [fast[i] for i in range(16)]
y, hard, xt, use_t = (torch.stack([b[j] for b in B]) for j in (1, 2, 3, 4))
use_t[3] += 2 if use_t[3] < 2 else 0
tea = lambda v: torch.stack([v.mean((1, 2, 3)) * k for k in range(1, 16)], 1)  # noqa: E731
got, pure = ts.teacher_targets(tea, "cpu", xt, y, hard, use_t)
u = torch.remainder(use_t, 2.0) > 0.5
want = y.clone()
want[u] = torch.sigmoid(tea((xt[u].float() / 255 - 0.5) / 0.5))
want = torch.where((hard > 0.5) | ~u[:, None], y, want)
assert torch.allclose(got, want) and torch.equal(pure, use_t > 1.5) and bool(pure[3]) and 0 < int(u.sum()) < 16
assert list(ts.Ahead(range(20), lambda v: v * 2)) == [2 * v for v in range(20)]
for v in ts.Ahead(range(10 ** 6), lambda v: v):  # leaving early must not hang
    if v == 5:
        break
try:
    list(ts.Ahead(range(3), lambda v: 1 // (v - 1)))
    raise SystemExit("an error in the thread was swallowed")
except ZeroDivisionError:
    pass
print("2b. targets and hand-over match")

# 3. worker time
ms = {}
for name, f in (("old", False), ("fast", True), ("old again", False)):
    ds = ts.DS(rows, True, online=True, online_crops=True, fast=f)
    t = time.perf_counter()
    for i in range(len(rows)):
        ds[i]
    ms[name] = round(1000 * (time.perf_counter() - t) / len(rows), 1)
print("3. worker ms per view:", ms)

# 4. two steps of the real loop
class Stub(torch.nn.Module):
    def forward(self, x):
        assert x.shape[1:] == (3, 224, 224) and x.dtype == torch.float32 and x.abs().max() <= 1.001
        return x.mean((2, 3)).repeat(1, 5)


ts.load_teacher = lambda c: Stub()
with tempfile.TemporaryDirectory() as tmp:
    json.dump(rows, open(f"{tmp}/l.json", "w"))
    json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2)
               for p in ("dev", "test") for i, r in enumerate(rows[:4])], open(f"{tmp}/t.json", "w"))
    ts._in_part = lambda v, p: [r for r in v if r["part"] == p]
    sys.argv = ["x", "--arch", "mv4s", "--epochs", "1", "--bs", "8", "--workers", "0", "--max-steps", "2", "--teacher", "stub",
                "--online-crops-only", "--fast-data", "--labels", f"{tmp}/l.json", "--test-json", f"{tmp}/t.json", "--out", tmp,
                "--backbone-lr-mult", "0.1", "--soft-weight", "1.0"]
    ts.main()
print("4. training loop ran")

# 5. image mixing on real training views
mix = ts.DS(rows, True, online=True, online_crops=True, fast=True, clean_all=True)
torch.manual_seed(5)
B = [mix[i] for i in range(len(rows))]
x, y, hard, xt, use_t, wh = (torch.stack([b[j] for b in B]) for j in range(6))
assert all(float(v.float().sum()) > 0 for v in xt), "every view must carry its teacher view"
x0, xt0 = x.float() / 255, xt.float() / 255
a, b = x0.clone(), xt0.clone()
m = ts.blend(a, b, wh, 0.5)
assert torch.equal(a[~m], x0[~m]) and torch.equal(b[~m], xt0[~m]) and 0 < int(m.sum()) < len(rows)
worst, lam, shape = 0.0, [], []
for i in torch.where(m)[0].tolist():
    best = (9.0, 0, 0.0)
    for j in torch.where(m)[0].tolist():  # the partner and the weight that explain the teacher's view
        d = xt0[i] - xt0[j]
        if j != i and float((d ** 2).sum()) > 0:
            w = float((d * (b[i] - xt0[j])).sum() / (d ** 2).sum())
            best = min(best, (float((w * xt0[i] + (1 - w) * xt0[j] - b[i]).abs().max()), j, w))
    _, j, w = best
    worst = max(worst, best[0], float((w * x0[i] + (1 - w) * x0[j] - a[i]).abs().max()))
    lam.append(w)
    shape.append(abs(np.log(float(wh[i, 0] / wh[i, 1]) / float(wh[j, 0] / wh[j, 1]))))
print(f"5. blended {int(m.sum())} of {len(rows)}, weights {min(lam):.2f}-{max(lam):.2f}, largest error {worst:.1e}, shape difference (log) median {np.median(shape):.2f}")
assert worst < 1e-3 and min(lam) > 0.499 and max(lam) < 1.001


# 6. several teachers, and the loop with mixing: count what the teacher is asked in every epoch
class Two(torch.nn.Module):
    asked = []

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        Two.asked.append(len(x))
        return x.mean((2, 3)).repeat(1, 5) * self.k


ts.load_teacher = lambda c: Two(float(c))
v = torch.rand(4, 3, 224, 224)
got = ts.load_teachers("2,-3", "1:1,1:2", "cpu", "cpu")(v)
lo, hi = Two(2.0)(v), Two(-3.0)(v)
w = torch.tensor([2 / 3 if t in ("t_casual", "t_reveal") else 1 / 2 for t in ts.TARGETS])
assert torch.allclose(got, (1 - w) * lo + w * hi, atol=1e-6)
Two.asked.clear()
with tempfile.TemporaryDirectory() as tmp:
    json.dump(rows, open(f"{tmp}/l.json", "w"))
    json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2)
               for p in ("dev", "test") for i, r in enumerate(rows[:4])], open(f"{tmp}/t.json", "w"))
    sys.argv = ["x", "--arch", "mv4s", "--epochs", "3", "--bs", "16", "--workers", "0", "--max-per-epoch", "48", "--teacher", "2,-3", "--teacher-w", "1:1,1:2",
                "--online-crops-only", "--fast-data", "--mix", "1.0", "--mix-off", "1", "--labels", f"{tmp}/l.json", "--test-json", f"{tmp}/t.json", "--out", tmp,
                "--backbone-lr-mult", "0.1", "--soft-weight", "1.0", "--eval-every", "3"]
    ts.main()
n = np.array(Two.asked).reshape(3, 3, 2)[:, :, 0].sum(1)  # 3 epochs x 3 batches x 2 teachers
print("6. teacher average matches; views the teacher labeled per epoch (of 48, everything blended in the first two):", n.tolist())
assert n[0] == n[1] == 48 and n[2] < 48
Two.asked.clear()
with tempfile.TemporaryDirectory() as tmp:
    json.dump(rows, open(f"{tmp}/l.json", "w"))
    json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2)
               for p in ("dev", "test") for i, r in enumerate(rows[:4])], open(f"{tmp}/t.json", "w"))
    sys.argv = ["x", "--arch", "mv4s", "--epochs", "1", "--bs", "16", "--workers", "0", "--max-per-epoch", "48", "--teacher", "2,-3", "--teacher-w", "1:1,1:2",
                "--online-crops-only", "--fast-data", "--teacher-all", "--labels", f"{tmp}/l.json", "--test-json", f"{tmp}/t.json", "--out", tmp,
                "--backbone-lr-mult", "0.1", "--soft-weight", "1.0"]
    ts.main()
assert Two.asked == [16] * 6, "--teacher-all: the teacher must score every view"

# 7. the TPU trainer, with an ordinary device in place of the chips
import train_tpu as tt  # noqa: E402

torch.manual_seed(7)
dl = torch.utils.data.DataLoader(mix, batch_size=24)
raw = list(dl)
for (x0, y0, hard0, xt0, _, wh0), (x, y, hard, xt, wh, partner, lam) in zip(raw, tt.Feed([[v.clone() for v in b] for b in raw], 0.6)):
    m = lam < 1
    assert torch.equal(partner[~m], torch.arange(24)[~m]) and torch.equal(partner[partner], torch.arange(24)) and 0 < int(m.sum()) < 24
    assert float(hard[m].abs().sum()) == 0 and torch.equal(hard[~m], hard0[~m]) and float(lam.min()) >= 0.5
    jit, ts.JITTER = ts.JITTER, (0, 0, 0, 0)
    a, b = tt.views(x, xt, wh, partner, lam)
    ts.JITTER = jit
    ref = torch.stack([lam[k] * x0[k] / 255 + (1 - lam[k]) * x0[partner[k]] / 255 for k in range(24)])
    reft = torch.stack([lam[k] * xt0[k] / 255 + (1 - lam[k]) * xt0[partner[k]] / 255 for k in range(24)])
    assert float((a - ref).abs().max()) < 2e-2 and float((b - reft).abs().max()) < 1e-6, (float((a - ref).abs().max()), float((b - reft).abs().max()))
big = [dict(path=f"ml/data/{'phone_train' if i < 100 else 'oi'}/{i}.jpg") for i in range(2000)]
it = iter(tt.Endless(big, np.ones(2000), 0.3, 1))
got = np.mean([next(it) < 100 for _ in range(20000)])
with tempfile.TemporaryDirectory() as tmp:
    json.dump(rows, open(f"{tmp}/l.json", "w"))
    json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2)
               for p in ("dev", "test") for i, r in enumerate(rows[:4])], open(f"{tmp}/t.json", "w"))
    Two.asked.clear()
    torch.save(ts.Net("mv4s", pretrained=False).state_dict(), f"{tmp}/i.pt")
    a = tt.parser().parse_args(["--plain", "--labels", f"{tmp}/l.json", "--test-json", f"{tmp}/t.json", "--teacher", "2,-3", "--teacher-w", "1:1,1:2", "--out", tmp,
                                "--init", f"{tmp}/i.pt", "--bs", "16", "--workers", "0", "--steps", "6", "--warm", "2", "--saves", "2", "--log-every", "3", "--mix-off", "0.34"])
    tt.work(0, a)
    log = json.load(open(f"{tmp}/log.json"))
    net = ts.load_net(f"{tmp}/last_ema.pt")
    assert sorted(f for f in os.listdir(tmp) if f.endswith(".pt")) == ["ema_3.pt", "i.pt", "last_ema.pt"] and Two.asked == [16] * 12
    assert log["log"][-1]["step"] == 6 and log["log"][-1]["mix"] == 0.0 and all(np.isfinite(v["loss"]) for v in log["log"])
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())

class Eye(torch.nn.Module):  # a teacher with an encoder: --feat
    def __init__(self, k):
        super().__init__()
        self.k, self.head = k, torch.nn.Linear(768, len(ts.TARGETS))

    def enc(self, pixel_values):
        return types.SimpleNamespace(pooler_output=torch.nn.functional.adaptive_avg_pool2d(pixel_values, 16).flatten(1) * self.k)

    def forward(self, x):
        return self.head(self.enc(x).pooler_output)


ts.load_teacher = lambda c: Eye(float(c))
two = ts.load_teachers("2,-3", "1:1,1:2", "cpu", "cpu")
z, e = tt.teach(two, v)
assert torch.allclose(z, two(v), atol=1e-6) and e.shape == (4, 1536)
f = tt.Features(1920, 1536, momentum=0.5)
for _ in range(30):
    f(torch.zeros(4, 1920), e)
assert torch.allclose(f.mu, e.mean(0), atol=1e-4) and torch.allclose(f.var, e.var(0, unbiased=False), atol=1e-4)
with tempfile.TemporaryDirectory() as tmp:
    json.dump(rows, open(f"{tmp}/l.json", "w"))
    json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2)
               for p in ("dev", "test") for i, r in enumerate(rows[:4])], open(f"{tmp}/t.json", "w"))
    torch.save(ts.Net("mv4s", pretrained=False).state_dict(), f"{tmp}/i.pt")
    tt.work(0, tt.parser().parse_args(["--plain", "--labels", f"{tmp}/l.json", "--test-json", f"{tmp}/t.json", "--teacher", "2,-3", "--teacher-w", "1:1,1:2", "--out", tmp,
                                       "--init", f"{tmp}/i.pt", "--bs", "16", "--workers", "0", "--steps", "3", "--warm", "1", "--saves", "1", "--log-every", "3", "--feat", "1"]))
    log = json.load(open(f"{tmp}/log.json"))["log"]
    assert log[-1]["feat"] > 0 and set(torch.load(f"{tmp}/last_ema.pt")) == set(torch.load(f"{tmp}/i.pt"))
print("8. --feat: same averaged answer, running statistics converge, 3 steps ran, nothing extra is saved")
lr = [tt.lr_at(k, 1000, 100) for k in range(1000)]
assert abs(lr[0] - 0.01) < 1e-9 and max(lr) == 1.0 and lr[-1] < 1e-5
print(f"7. TPU trainer: blends match, phone share asked 0.30, got {got:.3f}, 6 steps ran, checkpoint loads")
assert abs(got - 0.3) < 0.02
