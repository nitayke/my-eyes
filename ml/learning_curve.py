"""Do more VARIED phone regions help the student on searches it never saw? PC only, ~1.5 h (2 seeds x 3 sizes).

Fine-tunes f19 on nested groups of pack_r2 searches (f19 never trained on pack_r2) with the SAME number of steps for every size, so
only variety changes. Held out: a quarter of the searches. Metric: share of "sure modest" women (ft8 strong < 0.15) at or above the
threshold that keeps 90% of "sure strong" (ft8 strong >= 0.6). Falling with size = collect more; flat = change the recipe instead.
"""
import json, os, random, sys, time, zlib
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from train_student import load_net

torch.set_num_threads(5)
K = ["woman", "casual", "reveal", "manpart", "nude", "strong"]
STEPS, BS, INIT = 400, 24, "ml/out/f19_kaggle/out/best_ema.pt"
search = lambda r: os.path.basename(r["path"]).rsplit("_", 2)[0]
im = lambda r: torch.from_numpy(np.asarray(Image.open(r["path"]).convert("RGB").resize((320, 320), Image.BILINEAR)).copy()).permute(2, 0, 1)
X = lambda v: torch.stack([im(r) for r in v]).float() / 255
Y = lambda v: torch.tensor([[r["soft_t_" + k] for k in K] for r in v])
R = [r for r in json.load(open("ml/data/phone_train/pack_r2.json", encoding="utf-8")) if all(r.get("soft_t_" + k) is not None for k in K)]
names = sorted({search(r) for r in R}, key=lambda s: zlib.crc32(s.encode()))
held = set(names[:len(names) // 4])
te = [r for r in R if search(r) in held and r["soft_t_woman"] >= .5]
cl = [r for r in te if r["soft_t_strong"] < .15]; st = [r for r in te if r["soft_t_strong"] >= .6]
print("held-out searches", len(held), "clear", len(cl), "strong", len(st), flush=True)


def scores(net, v):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X(v[i:i + 32]))[:, 5] for i in range(0, len(v), 32)]).numpy()


def report(net, tag, t0):
    c, s = scores(net, cl), scores(net, st); rng = np.random.default_rng(0)
    f = lambda c, s: (c >= np.quantile(s, .10)).mean()
    b = [f(rng.choice(c, len(c)), rng.choice(s, len(s))) for _ in range(1000)]
    print(f"{tag}: clear covered at 90% strong recall {f(c, s):.1%} [{np.percentile(b, 2.5):.1%}-{np.percentile(b, 97.5):.1%}]  {time.time() - t0:.0f}s", flush=True)


report(load_net(INIT), "f19 before", time.time())
for seed in (0, 1):
    pool = names[len(held):]; random.Random(seed).shuffle(pool)
    for frac in (1 / 8, 3 / 8, 1.0):
        use = set(pool[:max(1, round(len(pool) * frac))]); tr = [r for r in R if search(r) in use]
        torch.manual_seed(seed); rnd = random.Random(seed); t0 = time.time(); net = load_net(INIT)
        bb = [p for k, p in net.named_parameters() if k.startswith("backbone")]; hd = [p for k, p in net.named_parameters() if not k.startswith("backbone")]
        o = torch.optim.AdamW([dict(params=bb, lr=1e-4), dict(params=hd, lr=1e-3)], weight_decay=.02)
        sch = torch.optim.lr_scheduler.OneCycleLR(o, [1e-4, 1e-3], total_steps=STEPS, pct_start=.15); q = []
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.eval()
        for _ in range(STEPS):
            while len(q) < BS: q += rnd.sample(tr, len(tr))
            v, q = q[:BS], q[BS:]; x = X(v)
            if rnd.random() < .5: x = x.flip(3)
            l = F.binary_cross_entropy_with_logits(net(x, logits=True)[:, :6], Y(v)); o.zero_grad(); l.backward(); o.step(); sch.step()
        report(net, f"seed {seed} searches {len(use)} regions {len(tr)}", t0)
