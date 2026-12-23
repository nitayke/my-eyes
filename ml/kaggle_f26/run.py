"""Kaggle T4 job: student f26 = f24 (f19's recipe, teachers ft8 + ft10 averaged) with one change: image mixing (mixup) with the teachers
online on the mixed picture. Why: the student fits phone regions but memorizes them (ml/fit_gap.py), its gap to the teacher is generalization. A blend of two
images is never seen twice and gets its own teacher label, so there is nothing to memorize ("a good teacher is patient and consistent", Beyer et al. 2022;
MobileNetV4 was distilled the same way). Never tried here before.
How: half of the samples of a batch are blended in pairs, weight 0.5-1.0; pairs have a similar shape, so both photos lie on each other in the student's
letterboxed view and in the teachers' 224 px view alike. A blended sample takes all its labels from the teachers. The last epoch is not blended.
Also new against f24, without a measurable effect expected: the 358 regions that may show a minor are out (`drop` in ft10_extra.json).
Same data assembly, watchdog and `-t` backstop as f24. Inputs: the datasets of f21 for the images, `nitayke/modesty-ft10-inputs`, kernels ft8 and ft10.
"""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

# ---- run config (edited per push; one change per run) ----
CONFIG = dict(
    run_name="f26_mv4s_f19init_ft8x10_mix_8ep",
    epochs=8,
    stop_epoch=0,          # >0 = smoke test: stop after this many epochs (schedule still defined for `epochs`)
    wall_min=120,          # watchdog: stop training after this many minutes of kernel time
    first_epoch_min=35,    # watchdog: no "epoch" line by then -> startup is stuck, stop
    use_ta=False,          # user 19 Dec: no f11_ema Teacher Assistant
    pack_w=1.0,            # None = the pack's own sample_w (2.0); a number overrides it for every pack row
    lr=0.001,              # warm start, as f19
    # name, weight in the average of the logits, weight for t_casual and t_reveal (ft8 learned the old level 3)
    teachers=[("ft8", 1, 1), ("ft10", 1, 2)],
    mix=0.5,               # share of the samples that are blended (0 = f24), and the last epochs without blending
    mix_off=1,
    init="f19_best_ema.pt",
    phone_epochs=2,        # f24p: 0 = skip the phone stage
    phone_samples=24000,   # samples per epoch of the phone stage
    phone_share=0.6,       # share of real phone regions among them
)
T_START = time.time()


def log(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f} min]", *a, flush=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"missing input file: {name}")
    return hits[0]


def find_dir_of(name):
    return os.path.dirname(find(name))


try:
    import timm  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)

log("config:", json.dumps(CONFIG))
inp = find_dir_of("f16_pack.shard")  # modesty-f16-inputs (other datasets also hold a train_student.py)
app = "/kaggle/working/app"
os.makedirs(app, exist_ok=True)
for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "locked_test.py"):
    shutil.copy(os.path.join(inp, f), app)

# image mixing needs the teachers' view of every sample; the copy of train_student.py gives it only for cropped ones
code = open(f"{app}/train_student.py", encoding="utf-8").read()
for a, b in (("        im = im.transpose(Image.FLIP_LEFT_RIGHT)\n    # Avoid cropping", "        im = im.transpose(Image.FLIP_LEFT_RIGHT)\n    if info is not None:\n"
              "        info[\"clean\"] = im\n    # Avoid cropping"),
             ("return x, y, hard, torch.zeros(3, 224, 224), torch.tensor(pure)",
              "return x, y, hard, (to_tensor(info[\"clean\"].resize((224, 224), Image.BICUBIC)) - 0.5) / 0.5, torch.tensor(pure)")):
    if code.count(a) != 1:
        raise SystemExit("train_student.py is not the version this patch was written for")
    code = code.replace(a, b)
open(f"{app}/train_student.py", "w", encoding="utf-8").write(code)

root, oi_tmp = "/tmp/root", "/kaggle/tmp"
os.makedirs(root, exist_ok=True)
os.makedirs(oi_tmp, exist_ok=True)

# 1. modesty-train-bin shards
tb = find_dir_of("test_public.json")
for s in sorted(glob.glob(f"{tb}/img_*.shard")):
    with tarfile.open(s) as tf:
        tf.extractall(root)
log("unpacked train_bin")

# 2. phone_synth, zone_labels, ft8_packs, explicit_train, f16_pack shards into root
shards = set(glob.glob("/kaggle/input/**/*.shard", recursive=True)) - set(glob.glob(f"{tb}/img_*.shard"))
for s in sorted(shards):
    with tarfile.open(s) as tf:
        tf.extractall(root)
    log("unpacked", os.path.basename(s))

# 3. oi_fetch + oi_fetch2 tars into /kaggle/tmp (paths /kaggle/tmp/oi*/<id>.jpg in the labels)
for t in sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)):
    with tarfile.open(t) as tf:
        tf.extractall(oi_tmp)
log("unpacked oi tars")

# 4. labels: every row scored by every teacher, averaged (ft8's labels are in the files f21 used); f16_pack keeps f17's weight
L3 = ("soft_t_casual", "soft_t_reveal")
FT8_FILES = [os.path.join(inp, f) for f in ("soft_labels_ft8.json", "explicit_extra.json", "pack.json")] + [find("phone_pack.json"), find("phone_pack2.json")]


def logit(p):
    p = min(max(p, 5e-4), 1 - 5e-4)
    return math.log(p / (1 - p))


names = [t[0] for t in CONFIG["teachers"]]
rows = json.load(open(find(f"soft_labels_{names[-1]}.json"), encoding="utf-8"))  # the newest teacher's file gives the rows and their other fields
total = {r["path"]: {k: [0.0, 0.0] for k in r if k.startswith("soft_")} for r in rows}  # path -> output -> [sum of w * logit, sum of w]
for name, w, w3 in CONFIG["teachers"]:
    n, seen = 0, set()
    for f in (FT8_FILES if name == "ft8" else [find(f"soft_labels_{name}.json")]):
        for r in json.load(open(f, encoding="utf-8")):
            t = total.get(r["path"])
            if t is None or r["path"] in seen:
                continue
            seen.add(r["path"])
            for k, v in r.items():
                if k in t and v is not None:
                    t[k][0] += (w3 if k in L3 else w) * logit(v)
                    t[k][1] += w3 if k in L3 else w
                    n += 1
    log(f"{name}: {n} soft labels on {len(seen)} rows")
    if len(seen) < 0.98 * len(rows):
        raise SystemExit(f"{name} did not score all the rows")
moved, cnt = 0.0, 0
for r in rows:
    for k, (a, w) in total[r["path"]].items():
        m = 1 / (1 + math.exp(-a / w))
        moved, cnt = moved + abs(m - r[k]), cnt + 1
        r[k] = round(m, 4)
del total
log(f"averaged {len(names)} teachers ({', '.join(names)}) on {len(rows)} rows; mean change against {names[-1]} alone {moved / cnt:.4f}")
ex = json.load(open(find("ft8_extra.json"), encoding="utf-8"))
boost_ids = [os.path.basename(p) for p in ex.get("boost", {}).keys()]
f16 = {r["path"] for r in json.load(open(os.path.join(inp, "pack.json"), encoding="utf-8"))}
for r in rows:
    if r["path"] in f16:
        r["sample_w"] = CONFIG["pack_w"]
log(f"averaged labels: {len(rows)} rows, {sum(r['path'] in f16 for r in rows)} of f16_pack, "
    f"{sum('/phone_train/' in r['path'] for r in rows)} real phone regions")
if len(rows) < 220000:
    raise SystemExit("the teachers' label files are not complete")

os.chdir(root)
keep = [r for r in rows if os.path.exists(r["path"])]
log(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}")
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of labeled images missing!")
drop = set(json.load(open(find("zone_labels.json"), encoding="utf-8"))["drop"])  # built once (ml/CLAUDE.md)
keep = [r for r in keep if r["path"] not in drop]
log(f"after zone drop: {len(keep)} rows")
minor = set(json.load(open(find("ft10_extra.json"), encoding="utf-8"))["drop"])  # guide v6: may show a minor
n = len(keep)
keep = [r for r in keep if r["path"] not in minor]
log(f"after dropping images that may show a minor: {len(keep)} rows ({n - len(keep)} of {len(minor)} dropped)")
if n - len(keep) < 200:
    raise SystemExit("the drop list did not match the student's paths")
labels_path = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels_path, "w", encoding="utf-8"))
boost_path = "/kaggle/working/boost_ids.json"
json.dump(boost_ids, open(boost_path, "w", encoding="utf-8"))

teachers = glob.glob("/kaggle/input/**/ft_last.pt", recursive=True)
log("teacher:", teachers)
# in the order the weights below expect; kernel modesty-teacher-ft12 holds two teachers in subfolders
teachers = [t for n in names for t in teachers if t.endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))]
if len(teachers) != len(names):
    raise SystemExit(f"expected the checkpoints of the kernels of {names}")
W = [[(w3 if "soft_" + k in L3 else w) for k in ("t_casual", "t_strong")] for _, w, w3 in CONFIG["teachers"]]  # [level 3, the rest] per teacher
# train_student.py takes one teacher: this wrapper gives it the same average, online on the cropped views
with open(f"{app}/mean_teacher.py", "w", encoding="utf-8") as f:
    f.write(f'''import os
import sys

import torch
import train_student as t

one = t.load_teacher
W = {W}


class Mean(torch.nn.Module):
    def __init__(self, nets):
        super().__init__()
        assert len(nets) == len(W)
        self.nets = torch.nn.ModuleList(nets)
        w = torch.tensor([[a if k in ("t_casual", "t_reveal") else b for k in t.TARGETS] for a, b in W], dtype=torch.float32)
        self.register_buffer("w", w / w.sum(0))
        self.devs = None

    def forward(self, x):
        if self.devs is None:  # placed at the first call, after train_student moved the whole module to cuda:0
            two = x.is_cuda and torch.cuda.device_count() > 1
            half = (len(self.nets) + 1) // 2  # the T4 x2 machine: half of the teachers work on the second GPU, at the same time
            self.devs = [torch.device("cuda:1") if two and i < half else x.device for i in range(len(self.nets))]
            for n, d in zip(self.nets, self.devs):
                n.to(d)
            print("teacher devices:", [str(d) for d in self.devs], flush=True)
        z = [n(x.to(d, non_blocking=True)).float().clamp(-7.6, 7.6) for n, d in zip(self.nets, self.devs)]
        return sum(w * v.to(x.device) for w, v in zip(self.w, z))


t.load_teacher = lambda paths: Mean([one(p) for p in paths.split(",")]).eval()


class Mix:
    """collate_fn: blends `share` of the samples in pairs of a similar shape, except in the last `off` epochs. A blended sample is
    labeled by the teachers only (hard = 0, use = 1), on the same blend of the two clean teacher views."""

    def __init__(self, share, off, epochs):
        self.share, self.stop = share, epochs - off
        self.epoch = torch.multiprocessing.Value("i", -1)  # shared with the workers

    def __call__(self, batch):
        x, y, hard, xt, use = torch.utils.data.default_collate(batch)
        if self.share <= 0 or self.epoch.value >= self.stop:
            return x, y, hard, xt, use
        seen = x.amax(1) > 0  # the letterboxed content: the rest of the canvas is exactly 0
        n, hh, ww = seen.shape
        h = (seen.any(2) * torch.arange(1, hh + 1)).amax(1)
        w = (seen.any(1) * torch.arange(1, ww + 1)).amax(1)
        pairs = torch.argsort(w / h.clamp(min=1))[:n // 2 * 2].view(-1, 2)
        i, j = pairs[torch.rand(len(pairs)) < self.share].T
        if len(i):
            la, lb = (0.5 + 0.5 * torch.rand(2, len(i), 1, 1, 1)).unbind(0)
            for v in (x, xt):
                a, b = v[i], v[j]
                v[i], v[j] = la * a + (1 - la) * b, lb * b + (1 - lb) * a
            for k in (i, j):
                hard[k], use[k] = 0.0, 1.0
        return x, y, hard, xt, use


def install_mix(share, off, epochs):
    """train_student.main() builds its sampler and loader from torch.utils.data: the sampler counts the epochs, the loader blends."""
    mix = Mix(share, off, epochs)
    sampler, loader = torch.utils.data.WeightedRandomSampler, torch.utils.data.DataLoader

    class Count(sampler):
        def __iter__(self):
            mix.epoch.value += 1
            return super().__iter__()

    class Loader(loader):
        def __init__(self, ds, **k):
            super().__init__(ds, collate_fn=mix, **k)
    torch.utils.data.WeightedRandomSampler, torch.utils.data.DataLoader = Count, Loader
    return mix


if __name__ == "__main__":
    print("teachers averaged:", {teachers}, "weights [level 3, the rest]:", W, flush=True)
    share, off = float(os.environ.get("MIX", 0)), int(os.environ.get("MIX_OFF", 1))
    install_mix(share, off, int(sys.argv[sys.argv.index("--epochs") + 1]))
    print("image mixing:", share, "of the samples, not in the last", off, "epochs", flush=True)
    t.main()
''')

out_dir = "/kaggle/working/out"
os.makedirs(out_dir, exist_ok=True)
args = [
    sys.executable, f"{app}/mean_teacher.py",
    "--arch", "mv4s", "--epochs", str(CONFIG["epochs"]), "--bs", "96", "--workers", "4",
    "--lr", str(CONFIG["lr"]), "--backbone-lr-mult", "0.1", "--max-per-epoch", "60000", "--soft-weight", "1.0",
    "--ema", "0.998", "--teacher", ",".join(teachers), "--labels", labels_path,
    "--test-json", f"{tb}/test_public.json", "--out", out_dir,
    "--online-crops-only", "--boost-ids", boost_path, "--boost", "3.0",
    "--init", find(CONFIG["init"]),
]
if CONFIG["use_ta"]:
    args += ["--ta-ckpt", os.path.join(inp, "f11_best_ema.pt"), "--ta-alpha", "0.5", "--ta-feat-weight", "0.5"]
if CONFIG["stop_epoch"] > 0:
    args += ["--stop-epoch", str(CONFIG["stop_epoch"])]
log("running:", " ".join(args))

env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones", MIX=str(CONFIG["mix"]), MIX_OFF=str(CONFIG["mix_off"]))
logf = open(f"{out_dir}/run.log", "w", encoding="utf-8")
proc = subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
state = {"epoch_seen": False, "why": "", "first_sec": None}


def watchdog():
    t_train = time.time()
    while proc.poll() is None:
        time.sleep(30)
        if not state["epoch_seen"] and time.time() - t_train > CONFIG["first_epoch_min"] * 60:
            state["why"] = f"no epoch line after {CONFIG['first_epoch_min']} min: startup stuck"
        elif state["first_sec"] is not None and not CONFIG["stop_epoch"]:
            # The LR schedule and EMA are set for the full length, so a run that cannot finish is useless:
            # stop right after epoch 1 when the projection does not fit (ml/OVERNIGHT.md: never truncate).
            proj = (time.time() - T_START) + state["first_sec"] * 1.03 * (CONFIG["epochs"] - 1)
            if proj > CONFIG["wall_min"] * 60:
                state["why"] = (f"too slow: epoch 1 took {state['first_sec']} s, projected {proj / 60:.0f} min "
                                f"> {CONFIG['wall_min']} min")
            state["first_sec"] = None
        elif time.time() - T_START > CONFIG["wall_min"] * 60:
            state["why"] = f"wall-clock limit {CONFIG['wall_min']} min"
        if state["why"]:
            log("WATCHDOG STOP:", state["why"])
            proc.terminate()
            time.sleep(60)
            if proc.poll() is None:
                proc.kill()
            return


threading.Thread(target=watchdog, daemon=True).start()
for line in proc.stdout:
    logf.write(line)
    logf.flush()
    print(line, end="", flush=True)
    if line.startswith('{"epoch"'):
        if not state["epoch_seen"]:
            try:
                state["first_sec"] = json.loads(line)["sec"]
            except Exception:  # noqa: BLE001
                pass
        state["epoch_seen"] = True
proc.wait()
log(f"train_student exit code {proc.returncode}; watchdog: {state['why'] or 'not triggered'}")
json.dump(dict(CONFIG, exit=proc.returncode, watchdog=state["why"], minutes=(time.time() - T_START) / 60),
          open(f"{out_dir}/kernel_status.json", "w"))


def base_w(r):
    """train_student.py's class weights (the sampler takes the larger of these and `sample_w`)."""
    hot = lambda t: r.get(t) == 1 or (r.get("soft_" + t) or 0) > 0.7  # noqa: E731
    return max(1.0, 2.0 * hot("t_reveal"), 3.0 * hot("t_manpart"), 5.0 * hot("t_nude"))


def phone_stage():
    import random
    phone = [dict(r) for r in keep if "/phone_train/" in r["path"].replace("\\", "/")]
    rest = [r for r in keep if "/phone_train/" not in r["path"].replace("\\", "/")]
    nude = [r for r in rest if base_w(r) == 5.0]
    other = [r for r in rest if base_w(r) != 5.0]
    replay = nude + random.Random(24).sample(other, min(15000, len(other)))
    goal = CONFIG["phone_share"] / (1 - CONFIG["phone_share"]) * sum(max(base_w(r), r.get("sample_w") or 0) for r in replay)
    lo, hi = 0.5, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(max(base_w(r), mid) for r in phone) < goal else (lo, mid)
    for r in phone:
        r["sample_w"] = round(hi, 2)
    log(f"phone stage: {len(phone)} phone regions x{hi:.2f}, replay {len(replay)} rows ({len(nude)} nude)")
    p2 = "/kaggle/working/labels_phone_stage.json"
    json.dump(phone + replay, open(p2, "w", encoding="utf-8"))
    out2 = "/kaggle/working/out_phone"
    os.makedirs(out2, exist_ok=True)
    a2 = list(args)
    for k, v in (("--epochs", str(CONFIG["phone_epochs"])), ("--max-per-epoch", str(CONFIG["phone_samples"])), ("--ema", "0.99"),
                 ("--labels", p2), ("--out", out2), ("--init", f"{out_dir}/best_ema.pt")):
        a2[a2.index(k) + 1] = v
    log("running:", " ".join(a2))
    with open(f"{out2}/run.log", "w", encoding="utf-8") as f2:
        rc = subprocess.run(a2, cwd=root, env=env, stdout=f2, stderr=subprocess.STDOUT, timeout=40 * 60).returncode
    print(open(f"{out2}/run.log", encoding="utf-8").read()[-6000:], flush=True)
    log(f"phone stage exit code {rc}")
    os.remove(p2)


if proc.returncode == 0 and CONFIG["phone_epochs"]:
    phone_stage()
