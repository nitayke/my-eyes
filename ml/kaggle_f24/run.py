"""Kaggle T4 job: student f24 = f19's recipe (warm start, 8 epochs, lr 0.001, no Teacher Assistant) with one change: teacher ft10.
Every label comes from ft10: soft_labels_ft10.json (all student rows and both phone packs, scored by ml/kaggle_ft10/run.py) and ft10
itself on the cropped views. It starts from f19_ema, the model in the app (f19 started from f17). Push only after ft10 beat ft8 on
the locked phone regions (ml/RUNS.md). Same data assembly, watchdog and `-t` backstop as ml/kaggle_f19/run.py.
Then a separate second model, f24p (out_phone/): two short epochs from the finished f24_ema that end on real phone regions (60% of the
samples, the rest is replay with every nude row). Why: ml/learning_curve.py, phone-only fine-tuning cut covers on unseen searches, while
the same rows diluted in f21 did nothing. f24 itself is untouched by it, so each model still tests one change.
Inputs: the datasets of f21 for the images, `nitayke/modesty-ft10-inputs` (f19_best_ema.pt), and the output of kernel modesty-teacher-ft10.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time

# ---- run config (edited per push; one change per run) ----
CONFIG = dict(
    run_name="f24_mv4s_f19init_ft10_8ep",
    epochs=8,
    stop_epoch=0,          # >0 = smoke test: stop after this many epochs (schedule still defined for `epochs`)
    wall_min=120,          # watchdog: stop training after this many minutes of kernel time
    first_epoch_min=35,    # watchdog: no "epoch" line by then -> startup is stuck, stop
    use_ta=False,          # user 19 Dec: no f11_ema Teacher Assistant
    pack_w=1.0,            # None = the pack's own sample_w (2.0); a number overrides it for every pack row
    lr=0.001,              # warm start, as f19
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

# 4. labels: everything scored by ft10 in one file; f16_pack keeps f17's weight
rows = json.load(open(find("soft_labels_ft10.json"), encoding="utf-8"))
ex = json.load(open(find("ft8_extra.json"), encoding="utf-8"))
boost_ids = [os.path.basename(p) for p in ex.get("boost", {}).keys()]
f16 = {r["path"] for r in json.load(open(os.path.join(inp, "pack.json"), encoding="utf-8"))}
for r in rows:
    if r["path"] in f16:
        r["sample_w"] = CONFIG["pack_w"]
log(f"ft10 labels: {len(rows)} rows, {sum(r['path'] in f16 for r in rows)} of f16_pack, "
    f"{sum('/phone_train/' in r['path'] for r in rows)} real phone regions")
if len(rows) < 220000:
    raise SystemExit("soft_labels_ft10.json is not complete")

os.chdir(root)
keep = [r for r in rows if os.path.exists(r["path"])]
log(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}")
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of labeled images missing!")
drop = set(json.load(open(find("zone_labels.json"), encoding="utf-8"))["drop"])  # built once (ml/CLAUDE.md)
keep = [r for r in keep if r["path"] not in drop]
log(f"after zone drop: {len(keep)} rows")
labels_path = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels_path, "w", encoding="utf-8"))
boost_path = "/kaggle/working/boost_ids.json"
json.dump(boost_ids, open(boost_path, "w", encoding="utf-8"))

teachers = glob.glob("/kaggle/input/**/ft_last.pt", recursive=True)
log("teacher:", teachers)
if len(teachers) != 1 or "ft10" not in teachers[0]:  # an older teacher under the same name would train a different experiment
    raise SystemExit("expected exactly one teacher checkpoint, from kernel modesty-teacher-ft10")

out_dir = "/kaggle/working/out"
os.makedirs(out_dir, exist_ok=True)
args = [
    sys.executable, f"{app}/train_student.py",
    "--arch", "mv4s", "--epochs", str(CONFIG["epochs"]), "--bs", "96", "--workers", "4",
    "--lr", str(CONFIG["lr"]), "--backbone-lr-mult", "0.1", "--max-per-epoch", "60000", "--soft-weight", "1.0",
    "--ema", "0.998", "--teacher", teachers[0], "--labels", labels_path,
    "--test-json", f"{tb}/test_public.json", "--out", out_dir,
    "--online-crops-only", "--boost-ids", boost_path, "--boost", "3.0",
    "--init", find("f19_best_ema.pt"),
]
if CONFIG["use_ta"]:
    args += ["--ta-ckpt", os.path.join(inp, "f11_best_ema.pt"), "--ta-alpha", "0.5", "--ta-feat-weight", "0.5"]
if CONFIG["stop_epoch"] > 0:
    args += ["--stop-epoch", str(CONFIG["stop_epoch"])]
log("running:", " ".join(args))

env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones")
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
