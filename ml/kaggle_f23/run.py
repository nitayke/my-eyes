"""Kaggle T4 job: student f23 = f21 exactly (30-epoch recipe from the ImageNet start + both real-phone packs) + one change:
as many epochs as the GPU budget allows, to test whether the student is under-trained. The faster data path of
train_student.py (--fast-data: colour jitter on the GPU, teacher on the second GPU) pays for them. Compare with f21 and f19.
The kernel first runs a short probe, which also tests the new code on a real GPU, and sets the number of epochs from its
speed; below MIN_EPOCHS it stops, because then the fast path did not help. train_student_f23.py comes from the private
dataset `nitayke/modesty-f23-inputs`; the other modules and the data are the ones f21 used. Always push with `-t 25200`.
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
MIN_EPOCHS, MAX_EPOCHS, EVAL_EVERY, PROBE_VIEWS = 60, 120, 5, 18000
CONFIG = dict(
    run_name="f23_mv4s_phonepacks12_long",
    epochs=0,              # set by the probe
    stop_epoch=0,          # >0 = smoke test: stop after this many epochs (schedule still defined for `epochs`)
    extra_pack="f16_pack",
    wall_min=405,          # watchdog: stop training after this many minutes of kernel time (7.7 h of quota left on 23 Dec)
    first_epoch_min=35,    # watchdog: no "epoch" line by then -> startup is stuck, stop
    use_ta=False,          # user 19 Dec: no f11_ema Teacher Assistant
    pack_w=1.0,            # None = the pack's own sample_w (2.0); a number overrides it for every pack row
    phone_pack_w=None,     # None = phone_pack's own sample_w
    lr=0.003,              # as f17
)
T_START = time.time()


def plan_epochs(train_sec, eval_sec, elapsed_sec, wall_min):
    """Epochs of 60k views that fit: probe time scaled up, 5% slack, one dev scoring every EVAL_EVERY epochs, 10 min reserve."""
    per_epoch = train_sec * 60000 / PROBE_VIEWS * 1.05 + eval_sec / EVAL_EVERY
    n = int((wall_min * 60 - 600 - elapsed_sec) / per_epoch)
    return min(MAX_EPOCHS, n // EVAL_EVERY * EVAL_EVERY), per_epoch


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
shutil.copy(find("train_student_f23.py"), f"{app}/train_student.py")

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

# 4. labels: soft_labels_ft8.json (100% ft8, ft8_packs already merged) + explicit_train + extra pack
rows = json.load(open(os.path.join(inp, "soft_labels_ft8.json"), encoding="utf-8"))
by_path = {r["path"]: r for r in rows}
ex = json.load(open(find("ft8_extra.json"), encoding="utf-8"))
boost_ids = [os.path.basename(p) for p in ex.get("boost", {}).keys()]
added_ex = 0
for r in json.load(open(os.path.join(inp, "explicit_extra.json"), encoding="utf-8")):
    if r["path"] not in by_path:
        rows.append(r)
        by_path[r["path"]] = r
        added_ex += 1
log(f"explicit_train merged: +{added_ex} trusted rows")
if CONFIG["extra_pack"]:
    added_x = 0
    for r in json.load(open(os.path.join(inp, "pack.json"), encoding="utf-8")):
        if CONFIG.get("pack_w"):
            r["sample_w"] = CONFIG["pack_w"]  # night menu: pack weight without re-uploading the pack
        if r["path"] not in by_path:
            rows.append(r)
            by_path[r["path"]] = r
            added_x += 1
    log(f"{CONFIG['extra_pack']} merged: +{added_x} soft-label rows")
for name, want in (("phone_pack.json", 9903), ("phone_pack2.json", 7396)):
    added_p = 0
    for r in json.load(open(find(name), encoding="utf-8")):
        if CONFIG.get("phone_pack_w"):
            r["sample_w"] = CONFIG["phone_pack_w"]
        if r["path"] not in by_path and os.path.exists(os.path.join(root, r["path"])):
            rows.append(r)
            by_path[r["path"]] = r
            added_p += 1
    log(f"{name} merged: +{added_p} soft-label rows")
    if added_p != want:
        raise SystemExit(f"{name}: {added_p} rows with an image, expected {want}")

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

out_dir = "/kaggle/working/out"
os.makedirs(out_dir, exist_ok=True)
args = [
    sys.executable, f"{app}/train_student.py",
    "--arch", "mv4s", "--epochs", str(CONFIG["epochs"]), "--bs", "96", "--workers", "4",
    "--lr", str(CONFIG["lr"]), "--backbone-lr-mult", "0.1", "--max-per-epoch", "60000", "--soft-weight", "1.0",
    "--ema", "0.998", "--teacher", find("ft_last.pt"), "--labels", labels_path,
    "--test-json", f"{tb}/test_public.json", "--out", out_dir,
    "--online-crops-only", "--boost-ids", boost_path, "--boost", "3.0",
    "--fast-data", "--eval-every", str(EVAL_EVERY),
]
if CONFIG["use_ta"]:
    args += ["--ta-ckpt", os.path.join(inp, "f11_best_ema.pt"), "--ta-alpha", "0.5", "--ta-feat-weight", "0.5"]
if CONFIG["stop_epoch"] > 0:
    args += ["--stop-epoch", str(CONFIG["stop_epoch"])]
env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones")


def with_args(**kv):
    a = list(args)
    for k, v in kv.items():
        a[a.index("--" + k.replace("_", "-")) + 1] = str(v)
    return a


# short probe: same command, 18k views, one epoch. Fails fast if the new code breaks on the GPU.
probe = with_args(epochs=2, max_per_epoch=PROBE_VIEWS, out="/kaggle/working/probe") + ["--stop-epoch", "1"]
os.makedirs("/kaggle/working/probe", exist_ok=True)
p = subprocess.run(probe, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1500)
lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith('{"epoch"')]
print(p.stdout[-6000:], flush=True)
if p.returncode or not lines:
    raise SystemExit(f"probe failed, exit code {p.returncode}")
CONFIG["epochs"], sec = plan_epochs(lines[0]["train_sec"], lines[0]["sec"] - lines[0]["train_sec"], time.time() - T_START, CONFIG["wall_min"])
log(f"probe: {lines[0]['train_sec']} s for {PROBE_VIEWS} views (waiting for data {lines[0]['data_wait']} s) -> "
    f"{sec:.0f} s per epoch (f21: 540 s), {CONFIG['epochs']} epochs")
if CONFIG["epochs"] < MIN_EPOCHS:
    raise SystemExit(f"fewer than {MIN_EPOCHS} epochs fit: the fast path did not help enough, stopping to save quota")
shutil.rmtree("/kaggle/working/probe", ignore_errors=True)
args = with_args(epochs=CONFIG["epochs"])
log("running:", " ".join(args))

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
