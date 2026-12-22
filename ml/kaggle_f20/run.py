"""Kaggle T4 job: student f20 = warm start from f19 for 8 epochs; ONE change vs f19: the real-phone pack is ~25% of
the training samples instead of 4.3% (ml/RUNS.md 23 Dec). train_student.py's sampler takes max(base weight, sample_w),
so each phone row gets sample_w = its own base weight x k (positives keep their boost inside the pack).
f19's best_ema.pt comes from the output of kernel `nitayke/modesty-student-f19`. Everything else as ml/kaggle_f19/run.py.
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
    run_name="f20_mv4s_f19init_phone25_8ep",
    epochs=8,
    stop_epoch=0,          # >0 = smoke test: stop after this many epochs (schedule still defined for `epochs`)
    extra_pack="f16_pack",
    wall_min=120,          # watchdog: stop training after this many minutes of kernel time
    first_epoch_min=35,    # watchdog: no "epoch" line by then -> startup is stuck, stop
    use_ta=False,          # user 19 Dec: no f11_ema Teacher Assistant
    pack_w=1.0,            # None = the pack's own sample_w (2.0); a number overrides it for every pack row
    phone_share=0.25,      # target share of phone_pack in the sampled epoch
    lr=0.001,              # warm start: lower peak LR than f17's 0.003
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
added_p = 0
for r in json.load(open(find("phone_pack.json"), encoding="utf-8")):
    r["is_phone"] = True
    if r["path"] not in by_path:
        rows.append(r)
        by_path[r["path"]] = r
        added_p += 1
log(f"phone_pack merged: +{added_p} soft-label rows")

os.chdir(root)
keep = [r for r in rows if os.path.exists(r["path"])]
log(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}")
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of labeled images missing!")
drop = set(json.load(open(find("zone_labels.json"), encoding="utf-8"))["drop"])  # built once (ml/CLAUDE.md)
keep = [r for r in keep if r["path"] not in drop]
log(f"after zone drop: {len(keep)} rows")


def base_w(r):
    """Same rules as the sampler in train_student.py (without sample_w for phone rows)."""
    v, p = 1.0, r["path"].replace("\\", "/")
    lay = any(m in p for m in ("phone_synth", "ext_nude_synth", "web_train", "ext_web"))
    if r.get("t_reveal") == 1 or r.get("soft_t_reveal", 0) > 0.7:
        v = max(v, 2.0)
    if r.get("t_manpart") == 1 or r.get("soft_t_manpart", 0) > 0.7:
        v = max(v, 3.0)
    if r.get("t_nude") == 1 or r.get("soft_t_nude", 0) > 0.7:
        v = max(v, 6.0 if lay else 5.0)
    elif "ext_nude_synth" in p:
        v = max(v, 3.0)
    if "synth_misalign/" in p or "ext_web4/" in p or "zones_claude2/" in p:
        v = max(v, 2.0)
    if r.get("sample_w") and not r.get("is_phone"):
        v = max(v, float(r["sample_w"]))
    if r.get("trusted") and os.path.basename(p) in boost_set:
        v = max(v, 3.0)
    return v


boost_set = set(boost_ids)
bw = [base_w(r) for r in keep]
ph = sum(w for w, r in zip(bw, keep) if r.get("is_phone"))
other = sum(bw) - ph
k = CONFIG["phone_share"] * other / ((1 - CONFIG["phone_share"]) * ph)
for w, r in zip(bw, keep):
    if r.pop("is_phone", None):
        r["sample_w"] = w * k
log(f"phone rows: weight share {ph / (ph + other):.1%} -> {CONFIG['phone_share']:.0%} (x{k:.2f})")
if not 4 < k < 12:
    raise SystemExit(f"unexpected phone weight factor {k}")
labels_path = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels_path, "w", encoding="utf-8"))
boost_path = "/kaggle/working/boost_ids.json"
json.dump(boost_ids, open(boost_path, "w", encoding="utf-8"))

out_dir = "/kaggle/working/out"
hits = [p for p in glob.glob("/kaggle/input/**/best_ema.pt", recursive=True) if "f19" in p]
if len(hits) != 1:
    raise SystemExit(f"f19 best_ema.pt: {hits}")
init_ckpt = hits[0]
log("init:", init_ckpt)
os.makedirs(out_dir, exist_ok=True)
args = [
    sys.executable, f"{app}/train_student.py",
    "--arch", "mv4s", "--epochs", str(CONFIG["epochs"]), "--bs", "96", "--workers", "4",
    "--lr", str(CONFIG["lr"]), "--backbone-lr-mult", "0.1", "--max-per-epoch", "60000", "--soft-weight", "1.0",
    "--ema", "0.998", "--teacher", find("ft_last.pt"), "--labels", labels_path,
    "--test-json", f"{tb}/test_public.json", "--out", out_dir,
    "--online-crops-only", "--boost-ids", boost_path, "--boost", "3.0",
    "--init", init_ckpt,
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
