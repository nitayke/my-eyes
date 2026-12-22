"""Kaggle T4 job: student f19 = warm start from f17 (no TA, f16_pack at weight 1) for 8 epochs + phone_pack: real phone
regions cut by the app's finder from public searches and WhatsApp (no people), labeled by ft8 only
(ml/phone_train_prep.py; ml/RUNS.md 22 Dec). One change vs f17: the real-phone pack (plus the short warm-start schedule
that saves GPU; user, 22 Dec 2026). Extra inputs (phone_pack.shard, phone_pack.json, f17_best_ema.pt) come from the
private dataset `nitayke/modesty-f19-inputs`.

Same data assembly as modal_train.py, with Kaggle input paths. Code (train_student.py etc.), soft_labels_ft8.json, the
f11_ema Teacher Assistant, explicit_train and f16_pack come from the private dataset `nitayke/modesty-f16-inputs`;
the rest from the datasets / kernel outputs Modal itself was synced from (modal_train.py sync_data).

Self-stopping (ml/OVERNIGHT.md): a watchdog kills training if the first epoch line has not appeared after
FIRST_EPOCH_MIN minutes, or when WALL_MIN minutes have passed since the kernel started; the push also carries
`-t` as the server-side backstop. Outputs (best/last checkpoints, log.json, run.log) land in /kaggle/working/out.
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
    run_name="f19_mv4s_f17init_phonepack_8ep",
    epochs=8,
    stop_epoch=0,          # >0 = smoke test: stop after this many epochs (schedule still defined for `epochs`)
    extra_pack="f16_pack",
    wall_min=120,          # watchdog: stop training after this many minutes of kernel time
    first_epoch_min=35,    # watchdog: no "epoch" line by then -> startup is stuck, stop
    use_ta=False,          # user 19 Dec: no f11_ema Teacher Assistant
    pack_w=1.0,            # None = the pack's own sample_w (2.0); a number overrides it for every pack row
    phone_pack_w=None,     # None = phone_pack's own sample_w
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
    if CONFIG.get("phone_pack_w"):
        r["sample_w"] = CONFIG["phone_pack_w"]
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
    "--init", find("f17_best_ema.pt"),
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
