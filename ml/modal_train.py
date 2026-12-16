"""Run student training on Modal (NVIDIA L4 GPU, ~$0.74/hr) using the same pipeline as Kaggle.

One-time data sync from Kaggle into a persistent Modal Volume (`my-eyes-data`, datacenter speed):
    ml/.venv/Scripts/modal run ml/modal_train.py::sync_data

Smoke / speed benchmark (2 epochs of conv-small on L4, ~$0.15):
    ml/.venv/Scripts/modal run ml/modal_train.py --run-name l4_bench --arch mv4s --epochs 14 --stop-epoch 2

Full 30-epoch student distilled from ft8 (our new best teacher):
    ml/.venv/Scripts/modal run --detach ml/modal_train.py --run-name f9_mv4s_ft8_30ep --arch mv4s --epochs 30 --teacher-dir ft8

Download outputs from the Volume to local ml/out/:
    ml/.venv/Scripts/modal volume get my-eyes-data runs/f9_mv4s_ft8_30ep ml/out/
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import time

import modal

APP_NAME = "my-eyes-train"
VOL_NAME = "my-eyes-data"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

sync_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("kaggle", "six")
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "timm",
        "transformers",
        "pillow",
        "numpy",
        "scipy",
        "scikit-learn",
    )
    .add_local_file("ml/train_student.py", remote_path="/app/train_student.py")
    .add_local_file("ml/dataset.py", remote_path="/app/dataset.py")
    .add_local_file("ml/levels.py", remote_path="/app/levels.py")
    .add_local_file("ml/exp0_eval.py", remote_path="/app/exp0_eval.py")
)


def _run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


@app.function(
    image=sync_image,
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("kaggle-auth")],
    timeout=3600,
    cpu=4.0,
    memory=8192,
)
def sync_data(force: bool = False):
    """Download all Kaggle datasets & kernel outputs once into /data/packs/ on the Modal Volume."""
    os.makedirs("/data/packs", exist_ok=True)
    datasets = [
        ("nitayke/modesty-train-bin", "train_bin"),
        ("nitayke/modesty-phone-synth", "phone_synth"),
        ("nitayke/modesty-zone-labels", "zone_labels"),
        ("nitayke/modesty-ft8-packs", "ft8_packs"),
    ]
    kernels = [
        ("nitayke/modesty-ft-label7", "ft_label7"),
        ("nitayke/modesty-oi-fetch", "oi_fetch"),
        ("nitayke/modesty-oi-fetch2", "oi_fetch2"),
        ("nitayke/modesty-teacher-ft8", "ft8"),
    ]
    for ref, name in datasets:
        dst = f"/data/packs/{name}"
        marker = f"{dst}/.done"
        if os.path.exists(marker) and not force:
            print(f"skip dataset {ref} (already synced)", flush=True)
            continue
        os.makedirs(dst, exist_ok=True)
        _run(["kaggle", "datasets", "download", "-d", ref, "-p", dst, "--unzip"])
        open(marker, "w").write("ok\n")
        vol.commit()

    for ref, name in kernels:
        dst = f"/data/packs/{name}"
        marker = f"{dst}/.done"
        if os.path.exists(marker) and not force:
            print(f"skip kernel {ref} (already synced)", flush=True)
            continue
        os.makedirs(dst, exist_ok=True)
        _run(["kaggle", "kernels", "output", ref, "-p", dst])
        open(marker, "w").write("ok\n")
        vol.commit()

    print("sync complete! /data/packs contents:", os.listdir("/data/packs"), flush=True)


@app.function(
    image=train_image,
    gpu="L4",
    volumes={"/data": vol},
    timeout=21600,  # 6 hours max
    cpu=8.0,
    memory=24576,
)
def train_student_gpu(
    run_name: str,
    arch: str = "mv4s",
    epochs: int = 30,
    stop_epoch: int = 0,
    lr: float = 3e-3,
    backbone_lr_mult: float = 0.1,
    bs: int = 96,
    max_per_epoch: int = 60000,
    ema: float = 0.0,
    size: int = 320,
    teacher_dir: str = "ft8",
    online_crops_only: bool = True,
    use_ft8_packs: bool = True,
    boost_factor: float = 3.0,
):
    """Unpack shards to local NVMe /tmp and run ml/train_student.py on an L4 GPU."""
    t0 = time.time()
    root = "/tmp/root"
    oi_tmp = "/kaggle/tmp"  # matches /kaggle/tmp/oi/<id>.jpg paths in soft_labels_big.json
    os.makedirs(root, exist_ok=True)
    os.makedirs(oi_tmp, exist_ok=True)

    # 1. Unpack modesty-train-bin shards
    tb = "/data/packs/train_bin"
    for s in sorted(glob.glob(f"{tb}/img_*.shard")):
        with tarfile.open(s) as tf:
            tf.extractall(root)
    print(f"unpacked train_bin shards ({time.time() - t0:.0f}s)", flush=True)

    # 2. Unpack phone_synth, zone_labels, ft8_packs into root
    for sub in ("phone_synth", "zone_labels", "ft8_packs"):
        for s in sorted(glob.glob(f"/data/packs/{sub}/*.shard")):
            with tarfile.open(s) as tf:
                tf.extractall(root)
    print(f"unpacked synth/zone/ft8 shards ({time.time() - t0:.0f}s)", flush=True)

    # 3. Unpack oi_fetch + oi_fetch2 tars into /kaggle/tmp
    for sub in ("oi_fetch", "oi_fetch2"):
        for t in sorted(glob.glob(f"/data/packs/{sub}/oi*_*.tar")):
            with tarfile.open(t) as tf:
                tf.extractall(oi_tmp)
    print(f"unpacked oi tars ({time.time() - t0:.0f}s)", flush=True)

    # 4. Build labels_present.json
    rows = json.load(open("/data/packs/ft_label7/soft_labels_big.json", encoding="utf-8"))
    by_path = {r["path"]: r for r in rows}

    boost_ids = []
    if use_ft8_packs and os.path.exists("/data/packs/ft8_packs/ft8_extra.json"):
        ex = json.load(open("/data/packs/ft8_packs/ft8_extra.json", encoding="utf-8"))
        added = 0
        updated = 0
        for r in ex.get("extra_rows", []):
            p = r["path"]
            if p in by_path:
                by_path[p].update(r)
                updated += 1
            else:
                rows.append(r)
                by_path[p] = r
                added += 1
        boost_ids = [os.path.basename(p) for p in ex.get("boost", {}).keys()]
        print(f"ft8_packs merged: +{added} new, {updated} updated, {len(boost_ids)} boost ids", flush=True)

    os.chdir(root)
    keep = [r for r in rows if os.path.exists(r["path"])]
    print(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}", flush=True)
    if len(keep) < 0.9 * len(rows):
        raise SystemExit("more than 10% of labeled images missing!")

    zl = "/data/packs/zone_labels/zone_labels.json"
    if os.path.exists(zl):
        drop = set(json.load(open(zl, encoding="utf-8"))["drop"])
        keep = [r for r in keep if r["path"] not in drop]
        print(f"after zone drop: {len(keep)} rows", flush=True)

    labels_path = "/tmp/labels_present.json"
    json.dump(keep, open(labels_path, "w", encoding="utf-8"))

    boost_path = ""
    if boost_ids and boost_factor > 1.0:
        boost_path = "/tmp/boost_ids.json"
        json.dump(boost_ids, open(boost_path, "w", encoding="utf-8"))

    out_dir = f"/data/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    teacher_pt = f"/data/packs/{teacher_dir}/ft_last.pt"
    if not os.path.exists(teacher_pt):
        raise SystemExit(f"missing teacher checkpoint: {teacher_pt}")

    args = [
        sys.executable,
        "/app/train_student.py",
        "--arch", arch,
        "--epochs", str(epochs),
        "--bs", str(bs),
        "--workers", "6",
        "--lr", str(lr),
        "--backbone-lr-mult", str(backbone_lr_mult),
        "--max-per-epoch", str(max_per_epoch),
        "--soft-weight", "1.0",
        "--ema", str(ema),
        "--teacher", teacher_pt,
        "--labels", labels_path,
        "--test-json", f"{tb}/test_public.json",
        "--out", out_dir,
    ]
    if stop_epoch > 0:
        args += ["--stop-epoch", str(stop_epoch)]
    if size != 320:
        args += ["--size", str(size)]
    if online_crops_only:
        args += ["--online-crops-only"]
    if boost_path:
        args += ["--boost-ids", boost_path, "--boost", str(boost_factor)]

    print(f"setup took {time.time() - t0:.0f}s; running:", " ".join(args), flush=True)
    env = dict(os.environ, PYTHONPATH="/app", OUTPUTS="zones")
    subprocess.run(args, check=True, cwd=root, env=env)
    vol.commit()
    print(f"DONE {run_name} in {time.time() - t0:.0f}s; saved to {out_dir}", flush=True)


@app.local_entrypoint()
def main(
    run_name: str = "l4_bench",
    arch: str = "mv4s",
    epochs: int = 30,
    stop_epoch: int = 0,
    lr: float = 3e-3,
    ema: float = 0.0,
    teacher_dir: str = "ft8",
    boost_factor: float = 3.0,
):
    train_student_gpu.remote(
        run_name=run_name,
        arch=arch,
        epochs=epochs,
        stop_epoch=stop_epoch,
        lr=lr,
        ema=ema,
        teacher_dir=teacher_dir,
        boost_factor=boost_factor,
    )
