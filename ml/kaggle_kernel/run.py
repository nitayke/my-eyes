"""Kaggle GPU job: train the student on the packaged public data (ml/kaggle_pack.py).
Weights land in /kaggle/working/out; the PC downloads them and evaluates on the private feed set."""
import glob
import os
import subprocess
import sys

base = os.path.dirname(glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0])
sys.path.insert(0, base)
from kaggle_data import materialize  # noqa: E402  (unpacks the image shards, fails fast on missing files)
base, root = materialize()
print("labels dir:", base, "image root:", root, flush=True)
os.chdir(root)
# Teacher soft labels (kernel modesty-ft-label: fine-tuned SigLIP, max over tiles) cover the Open Images shards too (modesty-oi-fetch).
labels = os.path.join(base, "soft_labels.json")
big = glob.glob("/kaggle/input/**/soft_labels_big.json", recursive=True)
if big:
    import tarfile
    labels = big[0]
    for t in sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            tf.extractall("/kaggle/tmp")
    print("big labels:", labels, flush=True)
# Phone-layout crops (ml/phone_synth.py, dataset modesty-phone-synth): unpack them under the image root
# so their labeled rows (soft labels from modesty-ft-label) survive the presence check below.
import tarfile  # noqa: E402
for t in glob.glob("/kaggle/input/**/img_synth.shard", recursive=True):
    with tarfile.open(t) as tf:
        tf.extractall(root)
    print("phone_synth unpacked", t, flush=True)
# The labels can name images that a later pack no longer ships (4 Dec: Bikini_backs.jpg crashed v3 after
# 4 minutes). Keep only rows whose image exists, and say how many were dropped.
import json  # noqa: E402
# Zone labels dataset (ml/pack_zone_labels.py): images missing from the pack (unpacked BEFORE the presence
# check below) + the current training code (train_student.py with zone outputs and the loss fix).
code = base
zl = glob.glob("/kaggle/input/**/zone_labels.json", recursive=True)
if zl:
    zd = os.path.dirname(zl[0])
    for t in glob.glob(os.path.join(zd, "*.shard")):
        with tarfile.open(t) as tf:
            tf.extractall(root)
    print("zone dataset:", zd, flush=True)
rows = json.load(open(labels, encoding="utf-8"))
keep = [r for r in rows if os.path.exists(r["path"])]
print(f"label rows {len(rows)}, image present {len(keep)}, dropped {len(rows) - len(keep)}", flush=True)
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of the labeled images are missing: check the data, not the code")
if zl:
    if os.path.exists(os.path.join(os.path.dirname(zl[0]), "train_student.py")):
        code = os.path.dirname(zl[0])
    keep = [r for r in keep if r["path"] not in set(json.load(open(zl[0]))["drop"])]
    print("zone dataset rows kept", len(keep), flush=True)
labels = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels, "w"))
# Edit before each push (the kernel takes no CLI arguments).
OUTPUTS = "zones"  # "zones" (guide v4) only with soft labels from a zone teacher (ml/kaggle_ft OUTPUTS=zones)
ARCH = "large"  # 4 Dec: v3 and v4 (small) are equal at equal recall on the phone set; test capacity
args = ["--epochs", "14", "--bs", "96", "--workers", "4", "--lr", "3e-3", "--max-per-epoch", "60000", "--soft-weight", "1.0"]
print("args:", args, flush=True)
subprocess.run([sys.executable, os.path.join(code, "train_student.py"), "--arch", ARCH,
                "--labels", labels,
                "--test-json", os.path.join(base, "test_public.json"),
                "--out", "/kaggle/working/out", *args], check=True, cwd=root,
               env=dict(os.environ, PYTHONPATH=code + os.pathsep + base, OUTPUTS=OUTPUTS))
