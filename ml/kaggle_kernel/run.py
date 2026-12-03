"""Kaggle GPU job: train the student on the packaged public data (ml/kaggle_pack.py).
Weights land in /kaggle/working/out; the PC downloads them and evaluates on the private feed set."""
import glob
import os
import subprocess
import sys

base = None
for p in glob.glob("/kaggle/input/**/soft_labels.json", recursive=True):
    d = os.path.dirname(p)
    for cand in (d, os.path.dirname(d)):
        if glob.glob(os.path.join(cand, "**", "fashionpedia"), recursive=True):
            base = d
            break
print("labels dir:", base, flush=True)
# Image paths in the json are relative ("ml/data/..."); find the root that contains them.
root = next(r for r in [base] + glob.glob("/kaggle/input/**/", recursive=True)
            if os.path.isdir(os.path.join(r, "ml", "data")))
print("image root:", root, flush=True)
os.chdir(root)
# Teacher soft labels (kernel modesty-ft-label: fine-tuned SigLIP, max over tiles) cover the Open Images shards too (modesty-oi-fetch).
labels = os.path.join(base, "soft_labels.json")
big = glob.glob("/kaggle/input/**/soft_labels_big.json", recursive=True)
if big:
    import tarfile
    labels = big[0]
    for t in sorted(glob.glob("/kaggle/input/**/oi_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            tf.extractall("/kaggle/tmp")
    print("big labels:", labels, flush=True)
# Edit before each push (the kernel takes no CLI arguments).
args = ["--epochs", "14", "--bs", "96", "--workers", "4", "--lr", "3e-3", "--max-per-epoch", "40000", "--soft-weight", "1.0"]
print("args:", args, flush=True)
subprocess.run([sys.executable, os.path.join(base, "train_student.py"), "--arch", "small",
                "--labels", labels,
                "--test-json", os.path.join(base, "test_public.json"),
                "--out", "/kaggle/working/out", *args], check=True, cwd=root,
               env=dict(os.environ, PYTHONPATH=base))
