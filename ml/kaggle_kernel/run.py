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
args = sys.argv[1:] or ["--epochs", "14", "--bs", "96", "--workers", "4", "--lr", "3e-3"]
subprocess.run([sys.executable, os.path.join(base, "train_student.py"), "--arch", "small",
                "--labels", os.path.join(base, "soft_labels.json"),
                "--test-json", os.path.join(base, "test_public.json"),
                "--out", "/kaggle/working/out", *args], check=True, cwd=root,
               env=dict(os.environ, PYTHONPATH=base))
