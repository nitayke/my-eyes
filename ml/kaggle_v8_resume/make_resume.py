"""Build and push a Kaggle kernel that continues the v8 student training of a previous kernel.

Usage: make_resume.py --src nitayke/modesty-v8-all2 --slug modesty-v8-r1 --epochs-left 9

The new kernel mounts the previous kernel as a kernel source, skips the teacher scoring of
label8.py (only its image extraction runs, SKIP_SCORE=1), reuses soft_labels_big.json and
teacher_emb.npy from the previous output and starts the student from its last.pt (--init).
The LR schedule and the EMA restart (a warm restart), the optimizer state is not saved by
train_student.py. With --full it pushes the original all-in-one run.py under the new slug instead.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "..", "kaggle_v8_all", "run.py")
KAGGLE = os.path.join(HERE, "..", ".venv", "Scripts", "kaggle.exe")
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="nitayke/modesty-v8-state")
ap.add_argument("--slug", required=True)
ap.add_argument("--epochs-left", type=int, default=18)
ap.add_argument("--lr", default="1e-3")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--full", action="store_true", help="no usable output of --src: rerun both stages")
a = ap.parse_args()
user, src_slug = a.src.split("/")

text = open(ORIG, encoding="utf-8").read()
meta = json.load(open(os.path.join(HERE, "..", "kaggle_v8_all", "kernel-metadata.json")))
out_dir = os.path.join(HERE, a.slug)
os.makedirs(out_dir, exist_ok=True)

if a.full:
    run = text
    sources = meta["kernel_sources"]
else:
    head = text[:text.index('print("=== STAGE 1')]
    # patch the embedded label8.py: stop after the image extraction (no teacher scoring)
    blobs = re.findall(r"b64decode\('([^']+)'\)", head)
    label8 = zlib.decompress(base64.b64decode(blobs[0])).decode("utf-8")
    marker = '        have = {r["path"] for r in rows}'
    assert label8.count(marker) == 1, "label8.py layout changed"
    label8 = label8.replace(marker, '        if os.environ.get("SKIP_SCORE"):\n            return\n' + marker)
    new_blob = base64.b64encode(zlib.compress(label8.encode("utf-8"), 9)).decode("ascii")
    head = head.replace(blobs[0], new_blob)
    stage2 = f'''
SRC = "modesty-v8-state"  # private dataset: soft_labels_big.json, teacher_emb.npy, optional last.pt
print("=== RESUME: extract images only (SKIP_SCORE) ===", flush=True)
subprocess.run([sys.executable, "/kaggle/working/label8.py"], check=True, env=dict(os.environ, SKIP_SCORE="1"))
def find_src(name):
    hits = [p for p in glob.glob("/kaggle/input/**/" + name, recursive=True) if SRC in p]
    return hits[0] if hits else None
import shutil
for n in ("soft_labels_big.json", "teacher_emb.npy"):
    p = find_src(n)
    if not p:
        raise SystemExit("previous output is missing " + n)
    shutil.copy(p, "/kaggle/working/" + n)
init = find_src("last.pt")
print("resume init:", init, flush=True)

print("=== STAGE 2 (RESUME): TRAIN STUDENT V8 ===", flush=True)
base = os.path.dirname(glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0])
sys.path.insert(0, base)
from kaggle_data import materialize  # noqa: E402
base, root = materialize()
os.chdir(root)
zl = glob.glob("/kaggle/input/**/zone_labels.json", recursive=True)
code_dir = os.path.dirname(zl[0]) if zl else base
rows = json.load(open("/kaggle/working/soft_labels_big.json", encoding="utf-8"))
keep = [r for r in rows if os.path.exists(r["path"])]
print(f"stage 2 rows: {{len(rows)}}, present: {{len(keep)}}", flush=True)
if len(keep) < 0.9 * len(rows):
    raise SystemExit("more than 10% of labeled images missing")
if zl:
    drop = set(json.load(open(zl[0]))["drop"])
    keep = [r for r in keep if r["path"] not in drop]
labels = "/kaggle/working/labels_present.json"
json.dump(keep, open(labels, "w"))
args = ["--arch", "mv4_small", "--epochs", "{a.epochs_left}", "--bs", "96", "--workers", "4", "--lr", "{a.lr}",
        "--max-per-epoch", "60000", "--soft-weight", "1.0", "--ema", "0.998",
        "--feat-emb", "/kaggle/working/teacher_emb.npy", "--feat-weight", "0.5"]
if init:
    args += ["--init", init]
print("train args:", args, flush=True)
subprocess.run([sys.executable, "/kaggle/working/train_student.py",
                "--labels", labels,
                "--test-json", os.path.join(base, "test_public.json"),
                "--out", "/kaggle/working/out", *args], check=True, cwd=root,
               env=dict(os.environ, PYTHONPATH="/kaggle/working" + os.pathsep + code_dir + os.pathsep + base, OUTPUTS="zones"))
print("=== V8 ALL-IN-ONE DONE ===", flush=True)
'''
    run = head + stage2
    keep_src = ("nitayke/modesty-oi-fetch", "nitayke/modesty-oi-fetch2")
    sources = [s for s in meta["kernel_sources"] if s in keep_src]
    meta = dict(meta, dataset_sources=meta["dataset_sources"] + ["nitayke/modesty-v8-state"])

open(os.path.join(out_dir, "run.py"), "w", encoding="utf-8", newline="\n").write(run)
meta2 = dict(meta, id=f"{user}/{a.slug}", title=a.slug, kernel_sources=sources)
json.dump(meta2, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
if a.dry:
    sys.exit(0)
r = subprocess.run([KAGGLE, "kernels", "push", "-p", "."], cwd=out_dir, capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip())
sys.exit(0 if "successfully pushed" in r.stdout else 1)
