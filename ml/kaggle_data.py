"""Shared by every Kaggle kernel: unpack the image shards of modesty-train-data and check them.

Images travel as tar shards (img_XX.shard: Kaggle auto-extracts .tar uploads back into loose files, paths "ml/data/...") because a dataset version with ~33k loose
files was only partly unpacked on Kaggle (3 Dec 2026): runs crashed hours in on a missing test image.
materialize() extracts the shards once to /kaggle/tmp/root and fails FAST if any test image or more than
1% of the training images is missing, before any GPU time is spent.
"""
import glob
import json
import os
import tarfile

ROOT = "/kaggle/tmp/root"


def materialize():
    lab = glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0]
    base = os.path.dirname(lab)
    tars = sorted(glob.glob(os.path.join(base, "img_*.shard")) + glob.glob(os.path.join(base, "img_*.tar")))
    if tars:
        if not os.path.exists(f"{ROOT}/.done"):
            os.makedirs(ROOT, exist_ok=True)
            for t in tars:
                with tarfile.open(t) as tf:
                    tf.extractall(ROOT)
            open(f"{ROOT}/.done", "w").close()
        root = ROOT
    else:  # older versions with loose files
        root = next(r for r in [base] + glob.glob("/kaggle/input/**/", recursive=True)
                    if os.path.isdir(os.path.join(r, "ml", "data")))
    test = json.load(open(os.path.join(base, "test_public.json")))
    rows = json.load(open(lab))
    miss_t = [r["path"] for r in test if not os.path.exists(os.path.join(root, r["path"]))]
    miss_r = [r["path"] for r in rows if not os.path.exists(os.path.join(root, r["path"]))]
    print(f"data root {root}: {len(tars)} shards, test {len(test)} (missing {len(miss_t)}), "
          f"train {len(rows)} (missing {len(miss_r)})", flush=True)
    if miss_t or len(miss_r) > 0.01 * len(rows):
        raise SystemExit(f"missing files, e.g. {(miss_t + miss_r)[:3]}")
    return base, root
