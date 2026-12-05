"""Package training data + code for GPU training on Kaggle (PRIVATE dataset).

Includes: every image in ml/out/soft_labels.jsonl (public sources: Fashionpedia, Open Images,
Commons, public web crops) and the whole test set (feed + feed2 region crops from the developer's
phone, web_test, Commons holdout) so every epoch is scored on the real test set. The developer
allowed uploading their own phone crops to the private Kaggle dataset (3 Dec 2026). They are TEST
only: the assert below keeps them out of the training rows. Raw dumps (apps/.../tools/build) never go.

    ml/.venv/Scripts/python ml/kaggle_pack.py      -> ml/out/kaggle/data/ (images + json) + code
"""
import glob
import json
import os
import shutil
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ALL_TARGETS, TARGETS, build, feed_test  # noqa: E402

OUT = "ml/out/kaggle"
SHARD = 4000  # images per tar shard
NEW_DIRS = ("ml/data/web_train2/", "ml/data/web_train3/", "ml/data/active3/", "ml/data/active4/", "ml/data/commons/")
TEST_ONLY = ("ml/data/feed/", "ml/data/feed2/", "ml/data/web_test/", "ml/data/web_test2/", "ml/data/nude_test/")


def main():
    rows = [json.loads(l) for l in open("ml/out/soft_labels.jsonl")]
    # New crops the local teacher has not seen yet (e.g. web_train2): the Kaggle teacher
    # (ml/kaggle_teacher) labels them and runs its own child gate on every untrusted row.
    have = {r["path"] for r in rows}
    rows += [r for r in build() if r["path"] not in have and r["path"].startswith(NEW_DIRS)
             # active4 is a pool of 15k OI photos; only the Gemini-labeled ones are worth uploading
             and not (r["path"].startswith("ml/data/active4/") and all(r.get(t) is None for t in TARGETS))]
    # Zone and t_strong labels (levels.ZONES) come from the manifest; older soft-label rows predate them.
    man = {r["path"]: r for r in build()}
    for r in rows:
        for t in ALL_TARGETS:
            if r.get(t) is None and r["path"] in man and man[r["path"]].get(t) is not None:
                r[t] = man[r["path"]][t]
    test = feed_test()
    if os.path.exists("ml/data/nude_test/labels.jsonl"):  # nudity test (ml/fetch_nudity_test.py): t_nude only
        test += [dict(path=r["path"], t_nude=r["t_nude"]) for r in
                 (json.loads(l) for l in open("ml/data/nude_test/labels.jsonl", encoding="utf-8"))]
    for r in rows:
        assert not r["path"].startswith(TEST_ONLY + ("apps/",)), r["path"]
    for r in test:
        assert not r["path"].startswith("apps/"), r["path"]
    os.makedirs(f"{OUT}/data", exist_ok=True)
    # Images go in tar shards (ml/kaggle_data.py explains why); loose copies from older packs are removed.
    if os.path.isdir(f"{OUT}/data/ml"):
        shutil.rmtree(f"{OUT}/data/ml")
    for old in glob.glob(f"{OUT}/data/img_*.*"):
        os.remove(old)
    paths = sorted({r["path"] for r in rows + test})
    for k in range(0, len(paths), SHARD):
        with tarfile.open(f"{OUT}/data/img_{k // SHARD:02d}.shard", "w") as tf:
            for p in paths[k:k + SHARD]:
                tf.add(p, arcname=p)
    n = len(paths)
    json.dump(rows, open(f"{OUT}/data/soft_labels.json", "w"))
    json.dump(test, open(f"{OUT}/data/test_public.json", "w"))
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "kaggle_data.py"):
        shutil.copy(f"ml/{f}", f"{OUT}/data/{f}")
    json.dump({"title": "modesty-train-bin", "id": "nitayke/modesty-train-bin",
               "licenses": [{"name": "other"}]}, open(f"{OUT}/data/dataset-metadata.json", "w"))
    print(f"packed {n} images in {(n + SHARD - 1) // SHARD} shards; train rows {len(rows)}, public test rows {len(test)}")


if __name__ == "__main__":
    main()
