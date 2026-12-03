"""Package PUBLIC training data + code for GPU training on Kaggle (private dataset).

Includes: every image in ml/out/soft_labels.jsonl (public sources only: Fashionpedia, Open Images,
Commons, public web crops) and the public test sets (web_test, Commons holdout) for remote eval.
Never includes the developer's phone screenshots (ml/data/feed*, apps/.../tools/build): those stay
on the PC and are evaluated locally after downloading the weights.

    ml/.venv/Scripts/python ml/kaggle_pack.py      -> ml/out/kaggle/data/ (images + json) + code
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import feed_test  # noqa: E402

OUT = "ml/out/kaggle"
PRIVATE = ("ml/data/feed/", "ml/data/feed2/", "apps/")


def main():
    rows = [json.loads(l) for l in open("ml/out/soft_labels.jsonl")]
    test = [r for r in feed_test(sets=("web_test",))]
    for r in rows + test:
        assert not r["path"].startswith(PRIVATE), r["path"]
    os.makedirs(f"{OUT}/data", exist_ok=True)
    n = 0
    for r in rows + test:
        dst = f"{OUT}/data/{r['path']}"
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(r["path"], dst)
            n += 1
    json.dump(rows, open(f"{OUT}/data/soft_labels.json", "w"))
    json.dump(test, open(f"{OUT}/data/test_public.json", "w"))
    for f in ("train_student.py", "dataset.py", "exp0_eval.py"):
        shutil.copy(f"ml/{f}", f"{OUT}/data/{f}")
    json.dump({"title": "modesty-train-data", "id": "nitayke/modesty-train-data",
               "licenses": [{"name": "other"}]}, open(f"{OUT}/data/dataset-metadata.json", "w"))
    print(f"copied {n} new files; train rows {len(rows)}, public test rows {len(test)}")


if __name__ == "__main__":
    main()
