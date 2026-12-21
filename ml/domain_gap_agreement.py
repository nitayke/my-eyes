"""Agreement of the teacher ft8 with the independent labels on the ~200 train agreement rows (21 Dec 2026).

Labels: ml/out/gemini_domain_gap/labels_part*.jsonl (any agent), mapped to targets with levels.targets().
Teacher: ml/data/domain_gap/teacher_scores.jsonl (threshold 0.5 by default, plus AUC when both classes exist).
    ml/.venv/Scripts/python -I ml/domain_gap_agreement.py [--thr 0.5]
Prints per target: n positives (label), agreement, teacher recall, teacher false-positive rate, AUC.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import levels  # noqa: E402

ROOT = "ml/data/domain_gap"
TGT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"]
ALL_OUT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    ids = set(json.load(open(f"{ROOT}/agree_ids.json")))
    ts = {r["id"]: r["t"] for r in map(json.loads, open(f"{ROOT}/teacher_scores.jsonl", encoding="utf-8"))}
    lab = {}
    for f in glob.glob("ml/out/gemini_domain_gap/labels_part*.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in ids and not r.get("skip") and "woman_visible" in r:  # noqa
                lab[r["id"]] = r
    print("agreement rows labeled:", len(lab), "of", len(ids))
    from sklearn.metrics import roc_auc_score
    for k, name in enumerate(TGT):
        y, p = [], []
        for i, r in lab.items():
            if i in ts:
                t = levels.targets(r)
                if t is None:  # unreadable with no person = a negative (task file); skip / unreadable person = dropped
                    if r.get("skip") or r.get("woman_visible", "none") != "none":
                        continue
                    t = {n: 0 for n in TGT}
                y.append(int(t[name]))
                p.append(ts[i][k])
        n1 = sum(y)
        pred = [int(v >= a.thr) for v in p]
        agree = sum(int(a_ == b) for a_, b in zip(y, pred)) / max(1, len(y))
        rec = sum(1 for a_, b in zip(y, pred) if a_ and b) / max(1, n1)
        fpr = sum(1 for a_, b in zip(y, pred) if not a_ and b) / max(1, len(y) - n1)
        auc = roc_auc_score(y, p) if 0 < n1 < len(y) else float("nan")
        print(f"{name}: n={len(y)} pos={n1} agree={agree:.3f} teacher_recall={rec:.3f} teacher_fpr={fpr:.3f} auc={auc:.3f}")


if __name__ == "__main__":
    main()
