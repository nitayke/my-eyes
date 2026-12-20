"""Re-score the developer's field FP reports (ml/data/collector/*, split "test") with current models.

Each report is a region the user marked "should not be covered at level 2". A report counts as still covered when
`woman >= 0.40 AND strong >= --strong` (the app's L2 rule; default = f18's shipped threshold). The same threshold is
used for every model, so non-f18 counts are rough (not equal-recall). Run from the repo root:
    ml/.venv/Scripts/python.exe ml/fp_reports_eval.py
    ml/.venv/Scripts/python.exe ml/fp_reports_eval.py f18=ml/out/f18_kaggle/out/best_ema.pt ft9=teacher:ml/out/ft9/ft_last.pt
Writes ml/out/fp_reports_scores.json. First run (20 Dec 2026): ml/RESULTS.md "Field FP reports vs f18 / f11 / ft8".
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT = ["f18=ml/out/f18_kaggle/out/best_ema.pt",
           "f11=ml/out/f11_mv4m_ft8_clean_30ep_ema/best_ema.pt",
           "ft8=teacher:ml/out/ft8/ft_last.pt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT, help="name=ckpt or name=teacher:ckpt")
    ap.add_argument("--strong", type=float, default=0.239)
    ap.add_argument("--out", default="ml/out/fp_reports_scores.json")
    a = ap.parse_args()

    from PIL import Image
    from phone_eval import student, teacher
    models = {}
    for spec in a.models:
        name, ckpt = spec.split("=", 1)
        models[name] = teacher(ckpt[8:]) if ckpt.startswith("teacher:") else student(ckpt)

    splits = json.load(open("ml/data/collector/splits.json"))
    out = []
    for friend, split in splits.items():
        if split != "test":
            continue
        for line in open(f"ml/data/collector/{friend}/index.jsonl", encoding="utf-8"):
            r = json.loads(line)
            p = f"ml/data/collector/{friend}/{r['id']}.jpg"
            if r.get("kind") != "fp" or not os.path.exists(p):
                continue
            im = Image.open(p).convert("RGB")
            rec = dict(id=r["id"], friend=friend, cat=r.get("category"), pkg=r.get("pkg"),
                       app_version=r.get("app_version"), app_scores=r.get("scores"))
            for n, m in models.items():
                rec[n] = [round(float(x), 3) for x in m(im)[:6]]  # woman casual reveal manpart nude strong
            out.append(rec)

    covered = lambda s: s[0] >= 0.40 and s[5] >= a.strong
    print(f"{len(out)} FP reports with an image; covered at strong >= {a.strong}:")
    for n in models:
        by_cat = {}
        for rec in out:
            by_cat.setdefault(rec["cat"], [0, 0])
            by_cat[rec["cat"]][0] += covered(rec[n])
            by_cat[rec["cat"]][1] += 1
        detail = ", ".join(f"{c} {k}/{t}" for c, (k, t) in sorted(by_cat.items()))
        print(f"  {n}: {sum(covered(rec[n]) for rec in out)}/{len(out)}  ({detail})")
    with open(a.out, "w", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
