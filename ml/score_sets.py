"""Score the nudity test sets (nude_test, nude_screen_test) with students / teachers and save
{path: [5 outputs]} files that ml/nude_eval.py reads with --scores NAME=file.

    ml/.venv/Scripts/python ml/score_sets.py ml/out/scores v3=ml/out/student_v3/out/best.pt v4l=ml/out/student_v4l/out/best.pt@large ft2=teacher:ml/out/ft2/ft_last.pt
Writes <out>/<NAME>_nude.json. Students score the whole image; teachers too (no corner tiles since 10 Dec 2026).
"""
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import nude_screen_test, nude_test  # noqa: E402
from phone_eval import student, teacher  # noqa: E402


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    paths = sorted({r["path"] for r in nude_test(part="all") + nude_screen_test(part="all")})
    print(len(paths), "images", flush=True)
    for spec in sys.argv[2:]:
        name, v = spec.split("=", 1)
        f = teacher(v[8:]) if v.startswith("teacher:") else student(v)
        res = {}
        for k, p in enumerate(paths):
            try:
                res[p] = [round(float(x), 4) for x in f(Image.open(p).convert("RGB"))[:5]]
            except OSError:
                continue
            if k % 200 == 0:
                print(name, k, flush=True)
        json.dump(res, open(f"{out}/{name}_nude.json", "w"))
        print("wrote", name, len(res), flush=True)


if __name__ == "__main__":
    main()
