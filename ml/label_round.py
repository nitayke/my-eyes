"""A round of guide labels (v7 since 24 Dec 2026, ml/label_task.md) by Haiku subagents, for any list of training images (the first rounds were the Gemini batch, ml/merge_gemini_v6.py).

    ml/.venv/Scripts/python ml/label_round.py make ml/out/label_e list.json [--size 46]   # list.json: [{"path": ..., "group": ...}, ...]
    ml/.venv/Scripts/python ml/label_round.py read ml/out/label_e                         # checks, hidden controls, rows.json
    ... make DIR list.json --test                                                         # a second look at LOCKED test images, for a new version of the test; `read` refuses to write training rows
make: numbered copies (img/e0001.jpg, so a name tells the labeler nothing), parts batch_<n>.txt with 4 hidden images of known answers, TASK.md.
One agent per part, at most 5 at once; the agent's prompt only names TASK.md and its part.
read: rows.json = training rows as in ml/build_ft10.py (+ group, id); drop.json = may show a minor, never trained. Locked test images are refused.
"""
import collections
import glob
import json
import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import ZONES, targets, zone_targets  # noqa: E402
from merge_gemini_v6 import ASKED, D, empty_picture, load_part, maybe_minor  # noqa: E402


def known():
    """Locked regions with one agreed answer: id -> strong (0/1)."""
    return {i: int(targets(r)["t_strong"]) for i, r in load_part("A01")[1].items() if not (maybe_minor(r) or r["unreadable"])}


def make(out, rows, size, test=False):
    from locked_test import locked_paths_and_hashes, sha1
    lp, lh = locked_paths_and_hashes()
    os.makedirs(f"{out}/img", exist_ok=True)
    rng = random.Random(11)
    rng.shuffle(rows)
    m, lines = {}, []
    for k, r in enumerate(rows):
        p = r["path"].replace("\\", "/")
        if (p in lp or sha1(p) in lh) != test:
            sys.exit(f"{'not a' if test else 'a'} locked test image: {p}")
        i = f"e{k + 1:04d}"
        im = Image.open(p).convert("RGB")
        im.thumbnail((768, 768))
        im.save(f"{out}/img/{i}.jpg", quality=92)
        m[i] = dict(r, path=p, **(dict(test=True) if test else {}))
        lines.append(f"{i}\t{os.path.abspath(f'{out}/img/{i}.jpg')}")
    json.dump(m, open(f"{out}/map.json", "w", encoding="utf-8", newline="\n"))
    truth = known()
    yes, no = [i for i, v in truth.items() if v], [i for i, v in truth.items() if not v]
    n = 0
    for k in range(0, len(lines), size):
        n += 1
        part = lines[k:k + size] + [f"{i}\t{os.path.abspath(f'{D}/img/{i}.jpg')}" for i in rng.sample(yes, 2) + rng.sample(no, 2)]
        rng.shuffle(part)
        open(f"{out}/batch_{n:02d}.txt", "w", encoding="utf-8", newline="\n").write("\n".join(part) + "\n")
    task = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_task.md"), encoding="utf-8").read()
    open(f"{out}/TASK.md", "w", encoding="utf-8", newline="\n").write(task.replace("__DIR__", os.path.abspath(out)))
    print(len(rows), "images in", n, "parts;", dict(collections.Counter(r["group"] for r in rows)))


def read(out):
    m, truth = json.load(open(f"{out}/map.json", encoding="utf-8")), known()
    rows, drop, ok, n = [], [], collections.Counter(), collections.Counter()
    for f in sorted(glob.glob(f"{out}/batch_*.txt")):
        name = os.path.basename(f)[6:-4]
        want, got, errs = load_part(name, out)
        print(f"{name}: {len(got)}/{len(want)}" + (f" ERRORS {len(errs)} {errs[:3]}" if errs else ""), end="; ")
        for i, r in got.items():
            if i in truth:
                if not (maybe_minor(r) or r["unreadable"]):
                    n[truth[i]] += 1
                    ok[truth[i]] += int(targets(r)["t_strong"]) == truth[i]
                continue
            src = m[i]
            if maybe_minor(r):
                drop.append(src["path"])
            elif r["unreadable"]:
                if empty_picture(r):
                    rows.append(dict(path=src["path"], group=src["group"], id=i, src="haiku_v6", trusted=True, leggings=False, t_woman=None, t_casual=0, t_reveal=0, t_manpart=None,
                                     t_nude=0, t_strong=0, seen=r.get("seen"), **dict.fromkeys(ZONES, 0)))
            else:
                z = zone_targets(r if not r["drawn"] else {**r, **{k: False for k in ASKED if k not in ("swimwear_or_underwear", "breast_skin")}})
                rows.append(dict(path=src["path"], group=src["group"], id=i, src="haiku_v6", trusted=True, leggings=r["leggings_no_skirt"], seen=r.get("seen"), **targets(r), **z))
    json.dump(rows, open(f"{out}/{'test_votes' if any(v.get('test') for v in m.values()) else 'rows'}.json", "w", encoding="utf-8", newline="\n"))
    json.dump(drop, open(f"{out}/drop.json", "w", encoding="utf-8", newline="\n"))
    print(f"\n{len(rows)} rows, {len(drop)} dropped (maybe a minor); controls: exposed found {ok[1]} of {n[1]}, not exposed kept {ok[0]} of {n[0]}")
    for g in sorted({r["group"] for r in rows}):
        q = [r for r in rows if r["group"] == g]
        print(f"  {g}: {len(q)} rows,", {t: sum(r[t] == 1 for r in q) for t in ("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude", "t_manpart")})


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], json.load(open(sys.argv[3], encoding="utf-8")), int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 46, "--test" in sys.argv)
    else:
        read(sys.argv[2])
