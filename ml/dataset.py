"""Unified manifest of training images and their labels (docs/ml-modesty-plan.md §4, §6).

Targets (all for adults; nudity stays with NudeNet for now):
  t_woman   : a woman is visible (level 4)
  t_casual  : women >= casual (level 3)
  t_reveal  : women >= revealing (level 2)
  t_manpart : a man shirtless / swimwear / underwear
Each target is 1 / 0 / None (unknown). Sources and how they set targets:
  - gemini (v1 classes or v2 visible-skin): every target known;
  - fashionpedia mapped human attributes: positives only (absence is not evidence, see pilot1.py);
  - Open Images human image labels / boxes: positives only.
The feed dumps are NEVER in here: they are the test set.
"""
import json
import os

WOMEN = ["none", "modest", "casual", "revealing", "nude"]
MEN = ["none", "dressed", "partial", "nude"]
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart"]
REV = ("swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin")


def from_classes(women, men):
    w, m = WOMEN.index(women), MEN.index(men)
    return dict(t_woman=int(w >= 1), t_casual=int(w >= 2), t_reveal=int(w >= 3), t_manpart=int(m >= 2))


def from_positives(r):
    t = dict.fromkeys(TARGETS)
    if any(r.get(k) for k in REV):
        t.update(t_woman=1, t_casual=1, t_reveal=1)
    elif r.get("upper_arm_skin") or r.get("above_knee"):
        t.update(t_woman=1, t_casual=1)
    if r.get("man_partial"):
        t["t_manpart"] = 1
    return t


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def build():
    rows = {}

    def add(path, src, t, trusted):
        if os.path.exists(path):
            old = rows.get(path)
            if old is None or (trusted and not old["trusted"]):
                rows[path] = dict(path=path, src=src, trusted=trusted, **t)

    for r in _jsonl("ml/data/fashionpedia/labels_all.jsonl"):
        add(f"ml/data/fashionpedia/img512/{r['id']}.jpg", "fp", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_train.jsonl"):
        add(f"ml/data/openimages/img_train/{r['id']}.jpg", "oi_train", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_boxes.jsonl"):
        add(f"ml/data/openimages/img_train/{r['id']}.jpg", "oi_box", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_nopeople.jsonl"):
        add(f"ml/data/openimages/img_neg/{r['id']}.jpg", "oi_neg", dict.fromkeys(TARGETS, 0), True)
    amap = json.load(open("ml/data/active/map.json")) if os.path.exists("ml/data/active/map.json") else {}
    for r in _jsonl("ml/data/active/labels_gemini_v2.jsonl"):  # active-learning picks: label in place
        src = amap.get(r["id"])
        if src and "women" in r and not r.get("drop"):
            add(src, "gemini", from_classes(r["women"], r["men"]), True)
        elif src and r.get("drop"):
            rows.pop(src, None)
    # Gemini-labeled (trusted). Drop minors.
    for p, d in (("ml/data/openimages/labels_gemini.jsonl", "ml/data/openimages/img"),
                 ("ml/data/fashionpedia/pilot_gemini_v2.jsonl", "ml/data/fashionpedia/img512")):
        for r in _jsonl(p):
            if "women" in r and not r.get("drop"):
                add(f"{d}/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"]), True)
            elif r.get("drop"):
                rows.pop(f"{d}/{r['id']}.jpg", None)
    return list(rows.values())


def feed_test():
    """Feed regions where two Gemini models agree (v2). Test only."""
    a = {r["id"]: r for r in _jsonl("ml/data/feed/labels_v2_gemini-3.6-flash.jsonl")}
    b = {r["id"]: r for r in _jsonl("ml/data/feed/labels_v2_gemini-3.7-flash.jsonl")}
    out = []
    for i in sorted(a):
        if i in b and a[i].get("women") == b[i].get("women") and a[i].get("men") == b[i].get("men"):
            out.append(dict(path=f"ml/data/feed/img/{i}.jpg", **from_classes(a[i]["women"], a[i]["men"])))
    return out


if __name__ == "__main__":
    from collections import Counter
    rows = build()
    print(len(rows), Counter(r["src"] for r in rows))
    for t in TARGETS:
        print(t, Counter(str(r[t]) for r in rows))
