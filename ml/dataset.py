"""Unified manifest of training images and their labels (docs/ml-modesty-plan.md §4, §6).

Targets (all for adults; nudity stays with NudeNet for now):
  t_woman   : a woman is visible (level 4)
  t_casual  : women >= casual (level 3)
  t_reveal  : women >= revealing (level 2)
  t_manpart : a man shirtless / swimwear / underwear
  t_nude    : explicit nudity (exposed breasts, genitals or buttocks), any gender; replaces NudeNet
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
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
ACTIVE_DIRS = ("ml/data/active", "ml/data/active5", "ml/data/active6")  # label-in-place dirs (map.json)
REV = ("swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin")


def from_classes(women, men):
    w, m = WOMEN.index(women), MEN.index(men)
    return dict(t_woman=int(w >= 1), t_casual=int(w >= 2), t_reveal=int(w >= 3), t_manpart=int(m >= 2),
                t_nude=int(w == 4 or m == 3))


def from_positives(r):
    t = dict.fromkeys(TARGETS)
    if any(r.get(k) for k in REV):
        t.update(t_woman=1, t_casual=1, t_reveal=1)
    elif r.get("upper_arm_skin") or r.get("above_knee"):
        t.update(t_woman=1, t_casual=1)
    if r.get("man_partial"):
        t["t_manpart"] = 1
    return t


def from_commons(r):
    """Commons category labels: positives are reliable; nothing else is known."""
    t = dict.fromkeys(TARGETS)
    if r["women"] in ("revealing", "nude"):
        t.update(t_woman=1, t_casual=1, t_reveal=1)
    if r["men"] in ("partial", "nude"):
        t["t_manpart"] = 1
    if "nude" in (r["women"], r["men"]):
        t["t_nude"] = 1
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
    for wd in ("ml/data/web_train", "ml/data/web_train2", "ml/data/web_train3", "ml/data/active3", "ml/data/active4",
               "ml/data/openverse"):  # web crops; active3/4 = OI picks; openverse = fetch_openverse.py
        if os.path.isdir(f"{wd}/img"):  # the teacher fills the targets
            for f in sorted(os.listdir(f"{wd}/img")):
                add(f"{wd}/img/{f}", "web", dict.fromkeys(TARGETS), False)
        for r in _jsonl(f"{wd}/labels_gemini_v2.jsonl"):
            if "women" in r and not r.get("drop"):
                add(f"{wd}/img/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"]), True)
            elif r.get("drop") and "error" not in r:
                rows.pop(f"{wd}/img/{r['id']}.jpg", None)
    for r in _jsonl("ml/data/commons/labels.jsonl"):
        if not is_holdout(r["path"]):
            add(r["path"], "commons", from_commons(r), False)
    if os.path.exists("ml/data/men/pool.json"):  # man-only photos; the teacher fills the targets
        for q in json.load(open("ml/data/men/pool.json")):
            add(q, "men_pool", dict(dict.fromkeys(TARGETS), t_woman=None), False)
    for r in _jsonl("ml/data/men/labels_gemini_v2.jsonl"):
        if "women" in r and not r.get("drop"):
            add(f"ml/data/men/img/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"]), True)
        elif r.get("drop") and "error" not in r:
            rows.pop(f"ml/data/men/img/{r['id']}.jpg", None)
    for ad in ACTIVE_DIRS:  # picks labeled in place (pick_active.py)
        amap = json.load(open(f"{ad}/map.json")) if os.path.exists(f"{ad}/map.json") else {}
        for r in _jsonl(f"{ad}/labels_gemini_v2.jsonl"):
            src = amap.get(r["id"])
            if src and "women" in r and not r.get("drop"):
                add(src, "gemini", from_classes(r["women"], r["men"]), True)
            elif src and r.get("drop") and "error" not in r:
                rows.pop(src, None)
    # Gemini-labeled (trusted). Drop minors.
    for p, d in (("ml/data/openimages/labels_gemini.jsonl", "ml/data/openimages/img"),
                 ("ml/data/fashionpedia/pilot_gemini_v2.jsonl", "ml/data/fashionpedia/img512")):
        for r in _jsonl(p):
            if "women" in r and not r.get("drop"):
                add(f"{d}/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"]), True)
            elif r.get("drop") and "error" not in r:
                rows.pop(f"{d}/{r['id']}.jpg", None)
    return list(rows.values())


def is_holdout(path):
    """Every 6th Commons file (stable hash) is held out as the nudity/topless test set."""
    import zlib
    return zlib.crc32(path.encode()) % 6 == 0


def commons_test():
    return [dict(path=r["path"], **from_commons(r)) for r in _jsonl("ml/data/commons/labels.jsonl")
            if is_holdout(r["path"])]


def nude_test():
    """Dedicated nudity test (ml/fetch_nudity_test.py): t_nude only. Test only; never in build()."""
    return [dict(path=r["path"], group=r["group"], t_nude=r["t_nude"])
            for r in _jsonl("ml/data/nude_test/labels.jsonl")]


def nude_screen_test():
    """nude_test images pasted into synthetic phone layouts (ml/make_screen_test.py). Test only."""
    return [dict(path=r["path"], group=r["group"], layout=r["layout"], t_nude=r["t_nude"])
            for r in _jsonl("ml/data/nude_screen_test/labels.jsonl")]


def feed_test(sets=("feed", "feed2", "web_test", "web_test2", "web_test3")):
    """Feed regions where two Gemini models agree (v2). Test only; never in build().
    First model gemini-3.6-flash; second gemini-3.7-flash (sets up to web_test3) or, from 3 Dec 2026 on
    (user's cost decision), gemini-3.5-flash-lite."""
    out = []
    for name in sets:
        a = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.6-flash.jsonl")}
        b = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.7-flash.jsonl")
             or _jsonl(f"ml/data/{name}/labels_v2_gemini-3.5-flash-lite.jsonl")}
        for i in sorted(a):
            if i in b and "women" in a[i] and a[i].get("women") == b[i].get("women") and a[i].get("men") == b[i].get("men"):
                out.append(dict(path=f"ml/data/{name}/img/{i}.jpg", **from_classes(a[i]["women"], a[i]["men"])))
    return out + commons_test()


if __name__ == "__main__":
    from collections import Counter
    rows = build()
    print(len(rows), Counter(r["src"] for r in rows))
    for t in TARGETS:
        print(t, Counter(str(r[t]) for r in rows))
