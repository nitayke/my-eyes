"""Unified manifest of training images and their labels (docs/ml-modesty-plan.md §4, §6).

Targets (all for adults; nudity stays with NudeNet for now):
  t_woman   : a woman is visible (level 4)
  t_casual  : women >= casual (level 3)
  t_reveal  : women >= revealing (level 2)
  t_manpart : a man shirtless / swimwear / underwear
  t_nude    : explicit nudity (exposed breasts, genitals or buttocks), any gender; replaces NudeNet
  t_strong  : (v4, agreed 3 Dec 2026) a woman strongly revealing: swimwear/underwear, belly, cleavage or
              upper thigh, or nude; i.e. level 2 except "bare shoulders only". Appended LAST so index 4 is
              still t_nude for 5-output models. Needs the v2 visible-skin answers; class-only labels give
              0 below "revealing", 1 for nude, unknown for "revealing".
Each target is 1 / 0 / None (unknown). Sources and how they set targets:
  - gemini (v1 classes or v2 visible-skin): every target known;
  - fashionpedia mapped human attributes: positives only (absence is not evidence, see pilot1.py);
  - Open Images human image labels / boxes: positives only.
The feed dumps are NEVER in here: they are the test set.

Evaluation sets are split in two parts by group (part_of): "dev" for every decision (checkpoint
selection, thresholds, ablations) and "test", locked, for final reports only. Choose with the
environment variable EVAL_PART=dev (default) / test / all. Results before 3 Dec 2026 used "all".
"""
import json
import os
import re
import zlib

WOMEN = ["none", "modest", "casual", "revealing", "nude"]
MEN = ["none", "dressed", "partial", "nude"]
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"]
# Per-zone targets (levels.ZONES, guide v4): known only where visible-skin answers exist (Gemini v2,
# Claude, Fashionpedia/OI positives). Teachers/students trained with OUTPUTS=zones append them after TARGETS.
from levels import ZONES, zone_targets  # noqa: E402
ZONE_TARGETS = list(ZONES)
ALL_TARGETS = TARGETS + ZONE_TARGETS
ZONE_DIRS = ("ml/data/zones_claude", "ml/data/zones_claude2", "ml/data/zones_claude3", "ml/data/zones_claude4",
             "ml/data/zones_claude5", "ml/data/ext_openverse_nude")  # pick_zones.py / make_cut_pool.py / pick_v5.py (guide v5) pools
ACTIVE_DIRS = ("ml/data/active", "ml/data/active5", "ml/data/active6", "ml/data/active7")  # label-in-place dirs (map.json)
REV = ("swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin")
STRONG = ("swimwear_or_underwear", "belly_skin", "cleavage", "upper_thigh_skin")  # REV without shoulders


def strong_of(women, a=None):
    """t_strong from the class and, when present, the v2 visible-skin answers `a`."""
    if women == "nude":
        return 1
    if women != "revealing":
        return 0
    if a and "swimwear_or_underwear" in a:
        return int(any(a.get(k) for k in STRONG))
    return None


def from_classes(women, men, a=None):
    w, m = WOMEN.index(women), MEN.index(men)
    t = dict(t_woman=int(w >= 1), t_casual=int(w >= 2), t_reveal=int(w >= 3), t_manpart=int(m >= 2),
             t_nude=int(w == 4 or m == 3), t_strong=strong_of(women, a))
    if w <= 1:                                   # no woman / a modest woman: no zone is bare
        t.update(dict.fromkeys(ZONE_TARGETS, 0))
    elif a and "swimwear_or_underwear" in a:     # v2 visible-skin answers
        t.update(zone_targets(a))
        if w == 2:                               # casual: no level-2 zone
            t.update({z: 0 for z in ("z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up")})
    if w == 2 and not (a and a.get("above_knee")):
        t["t_casual"] = None  # a short sleeve alone (no level since 23 Dec 2026) or an unknown reason; the neckline was not asked
    return t


def from_positives(r):
    t = dict.fromkeys(TARGETS)
    t.update(zone_targets(r, positives_only=True))
    if any(r.get(k) for k in REV):
        t.update(t_woman=1, t_casual=1, t_reveal=1)
        if any(r.get(k) for k in STRONG):
            t["t_strong"] = 1
    elif r.get("above_knee"):
        t.update(t_woman=1, t_casual=1)
    elif r.get("upper_arm_skin"):
        t["t_woman"] = 1  # a short sleeve alone is covered at no level (user, 23 Dec 2026)
    if r.get("man_partial"):
        t["t_manpart"] = 1
    return t


def from_commons(r):
    """Commons category labels: positives are reliable; nothing else is known."""
    t = dict.fromkeys(TARGETS)
    if r["women"] in ("revealing", "nude"):
        t.update(t_woman=1, t_casual=1, t_reveal=1)
        if r["women"] == "nude" or r.get("group") == "bikini":
            t["t_strong"] = 1  # Commons "Bikinis" = swimwear
    if r["men"] in ("partial", "nude"):
        t["t_manpart"] = 1
    if "nude" in (r["women"], r["men"]):
        t["t_nude"] = 1
    return t


def from_explicit(r):
    """explicit_label_merge.py rows: only nudity is answered; a male group with genitals shows a man's genitals."""
    t = dict.fromkeys(TARGETS)
    t["t_nude"] = r["t_nude"]
    if r["genitals"] and r["group"].startswith("male"):
        t["t_manpart"] = 1
    return t


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


# Hard-case packs shown more often in training (15 Dec 2026: ~0.4% of ~190k rows would drown otherwise).
# Only TRUSTED (Gemini-labeled) rows are boosted: boosting teacher-filled rows would amplify the teacher's own error.
BOOST_BUCKETS = {"men_skin2": 5.0, "men_dressed2": 5.0}  # Openverse buckets (fetch_openverse.py)


def boost_map():
    """path -> repeat factor for the hard-case packs (see BOOST_BUCKETS)."""
    out = {}
    for r in _jsonl("ml/data/openverse/meta.jsonl"):
        f = BOOST_BUCKETS.get(r.get("bucket"))
        if f:
            out[f"ml/data/openverse/img/{r['id']}.jpg"] = f
    return out


def build(exclude_leaks=True):
    """Training rows. Rows listed in ml/out/test_leak.json (near-copies or same photo series as an
    evaluation image, ml/test_leak.py) are dropped unless exclude_leaks=False."""
    rows = {}

    def add(path, src, t, trusted):
        if os.path.exists(path):
            old = rows.get(path)
            if old is None or (trusted and not old["trusted"]):
                rows[path] = dict(path=path, src=src, trusted=trusted, **{**dict.fromkeys(ZONE_TARGETS), **t})

    for r in _jsonl("ml/data/fashionpedia/labels_all.jsonl"):
        add(f"ml/data/fashionpedia/img512/{r['id']}.jpg", "fp", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_train.jsonl"):
        add(f"ml/data/openimages/img_train/{r['id']}.jpg", "oi_train", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_boxes.jsonl"):
        add(f"ml/data/openimages/img_train/{r['id']}.jpg", "oi_box", from_positives(r), False)
    for r in _jsonl("ml/data/openimages/labels_nopeople.jsonl"):
        add(f"ml/data/openimages/img_neg/{r['id']}.jpg", "oi_neg", dict.fromkeys(ALL_TARGETS, 0), True)
    for wd in ("ml/data/web_train", "ml/data/web_train2", "ml/data/web_train3", "ml/data/active3", "ml/data/active4",
               "ml/data/openverse"):  # web crops; active3/4 = OI picks; openverse = fetch_openverse.py
        if os.path.isdir(f"{wd}/img"):  # the teacher fills the targets
            for f in sorted(os.listdir(f"{wd}/img")):
                add(f"{wd}/img/{f}", "web", dict.fromkeys(TARGETS), False)
        for r in _jsonl(f"{wd}/labels_gemini_v2.jsonl"):
            if "women" in r and not r.get("drop"):
                add(f"{wd}/img/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"], r), True)
            elif r.get("drop") and "error" not in r:
                rows.pop(f"{wd}/img/{r['id']}.jpg", None)
    for r in _jsonl("ml/data/commons/labels.jsonl"):
        if not is_holdout(r["path"]):
            add(r["path"], "commons", from_commons(r), False)
    for r in _jsonl("ml/data/ext_commons2/labels.jsonl"):  # 2nd Commons pull (4 Dec), disjoint from nude_test; training only
        add(r["path"], "commons2", from_commons(r), False)
    for r in _jsonl("ml/data/ext_explicit_train/labels.jsonl"):  # male genital close-ups, 2 Gemini votes (fetch_explicit_train.py)
        add(r["path"], "explicit_train", from_explicit(r), True)
    for r in _jsonl("ml/data/synth_misalign/labels.jsonl"):  # misaligned chat crops (make_misaligned_crops.py); 1s unknown
        add(r["path"], "misalign", {t: r.get(t) for t in ALL_TARGETS}, True)
    for r in _jsonl("ml/data/synth_neg/labels.jsonl"):  # flat / placeholder / UI negatives (make_flat_negatives.py)
        add(r["path"], "synth_neg", {t: 0 for t in ALL_TARGETS}, True)
    for r in _jsonl("ml/data/ext_nude_synth/labels.jsonl"):  # nude-vs-swimwear phone-layout crops (phone_synth --nude), train sources only
        add(r["path"], "nude_synth", {t: r.get(t) for t in TARGETS}, True)
    if os.path.exists("ml/data/men/pool.json"):  # man-only photos; the teacher fills the targets
        for q in json.load(open("ml/data/men/pool.json")):
            add(q, "men_pool", dict(dict.fromkeys(TARGETS), t_woman=None), False)
    for r in _jsonl("ml/data/men/labels_gemini_v2.jsonl"):
        if "women" in r and not r.get("drop"):
            add(f"ml/data/men/img/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"], r), True)
        elif r.get("drop") and "error" not in r:
            rows.pop(f"ml/data/men/img/{r['id']}.jpg", None)
    for ad in ACTIVE_DIRS:  # picks labeled in place (pick_active.py)
        amap = json.load(open(f"{ad}/map.json")) if os.path.exists(f"{ad}/map.json") else {}
        # labels_gemini_v2.jsonl: Gemini; labels_claude.jsonl: visual labels by Claude (single labeler, not
        # checked by a second model: training only, never a test set)
        for lf, src_name in (("labels_gemini_v2.jsonl", "gemini"), ("labels_claude.jsonl", "claude")):
            for r in _jsonl(f"{ad}/{lf}"):
                src = amap.get(r["id"])
                if src and "women" in r and not r.get("drop"):
                    if src_name == "claude" and not r.get("verified"):
                        continue  # visual labels: only the self-check agreed rows are used
                    add(src, src_name, from_classes(r["women"], r["men"], r), True)
                elif src and r.get("drop") and "error" not in r:
                    rows.pop(src, None)
    # Gemini-labeled (trusted). Drop minors.
    for p, d in (("ml/data/openimages/labels_gemini.jsonl", "ml/data/openimages/img"),
                 ("ml/data/fashionpedia/pilot_gemini_v2.jsonl", "ml/data/fashionpedia/img512")):
        for r in _jsonl(p):
            if "women" in r and not r.get("drop"):
                add(f"{d}/{r['id']}.jpg", "gemini", from_classes(r["women"], r["men"], r), True)
            elif r.get("drop") and "error" not in r:
                rows.pop(f"{d}/{r['id']}.jpg", None)
    for zd in ZONE_DIRS:  # Claude zone labels (guide v4, 2 votes): agreed fields override or add rows
        for path, t in zone_votes(zd).items():
            if t is None:
                rows.pop(path, None)  # minor / skip, and the photo a cut crop came from
                rows.pop(_crop_src(zd).get(path, ""), None)
            elif path in rows:
                rows[path].update({k: v for k, v in t.items() if v is not None})
                rows[path]["trusted"] = True
            elif os.path.exists(path):  # new images (cut crops, ext_web4 phone-layout crops)
                rows[path] = dict(path=path, src="zones_claude", trusted=True,
                                  **{**dict.fromkeys(ALL_TARGETS), **t})
    if exclude_leaks and os.path.exists("ml/out/test_leak.json"):
        leaks = json.load(open("ml/out/test_leak.json"))["paths"]
        for p in leaks:
            rows.pop(p, None)
    # Opt-in prune list of over-represented rows (ml/data_prune.py): DATA_DROP=ml/out/data_drop.json
    if os.environ.get("DATA_DROP"):
        for p in json.load(open(os.environ["DATA_DROP"]))["paths"]:
            rows.pop(p, None)
    # The locked test set (ml/locked_test.py) never trains, whatever folder a file sits in.
    from locked_test import locked_paths_and_hashes
    locked, _ = locked_paths_and_hashes()
    for p in [p for p in rows if p.replace("\\", "/") in locked]:
        rows.pop(p)
    return list(rows.values())


def _crop_src(d):
    return {r["path"]: r["src"] for r in _jsonl(f"{d}/pool.jsonl") if r.get("src")}


def zone_votes(d="ml/data/zones_claude"):
    """Two independent Claude votes per image (ml/pick_zones.py pool, docs/labeling-guide.md v4) ->
    {path: targets}. A field counts only where both votes agree; a level target is known only when every
    zone it depends on is agreed or one agreed zone already makes it 1. None = drop (minor, skip)."""
    from levels import L2_ZONES, L3_ZONES, NO_LEVEL_ZONES, strong_from_agreed
    pool = {r["id"]: r["path"] for r in _jsonl(f"{d}/pool.jsonl")}
    A, B = {}, {}
    for v, D in (("A", A), ("B", B)):
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.startswith(f"vote{v}_") and f.endswith(".jsonl"):
                D.update({r["id"]: r for r in _jsonl(f"{d}/{f}")})
    out = {}
    for i in set(A) | set(B):  # one vote only (a batch the second labeler has not done yet): use it alone
        if i not in pool:
            continue
        a, b = A.get(i) or B[i], B.get(i) or A[i]
        exposed = any(v.get(k) for v in (a, b) for k in ("nudity", "swimwear_or_underwear", "man_nude"))
        if (a.get("skip") or b.get("skip") or "yes" in (a.get("minor"), b.get("minor"))
                or (exposed and "unclear" in (a.get("minor"), b.get("minor")))):
            out[pool[i]] = None
            continue
        if a.get("unreadable") or b.get("unreadable"):
            continue
        agreed = {k: bool(a.get(k)) for k in a if k in b and not isinstance(a.get(k), str) and bool(a.get(k)) == bool(b.get(k))}
        drawn = bool(agreed.get("drawn"))
        if drawn:  # guide v5: a drawing counts only for nudity and the strong zones below
            agreed.update({z: False for z in L2_ZONES + L3_ZONES + NO_LEVEL_ZONES if z not in ("swimwear_or_underwear", "breast_skin")})
        t = zone_targets(agreed)
        notes = f"{a.get('note', '')} {b.get('note', '')}".lower()
        if t["z_chest"] == 0 and any(w in notes for w in ("strapless", "sweetheart", "tube", "off-the-shoulder", "off shoulder", "bandeau")):
            t["z_chest"] = None  # wave 1 (guide before 4 Dec 14:00) missed these necklines: unknown, not 0

        def level(zones):
            vals = [agreed.get(z) for z in zones]
            return 1 if any(v is True for v in vals) else (0 if all(v is False for v in vals) else None)
        # guide v5 votes also answer implied_nudity (level 1); v4 votes do not, so it is not required there
        nude = level(("nudity", "implied_nudity") if "implied_nudity" in a and "implied_nudity" in b else ("nudity",))
        t["t_nude"] = 1 if nude or agreed.get("man_nude") else (0 if nude == 0 and agreed.get("man_nude") is False else None)
        t["t_reveal"] = 1 if nude else level(L2_ZONES) if nude == 0 else None
        t["t_strong"] = 1 if nude else strong_from_agreed(agreed) if nude == 0 else None
        l3 = level(L3_ZONES)
        t["t_casual"] = 1 if (t["t_reveal"] or l3) else (0 if t["t_reveal"] == 0 and l3 == 0 else None)
        wv = a.get("woman_visible") if a.get("woman_visible") == b.get("woman_visible") else None
        if drawn and wv is not None:
            wv = "none"
        t["t_woman"] = 1 if (t["t_casual"] or (wv not in (None, "none"))) else (0 if wv == "none" else None)
        mp = [agreed.get("man_partial"), agreed.get("man_nude")]
        t["t_manpart"] = 1 if any(v is True for v in mp) else (0 if all(v is False for v in mp) else None)
        out[pool[i]] = t
    return out


def series(stem):
    """Photo-series key of a Commons-style file name: trailing numbers and separators dropped,
    so 'aktstudien-by-RalfR-22' and '...-RalfR-30' (same shoot) share one key."""
    k = re.sub(r"[\W_\d]+$", "", stem.lower())
    return k or stem.lower()


def group_key(path, src=None):
    """Rows with one key come from one screen, one web page or one photo series (near-copies):
    they always land in the same evaluation part."""
    p = (src or path).replace("\\", "/").split("/")
    d, stem = p[2] if len(p) > 3 else "", os.path.splitext(p[-1])[0]
    if d in ("feed", "feed2"):
        return d + "/" + re.sub(r"_r\d+(_region)?$", "", stem)      # one phone screen
    if d.startswith("web_test"):
        return d + "/" + stem.split("_")[0]                             # one web page (wNN)
    return "series/" + series(stem)                                     # commons, nude_test, screens


def part_of(path, src=None):
    return "dev" if zlib.crc32(group_key(path, src).encode()) % 2 == 0 else "test"


def eval_part():
    v = os.environ.get("EVAL_PART", "dev")
    assert v in ("dev", "test", "all"), v
    return v


def _in_part(rows, part=None):
    part = part or eval_part()
    for r in rows:
        r.setdefault("part", part_of(r["path"], r.get("src")))
    return rows if part == "all" else [r for r in rows if r["part"] == part]


def is_holdout(path):
    """Every 6th Commons file (stable hash) is held out as the nudity/topless test set."""
    import zlib
    return zlib.crc32(path.encode()) % 6 == 0


def commons_test(part=None):
    return _in_part([dict(path=r["path"], **from_commons(r)) for r in _jsonl("ml/data/commons/labels.jsonl")
                     if is_holdout(r["path"])], part)


def nude_test(part=None):
    """Dedicated nudity test (ml/fetch_nudity_test.py): t_nude only. Test only; never in build()."""
    return _in_part([dict(path=r["path"], group=r["group"], t_nude=r["t_nude"])
                     for r in _jsonl("ml/data/nude_test/labels.jsonl") if os.path.exists(r["path"])], part)
    # 11 files that may show a minor were deleted on 20 Dec 2026 (locked v3 review): skipped, never an error


def explicit_test(part=None):
    """Explicit content (sex acts, masturbation, genitals) from Commons (ml/fetch_explicit_test.py), labeled in
    Antigravity (ml/explicit_label_merge.py). Mostly positives: pair with nude_test negatives for false covers.
    Test only; never in build()."""
    return _in_part([dict(path=r["path"], group=r["group"], t_nude=r["t_nude"], genitals=r["genitals"],
                          sex_act=r["sex_act"]) for r in _jsonl("ml/data/explicit_test/labels.jsonl")], part)


def nude_screen_test(part=None):
    """nude_test images pasted into synthetic phone layouts (ml/make_screen_test.py). Test only.
    Each layout follows the part of its source photo."""
    return _in_part([dict(path=r["path"], src=r.get("src"), group=r["group"], layout=r["layout"], t_nude=r["t_nude"])
                     for r in _jsonl("ml/data/nude_screen_test/labels.jsonl") if os.path.exists(r["path"])], part)


def nude_test_hr(part=None):
    """nude_test re-downloaded at max side 1600 (ml/fetch_nude_test_hr.py; src512 = the 512 px copy). Test only."""
    return _in_part([dict(path=r["path"], src512=r["src512"], group=r["group"], t_nude=r["t_nude"])
                     for r in _jsonl("ml/data/nude_test_hr/labels.jsonl")], part)


def nude_screen_test_hr(part=None):
    """nude_test_hr photos in full 1080x2460 phone screens (ml/make_screen_test_hr.py); box = the pasted photo.
    Test only; each screen follows the part of its source photo."""
    return _in_part([dict(path=r["path"], src=r["src"], group=r["group"], layout=r["layout"], t_nude=r["t_nude"],
                          box=r["box"]) for r in _jsonl("ml/data/nude_screen_test_hr/labels.jsonl")], part)


def nude_screen_oracle_hr(part=None, kind=None):
    """Oracle crops of the hr screens (a perfect region splitter): kind "tight" = the photo box, "margin" = box +
    seeded 5-15% UI margin per side; None = both. Test only."""
    return _in_part([dict(path=r["path"], src=r["src"], screen=r["screen"], group=r["group"], layout=r["layout"],
                          t_nude=r["t_nude"], kind=r["kind"])
                     for r in _jsonl("ml/data/nude_screen_test_hr/oracle.jsonl") if kind in (None, r["kind"])], part)


def nude_screen_regions_hr(part=None):
    """PhotoRegions crops of the hr screens (ml/screen_regions_hr.py, regenerated when the splitter changes).
    t_nude = 1 only for a region holding >= 50% of a nude photo's box. Test only."""
    return _in_part([dict(path=r["path"], src=r["src"], screen=r["screen"], group=r["group"], layout=r["layout"],
                          t_nude=r["t_nude"], has_photo=r["has_photo"], photo_frac=r["photo_frac"])
                     for r in _jsonl("ml/data/nude_screen_test_hr/regions.jsonl")], part)


def feed_test(sets=("feed", "feed2", "web_test", "web_test2", "web_test3"), part=None):
    """Feed regions where two Gemini models agree (v2). Test only; never in build().
    First model gemini-3.6-flash; second gemini-3.7-flash (sets up to web_test3) or, from 3 Dec 2026 on
    (user's cost decision), gemini-3.5-flash-lite."""
    from make_review import human as _human
    human = _human()   # a person's labels (ml/make_review.py) win, also on rows the models disagree on
    out = []
    for name in sets:
        a = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.6-flash.jsonl")}
        b = {r["id"]: r for r in _jsonl(f"ml/data/{name}/labels_v2_gemini-3.7-flash.jsonl")
             or _jsonl(f"ml/data/{name}/labels_v2_gemini-3.5-flash-lite.jsonl")}
        for i in sorted(a):
            h = human.get(f"{name}/{i}")
            if h:
                t = from_classes(h[0], h[1])
                if h[0] == "revealing" and h[2] is not None:
                    t["t_strong"] = h[2]
                out.append(dict(path=f"ml/data/{name}/img/{i}.jpg", human=True, **t))
            elif i in b and "women" in a[i] and a[i].get("women") == b[i].get("women") and a[i].get("men") == b[i].get("men"):
                t = from_classes(a[i]["women"], a[i]["men"], a[i])
                if t["t_strong"] != from_classes(b[i]["women"], b[i]["men"], b[i])["t_strong"]:
                    t["t_strong"] = None  # the two labelers disagree on strong vs shoulders-only
                out.append(dict(path=f"ml/data/{name}/img/{i}.jpg", **t))
    return _in_part(out, part) + commons_test(part)


if __name__ == "__main__":
    from collections import Counter
    rows = build()
    print(len(rows), Counter(r["src"] for r in rows))
    for t in ALL_TARGETS:
        print(t, Counter(str(r[t]) for r in rows))
