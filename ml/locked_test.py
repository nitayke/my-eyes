"""Locked test set (user, 19 Dec 2026): one frozen list of images + labels that every model is measured on.

    ml/.venv/Scripts/python -I ml/locked_test.py build            # once; refuses to overwrite an existing version
    ml/.venv/Scripts/python -I ml/locked_test.py eval f13=ml/out/f13_mv4s_ta_f11_ft8_30ep/best_ema.pt \
        ft8=teacher:ml/out/ft8/ft_last.pt [--part dev|test|all]

The manifest ml/locked_test_v1.jsonl (in git: paths, sha1, labels; no images) freezes:
  - feed_test dev+test (the user's old phone dumps + web crops; two agreeing Gemini labels)
  - nude_test + explicit_test dev+test (Commons holdout / explicit test: L1 positives and swimwear/lingerie negatives)
  - the labeled phone regions (label_set + label_set_r3, labels_v4; all dev)
  - field FP reports with an image (ml/data/collector/*, split "test"): the user's own "this should not be covered"
Every file is checked against its sha1 before scoring: a changed or missing file is an error, never silently skipped.
A label change or a new source makes v2 (a new file); v1 numbers stay comparable forever.
v2 (20 Dec 2026) = v1 + ml/locked_test_fixes_v2.jsonl (relabels and drops after a Gemini Pro review, one vote,
ml/out/locked_v2_review): `build --version v2`.
v3 (20 Dec 2026) = v2 + ml/locked_test_fixes_v3.jsonl (review of all remaining nude_test hard negatives and the no_person
rows f13 covered, ml/out/locked_v3_review).
v4 (22 Dec 2026) = v3 + new rows (`add_v4`): real phone regions of 52 public searches (YouTube, TikTok, Google Images,
Commons; apps/android-spike/tools/collect_v4.sh + ml/v4_prep.py, split by query, one Sonnet vote per region, guide v5)
and the domain-gap test split (ml/data/domain_gap: Sonnet labels where people are possible, else no_person).
v5 (22 Dec 2026) = v4 + ml/locked_test_fixes_v5.jsonl: a blind second Sonnet vote on the 173 phone4 test rows where
ft8 disagreed with the label; 17 relabeled where vote 2 sided with ft8, 1 dropped (possible minor). Pick the version with --version (default: the newest).
v6 (24 Dec 2026) = v5 + ml/locked_test_fixes_v6.jsonl: the level-3 definition of 23 Dec 2026 on the phone4 regions. Only `t_casual` changes, on 68 rows:
55 short-sleeve-only women are no longer level 3, 13 in leggings or tights without a skirt are (asked on 148 sportswear regions only). Level 1 and
level 2 labels are v5's; the 55 count as modest women now. The older sets (feed, phone) keep the old level-3 label: their answers do not separate sleeves.
v7 (24 Dec 2026) = v6 + ml/locked_test_fixes_v7.jsonl: a blind second look (Haiku; the disputed ones decided by the main session) at the nudity positives that
a model doubts or the not-nude rows it covers (261 with controls) and at the screen regions where the average of the five teachers disagrees with the level-2
label (280 with controls). Rows of nudity got `nude_kind`: real, real_small, implied, string (a thong-type garment: nudity only because more than half of a
buttock is bare). "borderline" and "unknown" rows count in no number. Rows that may show a minor are out. Only rows on which a model disagreed were checked,
so v7 is kinder to every model than v6: compare models on it, do not compare a v7 number with a v6 number.
v8 (25 Dec 2026) = v7 + ml/locked_test_fixes_v8.jsonl: guide v7 (a part of a body with no clue that it is a woman's is not a woman) on the 245 phone regions whose old label may rest on such a part:
two Haiku votes, and the main session looked at every change that both made (of 27 that both moved out of level 2 it kept 6 and put 9 aside as borderline: Haiku misses small exposures). 28 level-2 regions
are gone from the positives (10 to "no person", 2 to level 3, 12 borderline, 4 may show a minor) and 2 came in. `slice`: limb_unknown = parts without a clue (must not be covered), limb_woman = parts that are clearly a woman's (must be).
v9 (26 Dec 2026) = v8 + ml/locked_test_fixes_v9.jsonl: guide v8 (user, 26 Dec 2026): a thong is level 2 (51 thong-only nude rows: 44 tagged `nude_kind=string` in v7 + 7 v2-reviewed thong-only rows move from `nude` to `l2_strong`, `t_nude=0, t_strong=1`; a man's bare buttocks with a thong stay nudity: 2 rows), and an open back alone is level 3 (23 `back_skin`-only `l2_strong` rows move to `shoulders` or `level3_only`, `t_strong=0`).
v10 (27 Dec 2026) = v9 + ml/locked_test_fixes_v10.jsonl: the main session looked at 118 rows whose nudity label a phone model disputes (46 labelled nude with a low score in f30g or f31, 72 labelled not nude with a high one).
102 labels were right. 12 rows are borderline now (nothing can be told, or medical pictures and an old woodcut), 1 is level 2 with nudity unknown, 2 are nude (small photos), 1 is out (may show a minor). Of the nine lowest nude
rows of the new model four were such rows, and a handful of them decided the nudity thresholds of the app. The rows were chosen by the scores of both compared models, so v10 is kinder to every model than v9.
v11 (27 Dec 2026) = v10 + ml/locked_test_fixes_v11.jsonl + ml/locked_test_add_v11.jsonl. Level 3: the main session looked at the 161 phone regions whose level-3 label the phone models and two teachers dispute, and changed only the
15 clear mistakes (8 strapless or off-the-shoulder dresses and 5 necklines, slits or leggings had been called modest). 87 pictures of two searches for crowds got `slice: crowd`: every person in them is tiny, the guide asks the skin
questions only from 1/6 of the picture's height on, and the labelers had split 32 to 53; they count at levels 1 and 2 and not at level 3 (a tenth of the level-3 positives were such crowds, and they had set the app's level-3 thresholds).
New: 142 photos of Wikimedia Commons (set commons3: 81 nude or implied, 61 that show no nudity, mostly men; two Haiku votes agreed), half dev and half test by series. Again kinder to every model than the version before.
v12 (27 Dec 2026) = v11 + ml/locked_test_fixes_v12.jsonl: guide v9 (user, 27 Dec 2026): one bare belly or one bare upper thigh alone is level 3. 67 rows (51 phone regions, 16 of the web sets) move from `l2_strong` to `shoulders`; found by the answers the labels
were made from, and the main session looked at every one (3 that the answers would move stay: a bra-like top, a bodysuit, a strip of belly over shorts). Web rows without zone answers (25) keep their label. Level 2 and level 3 of v11 and v12 are never compared.
v13 (30 Dec 2026) = v12 + ml/locked_test_fixes_v13.jsonl: guide v10 (user, 30 Dec 2026): level 2 by how much of ONE zone is bare. The main session looked at the 1,230 public rows of levels 2 and 3 (contact sheets, one vote, the model's
answers not shown; sports bras count as underwear; the 221 unclear ones a second time, larger). What stays unclear (tiny, cut, crowds) and the level-2 rows that were not looked at (PC-only) are `borderline`: in no number, and gone from level 3 too.
2 rows that may show a minor are out. Never compare a v13 number with a v12 number.

Two numbers, each on its own rows (the set is not balanced, and need not be):
  - recall: share of positives covered (L1 nude rows for the nude rule, L2 strong rows for the level-2 rule);
  - false covers: share of level-2 negatives covered (no person, man, modest woman, level-3-only, drawing).
Models are compared at EQUAL recall (thresholds picked per model on the same rows), with Wilson 95% intervals and a
paired bootstrap against the first model. Scoring uses the app's view (LETTERBOX=stretch; teacher 224 stretch).
Never train on these files: dataset.build() and pack_extra.py drop/refuse any path or sha1 in the manifest.
v14 (31 Dec 2026) = v13 + ml/locked_test_fixes_v14.jsonl: 10 drops, rows that were flagged as possibly showing a minor and had stayed in. They stay
out of every training, because the older manifests still list them (locked_paths_and_hashes).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

os.environ.setdefault("LETTERBOX", "stretch")
os.environ.setdefault("OUTPUTS", "zones")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VERSIONS = ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14")
VERSION = os.environ.get("LOCKED_VERSION", VERSIONS[-1])
MANIFEST = f"ml/locked_test_{VERSION}.jsonl"
FIXES = {"v2": ("v1", "ml/locked_test_fixes_v2.jsonl"), "v3": ("v2", "ml/locked_test_fixes_v3.jsonl"),
         "v5": ("v4", "ml/locked_test_fixes_v5.jsonl"), "v6": ("v5", "ml/locked_test_fixes_v6.jsonl"),
         "v7": ("v6", "ml/locked_test_fixes_v7.jsonl"), "v8": ("v7", "ml/locked_test_fixes_v8.jsonl"),
         "v9": ("v8", "ml/locked_test_fixes_v9.jsonl"), "v10": ("v9", "ml/locked_test_fixes_v10.jsonl"),
         "v11": ("v10", "ml/locked_test_fixes_v11.jsonl"), "v12": ("v11", "ml/locked_test_fixes_v12.jsonl"),
         "v13": ("v12", "ml/locked_test_fixes_v13.jsonl"), "v14": ("v13", "ml/locked_test_fixes_v14.jsonl")}  # version -> (base version, fixes file)
ADD = {"v11": "ml/locked_test_add_v11.jsonl"}  # version -> new rows, with their sha1
NEG_CATS = ("no_person", "man", "modest_woman", "level3_only", "drawing", "other_neg")
TW = 0.40  # the app's level-2 woman gate (assets/modesty_320.json rule)


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def category(t):
    if t.get("t_nude") == 1:
        return "nude"
    if t.get("t_strong") == 1:
        return "l2_strong"
    if t.get("t_reveal") == 1:
        return "shoulders"  # bare shoulders only: level 3 in the app's current rule; reported apart, in neither number
    if t.get("t_casual") == 1:
        return "level3_only"
    if t.get("t_woman") == 1:
        return "modest_woman"
    if t.get("t_manpart") == 1:
        return "man"
    if t.get("t_woman") == 0:
        return "no_person"
    return "unknown"


REPORT_CAT = {"modest": "modest_woman", "no_person": "no_person", "drawing": "drawing", "man_dressed": "man"}


def collect():
    from dataset import explicit_test, feed_test, nude_test
    rows = []
    for name, f in (("feed", feed_test), ("nude", nude_test), ("explicit", explicit_test)):
        for part in ("dev", "test"):
            for r in f(part=part):
                t = {k: r.get(k) for k in ("t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong")}
                cat = category(t)
                if cat == "unknown" and t.get("t_nude") == 0:
                    cat = "nude_neg"  # swimwear / lingerie / topless-man rows of the nudity sets: only the nude rule
                rows.append(dict(path=r["path"], set=name, part=part, cat=cat, labels=t))
    # phone regions (labels_v4, same reading as calibrate_rule.phone_rows)
    from levels import targets
    sp = json.load(open("ml/phone_split.json"))["part"]
    for D in ("apps/android-spike/tools/build/label_set", "apps/android-spike/tools/build/label_set_r3"):
        for l in open(f"{D}/labels_v4.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            a = json.loads(l)
            t = targets(a)
            if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
                t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
            p = f"{D}/img/{a['id']}.jpg"
            if t is not None and os.path.exists(p):
                rows.append(dict(path=p, set="phone", part=sp.get(a["id"], "dev"), cat=category(t), labels=t))
    # field FP reports (the user's judgement: should not be covered at level 2)
    splits = json.load(open("ml/data/collector/splits.json"))
    for friend, split in splits.items():
        if split != "test":
            continue
        idx = f"ml/data/collector/{friend}/index.jsonl"
        for l in open(idx, encoding="utf-8"):
            r = json.loads(l)
            p = f"ml/data/collector/{friend}/{r['id']}.jpg"
            if r.get("kind") == "fp" and os.path.exists(p):
                rows.append(dict(path=p, set="field_fp", part="test", cat=REPORT_CAT.get(r.get("category"), "other_neg"),
                                 labels=dict(t_nude=0, t_strong=0), report_category=r.get("category"), pkg=r.get("pkg")))
    seen, out = set(), []
    for r in rows:
        if r["path"] not in seen:
            seen.add(r["path"])
            out.append(r)
    return out


V4_PHONE = "apps/android-spike/tools/build/v4_label"


def _zero():
    return dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)


def add_v4():
    """New v4 rows: phone4 regions (labels_*.jsonl merged by id: agents sometimes wrote into another batch's file)
    and the domain-gap test split."""
    from levels import targets
    import glob
    lab = {}
    for f in sorted(glob.glob(f"{V4_PHONE}/labels_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                a = json.loads(l)
                lab[a["id"]] = a
    rows, miss = [], 0
    for m in json.load(open(f"{V4_PHONE}/manifest.json")):
        a = lab.get(m["id"])
        if a is None:
            miss += 1
            continue
        t = targets(a)
        if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
            t = _zero()
        if t is not None:
            rows.append(dict(path=m["path"], set="phone4", part=m["part"], cat=category(t), labels=t,
                             query=m["query"]))
    if miss:
        sys.exit(f"{miss} phone4 regions have no label yet")
    dl = {}
    for f in glob.glob("ml/out/gemini_domain_gap/labels_part*.jsonl"):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                a = json.loads(l)
                dl[a["id"]] = a
    need = {json.loads(l)["id"]: json.loads(l)["needs_label"] for l in open("ml/data/domain_gap/screen.jsonl")}
    for l in open("ml/data/domain_gap/meta.jsonl", encoding="utf-8"):
        m = json.loads(l)
        if m.get("split") != "test" or m["id"] not in need or not os.path.exists(m["path"]):
            continue
        if need[m["id"]]:
            a = dl.get(m["id"])
            t = targets(a) if a else None
            if t is None and a and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
                t = _zero()
        else:
            t = _zero()
        if t is not None:
            rows.append(dict(path=m["path"], set="domain_gap", part="test", cat=category(t), labels=t, gap_type=m["type"]))
    print(f"v4 adds {len(rows)} rows")
    return rows


def apply_fixes(rows, fixes_path):
    """Fixes file: one JSON per line, {"sha1", "action": "drop"|"relabel", "labels" (relabel), "why"} + optional "cat", "nude_kind" (v7) and "slice" (v8)."""
    fixes = {}
    for l in open(fixes_path, encoding="utf-8"):
        if l.strip():
            f = json.loads(l)
            fixes[f["sha1"]] = f
    out, n_drop, n_rel = [], 0, 0
    for r in rows:
        f = fixes.pop(r["sha1"], None)
        if f is None:
            out.append(r)
        elif f["action"] == "drop":
            n_drop += 1
        else:
            r = dict(r, labels=f["labels"], fixed=f.get("why", ""))
            r["cat"] = f.get("cat") or ("nude" if f["labels"].get("t_nude") == 1 else category(f["labels"]))
            r.update({k: f[k] for k in ("nude_kind", "slice") if k in f})
            out.append(r)
            n_rel += 1
    if fixes:
        sys.exit(f"{len(fixes)} fixes match no row of the base version")
    print(f"fixes: {n_rel} relabeled, {n_drop} dropped")
    return out


def build():
    if os.path.exists(MANIFEST):
        sys.exit(f"{MANIFEST} exists: a locked version is never rewritten. Bump VERSION for a new one.")
    if VERSION == "v4":
        rows = [json.loads(l) for l in open("ml/locked_test_v3.jsonl", encoding="utf-8") if l.strip()]
        old = {r["path"] for r in rows}
        for r in add_v4():
            if r["path"] not in old:
                r["sha1"] = sha1(r["path"])
                rows.append(r)
    elif VERSION in FIXES:
        base, fixes_path = FIXES[VERSION]
        rows = apply_fixes([json.loads(l) for l in open(f"ml/locked_test_{base}.jsonl", encoding="utf-8") if l.strip()],
                           fixes_path)
        if VERSION in ADD:
            have = {r["sha1"] for r in rows}
            new = [json.loads(v) for v in open(ADD[VERSION], encoding="utf-8") if v.strip()]
            if any(r["sha1"] in have for r in new):
                sys.exit("a new row is already in the test")
            rows += new
    else:
        rows = collect()
        for r in rows:
            r["sha1"] = sha1(r["path"])
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summarize(rows)
    print(f"wrote {MANIFEST}: {len(rows)} rows")


def load(part="all", verify=True):
    rows = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    if verify:
        bad = [r["path"] for r in rows if not os.path.exists(r["path"]) or sha1(r["path"]) != r["sha1"]]
        if bad:
            sys.exit(f"{len(bad)} locked files are missing or changed, e.g. {bad[:3]}")
    return rows if part == "all" else [r for r in rows if r["part"] == part]


def locked_paths_and_hashes():
    """For training-side guards: every path and sha1 of every locked version."""
    import glob
    paths, hashes = set(), set()
    for m in glob.glob("ml/locked_test_v*.jsonl") + glob.glob("ml/locked_stress_*.jsonl"):
        for l in open(m, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                paths.add(r["path"].replace("\\", "/"))
                hashes.add(r["sha1"])
    return paths, hashes


def summarize(rows):
    from collections import Counter
    c = Counter((r["part"], r["cat"]) for r in rows)
    for part in ("dev", "test"):
        print(f"{part}: " + ", ".join(f"{k} {c[(part, k)]}" for k in
                                      ("nude", "l2_strong", "shoulders") + NEG_CATS + ("nude_neg",) if c[(part, k)]))
    neg = sum(n for (p, k), n in c.items() if k in NEG_CATS)
    print(f"all: nude {sum(n for (p, k), n in c.items() if k == 'nude')}, l2_strong "
          f"{sum(n for (p, k), n in c.items() if k == 'l2_strong')}, level-2 negatives {neg}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return p, max(0, c - h), min(1, c + h)


def score_model(spec, rows, name):
    cache = f"ml/out/locked_{VERSION}_scores_{name}.json"
    have = {}
    for v in VERSIONS:  # scores are keyed by sha1, so every version's cache serves the others
        c = f"ml/out/locked_{v}_scores_{name}.json"
        if os.path.exists(c):
            have.update(json.load(open(c)))
    todo = [r for r in rows if r["sha1"] not in have]
    if todo:
        from PIL import Image
        from phone_eval import student, teacher
        f = teacher(spec[8:]) if spec.startswith("teacher:") else student(spec)
        for k, r in enumerate(todo):
            have[r["sha1"]] = [round(float(x), 4) for x in f(Image.open(r["path"]).convert("RGB"))[:6]]
            if k % 500 == 0:
                print(f"  {name}: scored {k}/{len(todo)}", flush=True)
        json.dump(have, open(cache, "w"))
    return np.array([have[r["sha1"]] for r in rows])


def thr_for_recall(pos_scores, rec):
    s = np.sort(pos_scores)[::-1]
    k = max(1, int(np.ceil(rec * len(s))))
    return float(s[k - 1])


def evaluate(models, part, recalls=(0.90, 0.95, 0.98), nude_recall=0.98, n_boot=2000):
    rows = load(part)
    cat = np.array([r["cat"] for r in rows])
    summarize(rows)
    neg = np.isin(cat, NEG_CATS)
    nude, strong = cat == "nude", cat == "l2_strong"
    S = {name: score_model(spec, rows, name) for name, spec in models}
    rng = np.random.default_rng(0)
    first = models[0][0]
    covered = {}
    app = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))["thresholds"]
    for name, _ in models:
        p = S[name]
        cov = (p[:, 4] >= app["t_nude"]) | ((p[:, 0] >= TW) & (p[:, 5] >= app["t_strong"]))
        k, n = int(cov[neg].sum()), int(neg.sum())
        fc, lo, hi = wilson(k, n)
        print(f"\n== {name} ({part}) at the app's balanced thresholds (nude {app['t_nude']}, strong {app['t_strong']}; "
              f"calibrated for the shipped model only): L1 recall {cov[nude].mean():.1%}, L2 strong recall "
              f"{cov[strong].mean():.1%}, false covers {fc:.1%} [{lo:.1%}-{hi:.1%}] ({k}/{n}); "
              + ", ".join(f"{c} {cov[cat == c].sum()}/{(cat == c).sum()}" for c in NEG_CATS if (cat == c).any()))
        tn = thr_for_recall(p[nude, 4], nude_recall)
        print(f"\n== {name} ({part}): nude gate for L1 recall {nude_recall:.0%} = {tn:.3f}")
        for rec in recalls:
            ts = thr_for_recall(p[strong & (p[:, 0] >= TW), 5], rec) if (strong & (p[:, 0] >= TW)).any() else 1.0
            cov = (p[:, 4] >= tn) | ((p[:, 0] >= TW) & (p[:, 5] >= ts))
            covered[(name, rec)] = cov
            r_strong = cov[strong].mean()
            k, n = int(cov[neg].sum()), int(neg.sum())
            fc, lo, hi = wilson(k, n)
            per = ", ".join(f"{c} {cov[cat == c].sum()}/{(cat == c).sum()}" for c in NEG_CATS if (cat == c).any())
            print(f"  L2 strong recall {r_strong:.1%} (target {rec:.0%}, strong thr {ts:.3f}): false covers {fc:.1%} "
                  f"[{lo:.1%}-{hi:.1%}] ({k}/{n}); {per}")
    for name, _ in models[1:]:
        print(f"\n== paired bootstrap: {name} - {first} (false-cover rate on level-2 negatives, negative = better)")
        idx = np.flatnonzero(neg)
        for rec in recalls:
            a, b = covered[(first, rec)][idx].astype(float), covered[(name, rec)][idx].astype(float)
            d = b.mean() - a.mean()
            bs = [(b[s].mean() - a[s].mean()) for s in (rng.integers(0, len(idx), len(idx)) for _ in range(n_boot))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            sig = "*" if lo > 0 or hi < 0 else ""
            print(f"  at {rec:.0%} recall: {d:+.1%} [{lo:+.1%}, {hi:+.1%}]{sig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "summary"])
    ap.add_argument("models", nargs="*", help="name=ckpt or name=teacher:ckpt")
    ap.add_argument("--part", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--version", default=None, choices=VERSIONS, help="locked version (default: newest)")
    ap.add_argument("--nude-recall", type=float, default=0.98, help="L1 recall the nude gate is set to (per model)")
    a = ap.parse_args()
    if a.version:
        global VERSION, MANIFEST
        VERSION, MANIFEST = a.version, f"ml/locked_test_{a.version}.jsonl"
    if a.cmd == "build":
        build()
    elif a.cmd == "summary":
        summarize(load("all", verify=False))
    else:
        evaluate([m.split("=", 1) for m in a.models], a.part, nude_recall=a.nude_recall)


if __name__ == "__main__":
    main()
