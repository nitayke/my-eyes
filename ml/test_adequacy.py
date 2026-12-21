"""Is the locked test set good enough to prove the launch targets? (PC only, no GPU, no phone.)

    ml/.venv/Scripts/python -I ml/test_adequacy.py [--version v3]

Answers, per stratum of the locked set (ml/locked_test.py), with numbers instead of impressions:
  1. SIZE      how many positives / negatives, how wide is the 95% interval, how many rows are needed to certify
               each paid-launch target (spec 2.3.4: L1 recall >= 99%, L2 recall >= 97%, false covers <= 10%)
  2. SOURCE    where the test positives come from (Commons photos vs phone-like screens), because the product runs on screens
  3. COVERAGE  cosine distance of each test row to its nearest TRAIN vector (SigLIP, ml/out/emb_siglip.npz) and, when
               routine phone screens have vectors, how far the real screens are from the nearest test row
  4. LABELS    how many rows the v2/v3 reviews flipped, per source (a high flip rate = the old labels cannot be trusted)
Writes ml/out/test_adequacy.md (gitignored) and prints the headline.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "ml/out"
Z = 1.96
# launch targets (spec 2.3.4) and the optimistic "true" rate a good model might have (the rate we need the set to certify)
TARGETS = dict(l1_recall=(0.99, 0.995), l2_recall=(0.97, 0.985))
FC_TARGET, FC_TRUE = 0.10, 0.08
PHONE_LIKE = ("feed", "phone", "field_fp")  # screens / app crops; the rest (nude, explicit) are Wikimedia Commons photos


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def need_lower(target, true_rate):
    """Smallest n whose expected result (true_rate * n successes) has a Wilson lower bound >= target."""
    for n in range(20, 200000, 10):
        if wilson(round(n * true_rate), n)[0] >= target:
            return n
    return None


def need_upper(target, true_rate):
    """Smallest n whose expected false-cover count has a Wilson upper bound <= target."""
    for n in range(20, 200000, 10):
        if wilson(round(n * true_rate), n)[1] <= target:
            return n
    return None


def half(n, p):
    return Z * math.sqrt(p * (1 - p) / n) if n else float("nan")


def pct(x):
    return "-" if x != x else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v3")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f"ml/locked_test_{a.version}.jsonl", encoding="utf-8") if l.strip()]
    md = [f"# Test set adequacy (locked {a.version}, {len(rows)} files)", ""]

    # 1. SIZE -----------------------------------------------------------------------------------------------------
    def sel(part, f):
        return [r for r in rows if r["part"] == part and f(r)]

    l1 = sel("test", lambda r: r["cat"] == "nude")
    l2 = sel("test", lambda r: r["cat"] == "l2_strong")
    neg2 = sel("test", lambda r: r["cat"] in ("no_person", "man", "modest_woman", "level3_only", "drawing", "other_neg"))
    md += ["## 1. Size of the test part vs the launch targets (95% Wilson; model assumed to be at the optimistic true rate)", ""]
    n_l1, n_l2, n_neg = len(l1), len(l2), len(neg2)
    nd1 = need_lower(*TARGETS["l1_recall"])
    nd2 = need_lower(*TARGETS["l2_recall"])
    nd3 = need_upper(FC_TARGET, FC_TRUE)
    md += [f"- L1 nudity recall target 99% (true 99.5%): have {n_l1} positives, need about {nd1} (zero misses needs {math.ceil(3 / 0.01)}). "
           f"Half-width at 98%: +-{100 * half(n_l1, 0.98):.1f} pts.",
           f"- L2 strong recall target 97% (true 98.5%): have {n_l2} positives, need about {nd2} (zero misses needs {math.ceil(3 / 0.03)}). "
           f"Half-width at 90%: +-{100 * half(n_l2, 0.90):.1f} pts.",
           f"- False covers <= 10% (true 8%): have {n_neg} level-2 negatives, need about {nd3}. Half-width at 10%: +-{100 * half(n_neg, 0.10):.1f} pts.",
           f"- Smallest model difference detectable on {n_l2} L2 positives at 90% recall (unpaired, conservative): "
           f"{100 * Z * math.sqrt(2 * 0.09 / max(n_l2, 1)):.1f} pts; on {n_l1} L1 positives at 98%: "
           f"{100 * Z * math.sqrt(2 * 0.0196 / max(n_l1, 1)):.1f} pts.", ""]
    short = {"L1 positives": (n_l1, nd1), "L2 strong positives": (n_l2, nd2), "level-2 negatives": (n_neg, nd3)}
    md += ["Shortfall (rows to add to the TEST part, not dev):"]
    for k, (have, need) in short.items():
        md.append(f"- {k}: have {have}, need {need}, missing {max(0, (need or 0) - have)}")
    md += ["", "False-cover rate by negative category (test part), half-width at an assumed 8% rate:",
           "| category | n | half-width | n for +-2 pts |", "|---|---|---|---|"]
    cc = Counter(r["cat"] for r in neg2)
    for c, n in cc.most_common():
        md.append(f"| {c} | {n} | +-{100 * half(n, 0.08):.1f} pts | {math.ceil((Z / 0.02) ** 2 * 0.08 * 0.92)} |")

    # 2. SOURCE ---------------------------------------------------------------------------------------------------
    md += ["", "## 2. Where the test positives come from (the product runs on phone screens)", ""]
    for name, grp in (("L1 nudity positives", l1), ("L2 strong positives", l2), ("level-2 negatives", neg2)):
        c = Counter(r["set"] for r in grp)
        phone = sum(v for k, v in c.items() if k in PHONE_LIKE)
        md.append(f"- {name} (test part, n={len(grp)}): " + ", ".join(f"{k}={v}" for k, v in c.most_common())
                  + f"; phone-like screens {100 * phone / max(len(grp), 1):.0f}%")
    pl = Counter(r["set"] for r in rows if r["set"] == "phone")
    md.append(f"- Phone-region rows in the whole locked set: {sum(pl.values())}, all in dev (`ml/phone_split.json`): "
              f"the TEST part has {sum(1 for r in rows if r['part'] == 'test' and r['set'] == 'phone')} real phone regions.")
    md.append("- Reading: a recall number on Commons photos says little about screens (web screenshots are the cluster family with the "
              "largest train-to-test distance, `data_map.md`).")

    # 4. LABELS (flips by the reviews) ---------------------------------------------------------------------------
    md += ["", "## 3. Label reliability: rows changed by the Gemini Pro reviews (v2, v3)", ""]
    by_sha = {r["sha1"]: r for r in rows}
    flips = defaultdict(Counter)
    for v in ("v2", "v3"):
        p = f"ml/locked_test_fixes_{v}.jsonl"
        if not os.path.exists(p):
            continue
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            f = json.loads(l)
            r = by_sha.get(f["sha1"])
            key = f"{v} {f['action']}"
            if r is None:
                flips["(dropped / not in v3)"][key] += 1
            else:
                flips[r["set"]][key] += 1
                if f["action"] == "relabel" and f.get("labels", {}).get("t_nude") == 1:
                    flips[r["set"]][f"{v} -> nude"] += 1
    sizes = Counter(r["set"] for r in rows)
    for s, c in sorted(flips.items()):
        tot = sum(v for k, v in c.items() if "relabel" in k or "drop" in k)
        md.append(f"- {s} (rows in set {sizes.get(s, '-')}): " + ", ".join(f"{k}={v}" for k, v in sorted(c.items()))
                  + (f"; changed share {100 * tot / sizes[s]:.1f}%" if sizes.get(s) else ""))
    nneg = sum(1 for r in rows if r["cat"] == "nude_neg")
    md.append(f"- The v3 review found that 61 of 428 old `nude_test` hard negatives were nudity (14%): single-vote labels on hard "
              f"negatives are the least reliable part; {nneg} `nude_neg` rows remain.")

    # 3. COVERAGE ------------------------------------------------------------------------------------------------
    md += ["", "## 4. Coverage: distance from each locked row to the nearest TRAIN vector (cosine, SigLIP)", ""]
    try:
        from data_map import load
        paths, x, grp, split, lab, tl, sc, thr = load()
        idx = {p: i for i, p in enumerate(paths)}
        tr = np.where(split == "train")[0]
        xt = x[tr]

        def nn(ids, exclude_self=False):
            out = np.empty(len(ids), np.float32)
            for k in range(0, len(ids), 512):
                b = ids[k:k + 512]
                s = x[b] @ xt.T
                if exclude_self:
                    pos = {int(t): j for j, t in enumerate(tr)}
                    for q, i in enumerate(b):
                        j = pos.get(int(i))
                        if j is not None:
                            s[q, j] = -9
                out[k:k + 512] = 1 - s.max(1)
            return out

        # reference: how far a random TRAIN row is from the rest of train (no self); near-duplicate pairs make this small
        rng = np.random.default_rng(0)
        ref = nn(rng.choice(tr, min(3000, len(tr)), replace=False), exclude_self=True)
        ref_med, ref_p90 = float(np.median(ref)), float(np.percentile(ref, 90))
        md.append(f"Reference (train rows vs the rest of train): median {ref_med:.3f}, p90 {ref_p90:.3f}. "
                  f"A test row beyond the reference p90 is in territory the model has hardly seen.")
        have = {r["path"]: idx[r["path"]] for r in rows if r["path"] in idx}
        md.append(f"Vectors exist for {len(have)} of {len(rows)} locked files "
                  f"(missing: " + ", ".join(f"{s}={sum(1 for r in rows if r['set'] == s and r['path'] not in idx)}"
                                            for s in sorted(sizes) if any(r['set'] == s and r['path'] not in idx for r in rows)) + ").")
        ids = np.array(list(have.values()))
        d = nn(ids)
        dmap = dict(zip(have.keys(), d))
        md += ["", "| source / category | n | median | share beyond ref p90 |", "|---|---|---|---|"]
        groups = defaultdict(list)
        for r in rows:
            if r["path"] in dmap:
                groups[(r["set"], r["cat"])].append(dmap[r["path"]])
        for k in sorted(groups, key=lambda k: -np.median(groups[k])):
            v = np.array(groups[k])
            if len(v) >= 8:
                md.append(f"| {k[0]} / {k[1]} | {len(v)} | {np.median(v):.3f} | {100 * np.mean(v > ref_p90):.0f}% |")
        allv = np.array(list(dmap.values()))
        md.append(f"\nAll locked rows with vectors: {100 * np.mean(allv > ref_p90):.0f}% lie beyond the train p90.")

        # deployment reference: routine phone screens (unlabeled) -> how far is the nearest TEST row?
        rt = [i for i, p in enumerate(paths) if "routine_screens" in p.replace("\\", "/")]
        n_routine_files = sum(len(fs) for _, _, fs in os.walk("ml/data/routine_screens"))
        md += ["", "### Deployment check: routine phone screens (unlabeled)",
               f"- files on disk under `ml/data/routine_screens`: {n_routine_files}; with a SigLIP vector: {len(rt)}."]
        if len(rt) >= 20:
            te = np.where(split == "locked_test")[0]
            xe = x[te]
            dr = np.array([1 - (x[rt[k:k + 512]] @ xe.T).max(1) for k in range(0, len(rt), 512)], dtype=object)
            dr = np.concatenate([np.asarray(v, np.float32) for v in dr])
            md.append(f"- distance from a routine screen to its nearest locked-test row: median {np.median(dr):.3f}, "
                      f"{100 * np.mean(dr > ref_p90):.0f}% beyond the reference p90 (they are not represented by the test set).")
        else:
            md.append("- too few vectors: run `ml/embed_sample.py` on the routine screens after the weekly pull, then rerun this script.")
    except Exception as e:  # keep the size / source / label sections even if vectors are unavailable
        md.append(f"(coverage section skipped: {type(e).__name__}: {e})")

    # verdict -----------------------------------------------------------------------------------------------------
    md += ["", "## Verdict (computed from the numbers above)", ""]
    ok1, ok2, ok3 = n_l1 >= (nd1 or 1e9), n_l2 >= (nd2 or 1e9), n_neg >= (nd3 or 1e9)
    md += [f"- L1 recall target provable on this test part: {'yes' if ok1 else 'NO'} ({n_l1} / {nd1})",
           f"- L2 recall target provable: {'yes' if ok2 else 'NO'} ({n_l2} / {nd2})",
           f"- False-cover target provable: {'yes' if ok3 else 'NO'} ({n_neg} / {nd3})"]
    with open(f"{OUT}/test_adequacy.md", "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
