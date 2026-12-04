"""Fast loop (minutes, CPU): does a data/label change help? Fit the SigLIP-base teacher heads on
cached embeddings with and without each data source and compare test AUC with 95% bootstrap CIs.
Only changes that move the teacher are worth a student run (the student rarely beats its teacher).

    ml/.venv/Scripts/python ml/ablate.py              # each source on top of the old data
    ml/.venv/Scripts/python ml/ablate.py web_train3   # all data minus X vs all data
    ml/.venv/Scripts/python ml/ablate.py leaked       # how much test leaks (ml/test_leak.py) inflated the numbers
Test rows: the dev part (dataset.EVAL_PART); every decision is taken on dev.
"""
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, feed_test, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402
from teacher import fit, load_cache, predict  # noqa: E402

NEW = {
    "commons_v2": lambda r: r["path"].startswith("ml/data/commons/") and r["path"] not in OLD_COMMONS,
    "active3": lambda r: r["path"].startswith("ml/data/active3/"),
    "web_train2": lambda r: r["path"].startswith("ml/data/web_train2/"),
    "web_train3": lambda r: r["path"].startswith("ml/data/web_train3/"),
    "openverse": lambda r: r["path"].startswith("ml/data/openverse/"),
    "active4": lambda r: r["path"].startswith("ml/data/active4/"),
    # near-copies / same photo series as a test image (ml/test_leak.py); build() drops them by default
    "leaked": lambda r: r["path"] in LEAKED,
}
LEAKED = set()
OLD_COMMONS = set()


def fpr_at(s, y, recall):
    pos = np.sort(s[y])
    return float((s[~y] >= pos[int(np.floor((1 - recall) * len(pos) + 1e-9))]).mean())


def product(p, test):
    """The product view (spec 2.3.1): false covers at 95/98% recall. L2 on feed+web (not the nudity
    test, whose bikinis are L2 positives by design); L1 on everything with a nudity label."""
    out = []
    nt = np.array(["/nude_test/" in r["path"] for r in test])
    g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in test], float)  # noqa: E731
    y2, s2 = np.fmax(g("t_reveal"), g("t_nude")), np.maximum(p["t_reveal"], p["t_nude"])
    m = ~np.isnan(y2) & ~nt
    out.append(f"L2 fp@95 {fpr_at(s2[m], y2[m] > 0, .95):.0%} fp@98 {fpr_at(s2[m], y2[m] > 0, .98):.0%}")
    y1 = g("t_nude")
    m = ~np.isnan(y1)
    out.append(f"L1 fp@95 {fpr_at(p['t_nude'][m], y1[m] > 0, .95):.0%} fp@98 {fpr_at(p['t_nude'][m], y1[m] > 0, .98):.0%}")
    return " | ".join(out)


def main():
    import json
    if os.path.exists("ml/out/commons_labels_v1_backup.jsonl"):
        OLD_COMMONS.update(json.loads(l)["path"] for l in open("ml/out/commons_labels_v1_backup.jsonl", encoding="utf-8"))
    cache = load_cache()
    if "leaked" in sys.argv[1:] and os.path.exists("ml/out/test_leak.json"):
        LEAKED.update(json.load(open("ml/out/test_leak.json"))["paths"])
    rows = [r for r in build(exclude_leaks=not LEAKED) if r["path"] in cache]
    test = [r for r in feed_test() + nude_test() if r["path"] in cache]
    x = np.stack([cache[r["path"]] for r in rows])
    xt = np.stack([cache[r["path"]] for r in test])
    # child gate scores are not cached here; untrusted rows already passed gates at download time
    only = sys.argv[1:]  # e.g. web_train3: compare "all but X" vs "all"
    if only:
        variants = {"- " + k: [k] for k in only}
    else:
        variants = {"old data": [k for k in NEW]}
        for k in NEW:
            variants["+ " + k] = [o for o in NEW if o != k]
    variants["all new"] = []
    for name, excl in variants.items():
        keep = [i for i, r in enumerate(rows) if not any(NEW[e](r) for e in excl)]
        heads = fit([rows[i] for i in keep], x[keep])
        p = predict(heads, xt)
        cells = []
        for t in TARGETS:
            m = np.array([r.get(t) is not None for r in test])
            y = np.array([r[t] for r in test if r.get(t) is not None], float)
            a, lo, hi = auc_ci(p[t][m], y, n=300)
            cells.append(f"{t[2:]} {a:.3f} [{lo:.2f}-{hi:.2f}]")
        nm = np.array(["/nude_test/" in r["path"] for r in test])
        yn = np.array([r["t_nude"] for r in test if "/nude_test/" in r["path"]], float)
        a, lo, hi = auc_ci(p["t_nude"][nm], yn, n=300)
        print(f"{name:14s} n={len(keep):5d} | " + " | ".join(cells) + f" | nude_test {a:.3f} [{lo:.2f}-{hi:.2f}]"
              + "\n" + " " * 15 + product(p, test), flush=True)


if __name__ == "__main__":
    main()
