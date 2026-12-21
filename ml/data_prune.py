"""Prune over-represented training images (a DROP LIST; no file is deleted, and nothing changes unless the
list is switched on with DATA_DROP=ml/out/data_drop.json, see dataset.build()).

What is dropped, in this order, only among rows that are NOT protected:
  1. near-duplicates: a row whose SigLIP vector has cosine >= --dup with a row we already keep (same cluster);
  2. clusters whose topic is over-represented in training compared with the real screens (data_balance.py):
     keep a diverse subset (greedy farthest-point) of at most --cap of the remaining droppable rows.
Protected (never dropped): trusted labels, any positive of t_reveal / t_nude / t_strong / t_manpart (recall first),
rows without a cached vector, and the in-domain folders we are short of (web screens, non-photo, zone crops).

    ml/.venv/Scripts/python ml/data_prune.py            # writes ml/out/data_drop.json + prints a report
    ml/.venv/Scripts/python ml/data_prune.py --eval     # fast loop: teacher heads on all rows vs pruned rows (dev)
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_balance import REAL, TOPICS, topic_vectors  # noqa: E402

OUT = "ml/out/data_drop.json"
KEEP_GROUPS = {"web_train", "web_train2", "web_train3", "ext_web4", "nonphoto", "probe_nonphoto", "zones_claude",
               "zones_claude2", "zones_claude3", "zones_claude4", "zones_claude5", "collector"}
RISK = ("t_reveal", "t_nude", "t_strong", "t_manpart")


def group(p):
    return p.split("/")[2]


def protected(r):
    return r["trusted"] or any(r.get(t) == 1 for t in RISK) or group(r["path"]) in KEEP_GROUPS


def farthest_first(v, k, rng):
    """Indices of k rows of v (unit vectors) spread as widely as possible."""
    n = len(v)
    if k >= n:
        return np.arange(n)
    first = int(rng.integers(n))
    chosen = [first]
    d = 1 - v @ v[first]
    for _ in range(k - 1):
        j = int(d.argmax())
        chosen.append(j)
        d = np.minimum(d, 1 - v @ v[j])
    return np.array(chosen)


def make_list(a):
    from dataset import build
    from sklearn.cluster import MiniBatchKMeans
    z = np.load("ml/out/emb_siglip.npz", allow_pickle=False)
    idx = {p: i for i, p in enumerate(z["paths"].tolist())}
    emb = z["emb"].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    rows = build()
    have = [r for r in rows if r["path"] in idx]
    x = emb[[idx[r["path"]] for r in have]]
    print(f"train rows {len(rows)}, with vector {len(have)}", flush=True)
    km = MiniBatchKMeans(a.k, batch_size=4096, n_init=3, random_state=0).fit(x)
    cl = km.labels_
    cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    topic = (cen @ topic_vectors().T).argmax(1)
    real = np.array([i for p, i in idx.items() if p.startswith("ml/data/") and group(p) in REAL])
    rcl = (emb[real] @ cen.T).argmax(1)
    T = len(TOPICS)
    tr_t = np.bincount(topic[cl], minlength=T) / len(cl)
    re_t = np.bincount(topic[rcl], minlength=T) / len(rcl)
    over = {i for i in range(T) if 100 * (tr_t[i] - re_t[i]) > a.over_pts}
    print("over-represented topics:", [TOPICS[i][1] for i in sorted(over)], flush=True)

    rng = np.random.default_rng(0)
    prot = np.array([protected(r) for r in have])
    drop = set()
    why = Counter()
    for c in range(a.k):
        m = np.where(cl == c)[0]
        kept = list(m[prot[m]])
        cand = [i for i in rng.permutation(m[~prot[m]])]
        # 1. near duplicates against everything kept so far in the cluster
        kv = x[kept] if kept else np.zeros((0, x.shape[1]), np.float32)
        survivors = []
        for i in cand:
            if len(kv) and (kv @ x[i]).max() >= a.dup:
                drop.add(have[i]["path"])
                why["near-duplicate"] += 1
            else:
                survivors.append(i)
                kv = np.vstack([kv, x[i:i + 1]])
        # 2. over-represented topic: diverse subset of the droppable rest
        if topic[c] in over and len(survivors) > a.min_keep:
            k = max(a.min_keep, int(len(survivors) * a.cap))
            sel = set(farthest_first(x[survivors], k, rng).tolist())
            for j, i in enumerate(survivors):
                if j not in sel:
                    drop.add(have[i]["path"])
                    why["over-represented topic"] += 1
    byg = Counter(group(p) for p in drop)
    tot = Counter(group(r["path"]) for r in rows)
    print(f"\nDROP {len(drop)} of {len(rows)} ({100 * len(drop) / len(rows):.1f}%):", dict(why))
    for g, n in byg.most_common():
        print(f"  {g:20s} -{n:5d} of {tot[g]:5d} ({100 * n / tot[g]:.0f}%)")
    kept_pos = {t: sum(1 for r in rows if r["path"] not in drop and r.get(t) == 1) for t in RISK}
    all_pos = {t: sum(1 for r in rows if r.get(t) == 1) for t in RISK}
    print("risk positives kept / all:", {t: f"{kept_pos[t]}/{all_pos[t]}" for t in RISK})
    json.dump({"params": vars(a), "reasons": dict(why), "by_group": dict(byg), "paths": sorted(drop)},
              open(OUT, "w", encoding="utf-8", newline="\n"), indent=0)
    print("written", OUT)
    return rows, drop


def evaluate(rows, drop):
    from ablate import groups, product
    from dataset import TARGETS, feed_test, nude_test
    from exp0_eval import auc_ci
    from teacher import fit, load_cache, predict
    cache = load_cache()
    rows = [r for r in rows if r["path"] in cache]
    test = [r for r in feed_test() + nude_test() if r["path"] in cache]
    xt = np.stack([cache[r["path"]] for r in test])
    for name, sel in (("all rows", rows), ("pruned", [r for r in rows if r["path"] not in drop])):
        x = np.stack([cache[r["path"]] for r in sel])
        p = predict(fit(sel, x), xt)
        cells = []
        for t in TARGETS:
            m = np.array([r.get(t) is not None for r in test])
            y = np.array([r[t] for r in test if r.get(t) is not None], float)
            au, lo, hi = auc_ci(p[t][m], y, n=300)
            cells.append(f"{t[2:]} {au:.3f} [{lo:.2f}-{hi:.2f}]")
        print(f"{name:9s} n={len(sel):6d} | " + " | ".join(cells) + "\n" + " " * 10 + product(p, test) + "\n" + " " * 10 + groups(p, test), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=400)
    ap.add_argument("--dup", type=float, default=0.95)
    ap.add_argument("--cap", type=float, default=0.5)
    ap.add_argument("--min-keep", type=int, default=30)
    ap.add_argument("--over-pts", type=float, default=2.0)
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    rows, drop = make_list(a)
    if a.eval:
        evaluate(rows, drop)
