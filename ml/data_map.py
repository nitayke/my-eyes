"""Data map: aggregate the cached SigLIP image vectors (ml/out/emb_siglip.npz) into clusters and report
where the data is thin, redundant, noisy or badly covered. Nothing here touches the phone or Kaggle.

    ml/.venv/Scripts/python ml/data_map.py [--k 300] [--umap-n 30000]

Writes (all gitignored, PC only):
    ml/out/data_map.md            tables the assistant reads
    ml/out/data_map_clusters.csv  one row per cluster
    ml/out/data_map.html          interactive UMAP (colour by source / split / cluster / error)
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "ml/out"
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"]  # score order in locked_*_scores
LOCKED = "ml/locked_test_v3.jsonl"
SCORES = "ml/out/locked_v3_scores_f18.json"
THR = "ml/out/f18_locked_thresholds.json"
SHOW = ("t_casual", "t_reveal", "t_nude")


def group_of(p):
    parts = p.replace("\\", "/").split("/")
    return parts[2] if len(parts) > 2 and parts[1] == "data" else parts[1] if len(parts) > 1 else "?"


def load():
    from dataset import build
    z = np.load(f"{OUT}/emb_siglip.npz", allow_pickle=False)
    paths = z["paths"].tolist()
    x = z["emb"].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    idx = {p: i for i, p in enumerate(paths)}
    n = len(paths)
    lab = np.full((n, len(TARGETS)), np.nan, np.float32)   # training labels (build())
    split = np.array(["other"] * n, dtype=object)
    for r in build():
        i = idx.get(r["path"])
        if i is not None:
            split[i] = "train"
            for j, t in enumerate(TARGETS):
                if r.get(t) is not None:
                    lab[i, j] = r[t]
    tl = np.full((n, len(TARGETS)), np.nan, np.float32)    # locked test labels
    sc = np.full((n, len(TARGETS)), np.nan, np.float32)    # f18 scores on locked test
    scores = json.load(open(SCORES))
    for line in open(LOCKED, encoding="utf-8"):
        r = json.loads(line)
        i = idx.get(r["path"])
        if i is None:
            continue
        split[i] = "locked_test"
        for j, t in enumerate(TARGETS):
            if r["labels"].get(t) is not None:
                tl[i, j] = r["labels"][t]
        if r["sha1"] in scores:
            sc[i] = scores[r["sha1"]]
    thr = json.load(open(THR))["balanced"]
    return paths, x, np.array([group_of(p) for p in paths]), split, lab, tl, sc, np.array([thr[t] for t in TARGETS])


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--umap-n", type=int, default=30000)
    a = ap.parse_args()
    from sklearn.cluster import MiniBatchKMeans
    paths, x, grp, split, lab, tl, sc, thr = load()
    n = len(paths)
    print("rows", n, Counter(split.tolist()), flush=True)
    km = MiniBatchKMeans(a.k, batch_size=4096, n_init=3, random_state=0).fit(x)
    cl = km.labels_
    cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    dist_c = 1 - (x * cen[cl]).sum(1)

    # distance of each locked-test vector to its nearest TRAIN vector (coverage gap)
    tr = np.where(split == "train")[0]
    te = np.where(split == "locked_test")[0]
    nn_d = np.full(n, np.nan, np.float32)
    xt = x[tr]
    for k in range(0, len(te), 512):
        b = te[k:k + 512]
        nn_d[b] = 1 - (x[b] @ xt.T).max(1)

    # label noise: a train label vs the mean label of its 10 nearest labeled train neighbours
    noise = {}
    for t in ("t_nude", "t_reveal", "t_casual"):
        j = TARGETS.index(t)
        ids = tr[~np.isnan(lab[tr, j])]
        xi, yi = x[ids], lab[ids, j]
        sus = np.zeros(len(ids), np.float32)
        for k in range(0, len(ids), 2048):
            s = xi[k:k + 2048] @ xi.T
            s[np.arange(s.shape[0]), np.arange(k, k + s.shape[0])] = -9
            nb = np.argpartition(-s, 10, axis=1)[:, :10]
            sus[k:k + 2048] = np.abs(yi[k:k + 2048] - yi[nb].mean(1))
        noise[t] = (ids, sus)
        print("noise", t, "done", flush=True)
    noise_cl = {t: defaultdict(list) for t in noise}
    for t, (ids, sus) in noise.items():
        for i, s in zip(ids, sus):
            noise_cl[t][cl[i]].append(s >= 0.8)

    rows = []
    for c in range(a.k):
        m = np.where(cl == c)[0]
        if not len(m):
            continue
        ntr, nte = int((split[m] == "train").sum()), int((split[m] == "locked_test").sum())
        g = Counter(grp[m].tolist()).most_common(3)
        top = m[np.argsort(dist_c[m])[:3]]
        r = dict(cluster=c, n=len(m), train=ntr, locked_test=nte, top_groups=" ".join(f"{k}:{pct(v, len(m))}" for k, v in g),
                 main_group_share=g[0][1] / len(m), nn_dist_med=float(np.nanmedian(nn_d[m])) if nte else np.nan,
                 examples=" | ".join(paths[i] for i in top))
        for t in SHOW:
            j = TARGETS.index(t)
            ll = lab[m, j]
            r[f"{t}_train_rate"] = float(np.nanmean(ll)) if (~np.isnan(ll)).any() else np.nan
            tj = tl[m, j]
            ok = ~np.isnan(tj) & ~np.isnan(sc[m, j])
            pos, neg = ok & (tj == 1), ok & (tj == 0)
            pred = sc[m, j] >= thr[j]
            r[f"{t}_test_pos"], r[f"{t}_test_fn"] = int(pos.sum()), int((pos & ~pred).sum())
            r[f"{t}_test_neg"], r[f"{t}_test_fp"] = int(neg.sum()), int((neg & pred).sum())
            nz = noise_cl[t].get(c, [])
            r[f"{t}_noisy"] = int(sum(nz))
        rows.append(r)

    keys = list(rows[0])
    with open(f"{OUT}/data_map_clusters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    md = ["# Data map (SigLIP vectors)", f"rows {n}, clusters {a.k}, train {len(tr)}, locked_test v3 {len(te)}", ""]
    md += ["## Composition by group x split"]
    gs = Counter(zip(grp.tolist(), split.tolist()))
    for g in sorted({k[0] for k in gs}, key=lambda g: -sum(v for k, v in gs.items() if k[0] == g)):
        md.append(f"- {g}: " + ", ".join(f"{s}={gs[(g, s)]}" for s in ("train", "locked_test", "other") if gs.get((g, s))))
    # group spread: in how many clusters does each group live, and its biggest-cluster share
    md += ["", "## Group concentration (how many clusters hold 80% of the group)"]
    for g in sorted(set(grp.tolist())):
        cc = np.sort(np.bincount(cl[grp == g], minlength=a.k))[::-1]
        md.append(f"- {g}: n={cc.sum()}, clusters for 80% = {int(np.searchsorted(np.cumsum(cc), 0.8 * cc.sum()) + 1)}")

    def table(title, key, cols, top=15, flt=lambda r: True):
        md.extend(["", f"## {title}", "| cl | n | train | test | " + " | ".join(c for c, _ in cols) + " | groups | example |",
                   "|" + "---|" * (6 + len(cols))])
        for r in sorted([r for r in rows if flt(r)], key=key, reverse=True)[:top]:
            md.append(f"| {r['cluster']} | {r['n']} | {r['train']} | {r['locked_test']} | " +
                      " | ".join(f(r) for _, f in cols) + f" | {r['top_groups']} | {r['examples'].split(' | ')[0]} |")

    for t in SHOW:
        cols = [(f"{t} FN/pos", lambda r, t=t: f"{r[t + '_test_fn']}/{r[t + '_test_pos']}"),
                (f"FP/neg", lambda r, t=t: f"{r[t + '_test_fp']}/{r[t + '_test_neg']}"),
                ("train rate", lambda r, t=t: "-" if np.isnan(r[t + '_train_rate']) else f"{r[t + '_train_rate']:.2f}")]
        table(f"Worst clusters on locked test: {t} misses (FN)", lambda r, t=t: (r[t + "_test_fn"], r[t + "_test_pos"]), cols)
        table(f"Worst clusters on locked test: {t} false covers (FP)", lambda r, t=t: (r[t + "_test_fp"], r[t + "_test_neg"]), cols)
    cols = [("nn dist", lambda r: f"{r['nn_dist_med']:.3f}"),
            ("nude FN", lambda r: f"{r['t_nude_test_fn']}/{r['t_nude_test_pos']}"),
            ("reveal FN", lambda r: f"{r['t_reveal_test_fn']}/{r['t_reveal_test_pos']}")]
    table("Coverage gap: test clusters far from any train vector (median cosine dist to nearest train)",
          lambda r: r["nn_dist_med"], cols, flt=lambda r: r["locked_test"] >= 5)
    cols = [(f"{t} noisy", lambda r, t=t: str(r[t + "_noisy"])) for t in noise]
    table("Suspected label noise (train label differs from >=80% of its 10 neighbours)",
          lambda r: sum(r[t + "_noisy"] for t in noise), cols)
    table("Redundant / one-source clusters (large, one group > 90%)", lambda r: r["n"],
          [("main share", lambda r: f"{r['main_group_share']:.0%}")], flt=lambda r: r["main_group_share"] > 0.9)
    table("Thin clusters: test has them, train has < 20", lambda r: r["locked_test"],
          [("-", lambda r: "")], flt=lambda r: r["locked_test"] >= 5 and r["train"] < 20)
    # worst individual suspected labels
    md += ["", "## Top suspected label errors per target (path, label, neighbour disagreement)"]
    for t, (ids, sus) in noise.items():
        j = TARGETS.index(t)
        md.append(f"### {t}: {int((sus >= 0.8).sum())} of {len(ids)} rows >= 0.8")
        by = Counter(grp[ids[sus >= 0.8]].tolist()).most_common(8)
        md.append("by group: " + ", ".join(f"{g}={v}" for g, v in by))
        for i in ids[np.argsort(-sus)[:12]]:
            md.append(f"- {paths[i]} label={lab[i, j]:.0f}")
    with open(f"{OUT}/data_map.md", "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("report written", flush=True)

    # interactive UMAP on a stratified subsample (all locked-test rows + random rest)
    import plotly.graph_objects as go
    import umap
    rng = np.random.default_rng(0)
    rest = np.setdiff1d(np.arange(n), te)
    pick = np.concatenate([te, rng.choice(rest, min(a.umap_n - len(te), len(rest)), replace=False)])
    emb2 = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(x[pick])
    j_n, j_r = TARGETS.index("t_nude"), TARGETS.index("t_reveal")
    err = np.full(len(pick), "no label/score", dtype=object)
    for q, i in enumerate(pick):
        if split[i] == "locked_test" and not np.isnan(sc[i, j_r]):
            e = []
            for t in ("t_nude", "t_reveal"):
                j = TARGETS.index(t)
                if not np.isnan(tl[i, j]):
                    p = sc[i, j] >= thr[j]
                    e.append(f"{t[2:]} {'FN' if tl[i, j] == 1 and not p else 'FP' if tl[i, j] == 0 and p else 'ok'}")
            err[q] = ", ".join(e)
    hover = [f"{paths[i]}<br>cl {cl[i]} {grp[i]} {split[i]}" for i in pick]
    fig = go.Figure()
    modes = {"group": grp[pick], "split": split[pick], "cluster": cl[pick].astype(str), "locked-test error": err}
    for k, (name, vals) in enumerate(modes.items()):
        for v in sorted(set(vals.tolist())):
            m = vals == v
            fig.add_trace(go.Scattergl(x=emb2[m, 0], y=emb2[m, 1], mode="markers", name=str(v), text=np.array(hover)[m],
                                       hoverinfo="text", marker=dict(size=3), visible=(k == 0),
                                       meta=name, showlegend=True))
    names = list(modes)
    buttons = [dict(label=nm, method="update", args=[{"visible": [tr_.meta == nm for tr_ in fig.data]}]) for nm in names]
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.1)], height=850, template="plotly_dark",
                      title="SigLIP vector map (UMAP)")
    fig.write_html(f"{OUT}/data_map.html", include_plotlyjs=True)
    print("html written", flush=True)


if __name__ == "__main__":
    main()
