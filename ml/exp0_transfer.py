"""Stage 0c: domain transfer. Train probes on public images (Open Images, Gemini labels) and test
them on real feed regions from the phone dumps (Gemini labels too). Also reports how often two
Gemini models agree on the feed, which bounds how accurate any student can look.

    ml/.venv/Scripts/python ml/exp0_transfer.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp0_eval import MEN, WOMEN, auc, logreg  # noqa: E402
from exp0_public import mnv3_feats, siglip_feats  # noqa: E402


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if "women" in r}


def recall_at_fp(scores, y, fp=0.05):
    """Share of positives caught when the threshold lets through at most `fp` of negatives."""
    neg = np.sort(scores[y == 0])[::-1]
    if len(neg) == 0 or y.sum() == 0:
        return float("nan")
    t = neg[min(int(np.floor(fp * len(neg))), len(neg) - 1)]
    return float((scores[y == 1] > t).mean())


def main():
    pub = [r for r in load("ml/data/openimages/labels_gemini.jsonl").values() if not r.get("drop")]
    feed_a = load("ml/data/feed/labels_gemini.jsonl")
    feed_b = load("ml/data/feed/labels_gemini_b.jsonl")
    ids = sorted(i for i in feed_a if i in feed_b)

    print(f"Gemini agreement on {len(ids)} feed regions (3.6-flash vs 3.7-flash):")
    for g, cls in (("women", WOMEN), ("men", MEN)):
        a = np.array([cls.index(feed_a[i][g]) for i in ids])
        b = np.array([cls.index(feed_b[i][g]) for i in ids])
        print(f"  {g}: exact {np.mean(a == b):.0%}, within one class {np.mean(abs(a - b) <= 1):.0%}")
        for k in range(1, len(cls)):
            print(f"    >= {cls[k]:9s} agree {np.mean((a >= k) == (b >= k)):.0%}"
                  f"  (pos A={int((a >= k).sum())}, B={int((b >= k).sum())})")

    pub_paths = [f"ml/data/openimages/img/{r['id']}.jpg" for r in pub]
    feed_paths = [f"ml/data/feed/img/{i}.jpg" for i in ids]
    sig_pub, _ = siglip_feats(pub_paths, "google/siglip-base-patch16-224")
    sig_feed, _ = siglip_feats(feed_paths, "google/siglip-base-patch16-224")
    mn_pub, mn_feed = mnv3_feats(pub_paths, 320), mnv3_feats(feed_paths, 320)

    print("\nProbe trained on public images, tested on feed regions (labels: 3.6-flash)")
    print(f"{'threshold':22s} {'pos':>4s} {'siglip AUC':>11s} {'R@5%FP':>7s} {'mnv3s@320 AUC':>14s} {'R@5%FP':>7s}")
    for g, cls in (("women", WOMEN), ("men", MEN)):
        yp_all = np.array([cls.index(r[g]) for r in pub])
        yf_all = np.array([cls.index(feed_a[i][g]) for i in ids])
        for k in range(1, len(cls)):
            yp, yf = (yp_all >= k).astype(float), (yf_all >= k).astype(float)
            if yp.sum() < 5 or yf.sum() < 3 or len(yf) - yf.sum() < 3:
                continue
            row = []
            for xp, xf in ((sig_pub, sig_feed), (mn_pub, mn_feed)):
                mu, sd = xp.mean(0), xp.std(0) + 1e-6
                w, b = logreg((xp - mu) / sd, yp, l2=5.0, iters=800, lr=0.3)
                s = ((xf - mu) / sd) @ w + b
                row += [auc(s, yf), recall_at_fp(s, yf)]
            print(f"{g + ' >= ' + cls[k]:22s} {int(yf.sum()):4d} {row[0]:11.2f} {row[1]:7.0%} {row[2]:14.2f} {row[3]:7.0%}")


if __name__ == "__main__":
    main()
