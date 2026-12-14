"""Does a teacher need the 4 corner tiles to make good training labels, or is the whole image enough?

Tiles cost 5x on a CPU (ml/kaggle_label_cpu_bench: 0.57 vs ~3 img/s per teacher on Kaggle's 4 cores).
Scores every image ONCE with 5 crops and keeps both scores: whole = crop 0, tiles = max over the 5 crops
(the recipe in ml/kaggle_label). Sets: feed_test dev, nude_test dev, phone label sets (guide v4 labels).
Then a paired bootstrap of tiles - whole on the same rows (AUC, FPR at 95% / 98% recall).

    ml/.venv/Scripts/python ml/tiles_vs_whole.py ml/out/ft7/ft_last.pt [N=2000]
    SETS=phone THREADS=2 ...   # only the phone label sets, 2 cores
Scores are cached in ml/out/tiles_vs_whole_<ckpt dir>.json; delete it to re-score.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import feed_test, nude_test  # noqa: E402
from eval_report import fpr_at, levels  # noqa: E402
from exp0_eval import auc  # noqa: E402
from levels import targets  # noqa: E402

PHONE = ["apps/android-spike/tools/build/label_set", "apps/android-spike/tools/build/label_set_r3"]
torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))  # THREADS=2 on a busy PC


def teacher(ckpt):
    import torchvision.transforms as T
    from transformers import SiglipVisionModel

    class Net(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("model", sd)
    net = Net(sd["head.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    def score(im):
        W, H = im.size
        w, h = int(W * .6), int(H * .6)
        crops = [im] + [im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)]
        with torch.inference_mode():
            p = torch.sigmoid(net(torch.stack([tf(c) for c in crops]))).numpy()[:, :6]
        return p[0].round(4).tolist(), p.max(0).round(4).tolist()
    return score


def phone_rows():
    rows = []
    for D in PHONE:
        for l in open(f"{D}/labels_v4.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            a = json.loads(l)
            t = targets(a)
            if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
                t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)  # UI/text only
            if t is not None:
                rows.append(dict(path=f"{D}/img/{a['id']}.jpg", **t))
    return rows


def boot(y, sa, sb, n, rng):
    """Point estimate and 95% interval of metric(tiles) - metric(whole) on the same resampled rows."""
    m = ~np.isnan(y) & ~np.isnan(sa) & ~np.isnan(sb)
    y, sa, sb = y[m].astype(bool), sa[m], sb[m]
    f = {"auc": lambda s, yy: auc(s, yy.astype(float)),
         "fpr95": lambda s, yy: fpr_at(s, yy, .95)[0],
         "fpr98": lambda s, yy: fpr_at(s, yy, .98)[0]}
    d = {k: [] for k in f}
    for _ in range(n):
        b = rng.integers(0, len(y), len(y))
        yy = y[b]
        if yy.sum() < 5 or (~yy).sum() < 5:
            continue
        for k, fn in f.items():
            d[k].append(fn(sb[b], yy) - fn(sa[b], yy))
    out = [f"(pos {int(y.sum())}, n {len(y)})"]
    for k, fn in f.items():
        lo, hi = np.percentile(d[k], [2.5, 97.5])
        out.append(f"{k} whole {fn(sa, y):.3f} tiles {fn(sb, y):.3f} diff {fn(sb, y) - fn(sa, y):+.3f} "
                   f"[{lo:+.3f}, {hi:+.3f}]{'' if lo <= 0 <= hi else ' *'}")
    return "  ".join(out)


def main():
    ckpt = sys.argv[1]
    n = next((int(a[2:]) for a in sys.argv[2:] if a.startswith("N=")), 2000)
    sets = {"dev": feed_test(part="dev"), "nude_dev": nude_test(part="dev"), "phone": phone_rows()}
    if os.environ.get("SETS"):  # e.g. SETS=phone (feed/nude are answered from ft_scores_e5.json, RESULTS.md 10 Dec)
        sets = {k: v for k, v in sets.items() if k in os.environ["SETS"].split(",")}
    cache = f"ml/out/tiles_vs_whole_{os.path.basename(os.path.dirname(ckpt))}.json"
    S = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = sorted({r["path"] for rs in sets.values() for r in rs} - set(S))
    print({k: len(v) for k, v in sets.items()}, "to score", len(todo), flush=True)
    if todo:
        f = teacher(ckpt)
        for k, p in enumerate(todo):
            try:
                S[p] = f(Image.open(p).convert("RGB"))
            except OSError:
                continue
            if k % 100 == 0:
                print("scored", k, "/", len(todo), flush=True)
                json.dump(S, open(cache, "w"))
        json.dump(S, open(cache, "w"))
    rng = np.random.default_rng(0)
    for name, rows in sets.items():
        rows = [r for r in rows if r["path"] in S]
        W = np.array([S[r["path"]][0] for r in rows])
        T_ = np.array([S[r["path"]][1] for r in rows])
        if name == "nude_dev":
            y = np.array([r["t_nude"] for r in rows], float)
            print(f"{name} L1", boot(y, W[:, 4], T_[:, 4], n, rng), flush=True)
            continue
        Lw, _ = levels(W, rows)
        Lt, _ = levels(T_, rows)
        for lv in ("L1", "L2", "L3"):
            y, sa = Lw[lv]
            if np.nansum(y) < 5:
                continue
            print(f"{name} {lv}", boot(y, sa, Lt[lv][1], n, rng), flush=True)


if __name__ == "__main__":
    main()
