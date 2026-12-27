"""The last layer of a phone model, fitted again on the phone regions that have labels of our own (25 Dec 2026). The students only copy the teachers, and at level 3 the teachers themselves are behind the labels, so
the outputs that decide level 3 (casual, reveal) gain: out of fold (by search word) the needless answers of casual at 95% recall fall from 20.5% to 16.6%. `strong` (level 2) gains nothing out of fold: left alone.
Every output becomes a * old + hidden @ d + b, d held close to 0 (--lam): no new training, no change in the app. Then second_look caches and ml/calibrate_app.py, as after ml/mix_head.py.

    ml/.venv/Scripts/python ml/head_feats.py ml/out/f30/f30b.pt ml/out/f30/feats_f30b phone=ml/out/auto/list_phone_rows.json locked locked:0.12
    ml/.venv/Scripts/python ml/refit_head.py ml/out/f30/f30c.pt ml/out/f30/f30d.pt ml/out/f30/feats_f30b      # also writes the locked scores of f30d, both views
    ... refit_head.py ml/out/f30/f30c.pt ml/out/f30/f30e.pt ml/out/f30/feats_f30b --targets t_woman,t_casual,t_reveal,t_strong --also hard2.npz=ml/out/auto/list_hard2.json   # with the app screens and hard photos
"""
import argparse
import json
import os
import re

import numpy as np
import torch

from levels import to_v8, to_v9

PLACE = dict(t_woman=0, t_casual=1, t_reveal=2, t_manpart=3, t_nude=4, t_strong=5)
ROWS = "ml/out/ft14_inputs/ft14_extra.json"  # ml/build_ft14.py
OUT_OF_ALL, HELD = "ml/out/ft14_inputs/minors.json", "ml/out/ft14_inputs/held.json"  # ml/build_hard.py


def may_show_a_minor():
    """File names. The list names the held-out photos too, which only the trainings leave out."""
    return set(json.load(open(OUT_OF_ALL, encoding="utf-8"))) - {r["id"][:16] + ".jpg" for r in json.load(open(HELD, encoding="utf-8"))}


def hidden(h, net):
    x = h.astype("float32") @ net["head.0.weight"].float().numpy().T + net["head.0.bias"].float().numpy()
    return x * np.clip(x + 3, 0, 6) / 6  # Hardswish


def fit(x, z0, y, lam, w=None):
    """(d, b, a) of the new output a * z0 + x @ d + b: logistic regression, d on standardized inputs and pulled to 0."""
    x, z0, y = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in (x, z0, y))
    w = None if w is None else torch.tensor(w / w.mean(), dtype=torch.float32)
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-2)
    g = (x - mu) / sd
    d, b, a = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True), torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([d, b, a], max_iter=200, line_search_fn="strong_wolfe", history_size=20)

    def loss():
        opt.zero_grad()
        v = torch.nn.functional.binary_cross_entropy_with_logits(a * z0 + g @ d + b, y, weight=w) + lam * (d ** 2).sum() + 0.01 * ((a - 1) ** 2).sum()
        v.backward()
        return v

    opt.step(loss)
    d, b, a = d.detach(), b.detach(), a.detach()
    return (d / sd).numpy(), float(b - (mu / sd * d).sum()), float(a)


def needless(s, y, recall):
    t = np.sort(s[y == 1])[::-1][int(np.ceil(recall * (y == 1).sum())) - 1]
    return (s[y == 0] >= t).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("feats", help="folder of ml/head_feats.py, made with src or with a model that differs from it in the last layer only")
    ap.add_argument("--targets", default="t_casual,t_reveal")
    ap.add_argument("--lam", type=float, default=0.03)
    ap.add_argument("--phone-x", type=float, default=1.0, help="weight of a phone region in the fit against a picture of --also")
    ap.add_argument("--also", default="", help="more pictures with labels: files of ml/head_feats.py and their lists, whose rows carry the targets, a group and an id: hard2.npz=ml/out/auto/list_hard2.json,nude.npz=...")
    ap.add_argument("--two", action="store_true", help="fit on both views of every picture (the app's second look): needs the :0.12 files of ml/head_feats.py for all of them")
    ap.add_argument("--guide", choices=("v8", "v9"), default=os.environ.get("GUIDE", "v8"), help="level-definition conversion (v8 while judging f33 against f31g; v9 for next shipped model)")
    a = ap.parse_args()
    conv = to_v9 if a.guide == "v9" else to_v8
    sd = torch.load(a.src, map_location="cpu")
    net = sd.get("model", sd)
    w, b0 = net["head.3.weight"].clone(), net["head.3.bias"].clone()
    f = np.load(f"{a.feats}/phone.npz")
    near = lambda n: [hidden(np.load(f"{a.feats}/{n}_inner12.npz")["h"], net)] if a.two else []  # noqa: E731
    xi = near("phone")
    lab = {r["path"]: conv(r) for r in json.load(open(ROWS, encoding="utf-8"))["extra_rows"]}
    rows, x = [lab.get(str(p), {}) for p in f["paths"]], hidden(f["h"], net)
    word = [re.sub(r"_\d+(_\d+)?\.jpg$", "", str(p).split("/")[-1]) for p in f["paths"]]
    files = list(f["paths"])
    kind = ["phone"] * len(rows)
    for spec in filter(None, a.also.split(",")):
        f, lst = spec.split("=")
        xi += near(f[:-4])
        f, lst = np.load(f"{a.feats}/{f}"), {r["path"]: conv(r) for r in json.load(open(lst, encoding="utf-8"))}
        more = [lst.get(str(p), dict(group="no label", id=os.path.basename(str(p)))) for p in f["paths"]]  # a picture that got no label (left out, doubtful) plays no part
        rows, x = rows + more, np.concatenate([x, hidden(f["h"], net)])
        files += list(f["paths"])
        kind += [r["group"] if r["group"] in ("apps", "nudity pool", "drawn", "nobody", "clothes", "older photos") else "hard photos" for r in more]
        word += [r["id"][:7] if r["id"].startswith("mv") else r["id"][:60] for r in more]  # neighbouring screens (often one app), one photo or one series of photos
    left_out, files = may_show_a_minor(), [str(p) for p in files]
    rows = [{} if os.path.basename(p) in left_out else r for p, r in zip(files, rows)]
    xi = np.concatenate(xi) if xi else None
    assert xi is None or len(xi) == len(x)
    kind, names = np.array(kind), sorted(set(word))
    wt = np.where(kind == "phone", a.phone_x, 1.0)
    part = dict(zip(names, np.random.default_rng(1).integers(0, 5, len(names))))
    fold = np.array([part[v] for v in word])
    for t in filter(None, a.targets.split(",")):  # --targets "" only writes the scores
        k = PLACE[t]
        y = np.array([-1 if r.get(t) is None else r[t] for r in rows])
        z0, m, out = x @ w[k].float().numpy() + float(b0[k]), y >= 0, np.zeros(len(y))

        def fitted(u):
            if xi is None:
                return fit(x[u], z0[u], y[u], a.lam, wt[u])
            return fit(np.concatenate([x[u], xi[u]]), np.concatenate([z0[u], xi[u] @ w[k].float().numpy() + float(b0[k])]), np.tile(y[u], 2), a.lam, np.tile(wt[u], 2))
        for q in range(5):
            d, b, s = fitted(m & (fold != q))
            out[fold == q] = s * z0[fold == q] + x[fold == q] @ d + b
        home, want = ("nudity pool", (.98, .995)) if t == "t_nude" else ("phone", (.88, .95))  # the phone regions hold 66 nude ones
        p = m & (kind == home)
        print(f"{t}: {(y[p] == 1).sum()} yes, {(y[p] == 0).sum()} no; needless answers on {home} at {want[0]:.1%} / {want[1]:.1%} recall, out of fold: "
              + " / ".join(f"{needless(z0[p], y[p], g):.1%} -> {needless(out[p], y[p], g):.1%}" for g in want))
        for e in sorted(e for e in set(kind[m]) - {home} if (kind[m] == e).sum() > 9):  # at the threshold of the second recall
            q, at = m & (kind == e), [np.sort(v[p & (y == 1)])[::-1][int(np.ceil(want[1] * (p & (y == 1)).sum())) - 1] for v in (z0, out)]
            print(f"  {e}: {(y[q] == 1).sum()} yes, {(y[q] == 0).sum()} no; needless " + " -> ".join(f"{(v[q & (y == 0)] >= h).mean():.1%}" + (f" (found {(v[q & (y == 1)] >= h).mean():.1%})" if (y[q] == 1).any() else "") for v, h in zip((z0, out), at)))
        d, b, s = fitted(m)
        net["head.3.weight"][k] = s * w[k] + torch.tensor(d, dtype=w.dtype)
        net["head.3.bias"][k] = s * b0[k] + b
    torch.save(sd, a.dst)
    print("written:", a.dst)
    w, b0, name = net["head.3.weight"].float().numpy(), net["head.3.bias"].float().numpy(), os.path.splitext(os.path.basename(a.dst))[0]
    from locked_test import MANIFEST
    sha = {r["path"]: r["sha1"] for r in map(json.loads, open(MANIFEST, encoding="utf-8"))}
    for src, dst in (("locked", f"ml/out/locked_v7_scores_{name}.json"), ("locked_inner12", f"ml/out/locked_v7_inner12_{name}.json")):
        if os.path.exists(f"{a.feats}/{src}.npz"):
            f = np.load(f"{a.feats}/{src}.npz")
            p = 1 / (1 + np.exp(-(hidden(f["h"], net) @ w.T + b0).astype(float)))
            json.dump({sha[str(q)]: [round(float(v), 6) for v in r[:6]] for q, r in zip(f["paths"], p) if str(q) in sha}, open(dst, "w", encoding="utf-8", newline="\n"))
            print("written:", dst)


if __name__ == "__main__":
    main()
