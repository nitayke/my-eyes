"""Labels for teacher ft10 = ft8's data and recipe + labeled regions of real app screens + the level-3 definition of 23 Dec 2026.

    ml/.venv/Scripts/python ml/merge_gemini_v6.py --write --partial   # the labels first
    ml/.venv/Scripts/python ml/build_ft10.py                          # counts only
    ml/.venv/Scripts/python ml/build_ft10.py --write                  # ml/out/ft10_inputs/: ft10_extra.json (labels, ~2 MB) + f19_best_ema.pt

The images are already on Kaggle (phone_pack in modesty-f19-inputs, phone_pack2 in modesty-f21-inputs), so no image ships.
f19_best_ema.pt is the start of the student that follows (ml/kaggle_f24).
ft10_extra.json, read by ml/kaggle_ft10/run.py:
  extra_rows   guide-v6 rows, one vote each (Gemini, or Haiku since 24 Dec). None = unknown, the loss skips it.
  mask_casual  older women labeled "not level 3" who probably wear leggings or tights without a skirt (level 3 since guide v6):
               their t_casual becomes unknown. Found by a linear probe on SigLIP vectors, not by a label.
  boost        sampling weight of the new rows.
  drop         phone regions whose label says "may show a minor": never trained, also not by the student (ml/kaggle_f25; f19-f24 still had them).
Level-2 answers left out (unknown), measured on 24 Dec (ml/RESULTS.md). "The teacher" = ft8, and for rows ft10 did not train on the average of both:
  - "exposed" only because of `breast_skin` / `back_skin` where the teacher is sure it is not (< SURE_NO): Gemini's weakest questions;
  - Haiku's "not exposed" where the teacher is nearly sure it is (>= SURE_YES): Haiku misses small exposures (a strip of back, a small cleft).
"""
import collections
import json
import os
import shutil
import struct
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import ZONES  # noqa: E402
from locked_test import locked_paths_and_hashes, sha1  # noqa: E402

D, OUT = "ml/out/gemini_v6", "ml/out/ft10_inputs"
SURE_NO, SURE_YES, BOOST = 0.42, 0.85, 3.0
L2 = ("z_swim", "z_breast", "z_belly", "z_back", "z_thigh_up")  # the zones behind t_strong


def vectors(paths):
    """SigLIP vectors of `paths` that are in ml/out/emb_siglip.npz, read without loading the whole file: (found paths, unit rows)."""
    f = "ml/out/emb_siglip.npz"
    head = zipfile.ZipFile(f).getinfo("emb.npy").header_offset
    with open(f, "rb") as fh:
        fh.seek(head)
        a, b = struct.unpack("<HH", fh.read(30)[26:30])
        fh.seek(head + 30 + a + b)
        v = np.lib.format.read_magic(fh)
        shape, _, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
        emb = np.memmap(f, dtype=dt, mode="r", offset=fh.tell(), shape=shape)
    at = {p.replace("\\", "/"): k for k, p in enumerate(np.load(f)["paths"].tolist())}
    found = [p for p in paths if p in at]
    x = np.stack([np.asarray(emb[at[p]], np.float32) for p in found])
    return found, x / np.linalg.norm(x, axis=1, keepdims=True)


def ridge(x, y, lam=300.0):
    """Balanced ridge classifier -> weights and bias."""
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum()) * len(y)
    mu = (x * w[:, None]).sum(0) / w.sum()
    xc, t = x - mu, np.where(y, 1., -1.)
    k = (xc * w[:, None]).T @ xc
    k[np.diag_indices_from(k)] += lam / x.shape[1]
    c = np.linalg.solve(k, (xc * w[:, None]).T @ t)
    return c, -mu @ c


def old_women():
    """Paths ft8 trained on as "a woman, not level 3"."""
    k = "ml/out/kaggle"
    rows = {r["path"]: r for r in json.load(open(f"{k}/data/soft_labels.json", encoding="utf-8"))}
    z = json.load(open(f"{k}/zone_labels/zone_labels.json", encoding="utf-8"))
    for r in z["extra_rows"] + json.load(open(f"{k}/ft8_packs/ft8_extra.json", encoding="utf-8"))["extra_rows"]:
        rows.setdefault(r["path"], r)
    for p, t in z["labels"].items():
        if p in rows:
            rows[p].update(t)
    syn = [json.loads(line) for line in open("ml/out/kaggle_synth/phone_synth_labels.jsonl", encoding="utf-8")]
    return [r["path"] for r in list(rows.values()) + syn if r.get("t_woman") == 1 and r.get("t_casual") == 0]


def main():
    rows = json.load(open(f"{D}/teacher_rows.json", encoding="utf-8"))
    ft8 = {r["path"].replace("\\", "/"): r for r in json.load(open("ml/data/phone_train/pack.json", encoding="utf-8"))}
    ft10 = json.load(open("ml/out/ft10_kaggle/phone_rows.json", encoding="utf-8"))  # its scores of the phone regions
    learned = {r["path"] for r in json.load(open("ml/out/ft10_extra_v1_used_by_ft10.json", encoding="utf-8"))["extra_rows"]}
    logit = lambda v: np.log(np.clip(v, 5e-4, 1 - 5e-4) / (1 - np.clip(v, 5e-4, 1 - 5e-4)))  # noqa: E731
    lp, lh = locked_paths_and_hashes()
    st, out = collections.Counter(), []
    for r in rows:
        r["path"] = p = r["path"].replace("\\", "/")
        if p not in ft8:
            st["not in the phone packs"] += 1
            continue
        if p in lp or sha1(p) in lh:
            sys.exit(f"locked test image in the training rows: {p}")
        s = ft8[p]["soft_t_strong"]
        if p not in learned:
            s = 1 / (1 + np.exp(-(logit(s) + logit(ft10[p]["soft_t_strong"])) / 2))
        why = [z for z in L2 if r.get(z) == 1]
        if r["t_strong"] == 1 and s < SURE_NO and not r["t_nude"] and set(why) <= {"z_breast", "z_back"}:
            r.update(dict.fromkeys(["t_strong", *why]))
            st["masked: exposed only by a small cleft or back, the teacher says no"] += 1
        elif r["src"] == "haiku_v6" and r["t_strong"] == 0 and s >= SURE_YES:
            r.update(dict.fromkeys(["t_strong", *L2]))
            st["masked: Haiku says not exposed, the teacher nearly sure it is"] += 1
        if r["src"] == "haiku_v6" and r["z_shoulder"] == 1 and r["z_chest"] == 0:  # Haiku misses low necklines on bare-shoulder tops
            r["z_chest"] = None
            if not (r["z_knee"] or r["leggings"]):
                r["t_casual"] = None
            st["masked: Haiku's neckline on a bare-shoulder top"] += 1
        st[r["src"]] += 1
        out.append(r)

    # The probe: v6 women as examples, the threshold keeps 95% of their leggings when each search is predicted by the others.
    women = [r for r in out if r["t_woman"] == 1]
    leg = {r["path"]: bool(r["leggings"]) for r in women}
    p, x = vectors(list(leg))
    y, grp = np.array([leg[q] for q in p]), np.array([os.path.basename(q).rsplit("_", 2)[0] for q in p])
    fold = np.unique(grp, return_inverse=True)[1] % 5
    s = np.empty(len(p))
    for k in range(5):
        c, b = ridge(x[fold != k], y[fold != k])
        s[fold == k] = x[fold == k] @ c + b
    thr = np.quantile(s[y], 0.05)
    c, b = ridge(x, y)
    old, xo = vectors(old_women())
    mask = [q for q, v in zip(old, xo @ c + b) if v >= thr]
    print("rows:", dict(st))
    print(f"leggings probe: {int(y.sum())} of {len(y)} women; at 95% recall it also flags {np.mean(s[~y] >= thr):.0%} of the others")
    print(f"older 'not level 3' women with a vector: {len(old)}; masked as possible leggings: {len(mask)}")
    known = {t: collections.Counter(str(r.get(t)) for r in out) for t in ("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude", "t_manpart")}
    print("targets:", {t: dict(v) for t, v in known.items()})
    if "--write" in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        keep = ("path", "src", "trusted", "leggings", "t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong", *ZONES)
        drop = sorted({p.replace("\\", "/") for p in json.load(open(f"{D}/drop.json", encoding="utf-8"))} & set(ft8))
        assert not set(drop) & {r["path"] for r in out}
        json.dump(dict(extra_rows=[{k: r.get(k) for k in keep} for r in out], mask_casual=mask, boost={r["path"]: BOOST for r in out}, drop=drop),
                  open(f"{OUT}/ft10_extra.json", "w", encoding="utf-8", newline="\n"))
        json.dump({"title": "modesty-ft10-inputs", "id": "nitayke/modesty-ft10-inputs", "licenses": [{"name": "other"}]},
                  open(f"{OUT}/dataset-metadata.json", "w", encoding="utf-8", newline="\n"))
        shutil.copyfile("ml/out/f19_kaggle/out/best_ema.pt", f"{OUT}/f19_best_ema.pt")
        print("written", os.path.getsize(f"{OUT}/ft10_extra.json") // 1024, "KB")


if __name__ == "__main__":
    main()
