"""Finds and corrects wrong labels in the teachers' older rows (25 Dec 2026). Fashionpedia's attributes ("mini", "plunging") had made 3,800 rows level 2: a sixth of them are clothes on a hanger, coats, hoodies.

The teachers have learned these labels by heart (score .95-1 on them), so their own doubt says nothing. The judge is a linear model on the public SigLIP vectors (ml/out/emb_siglip.npz) that never saw the label's
source (Fashionpedia) or its fold (the others). What it doubts goes to Haiku; a label is turned around only when both say so, and becomes unknown where only Haiku does.

    ml/.venv/Scripts/python ml/audit_old.py doubt        # -> ml/out/hard/audit/: oof.json, sheets.json ("is anybody there?": ml/sheet_round.py, folder sheets_clothes), grid_strong.json, grid_rest.json
                                                         #    (all questions: ml/label_round.py make ... --grid, folders grid_strong, grid_rest)
    ml/.venv/Scripts/python ml/audit_old.py fix          # after `read` of these rounds: adds the corrections to ml/out/ft14_inputs/fix_old.json (made by ml/build_fix.py) and writes
                                                         #    ml/out/auto/list_audit.json (the same photos for ml/refit_head.py)
"""
import collections
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import ZONES  # noqa: E402

DIR, IN = "ml/out/hard/audit", "ml/out/ft14_inputs"
T = ("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude")
LOW = dict(fp=dict(t_casual=.3, t_reveal=.3, t_strong=.6), other=dict(t_woman=.2, t_casual=.2, t_reveal=.2, t_strong=.5, t_nude=.3))  # a "yes" under this is doubted
HIGH = dict(t_woman=.8, t_casual=.85, t_reveal=.8, t_strong=.7, t_nude=.6)  # a "no" from here on
SKIP = ("misalign", "synth_neg", "oi_neg", "men_pool", "web")


def old_rows():
    """The older rows as ml/kaggle_ft14/run.py puts them together, and the photo that each made-up phone screen shows."""
    rows = json.load(open("ml/out/kaggle/data/soft_labels.json", encoding="utf-8"))
    synth = [json.loads(v) for v in open("ml/out/kaggle_synth/phone_synth_labels.jsonl", encoding="utf-8")]
    rows += synth
    z = json.load(open("ml/out/kaggle/zone_labels/zone_labels.json", encoding="utf-8"))
    have = {r["path"] for r in rows}
    rows += [r for r in z.get("extra_rows", []) if r["path"] not in have and r.get("src") not in ("commons2", "nude_synth")]
    drop = set(z["drop"])
    rows = [r for r in rows if r["path"] not in drop]
    for r in rows:
        r.update(z["labels"].get(r["path"], {}))
    have = {r["path"] for r in rows}
    rows += [r for r in json.load(open("ml/out/kaggle/ft8_packs/ft8_extra.json", encoding="utf-8")).get("extra_rows", []) if r["path"] not in have]
    made = {}
    for v in open("ml/data/phone_synth/labels.jsonl", encoding="utf-8"):
        r = json.loads(v)
        made[r["path"].replace("\\", "/")] = (r["src_path"].replace("\\", "/"), r["mode"])
    return rows, made


def doubt():
    import torch
    torch.set_num_threads(4)
    rows, _ = old_rows()
    z = np.load("ml/out/emb_siglip.npz", allow_pickle=False)
    at = {p: i for i, p in enumerate(z["paths"].tolist())}
    rows = [r for r in rows if r["path"] in at]
    x = z["emb"][[at[r["path"]] for r in rows]].astype("float32")
    del z
    x = torch.tensor(x / np.linalg.norm(x, axis=1, keepdims=True)) * 30
    src, fold, oof = np.array([r["src"] for r in rows]), np.random.default_rng(0).integers(0, 5, len(rows)), {r["path"]: dict(src=r["src"]) for r in rows}
    for t in T:
        y = np.array([-1 if r.get(t) is None else int(r[t]) for r in rows])
        for q in range(5):
            m = torch.tensor((fold != q) & (src != "fp") & (y >= 0))
            xm, ym = x[m], torch.tensor(y.astype("float32"))[m]
            w, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], max_iter=120, line_search_fn="strong_wolfe")
            pos = ((ym == 0).sum() / (ym == 1).sum()).clamp(.5, 2)

            def loss():
                opt.zero_grad()
                v = torch.nn.functional.binary_cross_entropy_with_logits(xm @ w + b, ym, pos_weight=pos) + 2e-3 * (w ** 2).sum()
                v.backward()
                return v

            opt.step(loss)
            k = np.where(fold == q)[0]
            for i, v in zip(k, torch.sigmoid(x[torch.tensor(k)] @ w.detach() + b.detach()).tolist()):
                oof[rows[i]["path"]][t] = [round(v, 4), int(y[i])]
    done, mine = json.load(open(f"{IN}/fix_old.json", encoding="utf-8")), f"{IN}/fix_audit.json"
    if os.path.exists(mine):  # what an earlier audit corrected may be asked again
        done = set(done) - set(json.load(open(mine, encoding="utf-8")))
    clothes, rest, why = [], [], collections.Counter()
    for p, o in oof.items():
        if o["src"] in SKIP or p in done or not os.path.exists(p):
            continue
        if o["src"] == "fp" and o["t_woman"][1] == 1 and o["t_woman"][0] < .4:
            clothes.append(dict(path=p, group="clothes", id="fp_" + os.path.basename(p)[:-4]))
            continue
        low = LOW["fp" if o["src"] == "fp" else "other"]
        d = [(t, o[t][1]) for t in T if (o[t][1] == 1 and o[t][0] < low.get(t, 0)) or (o[t][1] == 0 and o[t][0] >= HIGH[t])]
        if d:
            rest.append(dict(path=p, group="old_" + o["src"], doubt=d))
            why.update((o["src"], *v) for v in d)
    for v in (clothes, rest):
        random.Random(3).shuffle(v)
    strong = [r for r in rest if any(t == "t_strong" for t, _ in r["doubt"])]
    os.makedirs(DIR, exist_ok=True)
    for name, v in dict(oof=oof, sheets=clothes, grid_strong=strong, grid_rest=[r for r in rest if r not in strong]).items():
        json.dump(v, open(f"{DIR}/{name}.json", "w", encoding="utf-8", newline="\n"))
    print("women without a woman?", len(clothes), "| doubted at level 2:", len(strong), "| other doubts:", len(rest) - len(strong), dict(why))


def fix():
    rows, made = old_rows()
    by, oof = {r["path"]: r for r in rows}, json.load(open(f"{DIR}/oof.json", encoding="utf-8"))
    out, drop, st = {}, set(), collections.Counter()
    path = {r["id"]: r["path"] for r in json.load(open(f"{DIR}/sheets.json", encoding="utf-8"))}
    for i, a in json.load(open(f"{DIR}/sheets_clothes/answers.json", encoding="utf-8")).items():
        p = path[i]
        old, o = by[p], oof[p]
        if a["child"] != "no":
            drop.add(p)
        elif a["people"] == "none" and a["woman"] == "no" and a["nude"] == a["exposed"] == "no":
            out[p] = dict(dict.fromkeys(("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude", *ZONES), 0), t_manpart=None)
            st["clothes: nobody there"] += 1
        elif a["woman"] == "no" and a["people"] == "yes" and a["exposed"] == "no" and a["nude"] == "no":  # a man, a child-size mannequin: nothing to cover
            out[p] = dict(dict.fromkeys(("t_woman", "t_casual", "t_reveal", "t_strong", *ZONES), 0))
            st["clothes: somebody, not a woman"] += 1
        elif old.get("t_strong") == 1 and a["exposed"] == "no" and o["t_strong"][0] < .6:
            low = o["t_strong"][0] < .3
            out[p] = dict(t_strong=0 if low else None, **{z: None for z in ZONES if old.get(z) == 1})
            st["clothes: a woman, level 2 " + ("turned off" if low else "unknown")] += 1
        else:
            st["clothes: the label stays"] += 1
    for d in ("grid_strong", "grid_rest"):
        f = f"{DIR}/{d}/rows.json"
        if not os.path.exists(f):
            print("not read yet:", f)
            continue
        drop |= set(json.load(open(f"{DIR}/{d}/drop.json", encoding="utf-8")))
        for r in json.load(open(f, encoding="utf-8")):
            p = r["path"]
            old, o, new = by[p], oof[p], {}
            for t in T:
                a, b = old.get(t), r[t]
                if b is None or a == b:
                    continue
                sure = o[t][0] >= .8 if b else o[t][0] < .3  # by eye (60 pictures): right nearly always under .3; .3-.6 are short dresses that end near the middle of the thigh
                new[t] = b if a is None or sure else None  # two against one, or nobody knew
                st[t, "unknown -> known" if a is None else "turned " + ("on" if b else "off") if new[t] is not None else "unknown now"] += 1
            if any(k in new for k in ("t_reveal", "t_strong", "t_casual", "t_woman")):
                new.update({z: r.get(z) for z in ZONES})
            if new.get("t_nude", old.get("t_nude")) == 1 and new.get("t_strong") == 0:  # somebody nude, mostly painted: never "nothing to cover"
                new["t_strong"] = None
            if r.get("t_nude") == 1 and new.get("t_nude") == 1:
                st["nude after all"] += 1
            if new:
                out[p] = new
            st[d, "corrected" if any(old.get(t) is not None for t in T if t in new) else "only more known" if new else "the label was right"] += 1
    shots = 0
    for p, (src, mode) in made.items():  # made-up phone screens of these photos: a photo that is shown whole has all its labels, a cut one only the "no"
        if p in by and src in out:
            v = {t: x if mode == "contain" or x == 0 else None for t, x in out[src].items() if t in T}
            v = {t: x for t, x in v.items() if by[p].get(t) != x and not (x is None and by[p].get(t) is None)}
            if v:
                out[p] = v
                shots += 1
        if p in by and src in drop:
            drop.add(p)
    mine, f = f"{IN}/fix_audit.json", f"{IN}/fix_old.json"
    whole = json.load(open(f, encoding="utf-8"))
    for p in json.load(open(mine, encoding="utf-8")) if os.path.exists(mine) else ():  # an earlier run of this
        whole.pop(p, None)
    none = dict.fromkeys(("t_woman", "t_casual", "t_reveal", "t_manpart", "t_strong", "t_nude", *ZONES))
    out.update({p: dict(none) for p in drop})  # may show a minor: no label at all, the trainer leaves such rows out
    assert not set(out) & set(whole), "a photo that ml/build_fix.py corrects too"
    json.dump(out, open(mine, "w", encoding="utf-8", newline="\n"))
    whole.update(out)
    json.dump(whole, open(f, "w", encoding="utf-8", newline="\n"))
    six = ("t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong")
    lst = [dict(path=p, group="clothes" if oof[p]["t_woman"][0] < .4 and oof[p]["src"] == "fp" else "older photos", id=os.path.basename(p)[:-4], **{t: v.get(t, by[p].get(t)) for t in six}) for p, v in out.items() if p in oof and p not in drop]
    json.dump(lst, open("ml/out/auto/list_audit.json", "w", encoding="utf-8", newline="\n"))
    for k, v in sorted(st.items(), key=str):
        print("  ", k, v)
    print(len(out), "rows corrected, of them", shots, "made-up phone screens;", len(drop), "may show a minor;", len(whole), "in fix_old.json;", len(lst), "photos for the last layer")


if __name__ == "__main__":
    dict(doubt=doubt, fix=fix)[sys.argv[1]]()
