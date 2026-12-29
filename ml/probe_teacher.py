"""A teacher that was never fine-tuned (25 Dec 2026): the public SigLIP network as it is, and one linear layer on its vector, fitted with a strong pull to zero. Alone it is about as good as ft8, but it could not
learn wrong labels by heart, so its mistakes are not those of the fine-tuned teachers: with a weight of .3 in their average the needless covers on the locked phone regions fall from 4.9% to 3.2% at 97% recall.

    ml/.venv/Scripts/python ml/probe_teacher.py NAME google/siglip-base-patch16-224 VECTORS.npz[,VECTORS.npz...] [--hard=1] [--lam=.008] [--no-file]
        -> ml/out/locked_v7_scores_NAME.json, and unless --no-file the linear layer in ml/out/ft14_inputs/probe_heads.pt: ml/merge_teachers.py makes a teacher (NAME) or a part of an average of weights (NAME_raw) of it
model = a name on Hugging Face, or NAME=FILE with the weights of its picture half (keys `enc.*`), e.g. google/siglip2-base-patch16-224=ml/out/probes/siglip2/siglip2_vision.pt (the whole of SigLIP 2 is 1.5 GB).
--rows-of A.npz,B.npz fits only on the pictures of these files, to compare two networks on the same rows.
VECTORS hold `paths` and `emb` of the teachers' rows and the locked test (ml/out/emb_siglip.npz) and of the hard pictures (ml/out/auto/list_hard_all.json; every eighth is held out and only judged).
"""
import json
import os
import sys

os.environ.update(OUTPUTS="zones")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import audit_old  # noqa: E402
import levels  # noqa: E402
import train_student as ts  # noqa: E402
from locked_test import MANIFEST  # noqa: E402

IN, UNIT = "ml/out/ft14_inputs", 30.0
LEVEL3_WHY = ("t_reveal", "t_nude", "t_strong", "z_knee", "z_chest", "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "leggings")  # as in ml/kaggle_ft14/run.py
NOPEOPLE = ("oi_neg", "oi_big_neg", "synth_neg")


def fit(x, y, w, lam):
    m = y >= 0
    x, y, w = x[torch.tensor(m)], torch.tensor(y[m], dtype=torch.float32), torch.tensor(w[m] / w[m].mean(), dtype=torch.float32)
    pos = ((w * (y == 0)).sum() / (w * (y == 1)).sum().clamp(min=1e-6)).clamp(1, 10)
    a, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=150, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        v = torch.nn.functional.binary_cross_entropy_with_logits(x @ a + b, y, weight=w, pos_weight=pos) + lam * (a ** 2).sum()
        v.backward()
        return v
    opt.step(loss)
    return a.detach(), b.detach()


def main():
    name, model, files = sys.argv[1:4]
    opt = dict(v[2:].split("=") if "=" in v else (v[2:], sys.argv[k + 1] if k + 1 < len(sys.argv) else "") for k, v in enumerate(sys.argv) if v.startswith("--"))
    hard_w, lam = float(opt.get("hard", 1)), float(opt.get("lam", .008))
    guide = opt.get("guide", os.environ.get("GUIDE", "v8"))
    conv = dict(v7=lambda r: r, v8=levels.to_v8, v9=levels.to_v9)[guide]
    torch.set_num_threads(4)
    norm = lambda p: p.replace("\\", "/")  # noqa: E731
    rows, _ = audit_old.old_rows()
    fix = json.load(open(f"{IN}/fix_old.json", encoding="utf-8"))
    rows = [dict(r, **fix.get(r["path"], {})) for r in rows]
    for r in rows:  # a short sleeve is covered at no level since 23 Dec 2026; lp1 and lp2 were fitted without this line and call every second one level 3 (RESULTS.md, 27 Dec 2026)
        if r.get("t_casual") == 1 and not any(r.get(k) for k in LEVEL3_WHY):
            r["t_casual"] = None
    phone = json.load(open(f"{IN}/ft14_extra.json", encoding="utf-8"))["extra_rows"]
    hard = json.load(open("ml/out/auto/list_hard_all_v9.json" if guide == "v9" else "ml/out/auto/list_hard_all.json", encoding="utf-8"))  # v9 needs the zones
    more = json.load(open(opt["more"], encoding="utf-8")) if opt.get("more") else []  # --more=ROWS.json: a new round of labels, weighted like the phone rows
    phone = phone + more
    out = {norm(r["path"]) for r in json.load(open(f"{IN}/held.json", encoding="utf-8"))}
    test = [json.loads(v) for v in open(MANIFEST, encoding="utf-8")]
    want, look = {norm(r["path"]) for q in (rows, phone, hard, test) for r in q}, {os.path.basename(r["path"]): norm(r["path"]) for r in hard}
    local = lambda p: look.get(p[8:], p) if p.startswith("oi_hard/") else norm(p)  # noqa: E731 - the hard pictures as the Kaggle jobs call them
    if opt.get("rows-of"):
        some = {local(p) for f in opt["rows-of"].split(",") for p in np.load(f)["paths"].tolist()}
        want = {p for p in want if p in some} | {norm(r["path"]) for r in test}
    at, parts, length, n = {}, [], [], 0
    for f in files.split(","):
        z = np.load(f, allow_pickle=False)
        names = [local(p) for p in z["paths"].tolist()]  # once: every z["paths"] reads the whole table from the file again
        keep = [i for i, p in enumerate(names) if p in want and p not in at]
        at.update({names[i]: n + k for k, i in enumerate(keep)})
        e = z["emb"][keep].astype("float32")
        size = np.linalg.norm(e, axis=1, keepdims=True)
        length += [] if abs(size.mean() - 1) < 1e-3 else size[:, 0].tolist()
        parts.append(e / size * UNIT)
        n += len(keep)
    x = torch.tensor(np.concatenate(parts))
    del parts
    get = lambda q: [r for r in q if norm(r["path"]) in at]  # noqa: E731
    held = [conv(r) for r in get(hard) if norm(r["path"]) in out]
    rows, phone, hard = [conv(r) for r in get(rows)], [conv(r) for r in get(phone)], [conv(r) for r in get(hard) if norm(r["path"]) not in out]
    vec = lambda q: x[[at[norm(r["path"])] for r in q]]  # noqa: E731
    nobody = np.array([r.get("src") in NOPEOPLE for r in rows])
    w = np.concatenate([np.where(nobody, .1 / max(nobody.sum(), 1), .9 / (~nobody).sum()) * len(rows), np.full(len(phone), 3.0), np.full(len(hard), hard_w)])
    data = rows + phone + hard
    test = get(test)  # rows that joined the test later have no vector here
    xa, xt = vec(data), vec(test)
    print(name, f"(guide {guide})", len(rows), "older rows,", len(phone), "phone rows,", len(hard), "hard pictures,", len(held), "held out", flush=True)
    A, B = [], []
    for t in ts.TARGETS:
        a, b = fit(xa, np.array([-1.0 if r.get(t) is None else float(r[t]) for r in data]), w, lam)
        A.append(a)
        B.append(b)
    A, B = torch.stack(A), torch.cat(B)
    p = torch.sigmoid(xt @ A.T + B).numpy().round(4)
    np.savez_compressed(f"ml/out/locked_v7_all_{name}.npz", sha1=[r["sha1"] for r in test], p=p.astype("float32"))  # the zones too
    p = p[:, :6]
    json.dump({r["sha1"]: v.tolist() for r, v in zip(test, p)}, open(f"ml/out/locked_v7_scores_{name}.json", "w"))
    if held:
        z = (vec(held) @ A.T + B).numpy()
        for t in ("t_strong", "t_nude"):
            y, s = np.array([-1 if r.get(t) is None else r[t] for r in held]), z[:, ts.TARGETS.index(t)]
            print(f"  held-out hard pictures, {t}: {int((y == 1).sum())} yes, {int((y == 0).sum())} no, right order {float((s[y == 1][:, None] > s[y == 0][None]).mean()):.3f}")
    if "no-file" in opt:
        return
    model, _, file = model.partition("=")
    usual = float(np.mean(length)) if length else 14.3
    heads = torch.load(f"{IN}/probe_heads.pt") if os.path.exists(f"{IN}/probe_heads.pt") else {}
    heads[name] = dict(model=model, file=file, weight=A, bias=B, unit=UNIT, usual=usual)
    torch.save(heads, f"{IN}/probe_heads.pt")
    print("  the layer is in probe_heads.pt; the usual length of a vector:", round(usual, 2), flush=True)


if __name__ == "__main__":
    main()
