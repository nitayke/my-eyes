"""A teacher that was never fine-tuned (25 Dec 2026): the public SigLIP network as it is, and one linear layer on its vector, fitted with a strong pull to zero. Alone it is about as good as ft8, but it could not
learn wrong labels by heart, so its mistakes are not those of the fine-tuned teachers: with a weight of .3 in their average the needless covers on the locked phone regions fall from 4.9% to 3.2% at 97% recall.

    ml/.venv/Scripts/python ml/probe_teacher.py NAME google/siglip-base-patch16-224 VECTORS.npz[,VECTORS.npz...] [--hard 1] [--lam .008] [--no-file]
        -> ml/out/locked_v7_scores_NAME.json, and unless --no-file ml/out/probes/NAME/ft_last.pt (the teachers' format and one more key, `unit`: train_student.load_teacher) and NAME_raw/ft_last.pt (without it:
           a plain layer for the usual length of a vector, for averages of weights, ml/score_teacher.py a.pt+b.pt)
model = a name on Hugging Face, or a file with the weights of its picture half (keys `enc.*`), e.g. ml/out/probes/siglip2/siglip2_vision.pt (the whole of SigLIP 2 is 1.5 GB).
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
import train_student as ts  # noqa: E402
from locked_test import MANIFEST  # noqa: E402

IN, UNIT = "ml/out/ft14_inputs", 30.0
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
    torch.set_num_threads(4)
    norm = lambda p: p.replace("\\", "/")  # noqa: E731
    rows, _ = audit_old.old_rows()
    fix = json.load(open(f"{IN}/fix_old.json", encoding="utf-8"))
    rows = [dict(r, **fix.get(r["path"], {})) for r in rows]
    phone = json.load(open(f"{IN}/ft14_extra.json", encoding="utf-8"))["extra_rows"]
    hard = json.load(open("ml/out/auto/list_hard_all.json", encoding="utf-8"))
    out = {norm(r["path"]) for r in json.load(open(f"{IN}/held.json", encoding="utf-8"))}
    test = [json.loads(v) for v in open(MANIFEST, encoding="utf-8")]
    want = {norm(r["path"]) for q in (rows, phone, hard, test) for r in q}
    at, parts, length, n = {}, [], [], 0
    for f in files.split(","):
        z = np.load(f, allow_pickle=False)
        names = [norm(p) for p in z["paths"].tolist()]  # once: every z["paths"] reads the whole table from the file again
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
    held = [r for r in get(hard) if norm(r["path"]) in out]
    rows, phone, hard = get(rows), get(phone), [r for r in get(hard) if norm(r["path"]) not in out]
    vec = lambda q: x[[at[norm(r["path"])] for r in q]]  # noqa: E731
    nobody = np.array([r.get("src") in NOPEOPLE for r in rows])
    w = np.concatenate([np.where(nobody, .1 / max(nobody.sum(), 1), .9 / (~nobody).sum()) * len(rows), np.full(len(phone), 3.0), np.full(len(hard), hard_w)])
    data = rows + phone + hard
    xa, xt = vec(data), vec(test)
    print(name, len(rows), "older rows,", len(phone), "phone rows,", len(hard), "hard pictures,", len(held), "held out", flush=True)
    A, B = [], []
    for t in ts.TARGETS:
        a, b = fit(xa, np.array([-1.0 if r.get(t) is None else float(r[t]) for r in data]), w, lam)
        A.append(a)
        B.append(b)
    A, B = torch.stack(A), torch.cat(B)
    p = torch.sigmoid(xt @ A.T + B)[:, :6].numpy().round(4)
    json.dump({r["sha1"]: v.tolist() for r, v in zip(test, p)}, open(f"ml/out/locked_v7_scores_{name}.json", "w"))
    if held:
        z = (vec(held) @ A.T + B).numpy()
        for t in ("t_strong", "t_nude"):
            y, s = np.array([-1 if r.get(t) is None else r[t] for r in held]), z[:, ts.TARGETS.index(t)]
            print(f"  held-out hard pictures, {t}: {int((y == 1).sum())} yes, {int((y == 0).sum())} no, right order {float((s[y == 1][:, None] > s[y == 0][None]).mean()):.3f}")
    if "no-file" in opt:
        return
    if model.endswith(".pt"):
        sd = {k: v for k, v in torch.load(model, map_location="cpu").items() if k.startswith("enc.")}
    else:
        from transformers import SiglipVisionModel
        sd = {f"enc.{k}": v.half() if v.is_floating_point() else v for k, v in SiglipVisionModel.from_pretrained(model).state_dict().items()}
    usual = float(np.mean(length)) if length else 14.3
    for folder, head, more in ((name, A, {"unit": torch.tensor(UNIT)}), (f"{name}_raw", A * UNIT / usual, {})):
        os.makedirs(f"ml/out/probes/{folder}", exist_ok=True)
        torch.save({**sd, "head.weight": head.half() if more else head, "head.bias": B, **more}, f"ml/out/probes/{folder}/ft_last.pt")
    print("  written; the usual length of a vector:", round(usual, 2), flush=True)


if __name__ == "__main__":
    main()
