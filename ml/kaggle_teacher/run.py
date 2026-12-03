"""Kaggle GPU job, run ONCE per data version: big SigLIP teacher -> soft labels for every image.

Inputs: dataset modesty-train-data (labeled public rows, ml/kaggle_pack.py) and the output of
kernel modesty-oi-fetch (Open Images tar shards). Embeds everything with SigLIP so400m (fp16),
drops untrusted images that look like a child, fits one logistic head per target on the labeled
rows (same recipe as ml/teacher.py), and writes soft labels for all images, including the new
unlabeled Open Images photos. Student runs reuse this output (kernel_sources), so the GPU-heavy
teacher never runs twice for the same data.
Output: soft_labels_big.json, heads_big.npz, emb_big.npy (fp16) + emb_paths.json, teacher_eval.json
"""
import glob
import json
import os
import sys
import tarfile

import numpy as np
import torch
from PIL import Image

MODEL = os.environ.get("TEACHER", "google/siglip-so400m-patch14-384")
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
OI_DIR = "/kaggle/tmp/oi"
OUT = "/kaggle/working"


def find_root():
    lab = glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0]
    base = os.path.dirname(lab)
    root = next(r for r in [base] + glob.glob("/kaggle/input/**/", recursive=True)
                if os.path.isdir(os.path.join(r, "ml", "data")))
    return base, root


def extract_oi():
    os.makedirs(OI_DIR, exist_ok=True)
    tars = sorted(glob.glob("/kaggle/input/**/oi_*.tar", recursive=True))
    for t in tars:
        with tarfile.open(t) as tf:
            tf.extractall(os.path.dirname(OI_DIR))
    meta = [json.loads(l) for p in glob.glob("/kaggle/input/**/oi_meta.jsonl", recursive=True) for l in open(p)]
    print("oi tars", len(tars), "meta", len(meta), flush=True)
    return meta


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, proc):
        self.paths, self.proc = paths, proc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            im = Image.open(self.paths[i]).convert("RGB")
            ok = 1
        except Exception:  # noqa: BLE001
            im, ok = Image.new("RGB", (64, 64)), 0
        return self.proc(images=im, return_tensors="pt")["pixel_values"][0], ok


def feats(out):
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def embed(model, proc, paths):
    dl = torch.utils.data.DataLoader(DS(paths, proc), batch_size=128, num_workers=4)
    es, oks = [], []
    with torch.no_grad():
        for k, (x, ok) in enumerate(dl):
            e = feats(model.get_image_features(pixel_values=x.cuda().half())).float()
            es.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
            oks.append(ok.numpy())
            if k % 50 == 0:
                print("embed", k * 128, "/", len(paths), flush=True)
    return np.concatenate(es), np.concatenate(oks).astype(bool)


def logreg(x, y, l2=5.0, iters=1000, lr=0.3):
    """Same full-batch gradient descent as exp0_eval.logreg, on the GPU."""
    x, y = torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda", dtype=torch.float32)
    w, b = torch.zeros(x.shape[1], device="cuda"), torch.zeros((), device="cuda")
    for _ in range(iters):
        g = torch.sigmoid(x @ w + b) - y
        w -= lr * (x.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w.cpu().numpy(), float(b)


def auc(s, y):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(s)
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    from transformers import AutoModel, AutoProcessor
    base, root = find_root()
    os.chdir(root)
    rows = json.load(open(os.path.join(base, "soft_labels.json")))
    test = json.load(open(os.path.join(base, "test_public.json")))
    for r in rows:
        for t in TARGETS:
            r.pop("soft_" + t, None)
    for m in extract_oi():
        p = f"{OI_DIR}/{m['id']}.jpg"
        if os.path.exists(p):
            neg = m["group"] == "neg"  # human-verified "no person"
            rows.append(dict(path=p, src="oi_big_" + m["group"], trusted=neg,
                             **{t: (0 if neg else None) for t in TARGETS}))
    print("rows", len(rows), "test", len(test), flush=True)
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    x, ok = embed(model, proc, [r["path"] for r in rows])
    xt, _ = embed(model, proc, [r["path"] for r in test])
    # child gate (ml/teacher.py child_gate)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**{k: v.cuda() for k, v in proc(
            text=prompts, padding="max_length", max_length=64, return_tensors="pt").items()})).float()
        t = (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()
        scale = float(model.logit_scale.exp())
    z = (x @ t.T) * scale
    pc = np.exp(z - z.max(1, keepdims=True))
    pc /= pc.sum(1, keepdims=True)
    for i, r in enumerate(rows):
        r["p_child"] = round(float(pc[i, 0]), 4)
    keep = [i for i, r in enumerate(rows) if ok[i] and (r["trusted"] or pc[i, 0] < 0.3)]
    from collections import Counter
    print("unreadable:", int((~ok).sum()), "child-dropped by source:",
          dict(Counter(r["src"] for i, r in enumerate(rows) if ok[i] and not r["trusted"] and pc[i, 0] >= 0.3)), flush=True)
    print(f"child gate / unreadable: dropped {len(rows) - len(keep)} of {len(rows)}", flush=True)
    rows, x = [rows[i] for i in keep], x[keep]
    heads, ev = {}, {}
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs, xts = (x - mu) / sd, (xt - mu) / sd
    for t in TARGETS:
        idx = [i for i, r in enumerate(rows) if r[t] is not None]
        w, b = logreg(xs[idx], np.array([rows[i][t] for i in idx], float))
        heads[t] = (w, b)
        m = [i for i, r in enumerate(test) if r.get(t) is not None]
        ev[t] = auc(xts[m] @ w + b, [test[i][t] for i in m])
        print(f"teacher public-test AUC {t:10s} {ev[t]:.3f} (labeled train {len(idx)})", flush=True)
        p = 1 / (1 + np.exp(-(xs @ w + b)))
        for i, r in enumerate(rows):
            r["soft_" + t] = round(float(p[i]), 4)
    json.dump(rows, open(f"{OUT}/soft_labels_big.json", "w"))
    np.savez(f"{OUT}/heads_big.npz", mu=mu, sd=sd, model=MODEL,
             **{f"w_{t}": heads[t][0] for t in TARGETS}, **{f"b_{t}": heads[t][1] for t in TARGETS})
    np.save(f"{OUT}/emb_big.npy", x.astype(np.float16))
    json.dump([r["path"] for r in rows], open(f"{OUT}/emb_paths.json", "w"))
    # Test embeddings + rows, and every row's child probability, so heads can be refit on the PC.
    np.save(f"{OUT}/emb_test.npy", xt.astype(np.float16))
    json.dump(test, open(f"{OUT}/test_rows.json", "w"))
    json.dump(rows, open(f"{OUT}/rows_kept.json", "w"))
    json.dump(ev, open(f"{OUT}/teacher_eval.json", "w"))
    print("done", flush=True)


main()
