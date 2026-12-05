"""Level-1 (nudity) report on the dedicated nudity tests: clean Commons photos and the same photos
inside synthetic phone layouts (ml/make_screen_test.py). Base SigLIP teacher heads vs NudeNet.

    ml/.venv/Scripts/python ml/nude_eval.py [--scores NAME=scores.json ...]

For each model: AUC with a 95% bootstrap CI, then the threshold that keeps 98% / 99% recall on the
positives of that test, and at it the false-cover rate per hard-negative group (bikini, lingerie,
shirtless men) and recall per layout. Spec 2.3.4 target: recall >= 99% with <= 10% false covers.
Teacher score = max(whole region, 4 corner tiles 60%) like vlm_eval.py. Extra --scores files map
path -> 5 outputs (TARGETS order), e.g. Kaggle fine-tuned teacher scores.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, nude_screen_test, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402

TILE_CACHE = "ml/out/emb_nude_tiles.npz"
NI = TARGETS.index("t_nude")


def tiles(im):
    w, h = im.size
    cw, ch = int(w * 0.6), int(h * 0.6)
    return [im.crop((x, y, x + cw, y + ch)) for x in (0, w - cw) for y in (0, h - ch)]


def tile_emb(paths):
    """Embeddings of 4 corner tiles per path, cached (path -> 4 x D)."""
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL
    cache = {}
    if os.path.exists(TILE_CACHE):
        z = np.load(TILE_CACHE, allow_pickle=False)
        cache = dict(zip(z["paths"].tolist(), z["emb"]))
    todo = [p for p in paths if p not in cache]
    if todo:
        torch.set_num_threads(8)
        model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
        with torch.no_grad():
            for k in range(0, len(todo), 16):
                part = todo[k:k + 16]
                ims = [t for p in part for t in tiles(Image.open(p).convert("RGB"))]
                e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
                e = (e / e.norm(dim=-1, keepdim=True)).numpy().reshape(len(part), 4, -1)
                cache.update(zip(part, e))
                if k % 320 == 0:
                    print("tiles", k, "/", len(todo), flush=True)
        np.savez(TILE_CACHE, paths=np.array(list(cache)), emb=np.stack(list(cache.values())))
    return np.stack([cache[p] for p in paths])


def teacher_scores(paths):
    from teacher import embed, fit, load_cache, predict
    cache = load_cache()
    rows = [r for r in build() if r["path"] in cache]
    heads = fit(rows, np.stack([cache[r["path"]] for r in rows]))
    whole = predict(heads, embed(paths))["t_nude"]
    te = tile_emb(paths)
    pt = predict(heads, te.reshape(-1, te.shape[-1]))["t_nude"].reshape(len(paths), 4)
    return {"teacher whole": dict(zip(paths, whole)), "teacher tiles": dict(zip(paths, np.maximum(whole, pt.max(1))))}


def report(name, S, rows, by):
    rows = [r for r in rows if r["path"] in S]
    y = np.array([r["t_nude"] for r in rows], dtype=float)
    s = np.array([S[r["path"]] for r in rows], dtype=float)
    a, lo, hi = auc_ci(s, y)
    pos = s[y == 1]
    out = [f"  {name}: AUC {a:.3f} [{lo:.3f}-{hi:.3f}] (pos {int(y.sum())}, neg {int((1 - y).sum())})"]
    for rec in (0.98, 0.99):
        thr = np.quantile(pos, 1 - rec)
        fc = {g: f"{np.mean([S[r['path']] >= thr for r in rows if r['group'] == g]):.0%}"
              for g in ("bikini", "lingerie", "shirtless_men")}
        line = f"    recall {rec:.0%}: false covers {fc}"
        if by:
            rl = {v: f"{np.mean([S[r['path']] >= thr for r in rows if r[by] == v and r['t_nude'] == 1]):.0%}"
                  for v in sorted({r[by] for r in rows})}
            line += f" | recall by {by} {rl}"
        out.append(line)
    print("\n".join(out), flush=True)


def student_region_scores(spec, paths):
    """Score screen layouts the way the Android app actually does: PhotoRegions.find() + max over regions
    (plus 4 corner tiles for large regions >= 533px). `spec` = `ckpt@arch` (e.g. ml/out/v6z/best.pt@large)."""
    import torch
    from PIL import Image
    from train_student import DEV, letterbox, load_net, to_tensor
    tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "apps", "android-spike", "tools"))
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import photo_regions as pr  # noqa: E402

    ckpt, arch = (spec.split("@", 1) if "@" in spec else (spec, "large"))
    net = load_net(ckpt, arch=arch).to(DEV).eval()
    scores = {}
    with torch.no_grad():
        for k, p in enumerate(paths):
            im = Image.open(p).convert("RGB")
            w, h = im.size
            regions = pr.find_regions(np.asarray(im), (0, 0, w, h))
            if not regions:
                regions = [(0, 0, w, h)]
            crops = []
            for x0, y0, x1, y1 in regions[:12]:
                sub = im.crop((x0, y0, x1, y1))
                crops.append(sub)
                if max(x1 - x0, y1 - y0) >= 533:
                    crops += tiles(sub)
            xs = torch.stack([to_tensor(letterbox(c)) for c in crops]).to(DEV)
            out = net(xs).cpu().numpy()
            scores[p] = float(out[:, NI].max()) if out.shape[1] > NI else 0.0
            if (k + 1) % 100 == 0:
                print(f"student-regions ({os.path.basename(ckpt)}): {k + 1}/{len(paths)}", flush=True)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="*", default=[])
    ap.add_argument("--student-regions", nargs="*", default=[],
                    help="NAME=ckpt@arch scored via PhotoRegions + corner tiles (real app pipeline)")
    a = ap.parse_args()
    clean, screen = nude_test(), nude_screen_test()
    paths = [r["path"] for r in clean + screen]
    S = teacher_scores(paths)
    for spec in a.scores:
        n, p = spec.split("=", 1)
        d = json.load(open(p))
        S[n] = {k: (v[NI] if isinstance(v, list) else v) for k, v in d.items()}
    for spec in a.student_regions:
        n, s = spec.split("=", 1)
        S[n] = student_region_scores(s, paths)
    from nudenet_compare import nudenet_scores
    S["NudeNet"] = dict(zip(paths, nudenet_scores([dict(path=p) for p in paths])))
    for title, rows, by in (("clean Commons photos (nude_test)", clean, "group"),
                            ("same photos inside phone layouts (nude_screen_test)", screen, "layout")):
        print(f"\n== {title}")
        for name, sc in S.items():
            report(name, sc, rows, by if by == "layout" else None)


if __name__ == "__main__":
    main()
