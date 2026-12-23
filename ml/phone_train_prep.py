"""Real-phone distillation pack (22 Dec 2026): photo regions the app's own finder cut from phone screens of public
searches (apps/android-spike/tools/collect_v4.sh with collect_train_queries.txt, disjoint from the locked-test
queries), labeled only by the teacher ft8 (15 outputs, `pure_teacher`) for modal_train.py `--extra-pack`.

Why: on locked v5's real phone regions the teacher ft8 has 7.7% false covers at 95% L2 recall and the student f18
22.8% (ml/RESULTS.md, 22 Dec); on v3's web crops the gap was ~2 pts, and the medium student f11 is no closer (31%),
so the gap is the phone domain, not capacity. No human labels: the student learns the teacher's view of real
phone regions.

Gates (same as ml/v4_prep.py): anything that may show a minor is deleted unviewed (SigLIP child prob > 0.05 on
Commons queries, > 0.5 elsewhere); near-copies (SigLIP cos >= 0.95) of ANY locked-test image or of each other are
dropped. Boxes get random margins (-5%..+15% per side, screen context included: ml/CLAUDE.md, never train on the
finder's exact crops), and every region is saved at long side 320 (pad == the app's stretch, as phone_view_pack.py).

    ml/.venv/Scripts/python -I ml/phone_train_prep.py [dump root] [--sample-w 1.0]
Default dump root: apps/android-spike/tools/build/phone_train. Output: ml/data/phone_train/{img,pack.json}.
Then: ml/.venv/Scripts/python -I ml/pack_extra.py ml/data/phone_train/pack.json <pack name>
"""
import argparse
import glob
import json
import os
import sys

import random

import numpy as np
from PIL import Image

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "ml")
from v4_prep import LONG_SIDE, MIN_SIDE, CHILD_THR_NUDE, CHILD_THR, LEAK_COS  # noqa: E402

OUT = "ml/data/phone_train"
TEACHER = "ml/out/ft8/ft_last.pt"
ALL_OUT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong",
           "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]


WA_NO_PEOPLE = 0.9  # user, 22 Dec 2026: WhatsApp regions WITHOUT people may go to Kaggle (bubbles, wallpapers, UI)


def cut(root, only=""):
    os.makedirs(f"{OUT}/img", exist_ok=True)
    locked_q = {l.split("|")[0].lstrip("d_") for l in open("apps/android-spike/tools/collect_v4_queries.txt")
                if l.strip() and not l.startswith("#")}
    rows = []
    for scan in sorted(glob.glob(f"{root}/*/*/scan.json")):
        d = os.path.dirname(scan)
        q, n = os.path.relpath(d, root).replace("\\", "/").split("/")
        if not q.startswith(only):
            continue
        if q.lstrip("d_") in locked_q:
            sys.exit(f"query {q} is a locked-test query")
        try:
            s = json.load(open(scan, encoding="utf-8"))
            screen = Image.open(f"{d}/screen.jpg").convert("RGB")
        except (OSError, ValueError) as e:  # still being pulled from the phone, or a broken pull
            print(f"skip {q}/{n}: {type(e).__name__}"); continue
        k = max(screen.size) / LONG_SIDE
        for j, (x0, y0, x1, y1) in enumerate(s.get("regions", [])):
            if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                continue
            p = f"{OUT}/img/{q}_{n}_{j}.jpg"
            if not os.path.exists(p):
                rng = random.Random(p)
                w, h = x1 - x0, y1 - y0
                jx = lambda: rng.uniform(-0.05, 0.15) * w
                jy = lambda: rng.uniform(-0.05, 0.15) * h
                W, H = screen.width / k, screen.height / k
                b = (max(0, x0 - jx()), max(0, y0 - jy()), min(W, x1 + jx()), min(H, y1 + jy()))
                im = screen.crop(tuple(round(v * k) for v in b))
                f = 320 / max(im.size)
                im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BICUBIC).save(p, quality=92)
            rows.append(dict(path=p, query=q))
    return rows


def gate(rows, old=()):
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL, embed
    from locked_test import locked_paths_and_hashes
    x = embed([r["path"] for r in rows])
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    z = (x @ t.T) * float(model.logit_scale.exp())
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    c = np.load("ml/out/emb_siglip.npz", allow_pickle=False)
    lp, _ = locked_paths_and_hashes()
    m = np.array([q.replace("\\", "/") in lp for q in c["paths"]])
    emb = c["emb"]  # once: every c["emb"] reads the whole file again
    lock = emb[m].astype(np.float32)
    print(f"leak check against {m.sum()} locked-test vectors (of {len(lp)} locked paths)")
    ix = {q.replace("\\", "/"): i for i, q in enumerate(c["paths"])}
    old_x = [emb[ix[r["path"]]].astype(np.float32) for r in old if r["path"] in ix]  # copies of earlier rounds
    print(f"copy check against {len(old_x)} of {len(old)} earlier rows")
    kept_x = np.zeros((len(old_x) + len(rows), x.shape[1]), np.float32)  # filled up to nk
    kept_x[:len(old_x)] = np.array(old_x).reshape(-1, x.shape[1]); nk = len(old_x)
    keep, stats = [], dict(child=0, wa_people=0, leak=0, dup=0)
    for r, v, q in zip(rows, x, p):
        thr = CHILD_THR_NUDE if r["query"].lstrip("d_").startswith("cm_") else CHILD_THR
        if q[0] > thr and q[2] < 0.5:  # may show a minor: delete unviewed
            os.remove(r["path"]); stats["child"] += 1; continue
        if r["query"].startswith("wa_") and q[2] < WA_NO_PEOPLE:  # WhatsApp: only regions without people may ship
            os.remove(r["path"]); stats["wa_people"] += 1; continue
        if float((lock @ v).max()) >= LEAK_COS:
            os.remove(r["path"]); stats["leak"] += 1; continue
        if nk and float((kept_x[:nk] @ v).max()) >= LEAK_COS:
            stats["dup"] += 1; continue
        keep.append(r); kept_x[nk] = v; nk += 1
    print(f"dropped {stats}; kept {len(keep)}", flush=True)
    return keep


def score(rows):
    import torch
    import torchvision.transforms as T
    from transformers import SiglipVisionModel

    class Net(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    sd = torch.load(TEACHER, map_location="cpu")
    sd = sd.get("model", sd)
    net = Net(sd["head.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    with torch.no_grad():
        for k in range(0, len(rows), 32):
            part = rows[k:k + 32]
            pt = torch.sigmoid(net(torch.stack([tf(Image.open(r["path"]).convert("RGB")) for r in part]))).numpy()
            for r, b in zip(part, pt):
                r["t"] = [round(float(v), 4) for v in b[:len(ALL_OUT)]]
            if k % 640 == 0:
                print(f"  scored {k}/{len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="apps/android-spike/tools/build/phone_train")
    ap.add_argument("--sample-w", type=float, default=1.0)
    ap.add_argument("--only", default="", help="cut only queries with this prefix (e.g. wa_)")
    ap.add_argument("--append", action="store_true", help="add the new rows to the existing pack.json")
    a = ap.parse_args()
    old = json.load(open(f"{OUT}/pack.json", encoding="utf-8")) if a.append else []
    have = {r["path"] for r in old}
    rows = [r for r in cut(a.root, a.only) if r["path"] not in have]
    print(f"cut {len(rows)} regions from {len({r['query'] for r in rows})} queries")
    rows = gate(rows, old)
    score(rows)
    pack = [dict(path=r["path"], trusted=False, pure_teacher=True, sample_w=a.sample_w,
                 **{f"soft_{k}": r["t"][j] for j, k in enumerate(ALL_OUT)}) for r in rows]
    pack = old + pack
    json.dump(pack, open(f"{OUT}/pack.json", "w", encoding="utf-8"))
    pos = sum(r["t"][5] > 0.5 or r["t"][4] > 0.5 for r in rows)
    print(f"wrote {OUT}/pack.json: {len(pack)} rows, {pos} teacher-positive (strong or nude > 0.5)")


if __name__ == "__main__":
    main()
