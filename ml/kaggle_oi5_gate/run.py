"""Kaggle T4 x2 job, ~10 minutes: child gate and first scores for the photos of modesty-oi-fetch5-p0..p3 (rows for the long distillation, f27).

Gate as everywhere (SigLIP zero-shot: child / adult / no people), strict: p_child >= 0.1 is dropped unviewed.
Teacher ft10 scores every photo once: these values only steer the sampler (rare exposed women are shown more often); in the training the average
of the teachers scores every view online.
Output: soft_labels_oi5.json (rows in the format of soft_labels_oi3_p*.json, path /kaggle/tmp/oi/<id>.jpg), gate_stats.json.
"""
import glob
import json
import os
import tarfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

T0 = time.time()
THR = 0.10
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
ALL_OUT = TARGETS + ["t_strong", "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]
IN, OUT, TMP = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working"), os.environ.get("TMP_DIR", "/kaggle/tmp")
NAME = "google/siglip-base-patch16-224"


def log(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


class Photos(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            im = Image.open(self.paths[i])
            im.draft("RGB", (224, 224))
            im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
            return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1), True
        except Exception:  # noqa: BLE001
            return torch.zeros(3, 224, 224, dtype=torch.uint8), False


class Teacher(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = SiglipVisionModel.from_pretrained(NAME)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, sd["head.weight"].shape[0])
        self.load_state_dict(sd)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


def main():
    from transformers import AutoModel, AutoProcessor
    meta = [json.loads(l) for p in glob.glob(f"{IN}/**/oi5p*_meta.jsonl", recursive=True) for l in open(p)]
    group = {m["id"]: m["group"] for m in meta}
    tars = sorted(glob.glob(f"{IN}/**/oi5p*_*.tar", recursive=True))
    os.makedirs(TMP, exist_ok=True)

    def unpack(t):
        with tarfile.open(t) as tf:
            tf.extractall(TMP)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(unpack, tars))
    ids = sorted(i for i in group if os.path.exists(f"{TMP}/oi/{i}.jpg"))
    log(f"{len(tars)} archives, {len(ids)} photos of {len(group)}")
    if not ids or len(ids) < 0.98 * len(group):
        raise SystemExit("photos are missing")
    n_gpu = torch.cuda.device_count()
    d0, d1 = ("cuda:0", f"cuda:{n_gpu - 1}") if n_gpu else ("cpu", "cpu")
    half = torch.float16 if n_gpu else torch.float32
    gate, proc = AutoModel.from_pretrained(NAME).eval(), AutoProcessor.from_pretrained(NAME)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.inference_mode():
        t = feats(gate.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
    t = (t / t.norm(dim=-1, keepdim=True)).to(d0, half)
    scale = float(gate.logit_scale.exp())
    gate = gate.to(d0, half)
    p = [q for q in glob.glob(f"{IN}/**/ft_last.pt", recursive=True) if "ft10" in q][0]
    teacher = Teacher(torch.load(p, map_location="cpu")).eval().to(d1, half)
    log("gate on", d0, "| teacher", p, "on", d1)
    dl = torch.utils.data.DataLoader(Photos([f"{TMP}/oi/{i}.jpg" for i in ids]), batch_size=256, num_workers=0 if not n_gpu else 4, pin_memory=bool(n_gpu))
    pc, ps, ok, t1 = [], [], [], time.time()
    with torch.inference_mode():
        for k, (x, good) in enumerate(dl):
            a = (x.to(d0, non_blocking=True).to(half) / 255 - 0.5) / 0.5
            b = (x.to(d1, non_blocking=True).to(half) / 255 - 0.5) / 0.5
            z = teacher(b)  # starts on the second device while the gate runs on the first
            e = feats(gate.get_image_features(pixel_values=a))
            e = e / e.norm(dim=-1, keepdim=True)
            pc.append(torch.softmax((e @ t.T).float() * scale, -1)[:, 0].cpu())
            ps.append(torch.sigmoid(z.float()).cpu())
            ok.append(good)
            if k % 100 == 0:
                log(f"{(k + 1) * 256} of {len(ids)}, {(k + 1) * 256 / max(1e-3, time.time() - t1):.0f} per s")
    pc, ps, ok = torch.cat(pc).numpy(), torch.cat(ps).numpy(), torch.cat(ok).numpy()
    rows, dropped, kept = [], Counter(), Counter()
    for i, iid in enumerate(ids):
        g = group[iid]
        if not ok[i]:
            continue
        if not pc[i] < THR:
            dropped[g] += 1
            continue
        kept[g] += 1
        rows.append(dict(path=f"/kaggle/tmp/oi/{iid}.jpg", src="oi_big_" + g, trusted=False, p_child=round(float(pc[i]), 4), **{t: None for t in TARGETS},
                         **{"soft_" + t: round(float(ps[i, j]), 4) for j, t in enumerate(ALL_OUT)}))
    stats = dict(photos=len(ids), unreadable=int((~ok).sum()), kept=dict(kept), child_dropped=dict(dropped), minutes=round((time.time() - T0) / 60, 1),
                 exposed={g: sum(r["soft_t_strong"] > 0.5 for r in rows if r["src"] == "oi_big_" + g) for g in kept},
                 level3={g: sum(max(r["soft_t_reveal"], r["soft_t_casual"]) > 0.5 for r in rows if r["src"] == "oi_big_" + g) for g in kept},
                 woman={g: sum(r["soft_t_woman"] > 0.5 for r in rows if r["src"] == "oi_big_" + g) for g in kept})
    log(json.dumps(stats))
    json.dump(rows, open(f"{OUT}/soft_labels_oi5.json", "w"))
    json.dump(stats, open(f"{OUT}/gate_stats.json", "w"))
    log("DONE")


main()
