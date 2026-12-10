"""Kaggle CPU job (no GPU quota): teacher soft labels for the fetch3 Open Images photos (kernel modesty-oi-fetch3).

One part of NPARTS (images with index % NPARTS == PART), so each part fits a 12 h CPU session: on Kaggle's 4 CPU
cores the teacher runs at ~3 img/s and the child gate at about the same (ml/kaggle_label_cpu_bench).
Teacher: ft7 alone, whole image only (no corner tiles: ml/tiles_vs_whole.py), its own nudity output, exactly the
v7 label recipe otherwise. Child gate: SigLIP-base zero-shot, rows with p_child >= 0.3 are dropped (ml/kaggle_label).
Output: soft_labels_oi3_p{PART}.json, rows in the soft_labels_big.json format (path /kaggle/tmp/oi/<id>.jpg,
src oi_big_<group>, untrusted, soft_<output> for the 15 ft7 outputs, p_child), and label_stats_p{PART}.json.
Written by ml/kaggle_oi3_label/make_parts.py: PART, NPARTS and PREFIX below are filled in per part folder.
Also labels fetch4 (PREFIX oi4, swimwear by machine labels).
"""
import glob
import io
import json
import os
import tarfile
import time
from collections import Counter

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

PART, NPARTS = 0, 3
PREFIX = "oi3"  # fetch output prefix: oi3 (fetch3) or oi4 (fetch4)
LIMIT = int(os.environ.get("LIMIT", "0"))  # local smoke test only
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
ALL_OUT = TARGETS + ["t_strong"] + ["z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest",
                                    "z_upper_arm", "z_knee"]
OUT = os.environ.get("OUT", "/kaggle/working")
IN = os.environ.get("IN", "/kaggle/input")
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
torch.set_num_threads(os.cpu_count())


class Net(torch.nn.Module):
    def __init__(self, n_out):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
        self.head = torch.nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


def load_images():
    """(id, group, PIL image) for this part, read straight from the fetch3 tars (nothing unpacked to disk)."""
    meta = [json.loads(l) for p in glob.glob(f"{IN}/**/{PREFIX}_meta.jsonl", recursive=True) for l in open(p)]
    group = {m["id"]: m["group"] for m in meta}
    ids = sorted(group)
    mine = set(ids[PART::NPARTS][:LIMIT or None])
    out = []
    for t in sorted(glob.glob(f"{IN}/**/{PREFIX}_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            for m in tf:
                iid = os.path.basename(m.name)[:-4]
                if m.isfile() and iid in mine:
                    out.append((iid, group[iid], tf.extractfile(m).read()))
    print(f"part {PART}/{NPARTS}: {len(out)} of {len(ids)} images", flush=True)
    return out


def open_im(b):
    try:
        return Image.open(io.BytesIO(b)).convert("RGB"), True
    except Exception:  # noqa: BLE001
        return Image.new("RGB", (224, 224)), False


def child_probs(items):
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip-base-patch16-224"
    model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    out, t0 = [], time.time()
    with torch.inference_mode():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = t / t.norm(dim=-1, keepdim=True)
        scale = float(model.logit_scale.exp())
        for k in range(0, len(items), 32):
            ims = [open_im(b)[0] for _, _, b in items[k:k + 32]]
            e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(torch.softmax(e @ t.T * scale, -1)[:, 0].numpy())
            if k % 3200 == 0:
                print(f"child {k}/{len(items)} {k / max(time.time() - t0, 1):.2f} img/s", flush=True)
    return np.concatenate(out)


def teacher_scores(items):
    p = next(q for q in glob.glob(f"{IN}/**/ft_last.pt", recursive=True) if "modesty-teacher-ft7" in q)
    sd = torch.load(p, map_location="cpu")
    net = Net(sd["head.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    print("teacher", p, flush=True)
    P, OK, t0 = [], [], time.time()
    with torch.inference_mode():
        for k in range(0, len(items), 32):
            ims = [open_im(b) for _, _, b in items[k:k + 32]]
            P.append(torch.sigmoid(net(torch.stack([TF(im) for im, _ in ims]))).numpy())
            OK += [ok for _, ok in ims]
            if k % 3200 == 0:
                print(f"teacher {k}/{len(items)} {k / max(time.time() - t0, 1):.2f} img/s", flush=True)
    return np.concatenate(P), np.array(OK)


def main():
    items = load_images()
    pc = child_probs(items)
    P, ok = teacher_scores(items)
    keep, dropped = [], Counter()
    for i, (iid, g, _) in enumerate(items):
        if not ok[i]:
            continue
        if pc[i] >= 0.3:
            dropped[g] += 1
            continue
        r = dict(path=f"/kaggle/tmp/oi/{iid}.jpg", src="oi_big_" + g, trusted=False, p_child=round(float(pc[i]), 4),
                 **{t: None for t in TARGETS})
        for j, t in enumerate(ALL_OUT[:P.shape[1]]):
            r["soft_" + t] = round(float(P[i, j]), 4)
        keep.append(r)
    stats = dict(part=PART, nparts=NPARTS, images=len(items), kept=len(keep), unreadable=int((~ok).sum()),
                 child_dropped=dict(dropped), groups=dict(Counter(g for _, g, _ in items)),
                 mean_soft={t: round(float(np.mean([r["soft_" + t] for r in keep])), 4) for t in ALL_OUT[:P.shape[1]]})
    print(json.dumps(stats), flush=True)
    json.dump(keep, open(f"{OUT}/soft_labels_{PREFIX}_p{PART}.json", "w"))
    json.dump(stats, open(f"{OUT}/label_stats_{PREFIX}_p{PART}.json", "w"))
    print("DONE", flush=True)


main()
