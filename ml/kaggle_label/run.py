"""Kaggle GPU job: soft labels from the FINE-TUNED teacher(s) for every training image.

Inputs: dataset modesty-train-data, kernel modesty-oi-fetch (Open Images shards), and one or more
fine-tuned teachers (kernel outputs of modesty-teacher-ft / modesty-teacher-ft-large, ft_last.pt).
Each image is scored like the teacher was evaluated: max(whole region, 4 corner tiles), averaged
over the teachers present. Untrusted rows whose SigLIP-base zero-shot child probability is >= 0.3
are dropped (same gate as ml/kaggle_teacher). Writes soft_labels_big.json in the format the student
kernel (ml/kaggle_kernel) already reads, plus label_stats.json.
"""
import glob
import json
import os
import tarfile
from collections import Counter

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
# Output names of a teacher with n outputs = ALL_OUT[:n] (5 for ft1/ft2; 15 with OUTPUTS=zones in ml/kaggle_ft).
ALL_OUT = TARGETS + ["t_strong"] + ["z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]
OI_DIR = "/kaggle/tmp/oi"
OUT = "/kaggle/working"
NORM = T.Normalize([0.5] * 3, [0.5] * 3)
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])
PRIMARY = "modesty-teacher-ft7"  # zone teacher (4 Dec); ft2 output stays in modesty-teacher-ft
BACKBONES = {"modesty-teacher-ft-large": "google/siglip-so400m-patch14-224",
             "modesty-teacher-ft3": "google/siglip-base-patch16-224",
             "modesty-teacher-ft7": "google/siglip-base-patch16-224",
             "modesty-teacher-ft": "google/siglip-base-patch16-224"}


def find_root():
    import sys
    base = os.path.dirname(glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0])
    sys.path.insert(0, base)
    from kaggle_data import materialize  # unpacks the image shards, fails fast on missing files
    return materialize()


class Net(torch.nn.Module):
    def __init__(self, model, n_out=len(TARGETS)):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = SiglipVisionModel.from_pretrained(model)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


class DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            im = Image.open(self.paths[i]).convert("RGB")
            ok = 1
        except Exception:  # noqa: BLE001
            im, ok = Image.new("RGB", (224, 224)), 0
        W, H = im.size
        w, h = int(W * .6), int(H * .6)
        crops = [im] + [im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)]
        return torch.stack([TF(c) for c in crops]), ok


def teachers():
    out = []
    for p in glob.glob("/kaggle/input/**/ft_last.pt", recursive=True):
        name = next((k for k in BACKBONES if f"/{k}/" in p or p.split("/")[-2] == k), None)
        if name is None:  # fall back on the folder name containing "large"
            name = "modesty-teacher-ft-large" if "large" in p else "modesty-teacher-ft"
        sd = torch.load(p, map_location="cpu")
        net = Net(BACKBONES[name], n_out=sd["head.weight"].shape[0])
        net.load_state_dict(sd)
        tag = p.split("/")[-2]  # input folder: modesty-teacher-ft (latest run) or modesty-ft1-weights
        out.append((tag, net.cuda().half().eval()))
        print("teacher", name, tag, p, flush=True)
    assert out, "no ft_last.pt in inputs"
    return out


def score(nets, paths, bs=24):
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=bs, num_workers=4)
    P, OK = [], []
    with torch.no_grad():
        for k, (x, ok) in enumerate(dl):
            b = x.shape[0]
            xx = x.flatten(0, 1).cuda().half()
            ps = [torch.sigmoid(n(xx).float()).view(b, 5, -1) for _, n in nets]
            # 4 Dec: the latest teacher (zoom + phone-layout crops) fixes the phone false covers, but its
            # nudity ranking on nude_test is a bit lower (0.911 vs 0.927, CI includes 0), and the mean of
            # both teachers gets it back (0.929). So: nudity = mean of all teachers; every other output =
            # the latest teacher alone (the mean would bring the phone false covers back).
            # Teachers may differ in width (5 vs 15 outputs): the extra outputs come from the primary alone.
            allm = torch.stack([q[:, :, :5] for q in ps]).mean(0)
            prim = [q for (tag, _), q in zip(nets, ps) if tag == PRIMARY] or ps
            w = min(q.shape[2] for q in prim)
            p = torch.stack([q[:, :, :w] for q in prim]).mean(0)
            if p.shape[2] <= 5:  # ft2-era primary: nudity = mean of all teachers (it was weaker alone)
                p[:, :, 4] = allm[:, :, 4]
            # zone primary (ft3, 4 Dec): its own nudity is far better in phone layouts (nude_screen_test AUC
            # 0.923 vs ft2 0.823), so it is used alone
            P.append(torch.maximum(p[:, 0], p[:, 1:].max(1).values).cpu().numpy())
            OK.append(ok.numpy())
            if k % 200 == 0:
                print("score", k * bs, "/", len(paths), flush=True)
    return np.concatenate(P), np.concatenate(OK).astype(bool)


def child_probs(paths):
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip-base-patch16-224"
    model, proc = AutoModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval(), AutoProcessor.from_pretrained(name)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**{k: v.cuda() for k, v in proc(
            text=prompts, padding="max_length", max_length=64, return_tensors="pt").items()})).float()
        t = t / t.norm(dim=-1, keepdim=True)
        scale = float(model.logit_scale.exp())
        out = []
        for k in range(0, len(paths), 128):
            ims = []
            for p in paths[k:k + 128]:
                try:
                    ims.append(Image.open(p).convert("RGB"))
                except Exception:  # noqa: BLE001
                    ims.append(Image.new("RGB", (64, 64)))
            e = feats(model.get_image_features(**{k2: v.cuda().half() for k2, v in proc(images=ims, return_tensors="pt").items()})).float()
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(torch.softmax(e @ t.T * scale, -1)[:, 0].cpu().numpy())
    return np.concatenate(out)


def main():
    base, root = find_root()
    os.chdir(root)
    rows = json.load(open(os.path.join(base, "soft_labels.json")))
    os.makedirs(OI_DIR, exist_ok=True)
    for t in sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            tf.extractall(os.path.dirname(OI_DIR))
    meta = [json.loads(l) for p in glob.glob("/kaggle/input/**/oi*_meta.jsonl", recursive=True) for l in open(p)]
    for m in meta:
        p = f"{OI_DIR}/{m['id']}.jpg"
        if os.path.exists(p):
            neg = m["group"] == "neg"
            rows.append(dict(path=p, src="oi_big_" + m["group"], trusted=neg, **{t: (0 if neg else None) for t in TARGETS}))
    for f in glob.glob("/kaggle/input/**/phone_synth_labels.jsonl", recursive=True):  # ml/phone_synth.py
        for t in glob.glob(os.path.join(os.path.dirname(f), "*.shard")):
            with tarfile.open(t) as tf:
                tf.extractall(root)
        syn = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows += [dict(r, trusted=True) for r in syn if os.path.exists(r["path"])]
        print("phone_synth rows", len(syn), flush=True)
    zl = glob.glob("/kaggle/input/**/zone_labels.json", recursive=True)  # ml/pack_zone_labels.py
    if zl:  # hard zone labels + Claude-labeled images missing from the pack (cut crops, ext_web4)
        z = json.load(open(zl[0]))
        for t in glob.glob(os.path.join(os.path.dirname(zl[0]), "*.shard")):
            with tarfile.open(t) as tf:
                tf.extractall(root)
        have = {r["path"] for r in rows}
        rows += [dict(r) for r in z.get("extra_rows", []) if r["path"] not in have and os.path.exists(r["path"])]
        drop = set(z["drop"])
        rows = [r for r in rows if r["path"] not in drop]
        for r in rows:
            r.update(z["labels"].get(r["path"], {}))
            if r.get("src") in ("commons2", "nude_synth"):  # their hard labels hurt ft6: students use soft labels only
                for t in ALL_OUT:
                    r[t] = None
        print("zone labels merged:", len(z["labels"]), "rows now", len(rows), flush=True)
    print("rows", len(rows), flush=True)
    paths = [r["path"] for r in rows]
    pc = child_probs(paths)
    nets = teachers()
    P, ok = score(nets, paths)
    keep = []
    for i, r in enumerate(rows):
        r["p_child"] = round(float(pc[i]), 4)
        if not ok[i] or (not r.get("trusted") and pc[i] >= 0.3):
            continue
        for j, t in enumerate(ALL_OUT[:P.shape[1]]):
            r["soft_" + t] = round(float(P[i, j]), 4)
        keep.append(r)
    dropped = Counter(r["src"] for i, r in enumerate(rows) if ok[i] and not r.get("trusted") and pc[i] >= 0.3)
    stats = dict(rows=len(rows), kept=len(keep), unreadable=int((~ok).sum()), child_dropped=dict(dropped),
                 teachers=[n for n, _ in nets],
                 mean_soft={t: float(np.mean([r["soft_" + t] for r in keep])) for t in ALL_OUT[:P.shape[1]]})
    print(json.dumps(stats), flush=True)
    json.dump(keep, open(f"{OUT}/soft_labels_big.json", "w"))
    json.dump(stats, open(f"{OUT}/label_stats.json", "w"))


main()
