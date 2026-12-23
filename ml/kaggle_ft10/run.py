"""Kaggle T4 job: teacher ft10 = ft8's recipe and data (ml/kaggle_ft/run.py, 5 epochs from SigLIP-base) + what is new since:
  1. ~4,000 labeled regions of real app screens (guide v6, one Gemini or Haiku vote each; ml/build_ft10.py): ft8 never saw one.
  2. The level-3 definition of 23 Dec 2026: a short sleeve is covered at no level, leggings or tights without a skirt are level 3.
Then the new teacher scores every image the phone model trains on, once, clean (as modal_train.py relabel_with_teacher did for ft8),
so the next student kernel only needs this kernel's output.

Output: ft_last.pt, ft_scores_e{k}.json, soft_labels_ft10.json (all student rows, phone packs included), status.json.
"""
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

MODEL = os.environ.get("BACKBONE", "google/siglip-base-patch16-224")
TARGETS = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude"]
# OUTPUTS=zones (guide v4): also t_strong and one output per body zone (keep in sync with ml/levels.py ZONES).
if os.environ.get("OUTPUTS", "zones") == "zones":  # kernels take no env: zones is the default from 4 Dec (ft3)
    TARGETS += ["t_strong"] + ["z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]
# ft6 (5 Dec): the positives-only Commons pull and the nude-vs-swimwear synth crops lowered nudity in phone
# layouts (0.880 vs ft3 0.923) and phone L2: the teacher trains without their hard labels (students still see
# the images with teacher soft labels).
TEACHER_EXCLUDE = ("commons2", "nude_synth")
NOPEOPLE = ("oi_neg", "oi_big_neg", "synth_neg")  # capped at 10% of the sampling weight together
OUT = "/kaggle/working"
T0 = time.time()
TRAIN_LIMIT_MIN = 90  # ft8 took 44 min; a run that cannot finish its schedule is useless, so it stops after epoch 1
# Reasons that make a woman level 3 or lower. A level-3 label with none of them came from a short sleeve or an unknown reason.
LEVEL3_WHY = ("t_reveal", "t_nude", "t_strong", "z_knee", "z_chest", "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder",
              "z_thigh_up", "leggings")
EPOCHS, PER_EPOCH, BS = 5, 24000, 64  # PER_EPOCH grows with the data (main): one pass over the rows, at least 24k
NORM = T.Normalize([0.5] * 3, [0.5] * 3)
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.3, 1.0), ratio=(0.5, 2.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])
ZOOM_P = float(os.environ.get("ZOOM_P", "0.25"))
ZOOM_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.02, 0.25), ratio=(0.6, 1.6)), T.RandomHorizontalFlip(),
                     T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])


def find_root():
    import sys
    base = os.path.dirname(glob.glob("/kaggle/input/**/soft_labels.json", recursive=True)[0])
    sys.path.insert(0, base)
    from kaggle_data import materialize  # unpacks the image shards, fails fast on missing files
    return materialize()


def phone_synth(root):
    """Phone-layout crops (ml/phone_synth.py) from the optional dataset modesty-phone-synth."""
    import tarfile
    found = glob.glob("/kaggle/input/**/phone_synth_labels.jsonl", recursive=True)
    if not found:
        print("no phone_synth dataset", flush=True)
        return []
    d = os.path.dirname(found[0])
    for t in glob.glob(os.path.join(d, "*.shard")):
        with tarfile.open(t) as tf:
            tf.extractall(root)
    rows = [json.loads(l) for l in open(found[0], encoding="utf-8")]
    rows = [r for r in rows if os.path.exists(os.path.join(root, r["path"]))]
    print("phone_synth rows", len(rows), flush=True)
    return rows


def one(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"missing input file: {name}")
    return hits[0]


def unpack(path, where):
    import tarfile
    with tarfile.open(path) as tf:
        tf.extractall(where)


def drop_sleeves(rows):
    """23 Dec 2026: a level-3 label without a reason other than a short sleeve becomes unknown."""
    n = 0
    for r in rows:
        if r.get("t_casual") == 1 and not any(r.get(k) for k in LEVEL3_WHY):
            r["t_casual"] = None
            n += 1
    return n


class TrainDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            im = Image.open(r["path"]).convert("RGB")
        except Exception:  # noqa: BLE001
            im = Image.new("RGB", (224, 224))
        y = torch.tensor([-1.0 if r.get(t) is None else float(r[t]) for t in TARGETS])
        if ZOOM_P and (y == 0).any() and random.random() < ZOOM_P:
            # Deep zoom (phone test, 4 Dec): face, lips and hand close-ups scored as "revealing" because
            # training photos are never that tight. A crop cannot add skin or people, so every 0 label
            # stays 0; a 1 label may be cropped out, so it becomes unknown.
            y = torch.where(y == 1, torch.full_like(y, -1.0), y)
            return ZOOM_TF(im), y
        return TRAIN_TF(im), y


class EvalDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        im = Image.open(self.rows[i]["path"]).convert("RGB")
        W, H = im.size
        w, h = int(W * .6), int(H * .6)
        crops = [im] + [im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)]
        return torch.stack([EVAL_TF(c) for c in crops])


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = SiglipVisionModel.from_pretrained(MODEL)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, len(TARGETS))

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)


def auc(s, y):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def evaluate(net, test):
    dl = torch.utils.data.DataLoader(EvalDS(test), batch_size=32, num_workers=4)
    outs = []
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for x in dl:
            b = x.shape[0]
            outs.append(torch.sigmoid(net(x.flatten(0, 1).cuda()).float()).view(b, 5, -1).cpu().numpy())
    p = np.concatenate(outs)  # [n, 5 crops, 5 targets]
    net.train()
    return p


def report(p, test, ep):
    s_whole, s_max = p[:, 0], np.maximum(p[:, 0], p[:, 1:].max(1))
    nt = np.array(["/nude_test/" in r["path"] for r in test])
    g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in test], float)  # noqa: E731
    y2 = np.fmax(g("t_reveal"), g("t_nude"))
    m = ~np.isnan(y2) & ~nt
    line = [f"epoch {ep}"]
    for name, s in (("whole", s_whole), ("tiles", s_max)):
        l2 = np.maximum(s[:, 2], s[:, 4])
        line.append(f"{name}: L2 AUC {auc(l2[m], y2[m]):.3f} | " + " ".join(
            f"{t[2:]} {auc(s[~np.isnan(g(t)), j], g(t)[~np.isnan(g(t))]):.3f}" for j, t in enumerate(TARGETS)
            if (~np.isnan(g(t))).any()))
    print(" || ".join(line), flush=True)


class CleanDS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return EVAL_TF(Image.open(self.paths[i]).convert("RGB"))
        except Exception:  # noqa: BLE001
            return torch.zeros(3, 224, 224)


def score_student_rows(net, root):
    """soft_labels_ft10.json: the rows of ml/kaggle_f21 (soft_labels_ft8 + explicit + f16 pack + both phone packs), re-scored."""
    os.makedirs("/kaggle/tmp", exist_ok=True)
    for s in ("img_explicit.shard", "f16_pack.shard"):
        unpack(one(s), root)
    for t in sorted(glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)):
        unpack(t, "/kaggle/tmp")  # paths /kaggle/tmp/oi*/<id>.jpg in the labels
    inp = os.path.dirname(one("f16_pack.shard"))
    rows, have, n = [], set(), {}
    for f in (f"{inp}/soft_labels_ft8.json", f"{inp}/explicit_extra.json", f"{inp}/pack.json", one("phone_pack.json"), one("phone_pack2.json")):
        add = [r for r in json.load(open(f, encoding="utf-8")) if r["path"] not in have and os.path.exists(r["path"])]
        rows += add
        have.update(r["path"] for r in add)
        n[os.path.basename(f)] = len(add)
    print("student rows with an image:", n, f"at {(time.time() - T0) / 60:.0f} min", flush=True)
    if len(rows) < 200000 or n["phone_pack.json"] != 9903 or n["phone_pack2.json"] != 7396:
        raise SystemExit("student images are missing, not scoring a partial set")
    print("student level-3 labels without a reason but a sleeve, now unknown:", drop_sleeves(rows), flush=True)
    dl = torch.utils.data.DataLoader(CleanDS([r["path"] for r in rows]), batch_size=256, num_workers=4, pin_memory=True)
    net.eval()
    out, t1 = [], time.time()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for b, x in enumerate(dl, 1):
            out.append(torch.sigmoid(net(x.cuda(non_blocking=True)).float()).cpu().numpy())
            if b % 200 == 0:
                print(f"scored {b * 256} of {len(rows)} ({b * 256 / (time.time() - t1):.0f} per s)", flush=True)
    p = np.concatenate(out)
    assert p.shape == (len(rows), len(TARGETS))
    for i, r in enumerate(rows):
        r.update({f"soft_{t}": round(float(p[i, j]), 4) for j, t in enumerate(TARGETS)})
    json.dump(rows, open(f"{OUT}/soft_labels_ft10.json", "w", encoding="utf-8"))
    json.dump(dict(rows=len(rows), per_file=n, minutes=round((time.time() - T0) / 60, 1)), open(f"{OUT}/status.json", "w"))
    print(f"all done at {(time.time() - T0) / 60:.0f} min", flush=True)


def main():
    base, root = find_root()
    os.chdir(root)
    rows = json.load(open(os.path.join(base, "soft_labels.json")))
    rows += phone_synth(root)
    test = json.load(open(os.path.join(base, "test_public.json")))
    zl = glob.glob("/kaggle/input/**/zone_labels.json", recursive=True)  # ml/pack_zone_labels.py
    if len(TARGETS) > 5 and not zl:
        raise SystemExit("zone outputs need the modesty-zone-labels dataset (not mounted yet?)")
    if zl:
        z = json.load(open(zl[0]))
        import tarfile
        for t in glob.glob(os.path.join(os.path.dirname(zl[0]), "*.shard")):  # images not in modesty-train-bin
            with tarfile.open(t) as tf:
                tf.extractall(root)
        have = {r["path"] for r in rows}
        rows += [r for r in z.get("extra_rows", []) if r["path"] not in have and os.path.exists(r["path"])
                 and r.get("src") not in TEACHER_EXCLUDE]
        drop = set(z["drop"])
        rows = [r for r in rows if r["path"] not in drop]
        for r in rows:
            for k, v in z["labels"].get(r["path"], {}).items():
                r[k] = v  # guide v4 labels (2 Claude votes agreed, or Gemini v2 attributes) win
        print("zone labels merged:", len(z["labels"]), "dropped", len(drop), flush=True)
    boost = {}
    for ef in sorted(glob.glob("/kaggle/input/**/ft8_extra.json", recursive=True)):
        import tarfile
        ed = os.path.dirname(ef)
        for t in glob.glob(os.path.join(ed, "*.shard")):
            with tarfile.open(t) as tf:
                tf.extractall(root)
        ex = json.load(open(ef, encoding="utf-8"))
        have = {r["path"] for r in rows}
        added = [r for r in ex.get("extra_rows", []) if r["path"] not in have and os.path.exists(r["path"])]
        rows += added
        boost.update(ex.get("boost", {}))
        print("ft8_extra merged:", len(added), "rows, boosted:", len(boost), flush=True)
    new = json.load(open(one("ft10_extra.json"), encoding="utf-8"))
    for s in ("phone_pack.shard", "phone_pack2.shard"):
        unpack(one(s), root)
    gone = [r["path"] for r in new["extra_rows"] if not os.path.exists(r["path"])]
    if gone:
        raise SystemExit(f"{len(gone)} of the new rows have no image, e.g. {gone[:3]}")
    have = {r["path"] for r in rows}
    if any(r["path"] in have for r in new["extra_rows"]):
        raise SystemExit("a new row was already in ft8's data")
    print("level-3 labels without a reason but a sleeve, now unknown:", drop_sleeves(rows), flush=True)
    leg, masked = set(new["mask_casual"]), 0
    for r in rows:
        if r["path"] in leg and r.get("t_casual") == 0:
            r["t_casual"] = None
            masked += 1
    rows += new["extra_rows"]
    boost.update(new["boost"])
    print("possible leggings, level 3 now unknown:", masked, "| new phone rows:", len(new["extra_rows"]), flush=True)
    rows = [r for r in rows if any(r.get(t) is not None for t in TARGETS)]
    nop = np.array([r.get("src") in NOPEOPLE for r in rows])
    w = np.where(nop, 0.10 / max(nop.sum(), 1), 0.90 / max((~nop).sum(), 1))
    if boost:
        bf = np.array([float(boost.get(r["path"], 1.0)) for r in rows])
        w = w * bf
        print("boost applied to", int((bf > 1.0).sum()), "rows (max factor", float(bf.max()), ")", flush=True)
    print("hard-labeled rows", len(rows), "no-person", int(nop.sum()), "test", len(test), flush=True)
    Y = np.array([[np.nan if r.get(t) is None else r[t] for t in TARGETS] for r in rows], float)
    pos = np.nansum(Y, 0)
    neg = np.sum(~np.isnan(Y), 0) - pos
    pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 10), dtype=torch.float32).cuda()
    print("pos", pos.tolist(), "neg", neg.tolist(), flush=True)
    per_epoch = max(PER_EPOCH, len(rows))  # 6 Dec: a fixed 24k let nude/swimwear rows thin out as the data grew
    print("samples per epoch", per_epoch, flush=True)
    sampler = torch.utils.data.WeightedRandomSampler(w, per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(TrainDS(rows), batch_size=BS, sampler=sampler, num_workers=4, drop_last=True)
    net = Net().cuda()
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 2e-5},
                             {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    steps = EPOCHS * (per_epoch // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            mask = (y >= 0).float()
            with torch.autocast("cuda", torch.float16):
                z = net(x).float()
            loss = (bce(z, y.clamp(min=0)) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        p = evaluate(net, test)
        report(p, test, ep)
        json.dump({r["path"]: {"whole": p[i, 0].round(4).tolist(), "tiles": p[i, 1:].round(4).tolist()}
                   for i, r in enumerate(test)}, open(f"{OUT}/ft_scores_e{ep}.json", "w"))
        print(f"epoch {ep} done {time.time() - t0:.0f}s loss {loss.item():.3f}", flush=True)
        if ep == 1 and (time.time() - t0) * EPOCHS > TRAIN_LIMIT_MIN * 60:
            raise SystemExit(f"too slow: {EPOCHS} epochs would take more than {TRAIN_LIMIT_MIN} min")
    torch.save(net.state_dict(), f"{OUT}/ft_last.pt")
    print(f"teacher saved at {(time.time() - T0) / 60:.0f} min", flush=True)
    del opt, dl
    score_student_rows(net, root)


main()
