"""Kaggle T4 x2 job: five teachers in one session (24 Dec 2026). GPU 0: ft14 (SigLIP base, 224), then ft17 and ft18; GPU 1: ft15 (SigLIP 2 base, 320), then ft16 (SigLIP 2 base, 224).
The recipe is ft12's (ml/kaggle_ft12/run.py). What is new:
  - labels: 621 more phone regions on which the five teachers hesitate and 36 corrected ones (ml/build_ft14.py), and the pictures of ml/kaggle_hard_people that the teachers get wrong: men
    without a woman, crowded beaches with tiny people, women they are unsure about, empty beaches, women cut to the head, close-ups of arms (hard_extra.json, ml/build_hard.py);
  - `whole` rows (tiny people) are never cropped much: the size of a person in the picture decides their label;
  - ft15 sees 320 x 320 pixels, as many as the phone model, instead of 224 x 224: small people and small pictures inside a region. Its position table is interpolated from the 384 one;
  - ft17 and ft18 (25 Dec) do not start from the public weights but from the mean of the weights of earlier teachers (ft8 + ft10 + ft12; ft11 + ft13), which is as good as the mean of their answers at level 2.
    They go on for three short epochs at a low learning rate, with the new pictures twice as often: the old knowledge and the new labels in one network;
  - no scoring of the student's images: the long training asks the teachers online. The files are saved in half precision.
ft8, ft10, ft12 and ft14 start from the same weights, so do ft11, ft13 and ft16: each family can be averaged into one network. A teacher joins the average only if the locked dev part improves
(ml/compare_teachers.py, on the PC).
Output: <name>/ft_last.pt, <name>/ft_scores_e{k}.json, status.json (exit codes: look at them, the job itself ends well even if a teacher failed, so that the others are kept).
"""
import gc
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

SOUP = dict(epochs=3, lr=1e-5, head_lr=2e-4, new_x=2.0)
RUNS = [[("ft14", "google/siglip-base-patch16-224", 224, {}),  # one list per GPU, one after the other
         ("ft17", "google/siglip-base-patch16-224", 224, dict(SOUP, start=("ft8", "ft10", "ft12"))),
         ("ft18", "google/siglip2-base-patch16-224", 224, dict(SOUP, start=("ft11", "ft13")))],
        [("ft15", "google/siglip2-base-patch16-384", 320, {}), ("ft16", "google/siglip2-base-patch16-224", 224, {})]]
LAST_START_MIN = 215  # no new teacher after this: the job is stopped from outside at 5 hours, and then nothing is kept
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
TRAIN_LIMIT_MIN = {224: 90, 320: 240}  # ft12 took 43 min; a run that cannot finish its schedule is useless, so it stops after epoch 1
# Reasons that make a woman level 3 or lower. A level-3 label with none of them came from a short sleeve or an unknown reason.
LEVEL3_WHY = ("t_reveal", "t_nude", "t_strong", "z_knee", "z_chest", "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder",
              "z_thigh_up", "leggings")
EPOCHS, PER_EPOCH, BS = 5, 24000, 64  # PER_EPOCH grows with the data (main): one pass over the rows, at least 24k
NORM = T.Normalize([0.5] * 3, [0.5] * 3)
ZOOM_P = float(os.environ.get("ZOOM_P", "0.25"))


def views(size):
    """The training crop, the deep zoom, the careful crop of a `whole` row, the evaluation view."""
    crop = lambda scale, ratio: T.Compose([T.RandomResizedCrop(size, scale=scale, ratio=ratio), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])  # noqa: E731
    return crop((0.3, 1.0), (0.5, 2.0)), crop((0.02, 0.25), (0.6, 1.6)), crop((0.8, 1.0), (0.8, 1.25)), T.Compose([T.Resize((size, size)), T.ToTensor(), NORM])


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


def soup(names):
    """The mean of the weights of earlier teachers; they started from the same network."""
    out = {}
    for n in names:
        hits = [f for f in glob.glob("/kaggle/input/**/ft_last.pt", recursive=True) if f.endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))]
        if len(hits) != 1:
            raise SystemExit(f"teacher {n}: {hits}")
        sd = torch.load(hits[0], map_location="cpu")
        for k, v in sd.get("model", sd).items():
            out[k] = out.get(k, 0) + v.float() / len(names)
    return out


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


def strong_v9(sw, br, be, th, sh, ch, old):
    """Level 2 under guide v9 from zone answers (1, 0 or None = nobody answered). `old` = the label of an earlier guide.

    What is recorded decides when the open zones cannot change it. Otherwise an old "yes" becomes unknown: it may have been one bare zone alone, which is
    level 3 now (3,445 of the teachers' 5,696 older level-2 rows have an open zone, 2,984 of them no swimwear or breast; 27 Dec 2026). An old "no" stays: it already said that no belly and no thigh is bare."""
    def level(blank):
        a, b, c, d, e, f = (int(bool(blank if v is None else v)) for v in (sw, br, be, th, sh, ch))
        return int(bool(a or b or c + d + int(bool(e or f)) >= 2))
    low, high = level(0), level(1)
    if None not in (sw, br, be, th, sh) and (sh or ch is not None or low == high):
        return low
    if old is None or old == 0:
        return old
    return 1 if low else None


def apply_guide(rows, guide):
    """Applies guide v8 (thong -> L2, open back alone -> L3) and, when guide == 'v9', guide v9 (single-zone belly or shorts -> L3, 2+ combo -> L2), matching ml/levels.py."""
    n_v8, n_v9 = 0, 0
    out = []
    for r in rows:
        old_nude, old_strong = r.get("t_nude"), r.get("t_strong")
        others = [r.get(z) for z in ("z_swim", "z_breast", "z_belly", "z_thigh_up")]
        if r.get("t_nude") == 1 and others[:2] == [1, 0] and r.get("t_woman") == 1 and not r.get("t_manpart"):
            r = dict(r, t_nude=0, t_strong=1, t_reveal=1, t_casual=1)
        elif r.get("t_nude") == 0 and r.get("t_strong") == 1 and r.get("z_back") == 1 and others == [0, 0, 0, 0]:
            r = dict(r, t_strong=0, t_reveal=r.get("z_shoulder"), t_casual=1)
        if (r.get("t_nude"), r.get("t_strong")) != (old_nude, old_strong):
            n_v8 += 1
        if guide == "v9" and r.get("t_nude") != 1 and r.get("t_woman") != 0:
            sw, br, be, sh, th, ch = (r.get(z) for z in ("z_swim", "z_breast", "z_belly", "z_shoulder", "z_thigh_up", "z_chest"))
            strong = strong_v9(sw, br, be, th, sh, ch, r.get("t_strong"))
            if r.get("t_strong") != strong:
                n_v9 += 1
            r = dict(r, t_strong=strong, t_casual=1 if (be or th or sh or ch) else r.get("t_casual"))
        out.append(r)
    return out, n_v8, n_v9


class TrainDS(torch.utils.data.Dataset):
    def __init__(self, rows, size):
        self.rows, (self.crop, self.zoom, self.careful, _), self.size = rows, views(size), size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            im = Image.open(r["path"]).convert("RGB")
        except Exception:  # noqa: BLE001
            im = Image.new("RGB", (self.size, self.size))
        y = torch.tensor([-1.0 if r.get(t) is None else float(r[t]) for t in TARGETS])
        if r.get("whole"):
            return self.careful(im), y
        if ZOOM_P and (y == 0).any() and random.random() < ZOOM_P:
            # Deep zoom (phone test, 4 Dec): face, lips and hand close-ups scored as "revealing" because
            # training photos are never that tight. A crop cannot add skin or people, so every 0 label
            # stays 0; a 1 label may be cropped out, so it becomes unknown.
            y = torch.where(y == 1, torch.full_like(y, -1.0), y)
            return self.zoom(im), y
        return self.crop(im), y


class EvalDS(torch.utils.data.Dataset):
    def __init__(self, rows, size):
        self.rows, self.tf = rows, views(size)[3]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        im = Image.open(self.rows[i]["path"]).convert("RGB")
        W, H = im.size
        w, h = int(W * .6), int(H * .6)
        crops = [im] + [im.crop((x, y, x + w, y + h)) for x in (0, W - w) for y in (0, H - h)]
        return torch.stack([self.tf(c) for c in crops])


def resized(enc, size):
    """The encoder for another input size: its table of positions is interpolated."""
    e = next(m for m in enc.modules() if hasattr(m, "position_embedding") and hasattr(m, "patch_embedding"))
    old, n = e.position_embedding.weight.data, size // e.patch_embedding.kernel_size[0]
    k = round(len(old) ** 0.5)
    if n != k:
        w = torch.nn.functional.interpolate(old.T.reshape(1, -1, k, k), size=(n, n), mode="bicubic", align_corners=False, antialias=n < k)[0].flatten(1).T
        e.position_embedding = torch.nn.Embedding.from_pretrained(w.contiguous(), freeze=False)
        e.num_patches = e.num_positions = n * n
        e.register_buffer("position_ids", torch.arange(n * n).expand((1, -1)), persistent=False)
        e.image_size = enc.config.image_size = size
    return enc


class Net(torch.nn.Module):
    def __init__(self, model, size=224):
        super().__init__()
        from transformers import SiglipVisionModel
        self.enc = resized(SiglipVisionModel.from_pretrained(model), size)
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


def evaluate(net, test, size):
    dl = torch.utils.data.DataLoader(EvalDS(test, size), batch_size=32 if size == 224 else 12, num_workers=4)
    outs = []
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for x in dl:
            b = x.shape[0]
            outs.append(torch.sigmoid(net(x.flatten(0, 1).cuda()).float()).view(b, 5, -1).cpu().numpy())
    p = np.concatenate(outs)  # [n, 5 crops, 5 targets]
    net.train()
    return p


def report(p, test, ep, name):
    s_whole, s_max = p[:, 0], np.maximum(p[:, 0], p[:, 1:].max(1))
    nt = np.array(["/nude_test/" in r["path"] for r in test])
    g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in test], float)  # noqa: E731
    y2 = np.fmax(g("t_reveal"), g("t_nude"))
    m = ~np.isnan(y2) & ~nt
    line = [f"{name} epoch {ep}"]
    for view, s in (("whole", s_whole), ("tiles", s_max)):
        l2 = np.maximum(s[:, 2], s[:, 4])
        line.append(f"{view}: L2 AUC {auc(l2[m], y2[m]):.3f} | " + " ".join(
            f"{t[2:]} {auc(s[~np.isnan(g(t)), j], g(t)[~np.isnan(g(t))]):.3f}" for j, t in enumerate(TARGETS)
            if (~np.isnan(g(t))).any()))
    print(" || ".join(line), flush=True)


def hard_rows(root):
    """Rows of hard_extra.json (ml/build_hard.py), cut out of the packs of the long training into oi_hard/. The packs are copied first: reading them picture by picture over the network is 6 a second."""
    import io
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    new = json.load(open(one("hard_extra.json"), encoding="utf-8"))["extra_rows"]
    need = sorted({r["img"][0] for r in new})
    os.makedirs("/tmp/packs", exist_ok=True)
    os.makedirs(os.path.join(root, "oi_hard"), exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda b: shutil.copyfile(one(b), f"/tmp/packs/{b}"), need))
    maps = {b: np.memmap(f"/tmp/packs/{b}", np.uint8, "r") for b in need}

    def write(r):
        b, off, n = r["img"]
        im = Image.open(io.BytesIO(maps[b][off:off + n].tobytes())).convert("RGB")
        if r.get("cut"):
            x0, y0, x1, y1 = r["cut"]
            x0, y0 = round(x0 * im.width), round(y0 * im.height)
            im = im.crop((x0, y0, max(x0 + 8, round(x1 * im.width)), max(y0 + 8, round(y1 * im.height))))
        im.save(os.path.join(root, r["path"]), "JPEG", quality=92)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(write, new))
    maps.clear()
    shutil.rmtree("/tmp/packs")
    print("hard rows:", len(new), f"at {(time.time() - T0) / 60:.0f} min", flush=True)
    return new


def main():
    import shutil
    import subprocess
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ") if shutil.which("nvidia-smi") else 0  # not torch: it would break the fork
    if gpus < len(RUNS) and not os.environ.get("DRY"):
        raise SystemExit(f"{gpus} GPUs, {len(RUNS)} needed")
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
    new = json.load(open(one("ft14_extra.json"), encoding="utf-8"))
    for s in ("phone_pack.shard", "phone_pack2.shard"):
        unpack(one(s), root)
    gone = [r["path"] for r in new["extra_rows"] if not os.path.exists(r["path"])]
    if gone:
        raise SystemExit(f"{len(gone)} of the new rows have no image, e.g. {gone[:3]}")
    have = {r["path"] for r in rows}
    if any(r["path"] in have for r in new["extra_rows"]):
        raise SystemExit("a new row was already in ft8's data")
    print("level-3 labels without a reason but a sleeve, now unknown:", drop_sleeves(rows), flush=True)
    fix, fixed = json.load(open(one("fix_old.json"), encoding="utf-8")), 0  # ml/build_fix.py: photos that only their Commons category calls nude
    for r in rows:
        if r["path"] in fix:
            r.update(fix[r["path"]])
            fixed += 1
    if not fixed:  # 18 on 25 Dec: most of the corrected photos are in the sets of TEACHER_EXCLUDE
        raise SystemExit("none of the corrected rows was found")
    print("older nudity labels corrected:", fixed, "of a list of", len(fix), flush=True)
    leg, masked = set(new["mask_casual"]), 0
    for r in rows:
        if r["path"] in leg and r.get("t_casual") == 0:
            r["t_casual"] = None
            masked += 1
    rows += [dict(r, new=1) for r in new["extra_rows"]]
    boost.update(new["boost"])
    hard = hard_rows(root)
    ids, n = {r["id"] for r in hard if not r["cut"]}, len(rows)  # the photo may be in the older rows too: the label of a look wins
    rows = [r for r in rows if os.path.splitext(os.path.basename(r["path"]))[0] not in ids]
    print("older rows of the same photos, taken out:", n - len(rows), flush=True)
    rows += [dict(r, new=1) for r in hard]
    boost.update({r["path"]: r["boost"] for r in hard})
    guide = os.environ.get("GUIDE", "v9")
    rows, n_v8, n_v9 = apply_guide(rows, guide)
    print(f"guide {guide} applied: {n_v8} rows changed by v8, {n_v9} rows changed by v9", flush=True)
    print("possible leggings, level 3 now unknown:", masked, "| new phone rows:", len(new["extra_rows"]), flush=True)
    rows = [r for r in rows if any(r.get(t) is not None for t in TARGETS)]
    nop = np.array([r.get("src") in NOPEOPLE for r in rows])
    w = np.where(nop, 0.10 / max(nop.sum(), 1), 0.90 / max((~nop).sum(), 1))
    if boost:
        bf = np.array([float(boost.get(r["path"], 1.0)) for r in rows])
        w = w * bf
        print("boost applied to", int((bf > 1.0).sum()), "rows (max factor", float(bf.max()), ")", flush=True)
    print("hard-labeled rows", len(rows), "no-person", int(nop.sum()), "test", len(test), flush=True)
    import multiprocessing as mp
    jobs = [mp.get_context("fork").Process(target=train_all, args=(gpu, runs, rows, w, test)) for gpu, runs in enumerate(RUNS)]
    for j in jobs:  # CUDA is first touched inside the children
        j.start()
    for j in jobs:
        j.join()
    codes = [j.exitcode for j in jobs]
    done = [n for g in RUNS for n, *_ in g if os.path.exists(f"{OUT}/{n}/ft_last.pt")]
    print("training exit codes:", codes, "teachers saved:", done, f"at {(time.time() - T0) / 60:.0f} min", "" if not any(codes) else "A TEACHER FAILED", flush=True)
    json.dump(dict(runs=RUNS, rows=len(rows), hard=len(hard), codes=codes, done=done, minutes=round((time.time() - T0) / 60, 1)), open(f"{OUT}/status.json", "w"))


def train_all(gpu, runs, rows, w, test):
    for k, (name, model, size, opt) in enumerate(runs):
        if (time.time() - T0) / 60 > LAST_START_MIN:
            print(name, "is left out: too late to start", flush=True)
            continue
        train(gpu, 10 * k + gpu, name, model, size, opt, rows, w, test)
        gc.collect()  # the finished network, before the next one comes in
        torch.cuda.empty_cache()


def train(gpu, seed, name, model, size, opt, rows, w, test):
    epochs, lr, head_lr = opt.get("epochs", EPOCHS), opt.get("lr", 2e-5), opt.get("head_lr", 1e-3)
    w = w * np.where([bool(r.get("new")) for r in rows], opt.get("new_x", 1.0), 1.0)
    torch.cuda.set_device(gpu)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(1400 + seed)
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    Y = np.array([[np.nan if r.get(t) is None else r[t] for t in TARGETS] for r in rows], float)
    pos = np.nansum(Y, 0)
    neg = np.sum(~np.isnan(Y), 0) - pos
    pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 10), dtype=torch.float32).cuda()
    if gpu == 0:
        print("pos", pos.tolist(), "neg", neg.tolist(), flush=True)
    per_epoch = max(PER_EPOCH, len(rows))  # 6 Dec: a fixed 24k let nude/swimwear rows thin out as the data grew
    bs, acc = (BS, 1) if size == 224 else (BS // 2, 2)  # the larger input in half batches, two for a step
    print(name, model, "samples per epoch", per_epoch, flush=True)
    sampler = torch.utils.data.WeightedRandomSampler(w, per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(TrainDS(rows, size), batch_size=bs, sampler=sampler, num_workers=4, drop_last=True)
    net = Net(model, size).cuda()
    if opt.get("start"):
        net.load_state_dict(soup(opt["start"]))
        report(evaluate(net, test, size), test, 0, name)
    print(name, "share of the new pictures in the views:", round(float(w[[bool(r.get("new")) for r in rows]].sum() / w.sum()), 3), flush=True)
    adam = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": lr},
                              {"params": net.head.parameters(), "lr": head_lr}], weight_decay=0.05)
    steps = epochs * (per_epoch // bs // acc)
    sched = torch.optim.lr_scheduler.OneCycleLR(adam, max_lr=[lr, head_lr], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        for k, (x, y) in enumerate(dl):
            if k >= per_epoch // bs // acc * acc:
                break
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            mask = (y >= 0).float()
            with torch.autocast("cuda", torch.float16):
                z = net(x).float()
            loss = (bce(z, y.clamp(min=0)) * mask).sum() / mask.sum().clamp(min=1)
            scaler.scale(loss / acc).backward()
            if (k + 1) % acc == 0:
                scaler.step(adam)
                scaler.update()
                adam.zero_grad()
                sched.step()
            if ep == 1 and k in (50, 500):
                print(f"{name}: {(k + 1) * bs / (time.time() - t0):.0f} pictures a second, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        p = evaluate(net, test, size)
        report(p, test, ep, name)
        json.dump({r["path"]: {"whole": p[i, 0].round(4).tolist(), "tiles": p[i, 1:].round(4).tolist()}
                   for i, r in enumerate(test)}, open(f"{OUT}/{name}/ft_scores_e{ep}.json", "w"))
        print(f"{name} epoch {ep} done {time.time() - t0:.0f}s loss {loss.item():.3f}", flush=True)
        if ep == 1 and (time.time() - t0) * epochs > TRAIN_LIMIT_MIN[size] * 60:
            print(f"{name}: too slow, {epochs} epochs would take more than {TRAIN_LIMIT_MIN[size]} min: left out", flush=True)
            return
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, f"{OUT}/{name}/ft_last.pt")
    print(f"{name} saved at {(time.time() - T0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
