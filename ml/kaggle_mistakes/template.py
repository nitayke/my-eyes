"""Free Kaggle CPU jobs (written by make.py from this file, do not edit them): only the phone model's own mistakes, out of very many public pictures (1 Jan 2027).

Why: f38 saw 21,000 new pictures of food, things and art, but only some 4,000 that f37n covers, and 45 of them were food; the reported wrong covers stayed (ml/RESULTS.md, "f38").
  1. the phone model (f37n) looks at every picture as the app does (both views near a bar) and keeps what it covers or nearly covers
  2. child gate (zero-shot SigLIP): p_child >= .1, or somebody exposed who may be a teenager, is thrown away unviewed and never leaves the job
  3. the three teachers of guide v9, with the v10 answer of `strong`: only what they clearly do not cover (nudity < .05 and strong < .1) is a mistake and is written
Output as of ml/kaggle_things, named mis<K>; mis_scores.npz holds both views of the phone model, the teachers' mix and `covers` (the app's rule at balanced level 2).
"""
import base64
import glob
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import zipfile
import zlib
from collections import Counter, defaultdict

CODE = __CODE__
PART, PLAN, LIMIT, MAX_MIN, NETS = __PLAN__  # number of the job, [(group, folder of the attached collection, first picture, how many pictures or 0 = all)], pictures in all (0 = no limit), minutes, {file: bar of `strong`}: the first one is the app's model, the others are candidates that are measured on the same new pictures
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
ROOT, OUT, TMP = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working"), os.environ.get("HP_TMP", "/tmp")


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


for mod in ("timm", "transformers"):
    if subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod])
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall(f"{TMP}/app")
sys.path.insert(0, f"{TMP}/app")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000
W, C, R, M, N, G = range(6)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{os.path.basename(name)}", recursive=True) if f.replace("\\", "/").endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a, b = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16), np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


def files_of(group, folder, first, n):
    """Only inside that collection: a walk over all of them takes an hour."""
    if folder.startswith("rows:"):  # pictures of our own packs, trained on already: only their names and scores are written (to be drawn more often)
        r = one(f"rows_{folder[5:]}.json")
        x = [v for v in json.load(open(r)) if v.get("img")]
        random.Random(5).shuffle(x)
        say(group, r, len(x), "rows")
        return [(group, (f"{os.path.dirname(r)}/{v['img'][0]}", v["img"][1], v["img"][2], v["path"])) for v in x[first:][:n or None]]
    tops = [d for d in glob.glob(f"{ROOT}/{folder}") + glob.glob(f"{ROOT}/datasets/*/{folder}") + glob.glob(f"{ROOT}/*/{folder}") if os.path.isdir(d)][:1]
    f = sorted(os.path.join(d, v) for t in tops for d, _, fs in os.walk(t) for v in fs if v.lower().endswith((".jpg", ".jpeg", ".png")))
    say(group, tops, len(f), "files")
    random.Random(5).shuffle(f)
    return [(group, v) for v in f[first:][:n or None]]


def part_of(im, k):
    """A part of the picture as the app often sees one (a cut thumbnail, half a picture at the edge of a feed): 45-85% of each side, always the same one for picture k."""
    r = random.Random(k)
    w, h = im.size
    a, b = int(w * r.uniform(.45, .85)), int(h * r.uniform(.45, .85))
    x, y = r.randint(0, w - a), r.randint(0, h - b)
    return im.crop((x, y, x + a, y + b))


def small(f, n):
    if isinstance(f, tuple):
        with open(f[0], "rb") as h:
            h.seek(f[1])
            f = io.BytesIO(h.read(f[2]))
    im = Image.open(f)
    im.draft("RGB", (n, n))
    im = im.convert("RGBA").convert("RGB") if im.mode in ("P", "LA", "PA") else im.convert("RGB")
    im.thumbnail((n, n))
    return im


class Pictures(torch.utils.data.IterableDataset):
    """Every worker takes its own files."""

    def __init__(self, files):
        self.files = files

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        for k in list(range(len(self.files)))[info.id::info.num_workers] if info else range(len(self.files)):
            try:
                im = small(self.files[k][1], 340 if not self.files[k][2] else 500)
                if self.files[k][2]:
                    im = part_of(im, k)
                if min(im.size) >= 110 or max(im.size) >= 200:
                    yield k, ts.to_u8(ts.letterbox(im))
            except Exception:  # noqa: BLE001
                continue


def main():
    files = [f + (c,) for p in PLAN for f in files_of(*p) for c in (False, True)]  # the whole picture and a part of it
    random.Random(1).shuffle(files)
    say(len(files), "files", dict(Counter(v[0] for v in files)))
    torch.set_num_threads(4)
    phones = [(ts.load_net(one(f)).eval().to(memory_format=torch.channels_last), bar) for f, bar in NETS.items()]
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip-base-patch16-224"
    clip, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    with torch.inference_mode():
        t = feats(clip.get_text_features(**proc(text=["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people.", "This is a photo of a teenager."], padding="max_length", max_length=64, return_tensors="pt")))
    t, scale = t / t.norm(dim=-1, keepdim=True), float(clip.logit_scale.exp())
    say("models are ready")

    @torch.inference_mode()
    def gate(xt):
        e = feats(clip.get_image_features(pixel_values=(xt.float() / 255 - .5) / .5)).float()
        g = e / e.norm(dim=-1, keepdim=True) @ t.T * scale
        return torch.cat([torch.softmax(g[:, :3], -1)[:, [0, 2]], torch.softmax(g, -1)[:, 3:]], 1).numpy()

    sg = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    q = np.load(one("teacher_heads_v10.npz"))
    mix = {"ft19x6_lp1v9_raw": .4, "ft20": .3, "lp2v9": .3}
    nets = {n: ts.load_teacher(one(f"teacher_{n}.pt")).float().eval() for n in mix}
    say("teachers are ready")

    @torch.inference_mode()
    def teachers(ims):
        z, ask = 0, dict(belly=0, thigh=0)
        for n, w in mix.items():
            x = torch.stack([ts.to_u8(im.resize((nets[n].size,) * 2, Image.BICUBIC)) for im in ims])
            h = nets[n].enc(pixel_values=(x.float() / 255 - .5) / .5).pooler_output
            z = z + w * nets[n].head(h).numpy().clip(-7.6, 7.6)
            u = (h / h.norm(dim=1, keepdim=True)).numpy() * float(q["scale"])
            for k in ask:
                ask[k] = ask[k] + (u @ q[f"{k}_{n}_w"] + q[f"{k}_{n}_b"]) / len(mix)
        g = np.max([z[:, 6], z[:, 7]] + [q[f"{k}_cal"][0] * v + q[f"{k}_cal"][1] for k, v in ask.items()], 0)
        return np.stack([sg(z[:, W]), sg(z[:, R]), sg(z[:, N]), sg(g)], 1)

    @torch.inference_mode()
    def phone(ims):
        x = (torch.stack([ts.to_u8(ts.letterbox(im)) for im in ims]).float() / 255).to(memory_format=torch.channels_last)
        return np.stack([sg(net(x, logits=True).float().numpy()) for net, _ in phones], 1)  # picture, model, answer

    def inner(im):
        w, h = im.size
        dx, dy = int(w * .12), int(h * .12)
        return im.crop((dx, dy, w - dx, h - dy))

    A, B = f"mis{PART}", f"misheld{PART}"
    every, rng, tally, seen, rows, keep, look, n = defaultdict(list), random.Random(3 + PART), defaultdict(Counter), set(), {A: [], B: []}, defaultdict(list), [], 0
    at = {k: [0, open(f"{OUT}/{k}_0.bin", "wb")] for k in rows}

    def judge(todo):
        """One lot of pictures that the phone model covers or nearly covers."""
        got = []
        for k in todo:
            try:
                o = io.BytesIO()
                whole = small(files[k][1], 640)
                (part_of(whole, k) if files[k][2] else whole).save(o, "JPEG", quality=86)
                im = Image.open(io.BytesIO(o.getvalue())).convert("RGB")
                s = signature(im)
            except Exception:  # noqa: BLE001
                continue
            if s[1].tobytes() in seen:
                tally[files[k][0]]["again"] += 1
                continue
            seen.add(s[1].tobytes())
            got.append((files[k][0], k, o.getvalue(), im, s, whole))
        if not got:
            return
        P, Q = (gate(torch.stack([ts.to_u8(v[j].resize((224, 224), Image.BICUBIC)) for v in got])) for j in (3, 5))  # a part may hide that it is a child: the whole picture decides too
        P = np.stack([np.maximum(P[:, 0], Q[:, 0]), np.minimum(P[:, 1], Q[:, 1]), np.maximum(P[:, 2], Q[:, 2])], 1)
        S1, S2 = phone([v[3] for v in got]), phone([inner(v[3]) for v in got])
        ok = []
        for i, v in enumerate(got):
            s = np.maximum(S1[i], S2[i]).max(0)
            if not P[i, 0] < .1 or P[i, 2] >= .5 and max(s[G], s[N]) >= .02 and P[i, 1] < .9:  # a thing (surely no people) is no teenager
                tally[v[0]]["child gate"] += 1
            else:
                ok.append(i)
        if not ok:
            return
        T = teachers([got[i][3] for i in ok])
        for i, t in zip(ok, T):
            g, k, data, im, sig, _ = got[i]
            m = sg((lg(S1[i]) + lg(S2[i])) / 2)
            each = [bool(v[N] >= .1824 or v[W] >= .3 and v[G] >= bar) for v, (_, bar) in zip(m, phones)]
            covers = any(each)
            clear = t[2] < .05 and t[3] < .1
            for j, v in enumerate(each):
                tally[g][f"model {j} covers"] += int(v)
                tally[g][f"model {j} mistakes"] += int(v and clear)
                tally[g][f"model {j} covers what the teachers cover"] += int(v and (t[2] >= .15 or t[3] >= .265 and t[0] >= .4))
            tally[g]["covered"] += int(covers)
            tally[g]["covered, a part"] += int(covers and files[k][2])
            every["one"].append(S1[i])
            every["two"].append(S2[i])
            every["teachers"].append(t)
            every["group"].append(g)
            if not clear:
                continue
            tally[g]["mistakes"] += int(covers)
            tally[g]["near mistakes"] += int(not covers)
            if covers:
                tally[g]["mistakes, a part"] += int(files[k][2])
                tally[g]["for nudity" if m[:, N].max() >= .1824 else "for strong"] += 1
            old = isinstance(files[k][1], tuple)
            own = files[k][1][3] if old and not files[k][2] else None
            part = B if not old and zlib.crc32(str(files[k][1]).encode()) % 20 == 0 else A
            f = at[part]
            if own is None:
                f[1].write(data)
            rows[part].append(dict(path=own or f"/kaggle/tmp/mistakes/{g}_{PART}_{k}.jpg", src=f"mis_{g}", trusted=False, p_child=round(float(P[i, 0]), 4), p_none=round(float(P[i, 1]), 4), sample_w=2.0, img=[f"{part}_0.bin", f[0], len(data)]))
            f[0] += len(data)
            for a, b in (("one", S1[i]), ("two", S2[i]), ("teachers", t), ("covers", covers), ("each", each), ("gate", P[i]), ("group", g), ("path", rows[part][-1]["path"]), ("held", part == B), ("h64", sig[0]), ("h256", sig[1]), ("col", sig[2])):
                keep[a].append(b)
            if P[i, 0] < .03 and P[i, 2] < .4 and t[2] < .02 and rng.random() < .1 and len(look) < 200:
                look.append((g, k, data))

    dl = torch.utils.data.DataLoader(Pictures(files), batch_size=64, num_workers=int(os.environ.get("WORKERS", "4")), prefetch_factor=4)
    todo = []
    for step, (ks, xs) in enumerate(dl):
        with torch.inference_mode():
            x = (xs.float() / 255).to(memory_format=torch.channels_last)
            S = np.max([sg(net(x, logits=True).float().numpy()) for net, _ in phones], 0)
        for k, s in zip(ks.tolist(), S):
            tally[files[k][0]]["pictures"] += 1
            if s[N] > .09 or s[G] > .27 and s[W] > .2:
                todo.append(k)
        if len(todo) >= 16:
            judge(todo[:16])
            todo = todo[16:]
        n += len(ks)
        if step % 200 == 10:
            say(n, "pictures,", len(keep["one"]), "mistakes,", sum(keep["covers"]), "of them covered,", f"{n / (time.time() - T0):.1f} a second; waiting", len(todo))
        if LIMIT and n >= LIMIT or (time.time() - T0) / 60 > MAX_MIN:
            say("enough")
            break
    for k in range(0, len(todo), 16):
        if (time.time() - T0) / 60 < MAX_MIN + 40:
            judge(todo[k:k + 16])
    for k in rows:
        at[k][1].close()
        json.dump(rows[k], open(f"{OUT}/rows_{k}.json", "w"))
    K = {k: np.array(v) for k, v in keep.items()}
    np.savez_compressed(f"{OUT}/mis_sigs.npz", h64=K["h64"], h256=K["h256"], col=K["col"].astype(np.uint8), paths=K["path"])
    np.savez_compressed(f"{OUT}/mis_scores.npz", paths=K["path"], **{k: K[k] for k in ("one", "two", "teachers", "covers", "each", "gate", "group", "held")})
    np.savez_compressed(f"{OUT}/mis_every.npz", **{k: np.array(v) for k, v in every.items()})  # no picture: every one that a phone model (nearly) covers, to compare models at the same recall
    with tarfile.open(f"{OUT}/look.tar", "w") as tf:
        for g, i, b in look:
            ti = tarfile.TarInfo(f"{g}_{i}.jpg")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
    for k, v in sorted(tally.items()):
        say(f"{k:8s}", dict(v))
    say("done", {f: f"{os.path.getsize(f'{OUT}/{f}') / 1e6:.0f} MB" for f in sorted(os.listdir(OUT)) if os.path.isfile(f"{OUT}/{f}")})
    os._exit(0)  # the workers are in the middle of a file


if __name__ == "__main__":
    main()
