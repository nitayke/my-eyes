"""Kaggle job on two T4s (about an hour of the free GPU time; run/run.py and check/run.py are written by make.py, do not edit them): pictures of social networks for the student's training (27 Dec 2026).

The phone model knows the phone pictures of its training by heart and is far from its teachers on ones it never saw: different pictures of that kind are missing, not steps. These sets hold the pictures themselves, all on one
host (Hugging Face), so nothing is fetched from other sites. Labels are not needed, the teachers answer online.
  1. download file by file, make small copies (long side 640), hashes for the leak check against the test (on the PC, ml/leak_sigs.py)
  2. child gate (zero-shot SigLIP) on every picture: p_child >= .1, or somebody exposed who may be a teenager, is thrown away unviewed and never leaves this job
  3. the phone model and its teachers answer: where is it wrong on such pictures?
Output, in the format of ml/kaggle_long_pack: soc0_*.bin + rows_soc0.json (a pack for the trainings); socheld_0.bin + rows_socheld.json (never to be trained on, to measure with); soc_scores.npz (student, its hidden layer, teachers),
soc_sigs.npz, look.tar (pictures on which the two disagree).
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
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CODE = __CODE__
PLAN, LIMIT, MAX_MIN = __PLAN__  # [(group, dataset, how many of its files)], pictures in all (0 = no limit), minutes
TEACHERS = "ft8+ft10+ft12+ft17*3+lp1_raw=40:40,ft15=30:30,lp2=30:30"  # as in the long training of f31
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
ROOT, OUT, TMP = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working"), os.environ.get("HP_TMP", "/tmp")
UA = {"User-Agent": "Mozilla/5.0 (compatible; image-research)"}


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


for mod in ("timm", "transformers", "pyarrow"):
    if subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod])
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall(f"{TMP}/app")
sys.path.insert(0, f"{TMP}/app")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import merge_teachers as mt  # noqa: E402
import train_long as tl  # noqa: E402
import train_student as ts  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000
W, C, R, M, N, G = range(6)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{os.path.basename(name)}", recursive=True) if f.replace("\\", "/").endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def teacher(n):
    if "+" in n or n.startswith("lp"):
        return mt.build(n, lambda v: mt.public(v, one("probe_heads.pt")) if v.startswith("lp") else mt.load(teacher(v)), f"{TMP}/merged/{n.replace('*', 'x').replace('+', '_')}/ft_last.pt")
    hits = [f for f in glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True) if f.endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))]
    if len(hits) != 1:
        raise SystemExit(f"teacher {n}: {hits}")
    return hits[0]


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a, b = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16), np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


def files_of(group, name, n, some=None):
    """some = (column, the values that are taken, which part of these pictures)."""
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/datasets/{name}", headers=UA), timeout=60))
    f = sorted(s["rfilename"] for s in d["siblings"] if s["rfilename"].endswith((".arrow", ".parquet")))
    return [(group, f"https://huggingface.co/datasets/{name}/resolve/main/{v}", some) for v in (f if not n else random.Random(5).sample(f, min(n, len(f))))]


class Pictures(torch.utils.data.IterableDataset):
    """Every worker takes its own files; the next one comes in while the pictures of this one are made small."""

    def __init__(self, files, view):
        self.files, self.view = files, view

    def fetch(self, k):
        f = f"{TMP}/dl_{k}{os.path.splitext(self.files[k][1])[1]}"
        for _ in range(4):
            if subprocess.run(["curl", "-sfL", "--retry", "4", "--speed-time", "60", "--speed-limit", "200000", "-o", f, self.files[k][1]]).returncode == 0:
                return f
            time.sleep(10)
        return None

    def blobs(self, f, some):
        import pyarrow as pa
        import pyarrow.parquet as pq
        batches = pa.ipc.open_stream(pa.memory_map(f)) if f.endswith(".arrow") else pq.ParquetFile(f).iter_batches(batch_size=128, columns=["image"] + ([some[0]] if some else []))
        rng = random.Random(f)
        for b in batches:
            take = [v in some[1] and rng.random() < some[2] for v in b.column(b.schema.get_field_index(some[0])).to_pylist()] if some else [True] * b.num_rows
            if not any(take):
                continue
            for v, t in zip(b.column(b.schema.get_field_index("image")).to_pylist(), take):
                if t and v and v.get("bytes"):
                    yield v["bytes"]

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        mine = list(range(len(self.files)))[info.id::info.num_workers] if info else list(range(len(self.files)))
        with ThreadPoolExecutor(1) as ex:
            job = ex.submit(self.fetch, mine[0]) if mine else None
            for q, k in enumerate(mine):
                f = job.result()
                job = ex.submit(self.fetch, mine[q + 1]) if q + 1 < len(mine) else None
                if not f:
                    continue
                for i, b in enumerate(self.blobs(f, self.files[k][2])):
                    try:
                        im = Image.open(io.BytesIO(b))
                        im.draft("RGB", (640, 640))
                        im = im.convert("RGBA").convert("RGB") if im.mode in ("P", "LA", "PA") else im.convert("RGB")
                        im.thumbnail((640, 640))
                        if min(im.size) < 110 or np.asarray(im.convert("L").resize((32, 32))).std() < 4:
                            continue
                        o = io.BytesIO()
                        im.save(o, "JPEG", quality=86)
                        im = Image.open(io.BytesIO(o.getvalue())).convert("RGB")  # what the training will read
                        yield self.files[k][0], f"{k}_{i}", o.getvalue(), ts.to_u8(ts.letterbox(im)), ts.to_u8(im.resize((self.view, self.view), Image.BICUBIC)), signature(im)
                    except Exception:  # noqa: BLE001
                        continue
                os.remove(f)


def together(b):
    g, n, data, xs, xt, sig = zip(*b)
    return g, n, data, torch.stack(xs), torch.stack(xt), sig


def main():
    files = [f for p in PLAN for f in files_of(*p)]
    random.Random(1).shuffle(files)
    say(len(files), "files", dict(Counter(v[0] for v in files)))
    gpu, dev = torch.cuda.device_count(), torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    far, half = torch.device("cuda:1") if gpu > 1 else dev, torch.float16 if gpu else torch.float32
    names, weights = zip(*(t.split("=") for t in TEACHERS.split(",")))
    big = tl.Teachers([teacher(n) for n in names], ",".join(weights), far, False, nude_mix=.15)
    net = ts.load_net(one("f31/last_ema.pt")).eval().to(dev, memory_format=torch.channels_last)
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip-base-patch16-224"
    clip, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    with torch.inference_mode():
        t = feats(clip.get_text_features(**proc(text=["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people.", "This is a photo of a teenager."], padding="max_length", max_length=64, return_tensors="pt")))
    t, scale, clip = (t / t.norm(dim=-1, keepdim=True)).to(dev), float(clip.logit_scale.exp()), clip.to(dev, half)
    say("models are ready")

    @torch.inference_mode()
    def near(xs, xt):
        z, h = net((xs.to(dev).float() / 255).to(memory_format=torch.channels_last), logits=True, return_feat=True)
        x = torch.nn.functional.interpolate((xt.to(dev).float() / 255 - .5) / .5, (224, 224), mode="bicubic", antialias=True, align_corners=False).clamp(-1, 1)
        e = feats(clip.get_image_features(pixel_values=x.to(half))).float()
        g = e / e.norm(dim=-1, keepdim=True) @ t.T * scale
        return torch.sigmoid(z.float()).cpu().numpy(), net.head[1](net.head[0](h)).float().cpu().numpy(), torch.cat([torch.softmax(g[:, :3], -1)[:, [0, 2]], torch.softmax(g, -1)[:, 3:]], 1).cpu().numpy()

    rng, tally, seen, rows, keep, disputed = random.Random(3), defaultdict(Counter), set(), {"soc0": [], "socheld": []}, defaultdict(list), {"no": [], "yes": []}
    at = {k: [0, 0, open(f"{OUT}/{k}_0.bin", "wb")] for k in rows}  # number of the file, place in it, the file
    dl, n = torch.utils.data.DataLoader(Pictures(files, big.view), batch_size=192 if gpu else 16, num_workers=int(os.environ.get("WORKERS", "4")), collate_fn=together, prefetch_factor=3, pin_memory=bool(gpu)), 0
    with ThreadPoolExecutor(2) as ex:
        for step, (gs, ids, data, xs, xt, sigs) in enumerate(dl):
            a, b = ex.submit(near, xs, xt), ex.submit(lambda v: big(v.to(far), True)[0].float().cpu().numpy(), xt)
            (S, H, P), T = a.result(), b.result()
            for i, g in enumerate(gs):
                tally[g]["pictures"] += 1
                if not P[i, 0] < .1 or P[i, 2] >= .5 and max(T[i, G], T[i, N], S[i, G], S[i, N]) >= .05:
                    tally[g]["child gate" if not P[i, 0] < .1 else "maybe a teenager"] += 1
                    continue
                key = sigs[i][1].tobytes()
                if key in seen:
                    tally[g]["again"] += 1
                    continue
                seen.add(key)
                part = "socheld" if rng.random() < .012 else "soc0"
                f = at[part]
                if f[1] > 1.6e9:
                    f[2].close()
                    f[:] = [f[0] + 1, 0, open(f"{OUT}/{part}_{f[0] + 1}.bin", "wb")]
                f[2].write(data[i])
                rows[part].append(dict(path=f"/kaggle/tmp/social/{g}_{ids[i]}.jpg", src=f"social_{g}", trusted=False, p_child=round(float(P[i, 0]), 4), p_none=round(float(P[i, 1]), 4), sample_w=2.0, img=[f"{part}_{f[0]}.bin", f[1], len(data[i])]))
                f[1] += len(data[i])
                for k, v in (("own", S[i]), ("h", H[i].astype("float16")), ("teacher", T[i]), ("gate", P[i]), ("group", g), ("path", rows[part][-1]["path"]), ("held", part == "socheld"), ("h64", sigs[i][0]), ("h256", sigs[i][1]), ("col", sigs[i][2])):
                    keep[k].append(v)
                tally[g]["kept"] += 1
                if P[i, 0] < .03 and P[i, 2] < .4:  # only for these may anybody look
                    side = "no" if S[i, G] > .25 and T[i, G] < .15 else "yes" if S[i, G] < .15 and T[i, G] > .5 else None
                    if side and len(disputed[side]) < 400:
                        disputed[side].append((g, ids[i], data[i]))
            n += len(gs)
            if step % 60 == 5:
                say(n, "pictures,", len(keep["own"]), "kept,", f"{n / (time.time() - T0):.0f} a second,", {k: f"{v[0] * 1.6 + v[1] / 1e9:.1f} GB" for k, v in at.items()}, {k: len(v) for k, v in disputed.items()})
            if LIMIT and n >= LIMIT or (time.time() - T0) / 60 > MAX_MIN or at["soc0"][0] * 1.6 + at["soc0"][1] / 1e9 > 16.5:
                say("enough")
                break
    for k in rows:
        at[k][2].close()
        json.dump(rows[k], open(f"{OUT}/rows_{k}.json", "w"))
    K = {k: np.array(v) for k, v in keep.items()}
    np.savez_compressed(f"{OUT}/soc_sigs.npz", h64=K["h64"], h256=K["h256"], col=K["col"].astype(np.uint8), paths=K["path"])
    np.savez_compressed(f"{OUT}/soc_scores.npz", own=K["own"].astype("float32"), h=K["h"], teacher=K["teacher"].astype("float32"), gate=K["gate"].astype("float32"), group=K["group"], paths=K["path"], held=K["held"])
    with tarfile.open(f"{OUT}/look.tar", "w") as tf:
        for side, v in disputed.items():
            for g, i, b in v:
                ti = tarfile.TarInfo(f"{side}/{g}_{i}.jpg")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
    S, T, g = K["own"], K["teacher"], K["group"]
    p, q = np.clip(T[:, :6], 5e-4, 1 - 5e-4), np.clip(S[:, :6], 5e-4, 1 - 5e-4)
    d = 1000 * (p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))).mean(1)
    for k in sorted(set(g)) + [None]:
        m = g == k if k else np.ones(len(g), bool)
        say(f"{k or 'all':8s}", dict(tally[k]) if k else "", f"| {m.sum()} | distance {d[m].mean():.1f} | teachers: a woman {np.mean(T[m, W] > .5):.0%}, exposed {np.mean(T[m, G] > .5):.1%}, unsure {np.mean((T[m, G] > .1) & (T[m, G] < .5)):.1%}, "
            f"level 3 {np.mean(T[m, C] > .5):.1%} | the phone model exposed (.3), the teachers not (.15): {np.mean((S[m, G] > .3) & (T[m, G] < .15)):.2%}; the other way: {np.mean((S[m, G] < .15) & (T[m, G] > .5)):.2%}")
    say("done", {f: f"{os.path.getsize(f'{OUT}/{f}') / 1e6:.0f} MB" for f in sorted(os.listdir(OUT)) if os.path.isfile(f"{OUT}/{f}")})


if __name__ == "__main__":
    main()
