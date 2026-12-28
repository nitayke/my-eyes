"""Free Kaggle CPU jobs (p0-p4, written by make.py from this file, do not edit them): more pictures of dressed people for the student's training, above all those whose clothes are a close call (28 Dec 2026).

Why these: at equal difficulty the phone model is as far from its teachers on web pictures as on phone regions (ml/held_errors.py, ml/phone_errors.py), so the gap is the borderline clothing itself, and any new woman of that kind teaches it.
All sets hold the pictures themselves, on one host (Hugging Face). No labels and no teachers here: they answer online in the training, and once before it on the rented machine.
  1. download file by file, small copies (long side 640)
  2. the phone model picks: a woman and a level-3 answer between .05 and .95 = always; surer ones 30%; everything else 8%
  3. child gate (zero-shot SigLIP) on every picked picture: p_child >= .1, or somebody exposed who may be a teenager, is thrown away unviewed and never leaves the job
Output, in the format of ml/kaggle_long_pack: women<K>_*.bin + rows_women<K>.json, womenheld<K>_0.bin + rows (never to be trained on), women_scores.npz (the phone model, the gate), women_sigs.npz (leak check on the PC), look.tar (a sample to look at).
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
PART, PLAN, LIMIT, MAX_MIN = __PLAN__  # number of the job, [(group, dataset, column, first file, how many of its files)], pictures in all (0 = no limit), minutes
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


def files_of(group, name, column, first, n):
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/datasets/{name}", headers=UA), timeout=60))
    f = sorted(v["rfilename"] for v in d["siblings"] if v["rfilename"].endswith(".parquet"))
    if first:
        random.Random(5).shuffle(f)
    return [(group, f"https://huggingface.co/datasets/{name}/resolve/main/{v}", column) for v in f[max(first, 0):][:n or None]]


class Pictures(torch.utils.data.IterableDataset):
    """Every worker takes its own files; the next one comes in while the pictures of this one are made small."""

    def __init__(self, files):
        self.files = files

    def fetch(self, k):
        f = f"{TMP}/dl_{k}{os.path.splitext(self.files[k][1])[1]}"
        for _ in range(4):
            if subprocess.run(["curl", "-sfL", "--retry", "4", "--speed-time", "60", "--speed-limit", "200000", "-o", f, self.files[k][1]]).returncode == 0:
                return f
            time.sleep(10)
        return None

    def blobs(self, f, column):
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=[column]):
            for v in b.column(0).to_pylist():
                v = v[0] if isinstance(v, list) and v else v
                if isinstance(v, dict) and v.get("bytes"):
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
                        yield self.files[k][0], f"{k}_{i}", o.getvalue(), ts.to_u8(ts.letterbox(im)), ts.to_u8(im.resize((224, 224), Image.BICUBIC)), signature(im)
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
    torch.set_num_threads(4)
    net = ts.load_net(one("f34m_raw.pt")).eval().to(memory_format=torch.channels_last)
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

    A, B = f"women{PART}", f"womenheld{PART}"
    rng, tally, seen, rows, keep, look, n = random.Random(3 + PART), defaultdict(Counter), set(), {A: [], B: []}, defaultdict(list), [], 0
    at = {k: [0, 0, open(f"{OUT}/{k}_0.bin", "wb")] for k in rows}  # number of the file, place in it, the file
    dl = torch.utils.data.DataLoader(Pictures(files), batch_size=64, num_workers=int(os.environ.get("WORKERS", "3")), collate_fn=together, prefetch_factor=4 if os.environ.get("WORKERS") != "0" else None)
    for step, (gs, ids, data, xs, xt, sigs) in enumerate(dl):
        with torch.inference_mode():
            S = torch.sigmoid(net((xs.float() / 255).to(memory_format=torch.channels_last), logits=True).float()).numpy()
        pick = []
        for i, g in enumerate(gs):
            tally[g]["pictures"] += 1
            v, key = max(S[i, C], S[i, R]), sigs[i][1].tobytes()
            p = .08 if S[i, W] < .3 or v < .05 else .3 if v > .95 else 1
            if rng.random() >= p:
                continue
            if key in seen:
                tally[g]["again"] += 1
                continue
            seen.add(key)
            pick.append(i)
        if pick:
            P = gate(xt[pick])
        for q, i in enumerate(pick):
            g = gs[i]
            if not P[q, 0] < .1 or P[q, 2] >= .5 and max(S[i, G], S[i, N]) >= .02:  # .02, not .05 as in kaggle_social: there the teachers looked for exposed ones too
                tally[g]["child gate" if not P[q, 0] < .1 else "maybe a teenager"] += 1
                continue
            part = B if rng.random() < .012 else A
            f = at[part]
            if f[1] > 1.6e9:
                f[2].close()
                f[:] = [f[0] + 1, 0, open(f"{OUT}/{part}_{f[0] + 1}.bin", "wb")]
            f[2].write(data[i])
            rows[part].append(dict(path=f"/kaggle/tmp/women/{g}_{ids[i]}.jpg", src=f"women_{g}", trusted=False, p_child=round(float(P[q, 0]), 4), p_none=round(float(P[q, 1]), 4), sample_w=2.0, img=[f"{part}_{f[0]}.bin", f[1], len(data[i])]))
            f[1] += len(data[i])
            for k, v in (("own", S[i]), ("gate", P[q]), ("group", g), ("path", rows[part][-1]["path"]), ("held", part == B), ("h64", sigs[i][0]), ("h256", sigs[i][1]), ("col", sigs[i][2])):
                keep[k].append(v)
            tally[g]["kept"] += 1
            tally[g]["close call"] += int(S[i, W] >= .3 and .05 <= max(S[i, C], S[i, R]) <= .95)
            if P[q, 0] < .03 and P[q, 2] < .4 and max(S[i, G], S[i, N]) < .3 and rng.random() < .01 and len(look) < 150:  # only such ones may anybody look at
                look.append((g, ids[i], data[i]))
        n += len(gs)
        if step % 100 == 5:
            say(n, "pictures,", len(keep["own"]), "kept,", f"{n / (time.time() - T0):.1f} a second,", {k: f"{v[0] * 1.6 + v[1] / 1e9:.2f} GB" for k, v in at.items()})
        if LIMIT and n >= LIMIT or (time.time() - T0) / 60 > MAX_MIN or at[A][0] * 1.6 + at[A][1] / 1e9 > 16.5:
            say("enough")
            break
    for k in rows:
        at[k][2].close()
        json.dump(rows[k], open(f"{OUT}/rows_{k}.json", "w"))
    K = {k: np.array(v) for k, v in keep.items()}
    np.savez_compressed(f"{OUT}/women_sigs.npz", h64=K["h64"], h256=K["h256"], col=K["col"].astype(np.uint8), paths=K["path"])
    np.savez_compressed(f"{OUT}/women_scores.npz", own=K["own"].astype("float32"), gate=K["gate"].astype("float32"), group=K["group"], paths=K["path"], held=K["held"])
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
