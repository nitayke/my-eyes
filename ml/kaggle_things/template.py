"""Free Kaggle CPU jobs (written by make.py from this file, do not edit them): food, things, drawn figures, art and shop pictures for the student's training (1 Jan 2027).

Why: the newest wrong covers (a spoon of chocolate, a drawing, chat pictures) are mistakes of the phone model alone: its teachers give them .00-.01. It needs other pictures of these kinds; the teachers answer online in the training.
  1. pictures of public Kaggle collections that are attached to the job, small copies (long side 640)
  2. the phone model (f37n) picks: everything that it covers or nearly covers, and a tenth of the rest
  3. child gate (zero-shot SigLIP) on every picked picture: p_child >= .1, or somebody exposed who may be a teenager, is thrown away unviewed and never leaves the job
Output as of ml/kaggle_women: things<K>_*.bin + rows_things<K>.json, thingsheld<K>_0.bin + rows (never to be trained on), things_scores.npz, things_sigs.npz (leak check).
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
from collections import Counter, defaultdict

CODE = __CODE__
PART, PLAN, LIMIT, MAX_MIN = __PLAN__  # number of the job, [(group, folder of the attached collection, how many pictures, 0 = all)], pictures in all (0 = no limit), minutes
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


def files_of(group, folder, n):
    f = sorted(os.path.join(d, v) for d, _, fs in os.walk(ROOT) if f"/{folder}" in d + "/" for v in fs if v.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(5).shuffle(f)
    return [(group, v) for v in f[:n or None]]


class Pictures(torch.utils.data.IterableDataset):
    """Every worker takes its own files."""

    def __init__(self, files):
        self.files = files

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        for k in list(range(len(self.files)))[info.id::info.num_workers] if info else range(len(self.files)):
            try:
                im = Image.open(self.files[k][1])
                im.draft("RGB", (640, 640))
                im = im.convert("RGBA").convert("RGB") if im.mode in ("P", "LA", "PA") else im.convert("RGB")
                im.thumbnail((640, 640))
                if min(im.size) < 110 or np.asarray(im.convert("L").resize((32, 32))).std() < 4:
                    continue
                o = io.BytesIO()
                im.save(o, "JPEG", quality=86)
                im = Image.open(io.BytesIO(o.getvalue())).convert("RGB")  # what the training will read
                yield self.files[k][0], f"{k}", o.getvalue(), ts.to_u8(ts.letterbox(im)), ts.to_u8(im.resize((224, 224), Image.BICUBIC)), signature(im)
            except Exception:  # noqa: BLE001
                continue


def together(b):
    g, n, data, xs, xt, sig = zip(*b)
    return g, n, data, torch.stack(xs), torch.stack(xt), sig


def main():
    files = [f for p in PLAN for f in files_of(*p)]
    random.Random(1).shuffle(files)
    say(len(files), "files", dict(Counter(v[0] for v in files)))
    torch.set_num_threads(4)
    net = ts.load_net(one("f37n.pt")).eval().to(memory_format=torch.channels_last)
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

    A, B = f"things{PART}", f"thingsheld{PART}"
    rng, tally, seen, rows, keep, look, n = random.Random(3 + PART), defaultdict(Counter), set(), {A: [], B: []}, defaultdict(list), [], 0
    at = {k: [0, 0, open(f"{OUT}/{k}_0.bin", "wb")] for k in rows}  # number of the file, place in it, the file
    dl = torch.utils.data.DataLoader(Pictures(files), batch_size=64, num_workers=int(os.environ.get("WORKERS", "3")), collate_fn=together, prefetch_factor=4 if os.environ.get("WORKERS") != "0" else None)
    for step, (gs, ids, data, xs, xt, sigs) in enumerate(dl):
        with torch.inference_mode():
            S = torch.sigmoid(net((xs.float() / 255).to(memory_format=torch.channels_last), logits=True).float()).numpy()
        pick = []
        for i, g in enumerate(gs):
            tally[g]["pictures"] += 1
            tally[g]["covered"] += int(S[i, N] > .1824 or S[i, G] > .43)
            key, hit = sigs[i][1].tobytes(), S[i, N] > .06 or S[i, G] > .2
            p = 1 if hit else .1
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
            rows[part].append(dict(path=f"/kaggle/tmp/things/{g}_{ids[i]}.jpg", src=f"things_{g}", trusted=False, p_child=round(float(P[q, 0]), 4), p_none=round(float(P[q, 1]), 4), sample_w=2.0, img=[f"{part}_{f[0]}.bin", f[1], len(data[i])]))
            f[1] += len(data[i])
            for k, v in (("own", S[i]), ("gate", P[q]), ("group", g), ("path", rows[part][-1]["path"]), ("held", part == B), ("h64", sigs[i][0]), ("h256", sigs[i][1]), ("col", sigs[i][2])):
                keep[k].append(v)
            tally[g]["kept"] += 1
            tally[g]["nearly covered"] += int(S[i, N] > .06 or S[i, G] > .2)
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
    np.savez_compressed(f"{OUT}/things_sigs.npz", h64=K["h64"], h256=K["h256"], col=K["col"].astype(np.uint8), paths=K["path"])
    np.savez_compressed(f"{OUT}/things_scores.npz", own=K["own"].astype("float32"), gate=K["gate"].astype("float32"), group=K["group"], paths=K["path"], held=K["held"])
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
