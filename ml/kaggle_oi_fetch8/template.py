"""Kaggle CPU job (free, ~3 h a part; p*/run.py are written by make_parts.py, do not edit them): drawings, statues, dolls, toys and pictures of pictures out of Open Images (25 Dec 2026).

The user's reports of needless covers hold cartoon horses, a planet, a taxi app's cartoon, icons; the training has a few hundred drawings. Open Images marks such things by hand: boxes of a person with
IsDepiction = 1 (a drawing, a statue, a doll, a photo of a photo) and labels such as Cartoon or Sculpture.
  1. every hosted photo with such a box or label that no earlier fetch took, without any child label
  2. the phone model scores all of them, with the last layer of f30b (in the app) and of f30g (fitted on our own labels): the suspicious ones are kept, and a fifth of the others
  3. child gate (zero-shot SigLIP) on what is kept: p_child >= .1 is thrown away unviewed and never leaves this kernel
  4. the merged teacher (ft8, ft10, ft12) scores the suspicious ones; what it would cover or is unsure about goes to a labeler (gate at .05)
Output, in the format of ml/kaggle_long_pack and ml/kaggle_hard_people: oi9p<part>_0.bin + rows_oi9p<part>.json (a pack for the trainings), oi9p<part>_meta.jsonl (every id that was handled),
oi9p<part>_sigs.npz (hashes for the leak check against the test, on the PC), hard_rows.json + hard_look.tar (ml/build_hard.py).
"""
import base64
import csv
import glob
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

CODE, LAST = __CODE__, __LAST__
PART, NPARTS = __PART__
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
BASE = "https://storage.googleapis.com/openimages/v7/"
BOXES = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
HOSTED = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
ROOT, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
ANNOT, TMP = os.environ.get("HP_ANNOT", ""), os.environ.get("HP_TMP", "/tmp")  # a test on the PC: small annotation files instead of the downloads
MAX_MIN = 330
WANT = dict(depicted=50000, drawn=50000, figures=25000)  # all parts together, filled in this order
LOOK, COLD, OTHERS = 800, 50, 0.2
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager", "child model", "play", "playground", "school", "kindergarten", "birth", "childbirth", "pregnancy",
         "family", "son", "daughter", "sibling"}
PERSON = {"person", "woman", "man", "human body", "human face", "human head"}
DRAWN = {"cartoon", "animated cartoon", "animation", "anime", "manga", "illustration", "drawing", "sketch", "line art", "comics", "comic book", "fictional character", "fiction", "superhero", "cg artwork",
         "clip art", "graphics", "graphic design", "poster", "album cover", "book cover", "movie", "pc game", "video game software", "adventure game", "strategy video game", "screenshot", "mythology",
         "legendary creature", "angel", "mermaid", "fairy", "dragon", "visual arts", "modern art", "painting", "watercolor paint", "acrylic paint", "mural", "street art", "graffiti", "caricature",
         "mascot", "stained glass", "tapestry", "tattoo", "icon", "logo", "costume design", "fashion illustration", "psychedelic art", "folk art", "figure drawing", "portrait painting", "collage"}
FIGURES = {"doll", "barbie", "toy", "action figure", "figurine", "stuffed toy", "teddy bear", "mannequin", "puppet", "sculpture", "statue", "stone carving", "carving", "bronze sculpture",
           "classical sculpture", "relief", "wax museum", "mask", "bust", "gargoyle", "garden gnome", "scarecrow", "robot", "lego"}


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

torch.set_num_threads(os.cpu_count())
W, C, R, M, N, G = range(6)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{os.path.basename(name)}", recursive=True) if f.replace("\\", "/").endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def lines(url):
    if ANNOT:
        with open(f"{ANNOT}/{os.path.basename(url)}", encoding="utf-8") as f:
            next(f)
            yield from f
        return
    for _ in range(4):  # read once from start to end; a broken connection starts it again
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                f = io.TextIOWrapper(r, encoding="utf-8")
                next(f)
                yield from f
            return
        except (OSError, urllib.error.URLError) as e:
            say("reading again:", type(e).__name__)
            time.sleep(10)
    raise SystemExit(f"cannot read {url}")


class Gate:
    """Zero-shot SigLIP, child / adult / no people, as in every other fetch."""

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        name = "google/siglip-base-patch16-224"
        self.model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
        self.feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output
        prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
        with torch.inference_mode():
            t = self.feats(self.model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        self.t, self.scale = t / t.norm(dim=-1, keepdim=True), float(self.model.logit_scale.exp())

    def __call__(self, blobs):
        out = []
        with torch.inference_mode():
            for k in range(0, len(blobs), 32):
                x = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)) for b in blobs[k:k + 32]])
                e = self.feats(self.model.get_image_features(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5))
                out.append(torch.softmax(e / e.norm(dim=-1, keepdim=True) @ self.t.T * self.scale, -1)[:, [0, 2]].numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


# 1. which photos
gate = Gate()  # first: without it there is nothing to download
for _ in range(5):
    try:
        if not os.path.exists(f"{TMP}/desc.csv"):
            open(f"{TMP}/desc.csv", "wb").write(urllib.request.urlopen(BASE + "oidv7-class-descriptions.csv", timeout=60).read())
        break
    except (OSError, urllib.error.URLError) as e:
        say("reading again:", type(e).__name__)
        time.sleep(10)
desc = {mid: name.lower() for mid, name in csv.reader(open(f"{TMP}/desc.csv", encoding="utf-8"))}
mids = lambda names: {m for m, n in desc.items() if n in names}  # noqa: E731
m_child, m_person, m_drawn, m_fig = mids(CHILD), mids(PERSON), mids(DRAWN), mids(FIGURES)
say("labels: child", len(m_child), "drawn", len(m_drawn), "figures", len(m_fig), "| not in Open Images:", sorted(x for x in DRAWN | FIGURES if x not in set(desc.values())))
hosted = {line.split(",", 1)[0] for line in lines(HOSTED)}
bad, S = set(), dict(depicted=set(), drawn=set(), figures=set())
for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if conf == "1" and iid in hosted:
        if mid in m_child:
            bad.add(iid)
        elif mid in m_drawn:
            S["drawn"].add(iid)
        elif mid in m_fig:
            S["figures"].add(iid)
say("hosted", len(hosted), "| labels by people:", {k: len(v) for k, v in S.items()}, "child", len(bad))
for line in lines(BOXES):
    v = line.rstrip("\n").split(",")
    if v[2] in m_child:
        bad.add(v[0])
    elif v[2] in m_person and v[11] == "1":
        S["depicted"].add(v[0])
    elif v[2] in m_fig:
        S["figures"].add(v[0])
say("with the boxes:", {k: len(v) for k, v in S.items()}, "child", len(bad))
for line in lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if iid not in hosted:
        continue
    if mid in m_child and float(conf) >= 0.3:
        bad.add(iid)
    elif mid in m_drawn and float(conf) >= 0.6:
        S["drawn"].add(iid)
    elif mid in m_fig and float(conf) >= 0.7:
        S["figures"].add(iid)
seen = {json.loads(q)["id"] for p in glob.glob(f"{ROOT}/**/oi*_meta.jsonl", recursive=True) for q in open(p)}
say("with the machine labels:", {k: len(v) for k, v in S.items()}, "child", len(bad), "| fetched before", len(seen))
if len(seen) < 750000 and not ANNOT:
    raise SystemExit("the lists of the earlier fetches are missing")
rng, pick, taken = random.Random(8), [], set()
for g, n in WANT.items():
    cand = sorted(i for i in S[g] if i in hosted and i not in bad and i not in seen and i not in taken)  # sorted: every part must draw the same list
    got = rng.sample(cand, min(n, len(cand)))
    taken.update(got)
    pick += [(i, g) for i in got]
    say(f"{g}: {len(cand)} photos, {len(got)} picked")
rng.shuffle(pick)
pick = pick[PART::NPARTS]
say(f"part {PART} of {NPARTS}: {len(pick)} photos, first {pick[0]}")

# 2-3. download, phone model, child gate
errors = Counter()


def dl(item):
    iid, g = item
    err = ""
    for attempt in range(4):
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(URL.format(iid), timeout=30).read()))
            im.draft("RGB", (896, 896))
            im = im.convert("RGB")
            im.thumbnail((448, 448))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=88)
            return iid, g, b.getvalue()
        except urllib.error.HTTPError as e:
            err = f"http{e.code}"
            if e.code == 404:
                break
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
        time.sleep(2 ** attempt + random.random())
    errors[err] += 1
    return iid, g, None


net = ts.load_net(one("f30b.pt")).eval().to(memory_format=torch.channels_last)
last = np.load(io.BytesIO(base64.b85decode(LAST)))
w, b0 = torch.tensor(last["w"]), torch.tensor(last["b"])
limit = np.array([.3, .3, .15, 9, .02, .05])  # woman alone is no reason: divided by 3 below
limit[W] = 9
pool, few = ThreadPoolExecutor(48), ThreadPoolExecutor(8)
name = f"oi9p{PART}"
rows, sigs, phone, dropped, kept, off = [], [], {}, Counter(), Counter(), 0
STEP = 2000 if not ANNOT else 40
chunks = [pick[k:k + STEP] for k in range(0, len(pick), STEP)]
ahead = ThreadPoolExecutor(1)
load = lambda c: [x for x in pool.map(dl, c) if x[2] is not None]  # noqa: E731
job = ahead.submit(load, chunks[0])
with open(f"{OUT}/{name}_0.bin", "wb") as big, open(f"{OUT}/{name}_meta.jsonl", "w") as meta, torch.inference_mode():
    for k in range(len(chunks)):
        got = job.result()
        if k + 1 < len(chunks):
            job = ahead.submit(load, chunks[k + 1])
        keep = []
        for q in range(0, len(got), 64):
            part = got[q:q + 64]
            x = torch.stack(list(few.map(lambda t: ts.to_u8(ts.letterbox(Image.open(io.BytesIO(t[2])).convert("RGB"))), part)))
            z, h = net((x.float() / 255).to(memory_format=torch.channels_last), logits=True, return_feat=True)
            both = torch.sigmoid(torch.stack([z[:, :6], net.head[1](net.head[0](h)) @ w.T + b0])).numpy()  # f30b, f30g
            for (iid, g, data), s in zip(part, both.transpose(1, 0, 2)):
                meta.write(json.dumps(dict(id=iid, group=g)) + "\n")
                hot = bool((s / limit).max() >= 1)
                kept["suspicious" if hot else "others"] += 1
                if hot or int(iid[-4:], 16) / 65536 < OTHERS:
                    keep.append((iid, g, data, hot, s))
        for (iid, g, data, hot, s), (pc, pn) in zip(keep, gate([t[2] for t in keep])):
            if not pc < 0.1:
                dropped[g] += 1
                continue
            big.write(data)
            rows.append(dict(path=f"/kaggle/tmp/oi/{iid}.jpg", src="oi_drawn_" + g, trusted=False, p_child=round(float(pc), 4), p_none=round(float(pn), 4), img=[f"{name}_0.bin", off, len(data)]))
            off += len(data)
            sigs.append(signature(Image.open(io.BytesIO(data)).convert("RGB")))
            if hot:
                phone[iid] = dict(f30b=[round(float(v), 4) for v in s[0]], f30g=[round(float(v), 4) for v in s[1]])
        say("asked", min((k + 1) * STEP, len(pick)), "of", len(pick), "| suspicious, others:", kept["suspicious"], kept["others"], "| kept", len(rows), "child gate", sum(dropped.values()), "errors", dict(errors))
        if (time.time() - T0) / 60 > MAX_MIN * .72:
            say("time limit")
            break
json.dump(rows, open(f"{OUT}/rows_{name}.json", "w"))
np.savez_compressed(f"{OUT}/{name}_sigs.npz", h64=np.stack([s[0] for s in sigs]), h256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]).astype(np.uint8), paths=np.array([r["path"] for r in rows]))
say(f"{len(rows)} photos kept, {off / 1e9:.2f} GB; child gate {dict(dropped)}")
del gate

# 4. the teacher on the suspicious ones
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
names = os.environ.get("HP_TEACHERS", "ft8,ft10,ft12").split(",")
files = [next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))) for n in names]
if len(files) > 1:
    sds = [torch.load(f, map_location="cpu") for f in files]
    sds = [sd.get("model", sd) for sd in sds]
    torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
    del sds
    files = [f"{TMP}/merged.pt"]
teacher = ts.load_teacher(files[0])
data = open(f"{OUT}/{name}_0.bin", "rb").read()
by = {os.path.basename(r["path"])[:-4]: r for r in rows}
blob = lambda i: data[by[i]["img"][1]:by[i]["img"][1] + by[i]["img"][2]]  # noqa: E731
ids = sorted(phone)
random.Random(9).shuffle(ids)
out, t1 = [], time.time()
with torch.inference_mode():
    for k in range(0, len(ids), 32):
        if (time.time() - T0) / 60 > MAX_MIN * .97:
            say("time limit at", k, "of", len(ids))
            break
        x = torch.stack(list(few.map(lambda i: ts.to_u8(Image.open(io.BytesIO(blob(i))).convert("RGB").resize((224, 224), Image.BICUBIC)), ids[k:k + 32])))
        z = torch.sigmoid(teacher((x.float() / 255 - 0.5) / 0.5).float()).numpy()
        for i, t in zip(ids[k:k + 32], z):
            r = by[i]
            out.append(dict(id=i, group="drawn", kind=r["src"][9:], path=r["path"], img=r["img"], cut=None, tall=[0, 0, 0], people=0, crowd=False, p_child=r["p_child"], p_none=r["p_none"], **phone[i],
                            teacher=[round(float(v), 4) for v in t]))
        if k // 32 % 40 == 5:
            say(k + 32, "of", len(ids), f"{(k + 32) / (time.time() - t1):.1f} a second")
over = lambda s: (s[W] >= .4 and s[G] >= .32) or s[N] >= .07  # noqa: E731
hot = [r for r in out if r["teacher"][G] >= .15 or r["teacher"][N] >= .03 or (r["teacher"][W] >= .3 and (r["teacher"][R] >= .3 or r["teacher"][C] >= .5))]
cold = [r for r in out if r not in hot]
say(f"teacher: {len(out)} suspicious photos, it covers {sum(over(r['teacher']) for r in out)} at level 2 and would look twice at {len(hot)}; f30b covers {sum(over(r['f30b']) for r in out)}, "
    f"of them the teacher not {sum(over(r['f30b']) and not over(r['teacher']) for r in out)}")
rng = random.Random(10)
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for q, n, k in ((hot, LOOK, "hot"), (cold, COLD, "sample")):
        q = [r for r in q if r["p_child"] < .05]
        pick = rng.sample(q, min(len(q), n))
        say(f"{k}: {len(q)} that may be shown, {len(pick)} in hard_look.tar", dict(Counter(r["kind"] for r in pick)))
        for r in pick:
            r["look"] = k
            ti = tarfile.TarInfo(f"{r['id']}.jpg")
            ti.size = r["img"][2]
            tf.addfile(ti, io.BytesIO(blob(r["id"])))
json.dump(out, open(f"{OUT}/hard_rows.json", "w"))
say("done")
