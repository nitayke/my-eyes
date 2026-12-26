"""Kaggle CPU job (free; p*/run.py are written by make_parts.py, do not edit them): pictures of web pages for the student's training, by theme (27 Dec 2026).

The phone model knows the phone regions of its training by heart and is far from its teachers on searches it never saw: different pictures are missing, not steps. Labels are not needed, the teachers answer online.
Source: COYO-700M (kakaobrain/coyo-700m, CC-BY-4.0 list of 747 million links with the text beside the picture, a face count and two safety scores; its makers left out everything that either score calls explicit).
  1. rows by theme (themes.py); a text that speaks of children is left out before anything is downloaded
  2. download (each picture once, no retries on dead links; sites that say "noai" are respected), the phone model scores all, and all suspicious ones and OTHERS of the rest go on
  3. child gate (zero-shot SigLIP): p_child >= .1, or an exposed person who may be a teenager, is thrown away unviewed and never leaves this kernel
  4. TEACH of the kept ones are scored by the merged teacher: where is the phone model wrong?
Output, in the format of ml/kaggle_long_pack: web<part>_0.bin + rows_web<part>.json (a pack for the trainings), web<part>_meta.jsonl, web<part>_sigs.npz (hashes for the leak check against the test, on the PC),
web<part>_scores.npz (student and teacher), look.tar (a few pictures of every theme for the eye).
"""
import base64
import glob
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CODE, LAST = __CODE__, __LAST__
PART, FILES, WANT, OTHERS, TEACH, LOOK, MAX_MIN = __PART__  # part, files of the list (0-127), pictures of every theme to ask for, share of the unsuspicious ones that is kept (by theme), how many the teacher scores, how many of a theme to look at, minutes
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
LIST = "https://huggingface.co/datasets/kakaobrain/coyo-700m/resolve/main/data/part-{:05d}-17da4908-939c-46e5-91d0-15f256041956-c000.snappy.parquet"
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
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import merge_teachers as mt  # noqa: E402
import themes as th  # noqa: E402
import train_student as ts  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000
torch.set_num_threads(os.cpu_count())
W, C, R, M, N, G = range(6)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{os.path.basename(name)}", recursive=True) if f.replace("\\", "/").endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def teacher(n):
    if "+" in n or n.startswith("lp"):
        return mt.build(n, lambda v: mt.public(v, one("probe_heads.pt")) if v.startswith("lp") else mt.load(teacher(v)), f"{TMP}/merged/ft_last.pt")
    hits = [f for f in glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True) if f.endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))]
    if len(hits) != 1:
        raise SystemExit(f"teacher {n}: {hits}")
    return hits[0]


class Gate:
    """Zero-shot SigLIP: child / adult / no people, as in every other fetch, and once more with a teenager among the answers."""

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        name = "google/siglip-base-patch16-224"
        self.model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
        self.feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output
        prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people.", "This is a photo of a teenager."]
        with torch.inference_mode():
            t = self.feats(self.model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        self.t, self.scale = t / t.norm(dim=-1, keepdim=True), float(self.model.logit_scale.exp())

    def __call__(self, blobs):
        """p_child, p_none (three answers), p_teen (four answers)"""
        out = []
        with torch.inference_mode():
            for k in range(0, len(blobs), 32):
                x = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)) for b in blobs[k:k + 32]])
                e = self.feats(self.model.get_image_features(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5))
                z = e / e.norm(dim=-1, keepdim=True) @ self.t.T * self.scale
                out.append(torch.cat([torch.softmax(z[:, :3], -1)[:, [0, 2]], torch.softmax(z, -1)[:, 3:]], 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


# 1. which pictures
gate = Gate()  # first: without it there is nothing to download
rng, picks, count = np.random.default_rng(1000 + PART), [], Counter()
site = lambda u: ".".join(re.sub(r"^\w+://", "", u).split("/")[0].lower().split(".")[-2:])  # noqa: E731
want = {n: WANT.get(n, WANT.get("each", 0)) for n in th.NAMES}
for q, k in enumerate(FILES):
    f = f"{TMP}/list.parquet"
    for _ in range(5):
        if subprocess.run(["curl", "-sfL", "--retry", "3", "-o", f, LIST.format(k)]).returncode == 0:
            break
        time.sleep(20)
    t = pq.read_table(f, columns=["id", "url", "text", "width", "height", "num_faces", "nsfw_score_opennsfw2", "nsfw_score_gantman"])
    low, ww, hh = pc.utf8_lower(t["text"]), t["width"].to_numpy(), t["height"].to_numpy()
    has = lambda col, r: pc.fill_null(pc.match_substring_regex(col, r), False).to_numpy()  # noqa: E731
    left = ~has(low, th.CHILD) & (np.minimum(ww, hh) >= 200) & (ww < 3 * hh) & (hh < 3 * ww)
    count["rows"] += len(ww)
    count["left after the words"] += int(left.sum())
    groups = {}
    for n, r in th.THEMES:
        m = left & has(low, r)
        groups[n], left = m, left & ~m
    tube, face = has(t["url"], th.HOSTS[0][1]), pc.fill_null(t["num_faces"], 0).to_numpy() > 0
    groups.update(youtube=left & tube, faces=left & ~tube & face, web=left & ~tube & ~face)
    for n, m in groups.items():
        idx, per, need = rng.permutation(np.flatnonzero(m)), Counter(), int(np.ceil(want[n] / len(FILES)))
        count[n] += len(idx)
        cap, got = need if n == "youtube" else max(2, need // 25), 0
        for i in idx[:need * 12].tolist():
            u = t["url"][i].as_py()
            s = site(u)
            if per[s] >= cap:
                continue
            per[s] += 1
            picks.append(dict(id=t["id"][i].as_py(), url=u, group=n, site=s, faces=int(t["num_faces"][i].as_py() or 0), nsfw=[round(float(t[c][i].as_py() or 0), 3) for c in ("nsfw_score_opennsfw2", "nsfw_score_gantman")]))
            got += 1
            if got >= need:
                break
    say(f"file {k}: rows of every theme", {n: int(m.sum()) for n, m in groups.items()})
    del t, low
    os.remove(f)
random.Random(PART).shuffle(picks)
say(len(picks), "pictures to fetch", dict(Counter(p["group"] for p in picks)), "of", len({p["site"] for p in picks}), "sites;", dict(count))

# 2-3. download, phone model, child gate
errors = Counter()


def dl(p):
    try:
        with urllib.request.urlopen(urllib.request.Request(p["url"], headers=UA), timeout=12) as r:
            tag = (r.headers.get("X-Robots-Tag") or "").lower()
            if "noai" in tag or "noimageai" in tag:
                errors["noai"] += 1
                return p, None
            data = r.read(12_000_000)
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (896, 896))
        im = im.convert("RGBA").convert("RGB") if im.mode in ("P", "LA", "PA") else im.convert("RGB")
        im.thumbnail((448, 448))
        if min(im.size) < 110 or np.asarray(im.convert("L").resize((32, 32))).std() < 4:
            errors["small or empty"] += 1
            return p, None
        b = io.BytesIO()
        im.save(b, "JPEG", quality=88)
        return p, b.getvalue()
    except Exception as e:  # noqa: BLE001
        errors[f"http{e.code}" if hasattr(e, "code") else type(e).__name__] += 1
        return p, None


net = ts.load_net(one("ema_35000.pt")).eval().to(memory_format=torch.channels_last)
last = np.load(io.BytesIO(base64.b85decode(LAST)))
w, b0 = torch.tensor(last["w"]), torch.tensor(last["b"])
limit = np.array([9, .3, .15, 9, .02, .05])  # from here on a picture is suspicious; a woman alone is no reason
pool, few, ahead, name = ThreadPoolExecutor(96), ThreadPoolExecutor(8), ThreadPoolExecutor(1), f"web{PART}"
rows, sigs, S, info, seen, tally, off = [], [], [], [], set(), defaultdict(Counter), 0
STEP = 1500
chunks = [picks[k:k + STEP] for k in range(0, len(picks), STEP)]
load = lambda c: [x for x in pool.map(dl, c) if x[1] is not None]  # noqa: E731
job = ahead.submit(load, chunks[0])
with open(f"{OUT}/{name}_0.bin", "wb") as big, open(f"{OUT}/{name}_meta.jsonl", "w") as meta, torch.inference_mode():
    for k in range(len(chunks)):
        got = job.result()
        if k + 1 < len(chunks):
            job = ahead.submit(load, chunks[k + 1])
        keep = []
        for p in chunks[k]:
            tally[p["group"]]["asked"] += 1
        for q in range(0, len(got), 64):
            part = got[q:q + 64]
            x = torch.stack(list(few.map(lambda t: ts.to_u8(ts.letterbox(Image.open(io.BytesIO(t[1])).convert("RGB"))), part)))
            z, h = net((x.float() / 255).to(memory_format=torch.channels_last), logits=True, return_feat=True)
            both = torch.sigmoid(torch.cat([z, net.head[1](net.head[0](h)) @ w.T + b0], 1)).numpy()  # the net's own 15 answers, then the six of the refitted last layer
            for (p, data), s in zip(part, both):
                tally[p["group"]]["alive"] += 1
                hot = bool((s[15:] / limit).max() >= 1)
                meta.write(json.dumps(dict(id=p["id"], group=p["group"], site=p["site"], nsfw=p["nsfw"], faces=p["faces"], hot=hot)) + "\n")
                if hot or p["id"] % 1000 / 1000 < OTHERS.get(p["group"], OTHERS["each"]):
                    keep.append((p, data, hot, s))
        for (p, data, hot, s), (pch, pn, pt) in zip(keep, gate([t[1] for t in keep])):
            if not pch < 0.1 or (pt >= .5 and (s[15 + G] >= .1 or s[15 + N] >= .03)):
                tally[p["group"]]["child gate" if not pch < 0.1 else "maybe a teenager"] += 1
                continue
            sig = signature(Image.open(io.BytesIO(data)).convert("RGB"))
            if sig[1].tobytes() in seen:
                tally[p["group"]]["again"] += 1
                continue
            seen.add(sig[1].tobytes())
            big.write(data)
            rows.append(dict(path=f"/kaggle/tmp/web/{p['id']}.jpg", src="web_" + p["group"], trusted=False, p_child=round(float(pch), 4), p_none=round(float(pn), 4), img=[f"{name}_0.bin", off, len(data)]))
            off += len(data)
            sigs.append(sig)
            S.append(s)
            info.append((p["nsfw"][0], p["nsfw"][1], p["faces"], float(pch), float(pt), hot))
            tally[p["group"]]["kept"] += 1
        say("asked", min((k + 1) * STEP, len(picks)), "of", len(picks), "| alive", sum(v["alive"] for v in tally.values()), "| kept", len(rows), f"{off / 1e9:.2f} GB | errors", dict(errors.most_common(7)))
        if (time.time() - T0) / 60 > MAX_MIN * .76:
            say("time limit")
            break
json.dump(rows, open(f"{OUT}/rows_{name}.json", "w"))
np.savez_compressed(f"{OUT}/{name}_sigs.npz", h64=np.stack([s[0] for s in sigs]), h256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]).astype(np.uint8), paths=np.array([r["path"] for r in rows]))
for n in th.NAMES:
    say(f"{n:10s}", dict(tally[n]))
del gate

# 4. the teacher
data = open(f"{OUT}/{name}_0.bin", "rb").read()
blob = lambda i: data[rows[i]["img"][1]:rows[i]["img"][1] + rows[i]["img"][2]]  # noqa: E731
order = sorted(random.Random(9).sample(range(len(rows)), len(rows)), key=lambda i: not info[i][5])[:TEACH]  # the suspicious ones first
T, t1 = np.full((len(rows), len(ts.TARGETS)), np.nan, "float32"), time.time()
net = ts.load_teacher(teacher("ft8+ft10+ft12+ft17*3+lp1_raw")) if order else None
with torch.inference_mode():
    for k in range(0, len(order), 32):
        if (time.time() - T0) / 60 > MAX_MIN * .97:
            say("time limit at", k, "of", len(order))
            break
        x = torch.stack(list(few.map(lambda i: ts.to_u8(Image.open(io.BytesIO(blob(i))).convert("RGB").resize((224, 224), Image.BICUBIC)), order[k:k + 32])))
        T[order[k:k + 32]] = torch.sigmoid(net((x.float() / 255 - 0.5) / 0.5).float()).numpy()
        if k // 32 % 25 == 5:
            say(k + 32, "of", len(order), f"{(k + 32) / (time.time() - t1):.1f} a second")
S, src = np.array(S, "float32"), np.array([r["src"][4:] for r in rows])
np.savez_compressed(f"{OUT}/{name}_scores.npz", own=S[:, :15], refit=S[:, 15:], teacher=T, group=src, info=np.array(info, "float32"), paths=np.array([r["path"] for r in rows]))
p, q = np.clip(T[:, :6], 5e-4, 1 - 5e-4), np.clip(S[:, :6], 5e-4, 1 - 5e-4)
kl = 1000 * (p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))).mean(1)
for n in th.NAMES + [None]:
    m = ~np.isnan(T[:, 0]) & ((src == n) if n else True)
    if m.sum():
        say(f"{n or 'all':10s} {m.sum():5d} | distance {kl[m].mean():6.1f} | teacher: a woman {np.mean(T[m, W] > .5):.0%}, exposed {np.mean(T[m, G] > .5):.0%}, unsure {np.mean((T[m, G] > .1) & (T[m, G] < .5)):.0%}, level 3 {np.mean(T[m, C] > .5):.0%}"
            f" | the phone model exposed, the teacher not: {np.mean((S[m, 15 + G] > .32) & (T[m, G] < .15)):.1%}; the other way: {np.mean((S[m, 15 + G] < .15) & (T[m, G] > .5)):.1%}")
rng = random.Random(10)
with tarfile.open(f"{OUT}/look.tar", "w") as tf:
    for n in th.NAMES:
        mine = [i for i in range(len(rows)) if src[i] == n and rows[i]["p_child"] < .05 and info[i][4] < .5]
        for i in rng.sample(mine, min(len(mine), LOOK)):
            ti = tarfile.TarInfo(f"{n}/{os.path.basename(rows[i]['path'])}")
            ti.size = rows[i]["img"][2]
            tf.addfile(ti, io.BytesIO(blob(i)))
say("done")
