"""Kaggle CPU job (free, ~2 h; written by ml/kaggle_hard_people/make.py, do not edit run.py): people pictures that the teachers get wrong, out of the Open Images photos that are
already packed for the long training (ml/kaggle_long_pack), so nothing is downloaded but the annotations. The teachers' own needless covers on phone regions are mostly men in
swimwear or shirtless and crowded beaches with tiny people (RESULTS.md, 24 Dec 2026); of their ~74,000 training rows only ~1,350 are bare-chested men without a woman.

  men    a Man box of at least 1/6 of the height, and no woman or girl in any box or label: not covered at any level unless nude. The boxes miss some women, so whatever the teacher would cover is looked at
  tiny   beaches, pools, crowds where every person box is under 1/6 of the height: the guide's size bar says that skin does not count there (Haiku looks at them)
  women  women that the merged teacher is unsure about, strong .15-.85 (Haiku looks at them)

The phone model f30b picks candidates (fast), the merged teacher (mean of the weights of ft8, ft10, ft12) scores them, and the wrong ones come first.
Output: hard_rows.json (every scored candidate: id, group, where its bytes are, boxes, both models' scores) and hard_look.tar (the pictures that somebody should look at).
"""
import base64
import csv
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
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CODE = __CODE__
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
BASE = "https://storage.googleapis.com/openimages/v7/"
BOXES = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
ROOT, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
ANNOT, TMP = os.environ.get("HP_ANNOT", ""), os.environ.get("HP_TMP", "/tmp")  # a test on the PC: small annotation files instead of the downloads
SIXTH = 1 / 6
MAX_MIN = __MAX_MIN__
CAND = dict(men=60000, tiny=20000, women=30000)     # scored by the phone model
TEACH = dict(men=7000, tiny=3000, women=3000)       # of them, scored by the teacher
LOOK = dict(men=1500, tiny=1500, women=1000)        # of them, for a labeler
WOMEN = {"woman", "lady", "girl", "bride", "female person", "fashion model", "model", "supermodel", "beauty", "blond", "bikini", "lingerie", "brassiere", "dress", "gown", "skirt",
         "miniskirt", "long hair", "bridesmaid", "princess", "ballet dancer", "photo shoot"}
PLACES = {"beach", "swimming pool", "water park", "sunbathing", "sun tanning", "swimming", "shore", "coast", "leisure centre", "water slide", "crowd", "resort", "lido", "surfing",
          "spring break", "summer", "vacation", "bathing", "seaside resort", "beach volleyball", "beach soccer", "festival", "audience"}
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager"}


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


# 1. the Open Images photos of the packs
where = {}
for p in ("base", "oi6"):
    f = one(f"rows_{p}.json")
    for r in json.load(open(f)):
        m = re.search(r"/oi/([0-9a-f]{16})\.jpg$", r["path"])
        if m:
            where.setdefault(m.group(1), (os.path.join(os.path.dirname(f), r["img"][0]), r["img"][1], r["img"][2], r["path"], r["img"][0]))
say(len(where), "Open Images photos in the packs")
if len(where) < 300000 and not ANNOT:
    raise SystemExit("too few photos: did the paths change?")

# 2. what the annotations say about them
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
m_women, m_places, m_child = mids(WOMEN), mids(PLACES), mids(CHILD)
b_woman, b_man, b_person = mids({"woman", "girl"}), mids({"man"}), mids({"person", "woman", "man", "girl", "boy", "human body"})
say("labels: women", len(m_women), "places", len(m_places), "| not in Open Images:", sorted(x for x in WOMEN | PLACES if x not in set(desc.values())))
child, woman_said, place = set(), set(), set()
for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if conf == "1" and iid in where:
        if mid in m_child:
            child.add(iid)
        if mid in m_women:
            woman_said.add(iid)
        if mid in m_places:
            place.add(iid)
say("human labels: a woman", len(woman_said), "places", len(place), "child", len(child))
tall, group = defaultdict(lambda: [0.0, 0.0, 0.0, 0]), set()  # tallest woman, man, person; number of person boxes
for line in lines(BOXES):
    v = line.rstrip("\n").split(",")
    iid, mid = v[0], v[2]
    if iid not in where:
        continue
    if mid in m_child:
        child.add(iid)
    if mid in b_person:
        h, t = float(v[7]) - float(v[6]), tall[iid]
        if v[10] == "1":  # a box around a group says nothing about the size of a person
            group.add(iid)
            if mid in b_woman:
                woman_said.add(iid)
            continue
        t[2], t[3] = max(t[2], h), t[3] + 1
        if mid in b_woman:
            t[0] = max(t[0], h)
        elif mid in b_man:
            t[1] = max(t[1], h)
say("photos with a box of a person", len(tall), "of a group", len(group))
for line in lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if iid in where and mid in m_women | m_places | m_child:
        c = float(conf)
        if mid in m_child and c >= 0.3:
            child.add(iid)
        if mid in m_women and c >= 0.5:
            woman_said.add(iid)
        if mid in m_places and c >= 0.7:
            place.add(iid)
say("with the machine labels: a woman", len(woman_said), "places", len(place), "child", len(child))
rng = random.Random(41)
pools = dict(men=[i for i, t in tall.items() if t[1] >= SIXTH and t[0] == 0 and i not in woman_said and i not in child],
             tiny=[i for i, t in tall.items() if i in place and t[3] > 0 and 0 < t[2] < SIXTH and i not in child],
             women=[i for i, t in tall.items() if t[0] >= SIXTH and i not in child])
taken = set()
for g in ("tiny", "men", "women"):
    left = sorted(i for i in pools[g] if i not in taken)
    pools[g] = rng.sample(left, min(len(left), CAND[g]))
    taken.update(pools[g])
    say(f"{g}: {len(left)} photos, {len(pools[g])} go to the phone model")

# 3. the phone model, as the app feeds it
maps = {}


def picture(iid):
    f, off, n = where[iid][:3]
    if f not in maps:
        maps[f] = np.memmap(f, np.uint8, "r")
    return Image.open(io.BytesIO(maps[f][off:off + n].tobytes())).convert("RGB")


def score(ids, make, run, bs, limit):
    out, t = {}, time.time()
    with ThreadPoolExecutor(8) as ex, torch.inference_mode():
        for k in range(0, len(ids), bs):
            if (time.time() - T0) / 60 > limit:
                say("time limit at", k, "of", len(ids))
                break
            z = torch.sigmoid(run(torch.stack(list(ex.map(lambda i: make(picture(i)), ids[k:k + bs]))))).numpy()
            out.update({i: [round(float(v), 4) for v in row] for i, row in zip(ids[k:k + bs], z)})
            if k // bs % 100 == 5:
                say(k + bs, "of", len(ids), f"{(k + bs) / (time.time() - t):.0f} a second")
    return out


net = ts.load_net(one("f30b.pt")).eval().to(memory_format=torch.channels_last)
W, C, R, M, N, G = range(6)
phone = {g: score(ids, lambda im: ts.to_u8(ts.letterbox(im)), lambda x: net((x.float() / 255).to(memory_format=torch.channels_last), logits=True), 64, MAX_MIN * 0.5) for g, ids in pools.items()}
for g, s in phone.items():
    x = np.array(list(s.values()))
    say(f"phone model on {g}: {len(x)}; strong >= .1 {np.mean(x[:, G] >= .1):.1%}, >= .32 {np.mean(x[:, G] >= .32):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 4. the teacher on the suspicious ones
sus = dict(men=lambda s: max(s[G] / .05, s[N] / .02, s[R] / .25, s[C] / .4), tiny=lambda s: s[G] / .08, women=lambda s: (.08 <= s[G] <= .93) * (1 + rng.random()))
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
sds = [torch.load(next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))), map_location="cpu") for n in ("ft8", "ft10", "ft12")]
sds = [sd.get("model", sd) for sd in sds]
torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
teacher = ts.load_teacher(f"{TMP}/merged.pt")
rows = []
for g in ("men", "tiny", "women"):
    ids = sorted((i for i, s in phone[g].items() if sus[g](s) >= 1), key=lambda i: -sus[g](phone[g][i]))
    n = len(ids)
    if g == "men":  # half of the budget the worst, half at random: the easy ones teach too
        top = ids[:TEACH[g] // 2]
        ids = top + rng.sample(ids[len(top):], min(TEACH[g] - len(top), len(ids) - len(top)))
    ids = ids[:TEACH[g]]
    s = score(ids, lambda im: ts.to_u8(im.resize((224, 224), Image.BICUBIC)), lambda x: teacher((x.float() / 255 - 0.5) / 0.5).float(), 32, MAX_MIN)
    rows += [dict(id=i, group=g, path=where[i][3], img=[where[i][4], where[i][1], where[i][2]], tall=[round(v, 3) for v in tall[i][:3]], people=tall[i][3], crowd=i in group, f30b=phone[g][i][:6], teacher=t) for i, t in s.items()]
    x = np.array(list(s.values()))
    say(f"teacher on {g}: {len(x)} of {n} suspicious; strong >= .15 {np.mean(x[:, G] >= .15):.1%}, >= .37 {np.mean(x[:, G] >= .37):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 5. what somebody should look at: what the teacher would cover (or is unsure about) first
wrong = dict(men=lambda t: max(t[G] / .15, t[N] / .03, t[R] / .4, t[C] / .5), tiny=lambda t: t[G] / .12, women=lambda t: float(.15 <= t[G] <= .85))
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for g in LOOK:
        mine = [r for r in rows if r["group"] == g]
        hot = sorted((r for r in mine if wrong[g](r["teacher"]) >= 1), key=lambda r: -wrong[g](r["teacher"]))
        cold = [r for r in mine if wrong[g](r["teacher"]) < 1]
        pick = (rng.sample(hot, min(len(hot), LOOK[g])) if g == "women" else hot[:LOOK[g]]) + (rng.sample(cold, min(len(cold), 100)) if g == "men" else [])
        for r in pick:
            r["look"] = wrong[g](r["teacher"]) >= 1 and "hot" or "sample"
            f, off, n = where[r["id"]][:3]
            data = maps[f][off:off + n].tobytes() if f in maps else open(f, "rb").read()[off:off + n]
            ti = tarfile.TarInfo(f"{r['id']}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        say(f"{g}: {len(hot)} that the teacher gets wrong or is unsure about, {len(pick)} in hard_look.tar")
json.dump(rows, open(f"{OUT}/hard_rows.json", "w"))
say("done:", dict(Counter(r["group"] for r in rows)), "to look at:", dict(Counter((r["group"], r["look"]) for r in rows if "look" in r)))
