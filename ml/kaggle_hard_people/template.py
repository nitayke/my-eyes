"""Kaggle CPU job (free, ~2 h; written by ml/kaggle_hard_people/make.py, do not edit run.py): people pictures that the teachers get wrong, out of the Open Images photos that are
already packed for the long training (ml/kaggle_long_pack), so nothing is downloaded but the annotations. The teachers' own needless covers on phone regions are mostly men in
swimwear or shirtless and crowded beaches with tiny people (RESULTS.md, 24 Dec 2026); of their ~74,000 training rows only ~1,350 are bare-chested men without a woman.

  men    a Man box of at least 1/6 of the height, and no woman or girl in any box or label: not covered at any level unless nude. The boxes miss some women, so whatever the teacher would cover is looked at
  tiny   beaches, pools, crowds where every person box is under 1/6 of the height: the guide's size bar says that skin does not count there (Haiku looks at them)
  women  women that the merged teacher is unsure about, strong .15-.85 (Haiku looks at them)
  women2 (24 Dec, after 500 labels of `women`: the teacher is unsure and only 3% are exposed at level 2; of those that it would cover at level 3 half are modest, short sleeves of the older guide): other photos,
         half of them unsure at level 2 (.3-.85), half covered at level 3 only
  empty  beaches, pools and coasts without any person box or label: all answers are no
  nobody (25 Dec) any photo without a person box or label where the phone model is suspicious: things that are covered for nothing are the user's main complaint
  men2   (25 Dec) more men: other photos than those that an earlier job scored
  heads  only the head of a woman in an exposed photo (a cut card at the edge of the screen, a round profile picture): cut at the chin by the head's box, so nothing below the neck is seen
  arms   close-ups of an arm, a hand or a foot, cut by their boxes (two of the user's reports are such pictures)
  legs   the same with legs. Guide v7 (user, 24 Dec 2026): a body part that does not tell whether it is a woman's is not covered, so somebody has to look for a clue in each of them

The phone model f30b picks candidates (fast), the merged teacher (mean of the weights of ft8, ft10, ft12) scores them, and the wrong ones come first.
Output: hard_rows.json (every scored candidate: id, group, where its bytes are, the cut box, boxes, both models' scores) and hard_look.tar (the pictures that somebody should look at).
The first run (24 Dec 2026) read the packs over Kaggle's network drive, picture by picture: 6 a second. They are copied to the local disk first now (25 GB in ~2 minutes).
"""
import base64
import csv
import glob
import io
import json
import os
import random
import re
import shutil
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
PLAN = __PLAN__  # groups in the order of work: how many the phone model scores, how many of them the teacher scores, how many go to a labeler
CAND, TEACH, LOOK = ({g: v[k] for g, v in PLAN.items()} for k in range(3))
WOMEN = {"woman", "lady", "girl", "bride", "female person", "fashion model", "model", "supermodel", "beauty", "blond", "bikini", "lingerie", "brassiere", "dress", "gown", "skirt",
         "miniskirt", "long hair", "bridesmaid", "princess", "ballet dancer", "photo shoot"}
PLACES = {"beach", "swimming pool", "water park", "sunbathing", "sun tanning", "swimming", "shore", "coast", "leisure centre", "water slide", "crowd", "resort", "lido", "surfing",
          "spring break", "summer", "vacation", "bathing", "seaside resort", "beach volleyball", "beach soccer", "festival", "audience"}
SEA = {"beach", "swimming pool", "shore", "coast", "water park", "seaside resort", "sea", "ocean", "bay", "resort", "resort town", "leisure centre"}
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
where, packs = {}, f"{TMP}/packs"
os.makedirs(packs, exist_ok=True)
PACKS = [p for p in ("base", "oi6", "oi8") if glob.glob(f"{ROOT}/**/rows_{p}.json", recursive=True)]  # oi7 is Commons, without annotations
bins = [f for p in PACKS for f in glob.glob(f"{os.path.dirname(one(f'rows_{p}.json'))}/{p}_*.bin")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f, f"{packs}/{os.path.basename(f)}"), bins))
say(len(bins), f"files, {sum(os.path.getsize(f) for f in bins) / 1e9:.1f} GB copied")
for p in PACKS:
    f = one(f"rows_{p}.json")
    for r in json.load(open(f)):
        m = re.search(r"/oi/([0-9a-f]{16})\.jpg$", r["path"])
        if m:
            where.setdefault(m.group(1), (f"{packs}/{r['img'][0]}", r["img"][1], r["img"][2], r["path"], r["img"][0]))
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
m_women, m_places, m_child, m_sea = mids(WOMEN), mids(PLACES), mids(CHILD), mids(SEA)
m_anyone = mids({"person", "woman", "man", "girl", "boy", "human body", "human face", "human head", "people", "crowd", "swimwear", "bikini", "clothing", "sun tanning", "human leg", "human arm"})
b_head, b_part, b_leg = mids({"human head", "human face"}), mids({"human arm", "human hand", "human foot"}), mids({"human leg"})
b_woman, b_man, b_person = mids({"woman", "girl"}), mids({"man"}), mids({"person", "woman", "man", "girl", "boy", "human body"})
say("labels: women", len(m_women), "places", len(m_places), "| not in Open Images:", sorted(x for x in WOMEN | PLACES if x not in set(desc.values())))
child, woman_said, place, sea, anyone = set(), set(), set(), set(), set()
for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if conf == "1" and iid in where:
        if mid in m_child:
            child.add(iid)
        if mid in m_women:
            woman_said.add(iid)
        if mid in m_places:
            place.add(iid)
        if mid in m_sea:
            sea.add(iid)
        if mid in m_anyone:
            anyone.add(iid)
say("human labels: a woman", len(woman_said), "places", len(place), "child", len(child))
tall, group = defaultdict(lambda: [0.0, 0.0, 0.0, 0]), set()  # tallest woman, man, person; number of person boxes
people, heads, parts, legs = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)  # boxes x0, y0, x1, y1
for line in lines(BOXES):
    v = line.rstrip("\n").split(",")
    iid, mid = v[0], v[2]
    if iid not in where:
        continue
    if mid in m_child:
        child.add(iid)
    xy = (float(v[4]), float(v[6]), float(v[5]), float(v[7]))
    if mid in b_head:
        heads[iid].append(xy)
    elif mid in b_part:
        parts[iid].append(xy)
    elif mid in b_leg:
        legs[iid].append(xy)
    if mid in b_person:
        people[iid].append(xy + (mid in b_woman,))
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
m_all = m_women | m_places | m_child | m_sea | m_anyone
for line in lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv"):
    iid, _, mid, conf = line.rstrip("\n").split(",")
    if iid in where and mid in m_all:
        c = float(conf)
        if mid in m_sea and c >= 0.7:
            sea.add(iid)
        if mid in m_anyone and c >= 0.3:
            anyone.add(iid)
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
             women=[i for i, t in tall.items() if t[0] >= SIXTH and i not in child],
             empty=[i for i in sea if i not in tall and i not in anyone and i not in woman_said and i not in child])
if "nobody" in CAND:
    pools["nobody"] = [i for i in where if i not in tall and i not in group and i not in anyone and i not in woman_said and i not in child]
if {"women2", "men2", "nobody"} & set(CAND):  # not the photos that an earlier job scored (its output is a source of this one)
    done = {r["id"] for f in glob.glob(f"{ROOT}/**/hard_rows.json", recursive=True) for r in json.load(open(f))}
    pools.update(women2=[i for i in pools["women"] if i not in done], men2=[i for i in pools["men"] if i not in done], nobody=[i for i in pools.get("nobody", []) if i not in done])
    say(len(pools["women"]) - len(pools["women2"]), "women and", len(pools["men"]) - len(pools["men2"]), "men are done already")
taken = set()
for g in (g for g in ("tiny", "empty", "men", "women", "women2", "men2", "nobody") if g in CAND):
    left = sorted(i for i in pools[g] if i not in taken)
    pools[g] = rng.sample(left, min(len(left), CAND[g]))
    taken.update(pools[g])
    say(f"{g}: {len(left)} photos, {len(pools[g])} go to the phone model")

# 3. the phone model, as the app feeds it
maps, cut = {}, {}  # cut: key -> the part of the photo that is used


def picture(key):
    f, off, n = where[key[:16]][:3]
    if f not in maps:
        maps[f] = np.memmap(f, np.uint8, "r")
    im = Image.open(io.BytesIO(maps[f][off:off + n].tobytes())).convert("RGB")
    if key in cut:
        x0, y0, x1, y1 = cut[key]
        im = im.crop((round(x0 * im.width), round(y0 * im.height), max(round(x0 * im.width) + 8, round(x1 * im.width)), max(round(y0 * im.height) + 8, round(y1 * im.height))))
    return im


def overlap(a, b):
    """Share of box a that box b covers."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h) / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def head_cut(iid):
    """The largest head of a photo with one person in it, down to the chin; None when another body would be in the cut."""
    hs = heads.get(iid, [])
    if not hs:
        return None
    x0, y0, x1, y1 = max(hs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    w, h = x1 - x0, y1 - y0
    if h < 0.12 or w < 0.05:
        return None
    y1 = max([y1] + [b[3] for b in hs if overlap(b, (x0, y0, x1, y1)) > 0.6])
    c = (max(0.0, x0 - rng.uniform(.1, .4) * w), max(0.0, y0 - rng.uniform(.1, .5) * h), min(1.0, x1 + rng.uniform(.1, .4) * w), min(1.0, y1 + rng.uniform(-.03, .08) * h))
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    others = [b for b in people.get(iid, []) if not (b[0] <= mid[0] <= b[2] and b[1] <= mid[1] <= b[3])]
    return None if any(overlap(c, b) > 0.03 for b in others) else c


def part_cut(boxes):
    """The largest close-up of a limb."""
    big = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= 0.08 and max(b[2] - b[0], b[3] - b[1]) >= 0.3 and min(b[2] - b[0], b[3] - b[1]) >= 0.12]
    if not big:
        return None
    x0, y0, x1, y1 = max(big, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    m = rng.uniform(-.06, .04)
    return (max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m))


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
phone = {}
for g in CAND:
    if g == "heads":  # of women that the phone model sees as exposed
        pools[g] = []
        for i in sorted((i for i, v in phone["women"].items() if v[G] >= .5), key=lambda i: rng.random())[:CAND[g]]:
            if c := head_cut(i):
                cut[i + "#h"] = c
                pools[g].append(i + "#h")
    elif g in ("arms", "legs"):
        pools[g], boxes = [], dict(arms=parts, legs=legs)[g]
        for i in sorted((i for i in boxes if i not in child), key=lambda i: rng.random()):
            if len(pools[g]) < CAND[g] and (c := part_cut(boxes[i])):
                cut[i + "#" + g[0]] = c
                pools[g].append(i + "#" + g[0])
    phone[g] = score(pools[g], lambda im: ts.to_u8(ts.letterbox(im)), lambda x: net((x.float() / 255).to(memory_format=torch.channels_last), logits=True), 64, MAX_MIN * 0.5)
for g, s in phone.items():
    if not s:
        say(f"phone model on {g}: none")
        continue
    x = np.array(list(s.values()))
    say(f"phone model on {g}: {len(x)}; strong >= .1 {np.mean(x[:, G] >= .1):.1%}, >= .32 {np.mean(x[:, G] >= .32):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 4. the teacher on the suspicious ones
sus = dict(men=lambda s: max(s[G] / .05, s[N] / .02, s[R] / .25, s[C] / .4), tiny=lambda s: s[G] / .08, women=lambda s: (.08 <= s[G] <= .93) * (1 + rng.random()),
           empty=lambda s: max(s[G] / .05, s[N] / .02, s[W] / .2), heads=lambda s: 1 + max(s[G] / .1, s[N] / .03), arms=lambda s: 1 + max(s[G] / .1, s[N] / .03))
sus["legs"] = sus["arms"]
sus["men2"], sus["nobody"] = sus["men"], lambda s: max(s[G] / .05, s[N] / .02, s[W] / .3)
sus["women2"] = lambda s: (.2 <= s[G] <= .97 or s[C] >= .5) * (1 + rng.random())
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
sds = [torch.load(next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))), map_location="cpu") for n in ("ft8", "ft10", "ft12")]
sds = [sd.get("model", sd) for sd in sds]
torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
teacher = ts.load_teacher(f"{TMP}/merged.pt")
rows = []
for g in TEACH:
    ids = sorted((i for i, s in phone[g].items() if sus[g](s) >= 1), key=lambda i: -sus[g](phone[g][i]))
    n = len(ids)
    if g in ("men", "men2", "heads", "arms", "legs"):  # half of the budget the worst, half at random: the easy ones teach too
        top = ids[:TEACH[g] // 2]
        ids = top + rng.sample(ids[len(top):], min(TEACH[g] - len(top), len(ids) - len(top)))
    ids = ids[:TEACH[g]]
    s = score(ids, lambda im: ts.to_u8(im.resize((224, 224), Image.BICUBIC)), lambda x: teacher((x.float() / 255 - 0.5) / 0.5).float(), 32, MAX_MIN)
    for i, t in s.items():
        q, b = where[i[:16]], tall.get(i[:16], [0, 0, 0, 0])
        rows.append(dict(id=i, group=g, path=q[3], img=[q[4], q[1], q[2]], cut=[round(v, 4) for v in cut[i]] if i in cut else None, tall=[round(v, 3) for v in b[:3]], people=b[3], crowd=i[:16] in group,
                         f30b=phone[g][i][:6], teacher=t))
    if not s:
        continue
    x = np.array(list(s.values()))
    say(f"teacher on {g}: {len(x)} of {n} suspicious; strong >= .15 {np.mean(x[:, G] >= .15):.1%}, >= .37 {np.mean(x[:, G] >= .37):.1%}; nude >= .07 {np.mean(x[:, N] >= .07):.1%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 5. what somebody should look at: what the teacher would cover (or is unsure about) first
wrong = dict(men=lambda t: max(t[G] / .15, t[N] / .03, t[R] / .4, t[C] / .5), tiny=lambda t: t[G] / .12, women=lambda t: float(.15 <= t[G] <= .85),
             empty=lambda t: max(t[G] / .15, t[N] / .03, t[W] / .3), heads=lambda t: max(t[G] / .15, t[N] / .04), arms=lambda t: max(t[G] / .15, t[N] / .04))
wrong["legs"] = wrong["arms"]
level2 = lambda t: .3 <= t[G] <= .85  # noqa: E731
wrong["men2"], wrong["nobody"] = wrong["men"], wrong["empty"]
wrong["women2"] = lambda t: float(level2(t) or (t[C] >= .5 and t[G] < .3))
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for g in LOOK:
        mine = [r for r in rows if r["group"] == g]
        hot = sorted((r for r in mine if wrong[g](r["teacher"]) >= 1), key=lambda r: -wrong[g](r["teacher"]))
        cold = [r for r in mine if wrong[g](r["teacher"]) < 1]
        pick = (rng.sample(hot, min(len(hot), LOOK[g])) if g == "women" else hot[:LOOK[g]]) + (rng.sample(cold, min(len(cold), 60)) if g in ("men", "men2", "heads", "arms", "legs", "empty", "nobody") else [])
        if g == "women2":
            pick = [r for w in (True, False) for q in [[r for r in hot if level2(r["teacher"]) == w]] for r in rng.sample(q, min(len(q), LOOK[g] // 2))]
        for r in pick:
            r["look"] = wrong[g](r["teacher"]) >= 1 and "hot" or "sample"
            b = io.BytesIO()
            picture(r["id"]).save(b, "JPEG", quality=92)
            data = b.getvalue()
            ti = tarfile.TarInfo(f"{r['id'].replace('#', '_')}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        say(f"{g}: {len(hot)} that the teacher gets wrong or is unsure about, {len(pick)} in hard_look.tar")
json.dump(rows, open(f"{OUT}/hard_rows.json", "w"))
say("done:", dict(Counter(r["group"] for r in rows)), "to look at:", dict(Counter((r["group"], r["look"]) for r in rows if "look" in r)))
