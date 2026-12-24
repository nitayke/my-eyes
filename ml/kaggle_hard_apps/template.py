"""Kaggle CPU job (free, ~1.5 h; run.py is written by `python ml/kaggle_hard_people/make.py 240 apps`, do not edit it): regions of app screens that the phone model or the teachers would cover.

The needless covers that the user reports come from apps: icons, products, drawings, ads, maps. ml/kaggle_app_screens cut ~136,000 regions out of the screens of 14,000 Android apps; nobody has labeled them.
  1. the phone model f30b scores all of them as the app feeds it
  2. the merged teacher (mean of the weights of ft8, ft10, ft12) scores those that the phone model would cover or nearly, and some that it sees a woman in and would not cover
  3. covered by the phone model and not by the teacher: seen more often by the next phone model, no label needed. Covered by the teacher, or it is unsure: somebody looks at them (Haiku), for the next teachers
Child rule: the regions passed the gate at 0.1 already; those that somebody looks at have to pass 0.05.
Output: hard_rows.json and hard_look.tar, as ml/kaggle_hard_people (read by ml/build_hard.py).
"""
import base64
import glob
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

CODE = __CODE__
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
ROOT, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
TMP, LIMIT = os.environ.get("HP_TMP", "/tmp"), int(os.environ.get("HP_LIMIT", "0"))
MAX_MIN = __MAX_MIN__
PLAN = __PLAN__  # how many regions the teacher scores: suspicious ones, others with a woman; how many go to a labeler: unsure ones, sure ones, a sample of the rest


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


# 1. the regions, without those that look like a picture of the test
packs, rows, maps = f"{TMP}/packs", {}, {}
os.makedirs(packs, exist_ok=True)
bins = [f for p in range(4) for f in glob.glob(f"{os.path.dirname(one(f'rows_app{p}.json'))}/app{p}_*.bin")]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: shutil.copyfile(f, f"{packs}/{os.path.basename(f)}"), bins))
drop = set(json.load(open(one("drop.json"))))
for p in range(4):
    for r in json.load(open(one(f"rows_app{p}.json"))):
        if r["path"] not in drop:
            rows[os.path.basename(r["path"])[:-4]] = r
ids = sorted(rows)
random.Random(43).shuffle(ids)
ids = ids[:LIMIT] if LIMIT else ids
say(len(bins), f"files, {sum(os.path.getsize(f) for f in bins) / 1e9:.1f} GB copied;", len(ids), "regions of", len({rows[i]["path"].split("/")[3] for i in ids}), "apps")


def picture(i):
    f, off, n = rows[i]["img"]
    if f not in maps:
        maps[f] = np.memmap(f"{packs}/{f}", np.uint8, "r")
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
            if k // bs % 200 == 5:
                say(k + bs, "of", len(ids), f"{(k + bs) / (time.time() - t):.0f} a second")
    return out


# 2. the phone model, as the app feeds it
net = ts.load_net(one("f30b.pt")).eval().to(memory_format=torch.channels_last)
phone = score(ids, lambda im: ts.to_u8(ts.letterbox(im)), lambda x: net((x.float() / 255).to(memory_format=torch.channels_last), logits=True), 64, MAX_MIN * 0.5)
x = np.array(list(phone.values()))
say(f"phone model: {len(x)}; strong >= .1 {np.mean(x[:, G] >= .1):.2%}, >= .25 {np.mean(x[:, G] >= .25):.2%}; nude >= .06 {np.mean(x[:, N] >= .06):.2%}; woman >= .4 {np.mean(x[:, W] >= .4):.1%}")

# 3. the teacher
found = glob.glob(f"{ROOT}/**/ft_last.pt", recursive=True)
sds = [torch.load(next(f for f in found if f.replace("\\", "/").endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))), map_location="cpu") for n in ("ft8", "ft10", "ft12")]
sds = [sd.get("model", sd) for sd in sds]
torch.save({k: (sum(sd[k].float() for sd in sds) / len(sds)) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}, f"{TMP}/merged.pt")
teacher, rng = ts.load_teacher(f"{TMP}/merged.pt"), random.Random(44)
sus = lambda s: max(s[G] / .1, s[N] / .03)  # noqa: E731
first = sorted((i for i, s in phone.items() if sus(s) >= 1), key=lambda i: -sus(phone[i]))
others = [i for i, s in phone.items() if sus(s) < 1 and s[W] >= .3]
say(len(first), "suspicious,", len(others), "others with a woman")
if len(first) > PLAN["suspicious"]:  # what the phone model would cover, and at random of the rest
    top = [i for i in first if phone[i][G] >= .25 or phone[i][N] >= .06]
    rest = [i for i in first if i not in set(top)]
    first = (rng.sample(top, PLAN["suspicious"]) if len(top) > PLAN["suspicious"] else top + rng.sample(rest, PLAN["suspicious"] - len(top)))
picked = set(first)
want = first + rng.sample(others, min(len(others), PLAN["others"]))
s = score(want, lambda im: ts.to_u8(im.resize((224, 224), Image.BICUBIC)), lambda x: teacher((x.float() / 255 - 0.5) / 0.5).float(), 32, MAX_MIN)
out = [dict(id=i, group="apps", path=rows[i]["path"], img=rows[i]["img"], cut=None, size=rows[i]["size"], p_child=rows[i]["p_child"], p_none=rows[i]["p_none"], suspicious=i in picked, f30b=phone[i][:6], teacher=t) for i, t in s.items()]
covers = lambda t: t[G] >= .37 or t[N] >= .07  # noqa: E731
for k, q in (("suspicious", [r for r in out if r["suspicious"]]), ("others", [r for r in out if not r["suspicious"]])):
    f = [r for r in q if r["f30b"][G] >= .25 or r["f30b"][N] >= .06]
    say(f"{k}: {len(q)}; the teacher covers {sum(covers(r['teacher']) for r in q)}; the phone model covers {len(f)}, of them needless by the teacher (strong < .15, nude < .05) {sum(r['teacher'][G] < .15 and r['teacher'][N] < .05 for r in f)}")

# 4. what somebody should look at
hot = lambda t: t[G] >= .15 or t[N] >= .03  # noqa: E731
free = [r for r in out if r["p_child"] < .05]
say(len(out) - len(free), "are not shown to anybody (child gate)")
unsure = [r for r in free if hot(r["teacher"]) and r["teacher"][G] < .8]
sure = [r for r in free if hot(r["teacher"]) and r["teacher"][G] >= .8]
cold = [r for r in free if not hot(r["teacher"])]
with tarfile.open(f"{OUT}/hard_look.tar", "w") as tf:
    for k, q in (("unsure", unsure), ("sure", sure), ("cold", cold)):
        pick = rng.sample(q, min(len(q), PLAN[k]))
        say(f"{k}: {len(q)}, {len(pick)} in hard_look.tar")
        for r in pick:
            r["look"] = "sample" if k == "cold" else "hot"
            b = io.BytesIO()
            picture(r["id"]).save(b, "JPEG", quality=92)
            data = b.getvalue()
            ti = tarfile.TarInfo(f"{r['id']}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
json.dump(out, open(f"{OUT}/hard_rows.json", "w"))
say("done:", len(out), "to look at:", dict(Counter(r["look"] for r in out if "look" in r)))
