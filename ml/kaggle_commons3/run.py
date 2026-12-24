"""Kaggle CPU job (no GPU quota), ~2 h: a third pull of adult photos from Wikimedia Commons for the long distillation: nudity, and what is easily taken for it
(sheer clothes, lingerie, thongs, swimwear, stage shows), and the everyday kinds of exposure that the training has least of: low necklines, open backs, short skirts and shorts,
bare bellies, women bodybuilders (24 Dec 2026: the needless covers come mostly from exposed content that the phone model scores too low, which forces the threshold down).
Why: at 99.5% nudity recall the phone model misses the rare kinds (sheer lingerie, close-ups, black-and-white, topless women in the street). The training has ~3k real
nude photos; the teachers know these kinds, so the photos need no labels: the teachers score every view online.

Safety, as in ml/fetch_commons.py and fetch_explicit_test.py, only stricter: a category or file name that hints at age, family, school or naturism is skipped; free licenses
only; no public events where families walk around; then the SigLIP gate runs here on every photo: p_child >= 0.05 is thrown away unviewed and never leaves this kernel.
The catalogue answers 10 requests a minute, so every request is one search that returns 50 random photos of a whole category tree with all that is needed.
Skipped too: every file and photo series of our test and training sets (hashed names in commons_used.json).
Output: oi7_*.tar (images under oi/), soft_labels_oi7.json (rows), oi7_sigs.npz (hashes for the leak check against the test images on the PC, ml/test_leak.py).
"""
import glob
import hashlib
import io
import json
import os
import random
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

OUT = "/kaggle/working"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "research-dataset-builder/0.2 (offline classifier training)"}
MAX_MIN, PER_SERIES, PER_MIN = 600, 8, 9.5  # the API lets one address send 10 requests a minute; the photos come at ~20 a minute
# (group, sampling weight, {category tree: how many requests}); a request returns 50 random photos of the whole tree (deepcat search)
GROUPS = [  # the most useful first: the first pull (kernel modesty-commons3, 24 Dec 2026, 2,204 photos) was mostly explicit
    ("sheer", 5, {"Transparent clothing": 16, "See-through shirts": 3, "See-through skirts": 1, "Females without brassieres": 2, "Wet T-shirts": 6, "Wet T-shirt contests": 3, "Negligees": 2}),
    ("nude_women", 5, {"Topless women": 30, "Nude women": 40, "Erotic photography": 10, "Nude photography": 10, "Glamour photography": 12}),
    ("necklines", 3, {"Cleavage (breasts)": 40, "Backless dresses": 3, "Halterneck dresses": 4, "Cocktail dresses": 7, "Strapless dresses": 15, "Tube tops": 2, "Little black dresses": 4,
                      "Minidresses": 15, "Corsets": 15, "Necklines": 10, "Wedding dresses": 15}),
    ("legs_belly", 3, {"Women wearing crop tops": 30, "Women wearing shorts": 25, "Women wearing miniskirts": 20, "Miniskirts": 10, "Hot pants": 5, "Belly dancers": 2}),
    ("fitness", 3, {"Female bodybuilders": 11, "Female bodybuilding": 8, "Fitness models": 15, "Sports bras": 3, "Leggings": 8, "Yoga pants": 2}),
    ("buttocks", 3, {"Female human buttocks": 16, "Partially bare women's buttocks": 12, "Female bottomlessness in photography": 3, "Female thin string lingerie seen from behind": 3}),
    ("bikini", 2, {"Bikinis": 30, "Women wearing bikinis": 15, "One-piece swimsuits": 10}),
    ("lingerie", 3, {"Women wearing lingerie": 15, "Women's underwear": 8, "Women wearing brassieres": 8}),
    ("protest", 5, {"Femen": 18, "Topless female protesters": 10, "Topless demonstrations and protests": 12, "Nudity in demonstrations and protests": 10}),
    ("stage", 2, {"Striptease": 10, "Pole dancing": 10, "Burlesque": 10}),
    ("nude_men", 5, {"Nude men": 25}),
]
BLOCK = re.compile(r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|son\b|daughter|mother|father|pregnan|paint|sculpt|statue|drawing|"
                   r"illustrat|art\b|artwork|engraving|fresco|mosaic|relief|lithograph|print|manuscript|icon|under ?age|loli|pedo|paedo|student|pupil|juvenil|puberty|circumcis|"
                   r"toddler|diagram|cartoon|comic|hentai|anime|sketch|anatom|medical|disease|surgery|infect|wart|herpes|syphil|lesion|injur|torture|video|animation|ultrasound|"
                   r"x-ray|mri\b|bike ride|parade|festival|carnival|breastfeed|lactat|nursing|birth|college|cheerlead|gymnast|ballet|pageant|scout|camp\b|\bcsd\b|\bpride\b|love ?parade|summer ?jam|cosplay|\b1[0-7][ -]?years?", re.I)
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? ?[0-9.]*)", re.I)
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def fetch(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(min(60, float(e.headers.get("Retry-After") or 0) or 2 ** k) + random.random())
        except OSError:
            time.sleep(2 ** k + random.random())
    return None


LAST = [0.0]


def ask(**q):
    time.sleep(max(0.0, LAST[0] + 60 / PER_MIN - time.time()))
    LAST[0] = time.time()
    b = fetch(API + "?" + urllib.parse.urlencode(dict(action="query", format="json", **q)))
    return json.loads(b).get("query", {}) if b else {}


def pages(tree, n):
    """Where to start each of n requests: different places of the tree's list of photos (sort=random gives the same 50 photos again for a while; the list ends at 10,000)."""
    total = ask(list="search", srsearch=f'deepcat:"{tree}" filetype:bitmap', srnamespace=6, srlimit=1, srinfo="totalhits", srprop="").get("searchinfo", {}).get("totalhits", 0)
    at = list(range(0, min(total, 9950), 50))
    return total, random.sample(at, min(n, len(at)))


def sample(tree, start):
    """50 photos of a category tree with their address, license and categories."""
    return list(ask(generator="search", gsrsearch=f'deepcat:"{tree}" filetype:bitmap', gsrnamespace=6, gsrlimit=50, gsroffset=start, prop="imageinfo|categories",
                    iiprop="url|mime|extmetadata", iiextmetadatafilter="LicenseShortName", iiurlwidth=500, cllimit=500, clshow="!hidden").get("pages", {}).values())


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def series(title):
    stem = os.path.splitext(fname(title))[0].lower()
    return re.sub(r"[\W_\d]+$", "", stem) or stem


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def usable(p):
    """(title, address, license) of a photo with a free license whose name and categories pass the word list, or None."""
    ii = (p.get("imageinfo") or [{}])[0]
    lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
    if ii.get("mime") not in ("image/jpeg", "image/png") or not OK_LICENSE.match(lic) or not ii.get("thumburl"):
        return None
    if any(BLOCK.search(x) for x in [p["title"]] + [c["title"][9:] for c in p.get("categories", [])]):
        return None
    return p["title"], ii["thumburl"], lic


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

    def __call__(self, ims):
        out = []
        with torch.inference_mode():
            for k in range(0, len(ims), 32):
                x = np.stack([np.asarray(im.resize((224, 224), Image.BICUBIC)) for im in ims[k:k + 32]])
                e = self.feats(self.model.get_image_features(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5))
                out.append(torch.softmax(e / e.norm(dim=-1, keepdim=True) @ self.t.T * self.scale, -1)[:, 0].numpy())
        return np.concatenate(out) if out else np.zeros(0)


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


def get(item):
    b = fetch(item[1])
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((512, 512))
        o = io.BytesIO()
        im.save(o, "JPEG", quality=88)
        return item, im, o.getvalue()
    except Exception:  # noqa: BLE001
        return item, None, None


def main():
    torch.set_num_threads(os.cpu_count())
    used = json.load(open(glob.glob("/kaggle/input/**/commons_used.json", recursive=True)[0]))
    names, keys = set(used["names"]), set(used["series"])
    say("names of our sets:", len(names), "photo series:", len(keys))
    if len(names) < 4000:
        raise SystemExit("the list of used photos is not complete")
    gate = Gate()
    first = glob.glob("/kaggle/input/**/soft_labels_oi7.json", recursive=True)  # the first pull
    seen = {r["title"] for f in first for r in json.load(open(f))}
    say(len(seen), "photos of the first pull are skipped")
    rows, sigs, kept, dropped, per, shard, asked = [], [], Counter(), Counter(), Counter(), 0, 0

    def flush(g, weight, jobs):
        """Downloaded photos of one group: child gate, tar, rows."""
        nonlocal shard
        got = [x.result() for x in jobs]
        ok = [x for x in got if x[1] is not None]
        p = gate([x[1] for x in ok])
        with tarfile.open(f"{OUT}/oi7_{shard:03d}.tar", "w") as tf:
            for ((title, _, lic), im, data), pc in zip(ok, p):
                if not pc < 0.05:
                    dropped[g] += 1
                    continue
                name = f"c3_{h(title)}.jpg"
                ti = tarfile.TarInfo("oi/" + name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                rows.append(dict(path="/kaggle/tmp/oi/" + name, src="commons3_" + g, trusted=False, sample_w=weight, title=title, license=lic, p_child=round(float(pc), 4)))
                sigs.append(signature(im))
                kept[g] += 1
        shard += 1
        json.dump(rows, open(f"{OUT}/soft_labels_oi7.json", "w"))
        say(f"  {g}: kept {kept[g]}, child gate {dropped[g]}, failed downloads {len(got) - len(ok)} of the last {len(got)}")

    with ThreadPoolExecutor(6) as ex:
        for g, weight, trees in GROUPS:
            jobs = []
            for tree, n in trees.items():
                new, found = 0, 0
                total, starts = pages(tree, n)
                asked += 1
                for start in starts:
                    got = sample(tree, start)
                    asked += 1
                    for q in got:
                        t = q["title"]
                        if t in seen:
                            continue
                        seen.add(t)
                        found += 1
                        x = usable(q)
                        if x is None or h(fname(t)) in names or h(series(t)) in keys or per[series(t)] >= PER_SERIES:
                            continue
                        per[series(t)] += 1
                        new += 1
                        jobs.append(ex.submit(get, x))
                    if time.time() - T0 > MAX_MIN * 60:
                        break
                    if len(jobs) >= 400:
                        flush(g, weight, jobs)
                        jobs = []
                say(f"{g} / {tree}: {total} photos in the tree, {found} new ones seen, {new} taken ({asked} requests so far)")
            if jobs:
                flush(g, weight, jobs)
            if time.time() - T0 > MAX_MIN * 60:
                say("time limit")
                break
    np.savez_compressed(f"{OUT}/oi7_sigs.npz", d64=np.stack([s[0] for s in sigs]), d256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]))
    say("done:", len(rows), "photos in", shard, "shards", dict(kept), "| child gate", dict(dropped))


main()
