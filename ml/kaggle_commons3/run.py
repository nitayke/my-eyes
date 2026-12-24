"""Kaggle CPU job (no GPU quota), ~2 h: a third pull of adult photos from Wikimedia Commons for the long distillation: nudity, and what is easily taken for it
(sheer clothes, lingerie, thongs, swimwear, stage shows).
Why: at 99.5% nudity recall the phone model misses the rare kinds (sheer lingerie, close-ups, black-and-white, topless women in the street). The training has ~3k real
nude photos; the teachers know these kinds, so the photos need no labels: the teachers score every view online.

Safety, as in ml/fetch_commons.py and fetch_explicit_test.py, only stricter: a category or file name that hints at age, family, school or naturism is skipped; free licenses
only; no public events where families walk around; then the SigLIP gate runs here on every photo: p_child >= 0.05 is thrown away unviewed and never leaves this kernel.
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
MAX_MIN, PER_SERIES = 300, 8
GROUPS = [  # (group, how many, sampling weight, root categories), filled in order
    ("explicit", 2500, 5, ["Vulva", "Female genitalia", "Human vulva", "Human penis", "Erect human penis", "Human scrotum", "Human sexual intercourse", "Oral sex", "Masturbation",
                           "Female masturbation", "Sex positions", "Human anus"]),
    ("sheer", 2500, 5, ["See-through clothing", "Transparent clothing", "Women wearing see-through clothing", "Sheer clothing", "Wet T-shirt contests", "Nipples through clothing"]),
    ("protest", 1500, 5, ["FEMEN", "Topless protests", "Topfreedom"]),
    ("nude_women", 9000, 5, ["Nude women", "Topless women", "Female toplessness", "Nude standing women", "Nude women lying", "Nude women sitting", "Nude photographs of women",
                             "Nude portrait photographs of women", "Women with bare breasts", "Female breasts", "Nude glamour photography", "Erotic photography", "Nude photography"]),
    ("nude_men", 3500, 5, ["Nude men", "Nude standing men", "Nude men lying", "Nude men sitting", "Nude photographs of men", "Nude portrait photographs of men"]),
    ("thong", 1500, 3, ["Thongs (clothing)", "G-strings", "Women wearing thongs", "Female buttocks", "Human female buttocks"]),
    ("lingerie", 3000, 3, ["Women wearing lingerie", "Lingerie models", "Lingerie", "Women wearing panties", "Women wearing bras", "Women wearing stockings", "Glamour photography"]),
    ("stage", 1500, 2, ["Striptease", "Strippers", "Go-go dancing", "Pole dancing", "Burlesque performers", "Neo-burlesque"]),
    ("bikini", 3000, 2, ["Bikinis", "Women wearing bikinis", "Women wearing swimsuits", "One-piece swimsuits"]),
]
BLOCK = re.compile(r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|son\b|daughter|mother|father|pregnan|paint|sculpt|statue|drawing|"
                   r"illustrat|art\b|artwork|engraving|fresco|mosaic|relief|lithograph|print|manuscript|icon|under ?age|loli|pedo|paedo|student|pupil|juvenil|puberty|circumcis|"
                   r"toddler|diagram|cartoon|comic|hentai|anime|sketch|anatom|medical|disease|surgery|infect|wart|herpes|syphil|lesion|injur|torture|video|animation|ultrasound|"
                   r"x-ray|mri\b|bike ride|parade|festival|carnival|breastfeed|lactat|nursing|birth|college|cheerlead|gymnast|ballet|pageant|scout|camp\b|\b1[0-7][ -]?years?", re.I)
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


def api(**kw):
    b = fetch(API + "?" + urllib.parse.urlencode(dict(kw, format="json", maxlag=5)))
    return json.loads(b) if b else {}


def members(cat, kind):
    out, cont = [], {}
    while True:
        d = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype=kind, cmlimit=500, **cont)
        out += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            return out
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}


def files_under(roots, ex, depth=3, cap=60000):
    """Titles under the roots, level by level."""
    seen, files, level = set(), {}, list(roots)
    for d in range(depth + 1):
        level = [c for c in dict.fromkeys(level) if c not in seen and not BLOCK.search(c)]
        seen.update(level)
        for got in ex.map(lambda c: members(c, "file"), level):
            files.update((t, None) for t in got if not BLOCK.search(t))
        if d == depth or len(files) >= cap or time.time() - T0 > 100 * 60:
            break
        level = [s.split(":", 1)[1] for got in ex.map(lambda c: members(c, "subcat"), level) for s in got]
    return list(files), len(seen)


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def series(title):
    stem = os.path.splitext(fname(title))[0].lower()
    return re.sub(r"[\W_\d]+$", "", stem) or stem


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def info(titles):
    d = api(action="query", prop="imageinfo", titles="|".join(titles), iiprop="url|mime|extmetadata", iiextmetadatafilter="LicenseShortName", iiurlwidth=500)
    out = []
    for p in d.get("query", {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        if ii.get("mime") in ("image/jpeg", "image/png") and OK_LICENSE.match(lic) and ii.get("thumburl"):
            out.append((p["title"], ii["thumburl"], lic))
    return out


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
    gate, rng = Gate(), random.Random(7)
    rows, sigs, kept, dropped, taken, shard = [], [], Counter(), Counter(), set(), 0
    with ThreadPoolExecutor(8) as ex:
        for g, count, weight, roots in GROUPS:
            titles, ncat = files_under(roots, ex)
            fresh = [t for t in titles if t not in taken and h(fname(t)) not in names and h(series(t)) not in keys]
            rng.shuffle(fresh)
            per, some = Counter(), []
            for t in fresh:  # a few photos of every shoot
                per[series(t)] += 1
                if per[series(t)] <= PER_SERIES:
                    some.append(t)
            some = some[:int(count * 1.7)]  # part of them has no free license or fails
            taken.update(some)
            got = [x for part in ex.map(info, [some[k:k + 50] for k in range(0, len(some), 50)]) for x in part][:count]
            say(f"group {g}: {ncat} categories, {len(titles)} files, {len(fresh)} new, {len(per)} series; asked about {len(some)}, {len(got)} free photos")
            for k in range(0, len(got), 1000):
                ok = [x for x in ex.map(get, got[k:k + 1000]) if x[1] is not None]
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
                say(f"  {g}: kept {kept[g]}, child gate {dropped[g]}, failed downloads {len(got[k:k + 1000]) - len(ok)} of the last {len(got[k:k + 1000])}")
                if time.time() - T0 > MAX_MIN * 60:
                    break
            if time.time() - T0 > MAX_MIN * 60:
                say("time limit")
                break
    np.savez_compressed(f"{OUT}/oi7_sigs.npz", d64=np.stack([s[0] for s in sigs]), d256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]))
    say("done:", len(rows), "photos in", shard, "shards", dict(kept), "| child gate", dict(dropped))


main()
