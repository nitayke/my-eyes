"""Kaggle CPU job (free, ~1.5 h; run.py is written by make.py, do not edit it): paintings and drawings of nude adults, and pin-up art, from Wikimedia Commons (25 Dec 2026).

Why: the labels of 25 Dec tell the teachers of ~3,000 drawings, statues and posters that they are not nude (the old teachers gave nudity .1-.99 to elephants, plants and maps). Without drawn nudity as the other
side they would learn "art is never nude"; the guide counts drawn nudity.
Safety: names and categories that hint at age, family, cupids or saints are skipped, and so are painters known for young models; free licenses only; then a zero-shot SigLIP gate for photos and for paintings:
p_child >= .05 in either is thrown away unviewed and never leaves this kernel. Labels: ml/sheet_round.py --art. Not used: statues (the guide does not speak of them), anime.
Output: oi10_0.bin + rows_oi10.json (a pack for the trainings), oi10_sigs.npz (hashes for the leak check on the PC), hard_rows.json + hard_look.tar (ml/build_hard.py).
"""
import base64
import csv  # noqa: F401
import glob
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

CODE, LAST = __CODE__, __LAST__
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0 = time.time()
ROOT, OUT, ANNOT, TMP = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working"), "", os.environ.get("HP_TMP", "/tmp")
MAX_MIN, FETCH_MIN = 170, float(os.environ.get("HP_FETCH_MIN", 95))
LOOK, COLD = 5000, 5000
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "research-dataset-builder/0.2 (offline classifier training)"}
PER_SERIES, PER_MIN = 6, 9.5  # the API lets one address send 10 requests a minute
GROUPS = [  # (kind, at most, {category tree: how many requests of 50})
    ("pinup", 350, {"Pin-up-art": 5, "Raphael Kirchner": 5, "Corsets in art": 3, "Corset advertisements": 3, "Swimwear in art": 3, "Bikinis in art": 2, "Lingerie in art": 2, "Underwear in art": 3}),
    ("nude_men", 160, {"Paintings of nude males": 4, "Nude males in drawings": 4}),
    ("nude_women", 900, {"Paintings of nude females": 8, "Drawings of nude women": 8, "Nude women in art": 14, "Nude females in drawings": 4, "Illustrations of nude women": 4, "20th-century nude paintings": 4,
                         "Paintings of topless sitting women": 4, "Topless standing women in art": 4, "Paintings of nude reclining females": 4, "20th-century paintings of nude standing females": 5,
                         "Female human buttocks in paintings": 2, "Engravings of nude females": 3}),
]
BLOCK = re.compile(r"child|girl|boy|teen|kid\b|kids|baby|babies|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|\bson\b|daughter|mother|father|pregnan|sculpt|statue|figurine|relief|bronze|marble|"
                   r"terracotta|\bbust\b|coin|medal|vase|potter|amphora|manuscript|icon\b|under ?age|loli|pedo|paedo|student|pupil|juvenil|puberty|circumcis|toddler|diagram|comic|hentai|anime|manga|anatom|"
                   r"medical|disease|surgery|injur|tortur|rape|martyr|video|animation|birth|nursing|breastfeed|lactat|putt[oi]|cupid|cherub|\bamor\b|\beros\b|angel|psyche|ganymed|hylas|hyacinth|narciss|ephe[bv]|"
                   r"kouros|madonna|\bchrist\b|jesus|holy|saint|nativity|massacre|innocen|eden|zoolog|tahit|polynes|samoa|balthus|schiele|gauguin|\btuke\b|fr[aä]nzi|marzella|heckel|pechstein|otto m[uü]ller|"
                   r"larsson|bouguereau|munch|peel\b|coleman|ovenden|eakins|gloeden|pl[uü]schow|galdi|koch\b|carroll|photograph|photo\b|\b1[0-7][ -]?years?|nymphet|kirchner, ernst|ernst ludwig kirchner|"
                   r"m[aä]dchen|knabe|\bkind(er|es)?\b|kindheit|\bjunge[rnms]?\b|jugend|enfant|\bfilles?\b|fillette|gar[cç]on|\bjeunes?\b|bambin|fanciull|ragazz|\bgiovan|\bni[nñ][oa]s?\b|muchach|\bjoven|"
                   r"menin[oa]|meisje|jongen|\bjonge\b|dziew|ch[lł]op|девоч|девуш|мальчик|реб[её]н|\bдет|\bюн|подрост|\bpige|\bdreng|flick(a|or)|\bpojk|\bjente|\bgutt|\bung\b|\bunge\b|tytt[oö]|poika|"
                   r"少女|少年|女孩|男孩|子供|こども|童|소녀|소년|아이|נער|ילד", re.I)
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? ?[0-9.]*)", re.I)


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


__SETUP__
class Gate:
    """Zero-shot SigLIP twice: the three questions of every other fetch, and the same for paintings and drawings. The higher p_child counts."""
    SETS = (["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."],
            ["This is a painting of a child.", "This is a painting of a baby angel or a cupid.", "This is a drawing of a naked child.",
             "This is a painting of an adult woman.", "This is a painting of an adult man.", "This is a drawing of a naked woman.", "This is a drawing of a naked man.", "This is a picture with no people."])

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        name = "google/siglip-base-patch16-224"
        self.model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
        self.feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output
        self.t = []
        with torch.inference_mode():
            for p in self.SETS:
                t = self.feats(self.model.get_text_features(**proc(text=p, padding="max_length", max_length=64, return_tensors="pt")))
                self.t.append(t / t.norm(dim=-1, keepdim=True))
        self.scale = float(self.model.logit_scale.exp())

    def __call__(self, blobs):
        out = []
        with torch.inference_mode():
            for k in range(0, len(blobs), 32):
                x = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)) for b in blobs[k:k + 32]])
                e = self.feats(self.model.get_image_features(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5))
                e = e / e.norm(dim=-1, keepdim=True)
                a, b = (torch.softmax(e @ t.T * self.scale, -1) for t in self.t)
                out.append(torch.stack([torch.maximum(a[:, 0], b[:, :3].sum(1)), a[:, 2]], 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))


__SIGNATURE__
GATE, NEXT, STEP = threading.Lock(), [0.0], [float(os.environ.get("HP_STEP", 1.0))]


def fetch(url, tries=6):
    """One request at a time for the whole job, at least STEP seconds apart. A 429 stops everybody for as long as the server asks (it asks for 10 minutes) and doubles STEP: until 25 Dec 2026 six
    threads asked again after a minute at most, and the picture server refused everything from then on."""
    for k in range(tries):
        with GATE:
            time.sleep(max(0.0, NEXT[0] - time.time()))
            NEXT[0] = time.time() + STEP[0]
            try:
                return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read()
            except urllib.error.HTTPError as e:
                if e.code in (400, 404):
                    return None
                wait = float(e.headers.get("Retry-After") or 0) or 2.0 ** k
                if e.code == 429:
                    STEP[0] = min(8.0, STEP[0] * 2)
                    say(f"the server asks to wait {wait:.0f} s; from now on {STEP[0]:.0f} s between requests")
                NEXT[0] = time.time() + wait + 5
            except OSError:
                NEXT[0] = time.time() + 2.0 ** k
    return None


LASTQ = [0.0]


def ask(**q):
    for _ in range(3):
        time.sleep(max(0.0, LASTQ[0] + 60 / PER_MIN - time.time()))
        LASTQ[0] = time.time()
        b = fetch(API + "?" + urllib.parse.urlencode(dict(action="query", format="json", **q)))
        r = json.loads(b) if b else {}
        if "query" in r or "batchcomplete" in r:
            return r.get("query", {})
        say("the catalogue answered:", str(r)[:160])
    return {}


def pages(tree, n):
    total = ask(list="search", srsearch=f'deepcat:"{tree}" filetype:bitmap', srnamespace=6, srlimit=1, srinfo="totalhits", srprop="").get("searchinfo", {}).get("totalhits", 0)
    at = list(range(0, min(total, 9950), 50))
    return total, random.sample(at, min(n, len(at)))


def sample(tree, start):
    return list(ask(generator="search", gsrsearch=f'deepcat:"{tree}" filetype:bitmap', gsrnamespace=6, gsrlimit=50, gsroffset=start, prop="imageinfo|categories",
                    iiprop="url|mime|extmetadata", iiextmetadatafilter="LicenseShortName", iiurlwidth=500, cllimit=500, clshow="!hidden").get("pages", {}).values())


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def series(title):
    stem = os.path.splitext(fname(title))[0].lower()
    return re.sub(r"[\W_\d]+$", "", stem) or stem


def h(s, n=12):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def usable(p):
    ii = (p.get("imageinfo") or [{}])[0]
    lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
    if ii.get("mime") not in ("image/jpeg", "image/png") or not OK_LICENSE.match(lic) or not ii.get("thumburl"):
        return None
    if any(BLOCK.search(x) for x in [p["title"]] + [c["title"][9:] for c in p.get("categories", [])]):
        return None
    return p["title"], ii["thumburl"], lic


def get(item):
    b = fetch(item[1])
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((448, 448))
        o = io.BytesIO()
        im.save(o, "JPEG", quality=88)
        return item, o.getvalue()
    except Exception:  # noqa: BLE001
        return item, None


gate = Gate()
used = json.load(open(one("commons_used.json")))
names, keys = set(used["names"]), set(used["series"])
if len(names) < 4000:
    raise SystemExit("the list of used photos is not complete")
net = ts.load_net(one("f30b.pt")).eval().to(memory_format=torch.channels_last)
last = np.load(io.BytesIO(base64.b85decode(LAST)))
w, b0 = torch.tensor(last["w"]), torch.tensor(last["b"])
few = ThreadPoolExecutor(4)
name = "oi10"
random.seed(12)
seen, rows, sigs, phone, kept, dropped, blocked, per, off = set(), [], [], {}, Counter(), Counter(), Counter(), Counter(), 0
big = open(f"{OUT}/{name}_0.bin", "wb")


def flush(g, jobs):
    global off
    got = [x for x in (j.result() for j in jobs) if x[1] is not None]
    for ((title, _, lic), data), (pc, pn) in zip(got, gate([x[1] for x in got])):
        if not pc < 0.05:
            dropped[g] += 1
            continue
        i = h(title, 16)
        im = Image.open(io.BytesIO(data)).convert("RGB")
        with torch.inference_mode():
            z, f = net((ts.to_u8(ts.letterbox(im))[None].float() / 255).to(memory_format=torch.channels_last), logits=True, return_feat=True)
            s = torch.sigmoid(torch.stack([z[:, :6], net.head[1](net.head[0](f)) @ w.T + b0])).numpy()[:, 0]
        big.write(data)
        rows.append(dict(path=f"/kaggle/tmp/oi/{i}.jpg", src="art_pack_" + g, trusted=False, p_child=round(float(pc), 4), p_none=round(float(pn), 4), title=title, license=lic, img=[f"{name}_0.bin", off, len(data)]))
        off += len(data)
        sigs.append(signature(im))
        phone[i] = dict(f30b=[round(float(v), 4) for v in s[0]], f30g=[round(float(v), 4) for v in s[1]])
        kept[g] += 1
    say(f"  {g}: kept {kept[g]}, child gate {dropped[g]}, failed downloads {len(jobs) - len(got)} of the last {len(jobs)}")


with ThreadPoolExecutor(2) as ex:
    for g, most, trees in GROUPS:
        jobs = []
        for tree, n in trees.items():
            if kept[g] + len(jobs) >= most or time.time() - T0 > FETCH_MIN * 60:
                break
            total, starts = pages(tree, n)
            new = found = 0
            for start in starts:
                for q in sample(tree, start):
                    t = q["title"]
                    if t in seen:
                        continue
                    seen.add(t)
                    found += 1
                    x = usable(q)
                    if x is None or h(fname(t)) in names or h(series(t)) in keys or per[series(t)] >= PER_SERIES:
                        blocked[g] += x is None
                        continue
                    per[series(t)] += 1
                    new += 1
                    jobs.append(ex.submit(get, x))
                if kept[g] + len(jobs) >= most * 1.3 or time.time() - T0 > FETCH_MIN * 60:
                    break
                if len(jobs) >= 200:
                    flush(g, jobs)
                    jobs = []
            say(f"{g} / {tree}: {total} files in the tree, {found} new ones seen, {new} taken; not usable so far {blocked[g]}")
        if jobs:
            flush(g, jobs)
big.close()
json.dump(rows, open(f"{OUT}/rows_{name}.json", "w"))
np.savez_compressed(f"{OUT}/{name}_sigs.npz", h64=np.stack([s[0] for s in sigs]), h256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]).astype(np.uint8), paths=np.array([r["path"] for r in rows]))
say(f"{len(rows)} pictures kept, {off / 1e6:.0f} MB; child gate {dict(dropped)}")
del gate

__TEACHER__
