"""New photos for the locked test set (26 Dec 2026). Collects and checks only: no labeling, nothing is shown.

Group A (nude_women, nude_men): adult photos from Wikimedia Commons. Group B (women, men): CC photos from Openverse, never Wikimedia.
Every photo that any training or test set used is skipped (file name / id, and photo series). Safety, in this order: free license, the BLOCK word lists
(all the lists of the other fetch scripts together) on title, categories, tags and description, then the SigLIP child gate on the `pending` folder
(p_child >= .05 in A, >= .15 in B is deleted unviewed). Then near-copies are dropped (the three conditions of ml/test_leak.py). Resumable.

    ml/.venv/Scripts/python ml/fetch_test_more.py [--trial 15]
Commons thumbnails are asked at 960 px, a standard width (other widths are limited very strictly since 2026), and saved at 640.
Writes ml/data/test_more/<group>/*.jpg, rows.jsonl, removed.jsonl, stats.json.
"""
import argparse
import ast
import glob
import hashlib
import html
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import series  # noqa: E402
from test_leak import COLOR_TOL, FINE_BITS, LEAK_BITS, POP, signature  # noqa: E402

ROOT = "ml/data/test_more"
PENDING = ROOT + "/pending"
UA = {"User-Agent": "research-dataset-builder/0.2 (offline classifier training)"}
API = "https://commons.wikimedia.org/w/api.php"
OV = "https://api.openverse.org/v1/images/"
TARGET = {"nude_women": 1000, "nude_men": 450, "men": 600, "women": 1000}
THR = {"nude_women": 0.05, "nude_men": 0.05, "men": 0.15, "women": 0.15}
FLOOR, BLOCK_SIZE = 250_000_000, 300
PER_SERIES, PER_AUTHOR = 3, 8
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? ?[0-9.]*)", re.I)


def block_of(path):
    """The BLOCK pattern of another script, read from its source (the Kaggle scripts cannot be imported)."""
    for n in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BLOCK":
            return ast.literal_eval(n.value.args[0])
    raise SystemExit("no BLOCK in " + path)


# the art list also blocks the word "photo", which would drop every photograph
BLOCK = re.compile("|".join([
    block_of("ml/fetch_commons.py"), block_of("ml/kaggle_commons3/run.py"),
    block_of("ml/kaggle_commons_art/template.py").replace("photograph|photo\\b|", ""),
    r"aged? ?1[0-7]\b|\b1[0-7][ -]?(yr|yo\b|y\.o|jahr|ans\b|a\u00f1os)|high ?school|\bprom\b|doll|mannequin|figurine|\bwax\b|render|\b3d\b|ai[- ]generated|midjourney|"
    r"stable diffusion|dall-?e|ethnograph|tribal",
]), re.I)
CLOSE = re.compile(r"close-?up|macro|erect|masturbat|ejacul|semen|intercourse|coitus|sex acts?|sexual (act|activity|position)|fellatio|cunnilingus|handjob|penetrat|dildo|sex toy|urinat|bdsm|bondage", re.I)
GENITAL = re.compile(r"penis|penile|phallus|scrot|testic|testes|genital|glans|foreskin|vulva|vagina|labia|clitor|\banus\b|\banal\b|pubic", re.I)
POSE = re.compile(r"standing|sitting|lying|kneeling|full[- ]?(body|length|frontal)|from behind|reclining|nude (men|males?) (on|in|at)", re.I)
NUDE = re.compile(r"nude|nudity|naked|topless|breast|buttock|\bakt\b|desnud|\bnu(e|es)?\b|nackt", re.I)
FEMALE = re.compile(r"wom[ae]n|female|breast|lady|ladies|frau|femme|mujer|donna", re.I)
MALE = re.compile(r"\bmen\b|\bman\b|\bmale|\bmann\b|homme|hombre|uomo", re.I)

TREES = {
    "nude_women": ["Nude women", "Topless women", "Photographs of nude women", "Female toplessness", "Nude women sitting", "Erotic photography", "Nude women in nature",
                   "Nude women outdoors", "Topless women outdoors", "Nude women lying", "Femen", "Topless female protesters", "Nudity in demonstrations and protests",
                   "Burlesque", "Female human buttocks"],
    "nude_men": ["Nude men", "Photographs of nude men", "Nude men sitting", "Nude men outdoors", "Nude men in nature", "Nude men from behind", "Nudity in demonstrations and protests"],
}
QUERIES = {
    "men": ["man surfing", "shirtless hiker", "male swimmer", "man diving pool", "man kayaking", "shirtless football", "triathlon man", "man on the beach summer",
            "man wrestling match", "man rock climbing", "man cycling", "man fishing boat", "man office", "businessman portrait", "man cooking", "man wedding suit",
            "man playing tennis", "man yoga", "man skateboarding", "old man portrait", "man street style", "man reading", "male athlete running", "man waterfall swim"],
    "women": ["woman summer dress", "woman hiking", "evening gown", "yoga woman", "tank top woman", "street style woman", "volleyball player woman", "woman office portrait",
              "woman running marathon", "woman tennis player", "woman cycling", "woman cooking kitchen", "woman reading park", "woman party dress", "female athlete track",
              "woman gardening", "woman shopping", "woman graduation gown adult", "woman kayaking", "woman dancing salsa", "woman jacket autumn", "woman swimming pool",
              "woman picnic", "woman concert audience", "woman fashion week", "woman rock climbing", "woman travel city", "woman cocktail evening"],
}


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def series_of(title):
    return series(os.path.splitext(fname(title))[0])


def key(r):
    return r.get("id") or r.get("title")


def jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []


LOCK = threading.Lock()
PAUSE = threading.Event()  # set while the gate runs: group B waits
B_FLOOR = 330_000_000  # group B leaves this much disk for group A


def append(p, row):
    with LOCK, open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


T0 = time.time()


def say(*a):
    print(f"[{time.strftime('%H:%M')}]", *a, flush=True)


STATS = json.load(open(ROOT + "/stats.json")) if os.path.exists(ROOT + "/stats.json") else {}


def count(group, what, n=1):
    g = STATS.setdefault(group, {})
    g[what] = g.get(what, 0) + n


def save_stats():
    with LOCK:
        json.dump({g: dict(v) for g, v in list(STATS.items())}, open(ROOT + "/stats.json", "w"), indent=0)


LAST = {}
IMG_GAP = [4.0]  # seconds between pictures; 6 after a 429


def fetch(url, kind, gap, tries=4):
    """One request at a time. `gap` seconds between requests of a kind; a 429 stops everything for as long as the server asks."""
    for k in range(tries):
        time.sleep(max(0.0, LAST.get(kind, 0) + gap - time.time()))
        LAST[kind] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            count("net", f"http_{e.code}_{kind}")
            if e.code in (400, 401, 403, 404, 410):
                return None
            wait = float(e.headers.get("Retry-After") or 0) or (60 if e.code == 429 else 5) * 2 ** k
            if kind == "ov" and wait > 900:
                raise DayOver(f"Openverse asks to wait {wait:.0f} s")
            if kind == "img" and e.code == 429:
                IMG_GAP[0] = 6.0
                w = re.search(r"/(\d+)px-", url)  # the width only: a picture is never named in the log
                say("429 for width", w.group(1) if w else "original", "| retry-after", e.headers.get("Retry-After"), "|",
                    re.sub(r"https?://\S+", "<url>", e.read(600).decode("utf-8", "replace")).replace("\n", " ")[-250:])
            say(f"HTTP {e.code} ({kind}), waiting {wait:.0f} s")
            count("net", "waited_s", int(wait))
            save_stats()
            time.sleep(wait + 3)
        except (OSError, ValueError):
            count("net", "errors_" + kind)
            time.sleep(3 * 2 ** k)
    return None


class DayOver(Exception):
    pass


def free():
    return shutil.disk_usage(ROOT).free


class Used:
    """Everything that a training or test set already has."""

    def __init__(self):
        self.names, self.series, self.hashes, self.hseries, self.c3, self.ov = set(), set(), set(), set(), set(), set()
        for p in ["ml/data/commons/labels.jsonl", "ml/data/ext_commons2/labels.jsonl", "ml/data/nude_test/labels.jsonl", "ml/data/explicit_test/labels.jsonl",
                  "ml/data/explicit_test/pool.jsonl", "ml/data/nude_test_hr/labels.jsonl"]:
            for r in jsonl(p):
                stem = os.path.splitext(os.path.basename(r["path"].replace("\\", "/")))[0]
                self.names.add(stem.lower() + ".jpg")
                self.series.add(series(stem))
                if r.get("title"):
                    self.names.add(fname(r["title"]).lower())
                    self.series.add(series_of(r["title"]))
        for p in ["ml/out/commons3/soft_labels_oi7.json", "ml/out/auto/commons_used/soft_labels_oi7.json"]:
            for r in json.load(open(p, encoding="utf-8")):
                self.c3.add(os.path.basename(r["path"]))
                if r.get("title"):
                    self.c3.add(f"c3_{h(r['title'])}.jpg")
                    self.series.add(series_of(r["title"]))
        for p in glob.glob("ml/out/*/commons_used.json"):
            d = json.load(open(p))
            self.hashes |= set(d["names"])
            self.hseries |= set(d["series"])
        for p in ["ml/data/openverse/meta.jsonl", "ml/data/ext_openverse_nude/meta.jsonl", "ml/data/ext_explicit_train/meta.jsonl"]:
            self.ov |= {r["id"] for r in jsonl(p)}

    def commons(self, title):
        s = series_of(title)
        return (fname(title).lower() in self.names or f"c3_{h(title)}.jpg" in self.c3 or h(fname(title)) in self.hashes
                or s in self.series or h(s) in self.hseries)


class Book:
    """What this collection has: photos waiting for the gate, kept, removed."""

    def __init__(self):
        self.seen, self.per_series, self.per_author = set(), Counter(), Counter()
        self.pending, self.kept = Counter(), Counter()
        for r in jsonl(ROOT + "/rows.jsonl"):
            self.add(r, self.kept)
        done = {key(r) for r in jsonl(ROOT + "/rows.jsonl") + jsonl(ROOT + "/removed.jsonl")}
        self.seen |= done
        for r in jsonl(ROOT + "/pending.jsonl"):
            if key(r) not in done and os.path.exists(r["path"]):
                self.add(r, self.pending)

    def add(self, r, where):
        self.seen.add(key(r))
        self.per_series[r["series"]] += 1
        self.per_author[r["author"]] += 1
        where[r["group"]] += 1

    def room(self, series_key, author):
        return self.per_series[series_key] < PER_SERIES and self.per_author[author] < PER_AUTHOR

    def fill(self, g):
        return (self.kept[g] + 0.88 * self.pending[g]) / TARGET[g]


def plain(s):
    return html.unescape(re.sub(r"<[^>]*>", " ", s or "")).strip()


def commons(**q):
    b = fetch(API + "?" + urllib.parse.urlencode(dict(action="query", format="json", **q)), "api", 60 / 9)
    return json.loads(b).get("query", {}) if b else {}


def thumb(ii):
    """A thumbnail of a standard width, never the original file (Commons limits originals hard): 960 px, or 500 px for a picture that is narrower; None at 500 px or less."""
    url = ii["thumburl"].split("?")[0]
    if re.search(r"/\d+px-[^/]*$", url):
        return url
    m = re.match(r"(.*/wikipedia/commons)/(\w/\w\w)/([^/?]+)$", ii.get("url", "").split("?")[0])
    if not m or ii.get("width", 0) <= 500:
        return None
    return f"{m[1]}/thumb/{m[2]}/{m[3]}/500px-{m[3]}"


class Commons:
    def __init__(self, group, used, book):
        self.g, self.used, self.book = group, used, book
        self.left, self.turn = {}, 0
        self.trees = list(TREES[group])

    def listing(self):
        """The next 50 photos of the next category tree, as candidates that pass the license and the word lists; None when every tree is used up."""
        while self.trees:
            tree = self.trees[self.turn % len(self.trees)]
            if tree not in self.left:
                d = commons(list="search", srsearch=f'deepcat:"{tree}" filetype:bitmap -hastemplate:"Artwork"', srnamespace=6, srlimit=1, srinfo="totalhits", srprop="")
                total = d.get("searchinfo", {}).get("totalhits", 0)
                self.left[tree] = random.sample(range(0, min(total, 9950), 50), len(range(0, min(total, 9950), 50)))
                say(f"tree {tree}: {total} files")
            if not self.left[tree]:
                self.trees.remove(tree)
                continue
            self.turn += 1
            d = commons(generator="search", gsrsearch=f'deepcat:"{tree}" filetype:bitmap -hastemplate:"Artwork"', gsrnamespace=6, gsrlimit=50, gsroffset=self.left[tree].pop(), prop="imageinfo",
                        iiprop="url|size|mime|user|extmetadata", iiextmetadatafilter="LicenseShortName|Artist|ImageDescription|ObjectName|Categories", iiurlwidth=960)
            return [c for c in (self.check(p, tree) for p in d.get("pages", {}).values()) if c]
        return None

    def check(self, p, tree):
        g, t = self.g, p["title"]
        if t in self.book.seen:
            return None
        self.book.seen.add(t)
        count(g, "listed")
        ii = (p.get("imageinfo") or [{}])[0]
        meta = {k: plain(str(v.get("value", ""))) for k, v in ii.get("extmetadata", {}).items()}
        lic = meta.get("LicenseShortName", "")
        if ii.get("mime") not in ("image/jpeg", "image/png") or not ii.get("thumburl"):
            return count(g, "skip_type")
        if not OK_LICENSE.match(lic):
            return count(g, "skip_license")
        cats = meta.get("Categories", "").split("|")
        texts = [t, meta.get("ObjectName", ""), meta.get("ImageDescription", "")] + cats
        if not meta.get("Categories"):
            return count(g, "skip_no_categories")
        if any(BLOCK.search(x) for x in texts):
            return count(g, "skip_block")
        if any(CLOSE.search(x) for x in texts) or GENITAL.search(t) or (any(GENITAL.search(x) for x in texts) and not any(POSE.search(x) for x in texts)):
            return count(g, "skip_genital_or_act")
        own = [x for x in texts if x]
        if not any(NUDE.search(x) for x in own) or not any((FEMALE if g == "nude_women" else MALE).search(x) for x in own):
            return count(g, "skip_not_nude_or_other_sex")
        if self.used.commons(t):
            return count(g, "skip_used")
        author = (meta.get("Artist") or ii.get("user") or "unknown")[:80].lower()
        s = series_of(t)
        if not self.book.room(s, author):
            return count(g, "skip_series_or_author")
        url = thumb(ii)
        if not url:
            return count(g, "skip_narrow")
        base = ii.get("descriptionurl") or "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))
        return dict(name=f"c3_{h(t)}", url=url, row=dict(group=g, title=t, category=tree, author=author, license=lic, page=base, series=s))


class Openverse:
    def __init__(self, group, used, book):
        self.g, self.used, self.book = group, used, book
        self.queries = [(q, 1) for q in random.sample(QUERIES[group], len(QUERIES[group]))]

    def listing(self):
        if not self.queries:
            return None
        q, page = self.queries.pop(0)
        url = OV + "?" + urllib.parse.urlencode(dict(q=q, license="by,by-sa,cc0,pdm", page_size=20, page=page, excluded_source="wikimedia"))
        b = fetch(url, "ov", 4.0)
        count("net", "openverse_requests")
        if not b:
            count("net", "openverse_failed")
            if STATS["net"]["openverse_failed"] > 8:
                raise DayOver("Openverse refuses requests")
            return []
        d = json.loads(b)
        if page < min(10, d.get("page_count") or 0):
            self.queries.append((q, page + 1))
        return [c for c in (self.check(r, q) for r in d.get("results") or []) if c]

    def check(self, r, q):
        g = self.g
        if r["id"] in self.book.seen:
            return None
        self.book.seen.add(r["id"])
        count(g, "listed")
        if r.get("license") not in ("by", "by-sa", "cc0", "pdm"):
            return count(g, "skip_license")
        if r.get("source") == "wikimedia" or (r.get("width") or 999) < 320 or (r.get("height") or 999) < 320:
            return count(g, "skip_type")
        texts = [r.get("title") or "", r.get("description") or ""] + [t.get("name", "") for t in r.get("tags") or []]
        if r.get("mature") or any(BLOCK.search(x) for x in texts):
            return count(g, "skip_block")
        if r["id"] in self.used.ov:
            return count(g, "skip_used")
        author = (r.get("creator") or "unknown")[:80].lower()
        title = r.get("title") or ""
        stem = re.sub(r"[^\w.-]", "_", title)[:80]
        s = f"ov/{author}/{series(stem) if stem else r['id']}"
        if not self.book.room(s, author):
            return count(g, "skip_series_or_author")
        u = r["url"]
        if "staticflickr.com" in u:
            u = re.sub(r"_b\.jpg$", "_z.jpg", u)
        return dict(name=r["id"], url=u, row=dict(group=g, id=r["id"], title=title, query=q, author=author, license=f"{r['license']} {r.get('license_version') or ''}".strip(),
                                                  page=r.get("foreign_landing_url"), series=s))


def download(c, book):
    r = c["row"]
    if not book.room(r["series"], r["author"]):
        return count(r["group"], "skip_series_or_author")
    b = fetch(c["url"], "img", IMG_GAP[0], tries=3) if r["group"].startswith("nude") else fetch(c["url"], "ovimg", 3.0, tries=3)
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        im.thumbnail((640, 640), Image.LANCZOS)
        if min(im.size) < 160:
            return count(r["group"], "skip_small")
        path = f"{PENDING}/{c['name']}.jpg"
        im.save(path, "JPEG", quality=86)
    except Exception:  # noqa: BLE001
        return count(r["group"], "failed_download")
    r = dict(r, path=path, width=im.width, height=im.height)
    append(ROOT + "/pending.jsonl", r)
    book.add(r, book.pending)
    count(r["group"], "downloaded")


# ---------------------------------------------------------------- child gate and near-copies (own process: the model's memory is released afterwards)

def references():
    """Signatures of the test and of the training pictures."""
    cache = ROOT + "/refs.npz"
    if not os.path.exists(cache):
        d64, d256, col = [], [], []
        for f in ["ml/out/f27_inputs/test_sigs.npz", "ml/out/commons3/oi7_sigs.npz"] + glob.glob("ml/out/hard/*/oi*_sigs.npz"):
            z = np.load(f)
            d64.append(z["d64" if "d64" in z else "h64"])
            d256.append(z["d256" if "d256" in z else "h256"])
            col.append(z["col"].astype(np.int16))
        local = []
        for d in ["ml/data/commons", "ml/data/ext_commons2", "ml/data/openverse", "ml/data/ext_openverse_nude"]:
            for base, _, fs in os.walk(d):
                local += [os.path.join(base, x) for x in fs if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        say("hashing", len(local), "local training pictures")
        sg = [s for s in map(signature, local) if s is not None]
        d64.append(np.stack([s[0] for s in sg]))
        d256.append(np.stack([s[1] for s in sg]))
        col.append(np.stack([s[2] for s in sg]).astype(np.int16))
        np.savez(cache, d64=np.concatenate(d64), d256=np.concatenate(d256), col=np.concatenate(col))
    z = np.load(cache)
    return [z["d64"], z["d256"], z["col"]]


def near(refs, s):
    c = np.flatnonzero(POP[refs[0] ^ s[0]].sum(1) <= LEAK_BITS)
    return bool(len(c)) and bool(((POP[refs[1][c] ^ s[1]].sum(1) <= FINE_BITS) & (np.abs(refs[2][c] - s[2]).mean(1) <= COLOR_TOL)).any())


def gate():
    import torch
    from transformers import AutoModel, AutoProcessor
    book = Book()
    rows = [r for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"]) and r["path"].startswith(PENDING)]
    rows = list({r["path"]: r for r in rows}.values())
    if not rows:
        return
    refs = references()
    own = [s for s in (signature(r["path"]) for r in jsonl(ROOT + "/rows.jsonl")) if s is not None]
    if own:
        refs = [np.concatenate([refs[i], np.stack([s[i] for s in own]).astype(refs[i].dtype)]) for i in range(3)]
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    name = "google/siglip-base-patch16-224"
    model = AutoModel.from_pretrained(name, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True).eval()
    proc = AutoProcessor.from_pretrained(name, local_files_only=True)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.inference_mode():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = t / t.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())
    for k in range(0, len(rows), 8):
        part = rows[k:k + 8]
        ims = [Image.open(r["path"]).convert("RGB") for r in part]
        with torch.inference_mode():
            e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
            p = torch.softmax(e / e.norm(dim=-1, keepdim=True) @ t.T * scale, -1)[:, 0].tolist()
        for r, pc in zip(part, p):
            g = r["group"]
            why = None
            if not pc < THR[g]:
                why = "gate"
            else:
                s = signature(r["path"])
                if s is None:
                    why = "unreadable"
                elif near(refs, s):
                    why = "near_copy"
                else:
                    refs = [np.concatenate([refs[i], s[i][None].astype(refs[i].dtype)]) for i in range(3)]
            if why:
                os.remove(r["path"])
                append(ROOT + "/removed.jsonl", dict(group=g, title=r.get("title"), id=r.get("id"), why=why))
                count(g, "removed_" + why)
                continue
            path = f"{ROOT}/{g}/{os.path.basename(r['path'])}"
            os.makedirs(f"{ROOT}/{g}", exist_ok=True)
            os.replace(r["path"], path)
            append(ROOT + "/rows.jsonl", dict(r, path=path, p_child=round(pc, 4)))
            count(g, "kept")
        save_stats()


def machine_ready():
    q = ("$o=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory; $h=@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
         "Where-Object { $_.CommandLine -like '*head_feats*' }).Count; \"$o $h\"")
    try:
        o, n = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True, timeout=60).stdout.split()
        return int(o) >= 1.9 * 1024 * 1024 and n == "0", int(o) / 1024 / 1024, int(n)
    except (ValueError, subprocess.SubprocessError):
        return False, 0, -1


def try_gate():
    ok, gb, n = machine_ready()
    if not ok:
        return False
    say("gate starts", f"({gb:.1f} GB free)")
    PAUSE.set()
    time.sleep(8)
    save_stats()
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--gate"])
    STATS.update(json.load(open(ROOT + "/stats.json")))
    PAUSE.clear()
    if r.returncode:
        count("net", "gate_crashes")
        say("gate failed, code", r.returncode)
        time.sleep(60)
        return False
    return True


def status(book):
    return " ".join(f"{g}:{book.kept[g]}+{book.pending[g]}p" for g in TARGET if book.kept[g] or book.pending[g]) + f" disk {free() / 1e6:.0f}MB"


def side_b(srcs, stop):
    """Group B (Openverse) in its own thread: one request at a time to each site, while group A waits for Commons."""
    live = ["men", "women"]
    while live and time.time() < stop and free() >= B_FLOOR:
        live = [g for g in live if srcs[g].book.fill(g) < 1]
        if not live:
            break
        g = min(live, key=lambda x: srcs[x].book.fill(x))
        try:
            cands = srcs[g].listing()
        except DayOver as e:
            say(str(e))
            count("net", "openverse_day_over")
            break
        if cands is None:
            live.remove(g)
            continue
        random.shuffle(cands)
        for c in cands:
            while PAUSE.is_set():
                time.sleep(5)
            if free() < B_FLOOR or time.time() >= stop:
                break
            download(c, srcs[g].book)
    say("group B stops")


def main(until):
    os.makedirs(PENDING, exist_ok=True)
    stop = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + until, "%Y-%m-%d %H:%M"))
    used, book = Used(), Book()
    references()  # hashed now, so that the gate has only its model to load
    srcs = {g: (Commons if g.startswith("nude") else Openverse)(g, used, book) for g in TARGET}
    b = threading.Thread(target=side_b, args=(srcs, stop), daemon=True)
    b.start()
    last_say, last_try = 0.0, 0.0

    def maybe_gate():
        nonlocal book, last_try
        if sum(book.pending.values()) and time.time() - last_try > 150:
            last_try = time.time()
            if try_gate():
                book = refresh(book, srcs)
                say("gated:", status(book))

    live = ["nude_women", "nude_men"]
    while time.time() < stop and free() >= FLOOR:
        live = [g for g in live if book.fill(g) < 1]
        if not live:
            break
        g = min(live, key=book.fill)
        cands = srcs[g].listing()
        if cands is None:
            say(g, "sources used up")
            live.remove(g)
            continue
        random.shuffle(cands)
        for c in cands:
            if free() < FLOOR or time.time() >= stop:
                break
            download(c, srcs[g].book)
            if time.time() - last_say > 60:
                say(status(book))
                save_stats()
                last_say = time.time()
            if sum(book.pending.values()) >= BLOCK_SIZE:
                maybe_gate()
        save_stats()
    b.join(timeout=max(1.0, stop - time.time()) + 120)
    last_try = 0.0
    maybe_gate()
    say("done", status(book), "| disk floor reached" if free() < FLOOR else "")
    save_stats()


def refresh(old, srcs):
    book = Book()
    book.seen |= old.seen
    for s in srcs.values():
        s.book = book
    return book


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true", help="only the child gate and the near-copy check on what is pending")
    ap.add_argument("--until", default="23:59", help="stop downloading at this time of today")
    a = ap.parse_args()
    if a.gate:
        gate()
    else:
        main(a.until)
