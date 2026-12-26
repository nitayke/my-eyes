"""Kaggle CPU job (free; */run.py are written by make_parts.py, do not edit them): phone-size screens with photo boxes for the photo map (ml/cellmap.py), 27 Dec 2026.

The map learned from 652 labeled screens and 2,590 screens with a teacher's labels. Here come tens of thousands of others:
  web   WebUI (biglab/webui-70k): whole web pages as an iPhone shows them, with the place of every element. Photos = <img> of 40 colours and more (the rule of our web test: things on a white ground count), CSS backgrounds of 100 and more, both sides >= 128 px of a 1080 px screen.
  apps  MobileViews (mllmTeam/MobileViews, MIT): Android screens with their view tree, the rules of ml/fetch_mobileviews.py; screens whose tree says nothing about pictures (web views, Flutter) come without boxes, for a teacher.
Boxes that are too uncertain to call a photo or not (too few colours, videos, frames, page-size backgrounds, small pictures) are "ignore". Pages of our web test and apps of the app test are left out.
Output: map_<src>_0.bin (PNG, every 4th pixel of a 1080 px wide screen, 270 x up to 616, what the map gets on the phone) + rows_map_<src>.json: photos and ignore in px of the 1080 screen, photos = None when nobody marked them.
"""
import gzip
import io
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

SRC, SIZE, TEST, MAX_MIN, HALF = __PART__  # "web" or "apps", how many parts (web: zip parts, apps: row groups) to read, hosts or apps of our tests, minutes, (which part, of how many)
NAME = SRC + (str(HALF[0]) if HALF[1] > 1 else "")
Image.MAX_IMAGE_PIXELS = 80_000_000
T0, OUT, TMP = time.time(), os.environ.get("HP_OUT", "/kaggle/working"), os.environ.get("HP_TMP", "/tmp")
UA, HF = {"User-Agent": "Mozilla/5.0 (compatible; image-research)"}, "https://huggingface.co/datasets/"
H = 616  # rows of the map's input: 2,464 px of a 1080 px wide screen


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def colours(px, b):
    a = px[b[1]:b[3]:6, b[0]:b[2]:6].reshape(-1, 3) >> 5
    return len(np.unique(a[:, 0].astype(int) * 64 + a[:, 1] * 8 + a[:, 2]))


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


# ---------------------------------------------------------------- web pages

class Parts(io.RawIOBase):
    """A zip cut into .001 .002 ..., read over HTTP: only for its table of contents."""

    def __init__(self, urls):
        self.u, self.n, self.p = urls, [], 0
        for u in urls:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={**UA, "Range": "bytes=0-0"}), timeout=60)
            self.n.append(int(r.headers["Content-Range"].split("/")[1]))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else sum(self.n) + o
        return self.p

    def readinto(self, b):
        k, start, n = 0, self.p, min(len(b), sum(self.n) - self.p)
        if n <= 0:
            return 0
        while start >= self.n[k]:
            start, k = start - self.n[k], k + 1
        n = min(n, self.n[k] - start)
        for q in range(6):
            try:
                d = urllib.request.urlopen(urllib.request.Request(self.u[k], headers={**UA, "Range": f"bytes={start}-{start + n - 1}"}), timeout=180).read()
                break
            except OSError:
                time.sleep(5 * (q + 1))
        b[:len(d)] = d
        self.p += len(d)
        return len(d)


def member(f, off, size, method):
    f.seek(off)
    head = f.read(30)
    a, b = struct.unpack("<HH", head[26:30])
    f.seek(off + 30 + a + b)
    d = f.read(size)
    return zlib.decompress(d, -15) if method == 8 else d


def web_page(job):
    try:
        return page_windows(job)
    except Exception as e:  # noqa: BLE001  one page in thousands is written in another way: it must not end the job
        return "odd: " + type(e).__name__, "", []


def page_windows(job):
    """[(png, photos, ignore)] of the windows of one page"""
    path, files, seed = job
    rng, D = random.Random(seed), "iPhone-13 Pro-"
    try:
        with open(path, "rb") as f:
            get = lambda n: member(f, *files[D + n])  # noqa: E731
            host = re.sub(r"^(www|m|mobile)\.", "", get("url.txt").decode("utf-8", "replace").split("//")[-1].split("/")[0].lower())
            if any(host == t or host.endswith("." + t) for t in TEST):
                return "of our test", host, []
            im = Image.open(io.BytesIO(get("screenshot-full.webp")))
            if im.size[0] != 1170 or im.size[1] < 1000:
                return "no phone layout", host, []
            px = np.asarray(im.convert("RGB"))
            bb, style, tree = (json.loads(gzip.decompress(get(n + ".json.gz"))) for n in ("bb", "style", "axtree"))
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, "", []
    kinds = {}
    for n in tree["nodes"] if isinstance(tree, dict) else tree:
        r, i = (n.get("role") or {}).get("value"), str(n.get("backendDOMNodeId"))
        if r in ("img", "image"):
            kinds[i] = "img"
        elif r in ("Video", "video", "Canvas", "canvas", "Iframe", "EmbeddedObject", "PluginObject"):
            kinds[i] = "other"
    for i, s in style.items():
        if i not in kinds and "url(" in str((s or {}).get("background-image", "")):
            kinds[i] = "back"
    photos, ignore, page = [], [], px.shape[0]
    for i, k in kinds.items():
        b, s = bb.get(i), style.get(i) or {}
        if not b or s.get("display") == "none" or s.get("visibility") in ("hidden", "collapse") or float(s.get("opacity") or 1) < .3:
            continue
        b = [max(0, round(b["x"] * 3)), max(0, round(b["y"] * 3)), min(1170, round((b["x"] + b["width"]) * 3)), min(page, round((b["y"] + b["height"]) * 3))]
        side = min(b[2] - b[0], b[3] - b[1])
        if side < 52 or b in photos or b in ignore:
            continue
        c = colours(px, b)
        if c < 25:
            continue
        big = (b[2] - b[0]) * (b[3] - b[1]) > .5 * 1170 * 2532
        (photos if side >= 139 and (k == "img" and c >= 40 or k == "back" and c >= 100 and not big) else ignore).append(b)
    if not photos and rng.random() > .25:
        return "no photo", host, []
    step, out = 1170 / 270, []
    high = int(H * step)
    starts = [0] if page <= high else [min(page - high, max(0, int(k * high + rng.uniform(-.4, .4) * high))) for k in range(-(-page // high))]
    rng.shuffle(starts)
    xs = ((np.arange(270) + .5) * step).astype(int)
    for y in sorted(set(starts))[:6]:
        ys = ((np.arange(min(H, int((page - y) / step))) + .5) * step).astype(int) + y
        to = lambda b: [round(b[0] * 1080 / 1170), round(max(b[1] - y, 0) * 1080 / 1170), round(b[2] * 1080 / 1170), round(min(b[3] - y, high) * 1080 / 1170)]  # noqa: E731
        P = [to(b) for b in photos if b[3] > y + 12 and b[1] < y + high - 12]
        I = [to(b) for b in ignore if b[3] > y and b[1] < y + high]
        if P or rng.random() < .2:
            out.append((png(px[ys][:, xs]), P, I))
        if len(out) == 3:
            break
    key = str(sorted({(b[0] // 48, (b[2] - b[0]) // 24, (b[3] - b[1]) // 24) for b in sorted(photos, key=lambda b: b[1])[:8]}))  # thousands of shops are one and the same page with other goods
    return "ok", (host, key), out


def web():
    base = HF + "biglab/webui-70k/resolve/main/train_split_web70k.zip."
    urls = [f"{base}{k:03d}" for k in range(1, 18)]
    f = Parts(urls)
    say("parts", len(f.n), f"{sum(f.n) / 1e9:.0f} GB")
    z = zipfile.ZipFile(io.BufferedReader(f, 32 << 20))
    ends, pages = np.cumsum(f.n), defaultdict(dict)
    need = {f"iPhone-13 Pro-{n}" for n in ("screenshot-full.webp", "bb.json.gz", "style.json.gz", "axtree.json.gz", "url.txt")}
    for i in z.infolist():
        a, b = i.filename.rsplit("/", 1)
        if b in need:
            pages[a][b] = (i.header_offset, i.compress_size, i.compress_type)
    del z
    pages = {p: v for p, v in pages.items() if len(v) == len(need)}
    by = defaultdict(list)
    for p, v in pages.items():
        k = {int(np.searchsorted(ends, o, "right")) for o, _, _ in v.values()} | {int(np.searchsorted(ends, o + n + 400, "right")) for o, n, _ in v.values()}
        if len(k) == 1:
            k = k.pop()
            by[k].append((p, {n: (o - int(ends[k - 1] if k else 0), s, m) for n, (o, s, m) in v.items()}))
    say(len(pages), "pages as a phone shows them; in the parts", {k: len(v) for k, v in sorted(by.items())})
    order, same = random.Random(5).sample(sorted(by), len(by))[:SIZE], Counter()
    with Pool(os.cpu_count()) as pool:
        for k in order:
            path = f"{TMP}/part.zip"
            for _ in range(5):
                if subprocess.run(["curl", "-sfL", "--retry", "3", "-o", path, urls[k]]).returncode == 0:
                    break
                time.sleep(20)
            jobs = [(path, v, hash(p) % 10 ** 6) for p, v in by[k]]
            if os.environ.get("CHECK") or SIZE == 1:
                jobs = jobs[:400]
            say("part", k, os.path.getsize(path) // 10 ** 6, "MB,", len(jobs), "pages")
            for why, host, got in pool.imap_unordered(web_page, jobs, chunksize=4):
                if why == "ok":
                    host, key = host
                    same[key] += 1
                    if same[key] > 5 and key != "[]":
                        why, got = "again the same layout", []
                yield why, host, got
            os.remove(path)
            if (time.time() - T0) / 60 > MAX_MIN:
                say("time limit")
                break


# ---------------------------------------------------------------- app screens

FILES = ["MobileViews_0-150000.parquet", "MobileViews_150001-291197.parquet", "MobileViews_300000-400000.parquet", "MobileViews_400000-522301.parquet"]
THIN = ("WebView", "FlutterView", "SurfaceView", "TextureView", "UnityPlayer", "GLSurfaceView")


def app_screen(job):
    """(why, app, [(png, photos, ignore)], hash) of one screen"""
    data, js = job
    try:
        vh = json.loads(js)
        app = (vh.get("foreground_activity") or "?").split("/")[0]
        if app in TEST:
            return "of our test", app, [], None
        views = vh.get("views") or []
        thin = len(views) < 15 or any(any(k in (v.get("class") or "") for k in THIN) for v in views)
        pics = sum(bool(v.get("visible")) and ("ImageView" in (v.get("class") or "") or (v.get("class") or "").endswith(".Image")) and min(v["bounds"][1][0] - v["bounds"][0][0], v["bounds"][1][1] - v["bounds"][0][1]) >= 128 for v in views if v.get("bounds"))
        if not pics and random.random() > (.3 if thin else .06):
            return "no picture in the tree", app, [], None
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, "", [], None
    if im.size[0] != 1080 or im.size[1] < 1600:
        return "other size", app, [], None
    px = np.asarray(im)
    row = np.flatnonzero(px[::4, ::8].max((1, 2)) > 0)
    px = px[:(int(row[-1]) + 1) * 4 if len(row) else 0]  # without the black band under the screen
    if len(px) < 1200 or px[::16, ::16].std() < 6:
        return "empty", app, [], None
    small = im.convert("L").resize((17, 16), Image.BILINEAR)
    a = np.asarray(small, dtype=np.int16)
    sig = np.packbits((a[:, 1:] > a[:, :-1]).flatten())
    pic = px[::4, ::4][:H]
    if thin:
        return "without boxes", app, [(png(pic), None, [])], sig
    photos, ignore = [], []
    for v in views:
        c = v.get("class") or ""
        if not v.get("visible") or not ("ImageView" in c or c.endswith(".Image") or "ImageButton" in c):
            continue
        (l, t), (r, b) = v.get("bounds") or [[0, 0], [0, 0]]
        b = [max(l, 0), max(t, 0), min(r, 1080), min(b, len(px))]
        side, area = min(b[2] - b[0], b[3] - b[1]), (b[2] - b[0]) * (b[3] - b[1])
        if side < 48 or b in photos or b in ignore:
            continue
        n = colours(px, b)
        if n >= 40:
            (photos if n >= 100 and side >= 128 and area <= .5 * px.shape[0] * 1080 and "ImageButton" not in c else ignore).append(b)
    return "ok" if photos else "no photo", app, [(png(pic), photos, ignore)], sig


def apps():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs, rnd, picks, per, sigs = HfFileSystem(), random.Random(7), [], Counter(), defaultdict(list)
    files = [pq.ParquetFile(fs.open("datasets/mllmTeam/MobileViews/MobileViews_Screenshots_ViewHierarchies/Parquets/" + n, "rb", block_size=16 << 20)) for n in FILES]
    all_ = [(i, g) for i, f in enumerate(files) for g in range(f.metadata.num_row_groups)]
    picks = rnd.sample(all_, len(all_))[HALF[0]::HALF[1]][:SIZE]
    say(len(all_), "row groups, reading", len(picks))
    cap = {"ok": 14, "no photo": 2, "without boxes": 5}
    with Pool(os.cpu_count()) as pool:
        for q, (i, g) in enumerate(picks):
            for _ in range(4):
                try:
                    t = files[i].read_row_group(g, columns=["image_content", "json_content"])
                    break
                except Exception as e:  # noqa: BLE001
                    say("again", type(e).__name__)
                    time.sleep(15)
            jobs = list(zip(t["image_content"].to_pylist(), t["json_content"].to_pylist()))
            for why, app, got, sig in pool.imap_unordered(app_screen, jobs, chunksize=8):
                if got:
                    if per[why, app] >= cap[why]:
                        why, got = "enough of the app", []
                    elif any(np.unpackbits(s ^ sig).sum() < 14 for s in sigs[app]):
                        why, got = "again the same screen", []
                    else:
                        per[why, app] += 1
                        sigs[app].append(sig)
                yield why, app, got
            if q % 10 == 9:
                say("groups", q + 1, "apps", len({a for _, a in per}))
            if (time.time() - T0) / 60 > MAX_MIN:
                say("time limit")
                break


rows, off, why, n = [], 0, Counter(), 0
def pieces():
    try:
        yield from (web if SRC == "web" else apps)()
    except Exception as e:  # noqa: BLE001  what was collected is kept
        say("ended early:", type(e).__name__, str(e)[:300])


with open(f"{OUT}/map_{NAME}_0.bin", "wb") as big:
    for w, name, got in pieces():
        why[w] += 1
        n += 1
        for data, photos, ignore in got:
            big.write(data)
            rows.append(dict(src=SRC, name=name, photos=photos, ignore=ignore, img=[f"map_{NAME}_0.bin", off, len(data)]))
            off += len(data)
        if n % 4000 == 0:
            say("seen", n, dict(why.most_common(9)), "| screens", len(rows), f"{off / 1e9:.2f} GB, photos", sum(len(r["photos"] or []) for r in rows))
        if off > 17e9:
            say("enough")
            break
json.dump(rows, open(f"{OUT}/rows_map_{NAME}.json", "w"))
say("seen", n, dict(why.most_common(12)))
say(len(rows), "screens of", len({r["name"] for r in rows}), "sites or apps,", sum(bool(r["photos"]) for r in rows), "with photos,", sum(r["photos"] is None for r in rows), "without boxes;",
    sum(len(r["photos"] or []) for r in rows), "photos,", sum(len(r["ignore"]) for r in rows), f"ignored boxes; {off / 1e9:.2f} GB")
import tarfile  # noqa: E402

with tarfile.open(f"{OUT}/look.tar", "w") as tf, open(f"{OUT}/map_{NAME}_0.bin", "rb") as f:
    for k, r in enumerate(random.Random(3).sample(rows, min(len(rows), 60))):
        f.seek(r["img"][1])
        for name, d in ((f"{k:02d}.png", f.read(r["img"][2])), (f"{k:02d}.json", json.dumps(r).encode())):
            i = tarfile.TarInfo(name)
            i.size = len(d)
            tf.addfile(i, io.BytesIO(d))
say("done")
