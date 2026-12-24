"""Kaggle CPU job (free): photo regions from the screens of thousands of Android apps, for the long distillation (written by ml/kaggle_app_screens/make_parts.py).

Why: the needless covers that the user reports are app content that public photos do not show (a drawn banner in a taxi app, a shopping grid of sandals, a stories row), and our
real phone regions come from one phone and about ten apps.
Screens: MobileViews (mllmTeam/MobileViews on Hugging Face, MIT licence): 522,000 screenshots of ~20,000 Android apps, taken by a robot, most of them 1080 px wide.
Regions: the app's own finder (PhotoRegions.kt on the JVM + the photo-cell map) with random margins, never its exact crops; now and then two neighbours together or a random window.
No labels: in the long training the five teachers score every view.
Child rule: every region passes the SigLIP gate here; p_child >= 0.1 is thrown away unviewed and never leaves this kernel.
Output: app<part>_*.bin + rows_app<part>.json (the format of ml/kaggle_long_pack), app<part>_sigs.npz (hashes for the leak check against the test images on the PC).
"""
import base64
import glob
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image, ImageFile
from torch import nn

ImageFile.LOAD_TRUNCATED_IMAGES = False
PART, NPARTS = 0, 4
CLASSES = __CLASSES__  # PhotoRegions.kt compiled for the JVM
CELLS = __CELLS__  # weights of the photo-cell map
SKIP = set(__SKIP__)  # screens of our test of the finder
OUT = os.environ.get("APPS_OUT", "/kaggle/working")
LIMIT = int(os.environ.get("APPS_LIMIT", "0"))  # row groups, for a test on the PC
MAX_MIN = float(os.environ.get("APPS_MIN", "400"))
PER_APP, PER_SCREEN, MIN_SIDE, WORKERS = 4, 4, 128, int(os.environ.get("APPS_WORKERS", "3"))
KOTLIN = ("https://repo1.maven.org/maven2/org/jetbrains/kotlin/kotlin-stdlib/2.0.21/kotlin-stdlib-2.0.21.jar", "618b539767b4899b4660a83006e052b63f1db551")
REPO, FOLDER = "mllmTeam/MobileViews", "MobileViews_Screenshots_ViewHierarchies/Parquets/"
FILES = ["MobileViews_0-150000.parquet", "MobileViews_150001-291197.parquet", "MobileViews_300000-400000.parquet", "MobileViews_400000-522301.parquet"]  # a part each
os.environ.update(HF_XET_HIGH_PERFORMANCE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# ---- the photo-cell map (ml/cellmap.py) ----
def _dw(cin, cout, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, padding=dil, dilation=dil, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


class Res(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.b = _dw(c, c, 1, dil)

    def forward(self, x):
        return x + self.b(x)


class CellNet(nn.Module):
    def __init__(self, w=(16, 32, 40)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 12, 3, 2, 1, bias=False), nn.BatchNorm2d(12), nn.ReLU6(True), _dw(12, w[0], 2))
        self.body = nn.Sequential(_dw(w[0], w[1], 2), Res(w[1], 1), _dw(w[1], w[2]), Res(w[2], 2), Res(w[2], 4), Res(w[2], 8), Res(w[2], 1))
        self.head = nn.Conv2d(w[2], 2, 1)

    def forward(self, x):
        return self.head(self.body(self.stem(x)))


class Finder:
    """The regions the app would classify on a screen: CellMap.kt (every 4th pixel, threshold 0.2) + PhotoRegions.find."""

    def __init__(self, java, classes, std):
        self.net = CellNet().eval()
        self.net.load_state_dict(torch.load(io.BytesIO(base64.b85decode(CELLS)), map_location="cpu")["model"])
        self.dir = tempfile.mkdtemp()
        self.p = subprocess.Popen([java, "-Xmx700m", "-cp", std + os.pathsep + classes, "app.filterspike.MainKt", "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, a, content):
        l, t, r, b = content
        gw, gh = (r - l) // 4 // 8, (b - t) // 4 // 8
        s = a[t:b, l:r][::4, ::4][:(b - t) // 4, :(r - l) // 4]
        x = torch.from_numpy(np.ascontiguousarray(s)).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.pad(x, (0, -x.shape[3] % 8, 0, -x.shape[2] % 8))
        with torch.inference_mode():
            m = (torch.sigmoid(self.net(x))[0].amax(0) >= 0.2).numpy()[:gh, :gw]
        img, mask = os.path.join(self.dir, "s.rgb"), os.path.join(self.dir, "s.mask")
        with open(img, "wb") as f:
            f.write(struct.pack(">HH", a.shape[1], a.shape[0]) + a.tobytes())
        with open(mask, "wb") as f:
            f.write(np.ascontiguousarray(m, dtype=np.uint8).tobytes())
        self.p.stdin.write(f"MASK {mask} {img} {l} {t} {r} {b}\n")
        self.p.stdin.flush()
        reply = self.p.stdout.readline().rstrip("\n")
        if reply.startswith("ERR"):
            raise RuntimeError(reply)
        return [tuple(int(v) for v in q.split()) for q in reply.split(";")] if reply else []


def signature(im):
    """As ml/test_leak.py: 64-bit and 256-bit difference hash, 8x8 colours."""
    g = im.convert("L")
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()


FIND = None


def start(java, classes, std):
    global FIND
    torch.set_num_threads(1)
    FIND = Finder(java, classes, std)


def cut(job):
    """The regions of one screen: [(name, jpeg, signature, 224 px picture for the gate, size)]."""
    sid, app, blob = job
    try:
        im = Image.open(io.BytesIO(blob)).convert("RGB")
        if im.width > im.height or not 700 <= im.width <= 1500 or im.height < 1200:
            return sid, app, None, "shape"
        k = 1080 / im.width
        if im.width != 1080:
            im = im.resize((1080, round(im.height * k)), Image.BICUBIC)
        a = np.asarray(im)
        if len(np.unique((a[::24, ::24] >> 5).reshape(-1, 3), axis=0)) < 12:
            return sid, app, None, "plain"
        W, H = im.size
        regs = [q for q in FIND(a, (0, 72, W, H - 48)) if q[2] - q[0] >= MIN_SIDE and q[3] - q[1] >= MIN_SIDE]
        rng = random.Random(sid)
        rng.shuffle(regs)
        out = []
        for j, (l, t, r, b) in enumerate(regs[:PER_SCREEN]):
            u = rng.random()
            if u < 0.12 and len(regs) > 1:  # with its nearest neighbour, as when the finder joins two cards
                c = [q for q in regs if q != (l, t, r, b)]
                q = min(c, key=lambda q: abs(q[0] + q[2] - l - r) + abs(q[1] + q[3] - t - b))
                l, t, r, b = min(l, q[0]), min(t, q[1]), max(r, q[2]), max(b, q[3])
            elif u < 0.18:  # any window of the screen
                w, h = rng.randint(200, 1000), rng.randint(200, 1200)
                l, t = rng.randint(0, W - w), rng.randint(72, max(73, H - 48 - h))
                r, b = l + w, min(H - 48, t + h)
            w, h = r - l, b - t
            box = [max(0, round(l - rng.uniform(-0.05, 0.15) * w)), max(0, round(t - rng.uniform(-0.05, 0.15) * h)), min(W, round(r + rng.uniform(-0.05, 0.15) * w)), min(H, round(b + rng.uniform(-0.05, 0.15) * h))]
            if box[2] - box[0] < 96 or box[3] - box[1] < 96:
                continue
            c = im.crop(box)
            size = c.size
            c.thumbnail((448, 448), Image.BICUBIC)
            o = io.BytesIO()
            c.save(o, "JPEG", quality=88)
            out.append((f"ml/data/app_screens/{app}/{sid}_{j}.jpg", o.getvalue(), signature(c), np.asarray(c.resize((224, 224), Image.BICUBIC)), size))
        return sid, app, out, "ok" if regs else "no region"
    except Exception as e:  # noqa: BLE001
        return sid, app, None, type(e).__name__ + str(e)[:80]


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
        self.model.text_model = None
        self.see = lambda x: self.feats(self.model.get_image_features(pixel_values=x))
        try:  # OpenVINO runs the same network faster on a CPU
            if subprocess.run([sys.executable, "-c", "import openvino"], stderr=subprocess.DEVNULL).returncode:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openvino"], check=True, stdout=subprocess.DEVNULL)
            import openvino as ov

            class Vision(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, x):
                    return self.m(pixel_values=x).pooler_output
            x = torch.rand(8, 3, 224, 224) * 2 - 1
            with torch.inference_mode():
                t0, want = time.time(), self.see(x)
                net = ov.compile_model(ov.convert_model(Vision(self.model.vision_model).eval(), example_input=x[:2]), "CPU")
                run = lambda v: torch.from_numpy(net(v.numpy())[0].copy())  # noqa: E731
                run(x)
                t1 = time.time()
                got = run(x)
                t2 = time.time()
                self.see(x)
                t3 = time.time()
            far = float((torch.nn.functional.cosine_similarity(got, want) - 1).abs().max())
            say(f"OpenVINO {ov.__version__[:12]}: {8 / (t2 - t1):.1f} pictures a second, torch {8 / (t3 - t2):.1f}; largest difference {far:.1e}")
            if far < 1e-4 and t2 - t1 < t3 - t2:
                self.see = run
        except Exception as e:  # noqa: BLE001
            say("no OpenVINO:", type(e).__name__, str(e)[:200])

    def __call__(self, xs):
        out = []
        with torch.inference_mode():
            for k in range(0, len(xs), 32):
                e = self.see((torch.from_numpy(np.stack(xs[k:k + 32])).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5)
                out.append(torch.softmax(e / e.norm(dim=-1, keepdim=True) @ self.t.T * self.scale, -1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))


def groups():
    """The row groups of this part's file, in order: the screens of an app stand together. The whole file (16-41 GB) is fetched first: reading it by ranges hung (24 Dec 2026)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, FOLDER + FILES[PART], repo_type="dataset", local_dir="/tmp/mv")
    f = pq.ParquetFile(path)
    say(f"{os.path.getsize(path) / 1e9:.1f} GB are here, {f.metadata.num_row_groups} row groups, {f.metadata.num_rows} screens")
    ids = range(f.metadata.num_row_groups)
    for g in random.Random(5).sample(ids, LIMIT) if LIMIT else ids:
        yield FILES[PART], g, f.read_row_group(g)


def main():
    java = os.environ.get("APPS_JAVA") or shutil.which("java")
    if not java:
        say(subprocess.run("apt-get update -qq 2>&1 | tail -1; apt-get install -y -qq default-jre-headless 2>&1 | tail -1", shell=True, stdout=subprocess.PIPE, text=True).stdout.strip()[-200:])
        java = shutil.which("java")
    tmp = tempfile.mkdtemp()
    zipfile.ZipFile(io.BytesIO(base64.b85decode(CLASSES))).extractall(f"{tmp}/classes")
    jar = urllib.request.urlopen(KOTLIN[0], timeout=60).read()
    assert hashlib.sha1(jar).hexdigest() == KOTLIN[1], "the Kotlin library is not the expected file"
    open(f"{tmp}/std.jar", "wb").write(jar)
    say("java:", java, "| cpus", os.cpu_count(), "| torch", torch.__version__)
    pool = mp.get_context("fork" if os.name == "posix" else "spawn").Pool(WORKERS, start, (java, f"{tmp}/classes", f"{tmp}/std.jar"))
    torch.set_num_threads(os.cpu_count())
    gate = Gate()
    say("ready")
    rows, sigs, near, per_app, why, dropped = [], [], defaultdict(int), Counter(), Counter(), Counter()
    f, off, shard, n_screens = None, 0, 0, 0
    waiting = []

    def flush():
        nonlocal f, off, shard, waiting
        if not waiting:
            return
        p = gate([w[3] for w in waiting])
        for (path, blob, sig, _, size), q in zip(waiting, p):
            if not q[0] < 0.1:
                dropped["child gate"] += 1
                continue
            if f is None or off > 200e6:
                if f:
                    f.close()
                name = f"app{PART}_{shard:03d}.bin"
                f, off, shard = open(f"{OUT}/{name}", "wb"), 0, shard + 1
            f.write(blob)
            rows.append(dict(path=path, src="app_screens", trusted=False, p_child=round(float(q[0]), 4), p_none=round(float(q[2]), 3), size=list(size), img=[os.path.basename(f.name), off, len(blob)]))
            sigs.append(sig)
            off += len(blob)
        f.flush()
        waiting = []

    def save():
        json.dump(rows, open(f"{OUT}/rows_app{PART}.json", "w"))
        np.savez_compressed(f"{OUT}/app{PART}_sigs.npz", d64=np.stack([s[0] for s in sigs]), d256=np.stack([s[1] for s in sigs]), col=np.stack([s[2] for s in sigs]))

    for i, (name, g, t) in enumerate(groups()):
        js, ims, by_app, rng = t.column("json_content"), t.column("image_content"), defaultdict(list), random.Random(f"{name}{g}")
        for k in range(t.num_rows):
            try:
                act = json.loads(js[k].as_py()).get("foreground_activity") or ""
            except (TypeError, ValueError, AttributeError):
                why["no app name"] += 1
                continue
            app = act.split("/")[0].strip() or "?"
            sid = f"mv{PART}_{g:03d}_{k:03d}"
            if sid not in SKIP and len(app) < 90 and "launcher" not in app:
                by_app[app].append((sid, k))
        jobs = []
        for app, ks in by_app.items():
            for sid, k in rng.sample(ks, min(len(ks), max(0, PER_APP - per_app[app]))):
                per_app[app] += 1
                jobs.append((sid, app, ims[k].as_py()))
        for sid, app, got, note in pool.imap_unordered(cut, jobs, chunksize=4):
            why[note] += 1
            n_screens += 1
            for r in got or ():
                h = r[2][0].tobytes()
                if near[h] >= 2:  # the same picture again: a logo, an advertisement, a placeholder
                    dropped["seen before"] += 1
                    continue
                near[h] += 1
                waiting.append(r)
        if len(waiting) >= 256 or LIMIT:
            flush()
        if i % 10 == 0 or LIMIT:
            save()
            say(f"{i + 1} groups, {len(per_app)} apps, {n_screens} screens, {len(rows)} regions kept, out {dict(dropped)}, screens {dict(why.most_common(8))}")
        if (time.time() - T0) / 60 > MAX_MIN:
            say("time is up")
            break
    flush()
    save()
    if f:
        f.close()
    say(f"done: {len(rows)} regions of {len({r['path'].split('/')[3] for r in rows})} apps, {sum(os.path.getsize(p) for p in glob.glob(f'{OUT}/app{PART}_*.bin')) / 1e9:.2f} GB, "
        f"no people in {np.mean([r['p_none'] > 0.5 for r in rows]):.0%}, out {dict(dropped)}")
    pool.terminate()


if __name__ == "__main__":
    main()
