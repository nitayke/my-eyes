"""The regions of app screens that ml/kaggle_hard_apps scored but did not show to anybody yet: where the merged teacher is unsure or sure of an exposure, and a sample of what only the phone model covers. Only cuts pictures: minutes."""
import collections
import glob
import io
import json
import random
import tarfile

from PIL import Image

W, C, R, M, N, G = range(6)
rows = json.load(open(glob.glob("/kaggle/input/**/hard_rows.json", recursive=True)[0]))
bins = {p.rsplit("/", 1)[1]: p for p in glob.glob("/kaggle/input/**/*.bin", recursive=True)}
rng = random.Random(45)
hot = lambda t: t[G] >= .15 or t[N] >= .03  # noqa: E731
free = [r for r in rows if r["p_child"] < .05 and "look" not in r]
want = [r for r in free if hot(r["teacher"])]
only = [r for r in free if not hot(r["teacher"]) and (r["f30b"][G] >= .25 or r["f30b"][N] >= .06)]
print(len(rows), "rows,", len(free), "not looked at yet;", len(want), "where the teacher is unsure or sure,", len(only), "that only the phone model covers", flush=True)
rng.shuffle(want)
with tarfile.open("/kaggle/working/hard_look.tar", "w") as tf:
    for look, q in (("hot", want), ("only", rng.sample(only, min(len(only), 100)))):
        for r in q:
            name, off, n = r["img"]
            with open(bins[name], "rb") as f:
                f.seek(off)
                im = Image.open(io.BytesIO(f.read(n))).convert("RGB")
            b = io.BytesIO()
            im.save(b, "JPEG", quality=92)
            data = b.getvalue()
            ti = tarfile.TarInfo(f"{r['id']}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
            r["look"] = look
new = {r["id"] for r in free}
out = [r for r in rows if r["id"] in new and "look" in r]
json.dump(out, open("/kaggle/working/hard_rows.json", "w"))
print("done:", len(out), dict(collections.Counter(r["look"] for r in out)), flush=True)
