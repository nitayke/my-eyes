"""Free Kaggle CPU job: copies some of our sources (packs of the long training, or .shard/.tar archives) without the pictures that may show a minor, proves that none is left, and only then sends the clean copy to the private R2 bucket (29 Dec 2026).
Nobody opens a flagged picture: they are found by file name and by sha1 and never decoded. Other files (weights, scores, lists) are copied as they are, but archives of any other kind stop the job.

A pack = <name>_<k>.bin + rows_<name>.json with "img": [file, offset, length] and "path". Without R2 (None) the clean copy stays in the job's private output.
"""
import collections
import glob
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

ROOT = os.environ.get("HP_ROOT", "/kaggle/input")
SOURCES, KEEP, FLAGGED, SHA1, R2 = __WHERE__  # folder names of the sources; keep the clean copies as the job's private output too (at most 20 GB); file names; sha1 of files; (endpoint, bucket, prefix, id, secret, session token) or None. The token is short-lived and opens only this bucket
NAMES = {os.path.basename(v.replace("\\", "/")) for v in FLAGGED}
OUT = os.environ.get("HP_OUT", "/kaggle/working/clean" if KEEP or not R2 else "/tmp/clean")
SHA1, COUNT, FOUND = set(SHA1), collections.Counter(), set()
PICTURES = (".look.tar", "look.tar")  # samples made to be looked at: not needed anywhere, never copied


def bad(path, data):
    n = os.path.basename(path.replace("\\", "/"))
    if n in NAMES or hashlib.sha1(data).hexdigest() in SHA1:
        FOUND.add(n)
        return True
    return False


def pack(src, dst, rows_file):
    rows = json.load(open(rows_file, encoding="utf-8"))
    keep, here = [], collections.defaultdict(list)
    for r in rows:
        here[r["img"][0]].append(r)
    for name, some in sorted(here.items()):
        with open(f"{src}/{name}", "rb") as f, open(f"{dst}/{name}", "wb") as g:
            done = {}  # several rows may show the same bytes
            for r in sorted(some, key=lambda r: r["img"][1]):
                at = tuple(r["img"][1:3])
                f.seek(at[0])
                data = f.read(at[1])
                if len(data) != at[1]:
                    sys.exit(f"{name}: a picture ends after the file")
                if bad(r["path"], data):
                    COUNT["dropped"] += 1
                    continue
                if at not in done:
                    done[at] = g.tell()
                    g.write(data)
                keep.append(dict(r, img=[name, done[at], at[1]] + r["img"][3:]))
                COUNT["kept"] += 1
    json.dump(keep, open(f"{dst}/{os.path.basename(rows_file)}", "w"))
    return set(here)


def archive(src, dst):
    with tarfile.open(src) as a, tarfile.open(dst, "w") as b:
        for m in a:
            if not m.isfile():
                continue
            data = a.extractfile(m).read()
            if bad(m.name, data):
                COUNT["dropped"] += 1
                continue
            m.size = len(data)
            b.addfile(m, io.BytesIO(data))
            COUNT["kept"] += 1


def prove(d):
    """Reads the copy again from the disk: no flagged name, no flagged content."""
    left = 0
    for f in glob.glob(f"{d}/**/rows_*.json", recursive=True):
        for r in json.load(open(f, encoding="utf-8")):
            with open(f"{os.path.dirname(f)}/{r['img'][0]}", "rb") as g:
                g.seek(r["img"][1])
                left += bad(r["path"], g.read(r["img"][2]))
    for f in glob.glob(f"{d}/**/*", recursive=True):
        if f.endswith((".shard", ".tar")):
            with tarfile.open(f) as a:
                left += sum(bad(m.name, a.extractfile(m).read()) for m in a if m.isfile())
        elif os.path.isfile(f) and f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            left += bad(f, open(f, "rb").read())
    if left:
        sys.exit(f"{left} flagged pictures are still in the copy: nothing is sent")


def clean(source, s3):
    COUNT.clear(), FOUND.clear()
    hits = [d for d in glob.glob(f"{ROOT}/**/{source}", recursive=True) if os.path.isdir(d)]
    if len(hits) != 1:
        sys.exit(f"{source}: {hits}")
    out = f"{OUT}/{source}"
    for d, _, files in os.walk(hits[0]):
        to = os.path.normpath(os.path.join(out, os.path.relpath(d, hits[0])))
        os.makedirs(to, exist_ok=True)
        done = set()
        for f in files:
            if f.startswith("rows_") and f.endswith(".json"):
                done |= pack(d, to, f"{d}/{f}") | {f}
        for f in files:
            if f in done or f.endswith(PICTURES) or f.startswith("__") or f.endswith((".log", ".html", ".ipynb")):
                continue
            if f.endswith((".shard", ".tar")):
                archive(f"{d}/{f}", f"{to}/{f}")
            elif f.endswith((".bin", ".zip", ".gz", ".parquet", ".npy", ".7z")):
                sys.exit(f"{source}/{f}: may hold pictures and no rows file names them")
            elif f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and bad(f, open(f"{d}/{f}", "rb").read()):
                COUNT["dropped"] += 1
            else:
                with open(f"{d}/{f}", "rb") as a, open(f"{to}/{f}", "wb") as b:
                    while v := a.read(1 << 24):
                        b.write(v)
    n = dict(source=source, **COUNT, flagged_found=len(FOUND))
    prove(out)
    print(n, "- proved: none is left", flush=True)
    json.dump(n, open(f"{out}/CLEAN.json", "w"))
    if not s3:
        return
    bucket, prefix, size = R2[1], R2[2], 0
    for f in sorted(glob.glob(f"{out}/**/*", recursive=True)):
        if os.path.isfile(f):
            name = f"{prefix}/{source}/{os.path.relpath(f, out)}"
            s3.upload_file(f, bucket, name)
            if s3.head_object(Bucket=bucket, Key=name)["ContentLength"] != os.path.getsize(f):
                sys.exit(f"{name}: the size in R2 is wrong")
            size += os.path.getsize(f)
            if not KEEP:
                os.remove(f)
    print(f"{source}: sent {size / 1e9:.2f} GB", flush=True)


def main():
    s3 = None
    if R2:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
        import boto3
        s3 = boto3.client("s3", endpoint_url=R2[0], aws_access_key_id=R2[3], aws_secret_access_key=R2[4], aws_session_token=R2[5], region_name="auto")
    for v in SOURCES:
        clean(v, s3)


if __name__ == "__main__":
    main()
