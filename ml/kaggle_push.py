"""Pushes Kaggle jobs one after the other and checks that every source is really attached. Kaggle leaves out a source whose job ended with an error or was cancelled, and the push still says "successfully pushed":
on 26 Dec 2026 a GPU job waited in the queue for hours without the file it had to go on from (put such a file in a private dataset instead).

    ml/.venv/Scripts/python ml/kaggle_push.py SECONDS DIR...      # SECONDS = the time cap; waits and tries again when all places are taken or the connection fails
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

K = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Scripts", "kaggle")
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")


def kaggle(*a, cwd=None):
    p = subprocess.run([K, *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=ENV, cwd=cwd, timeout=120)
    return [v for v in p.stdout.split("\n") if v.strip() and "outdated" not in v]


def bad(source):
    """Why a source cannot be used, or None."""
    kind, name = source
    for k in range(3):
        s = (kaggle(kind, "status", name) or [""])[-1]
        if "COMPLETE" in s or s.strip() == "ready":
            return None
        if "has status" in s or kind == "datasets" and s and "rror" not in s:
            break
        time.sleep(5)
    return f"{name}: {s[-90:]}"


def sources(m):
    return [("kernels", v) for v in m.get("kernel_sources", [])] + [("datasets", v) for v in m.get("dataset_sources", [])]


def push(d, seconds):
    want = json.load(open(os.path.join(d, "kernel-metadata.json"), encoding="utf-8"))
    with ThreadPoolExecutor(4) as ex:
        why = [v for v in ex.map(bad, sources(want)) if v]
    if why:
        print(time.strftime("%H:%M"), d, "NOT PUSHED, sources that cannot be attached:", *why, sep="\n   ")
        return False
    for n in range(1, 91):
        r = kaggle("kernels", "push", "-p", ".", "-t", seconds, cwd=d)
        if r and "successfully pushed" in r[-1]:
            break
        print(time.strftime("%H:%M"), d, f"try {n}:", (r or ["no answer"])[-1][:170], flush=True)
        time.sleep(60 if r and "Maximum batch" in r[-1] else 20)
    else:
        return False
    with tempfile.TemporaryDirectory() as t:
        kaggle("kernels", "pull", want["id"], "-m", "-p", t)
        got = json.load(open(os.path.join(t, "kernel-metadata.json"), encoding="utf-8"))
    lost = {v for _, v in sources(want)} - {v for _, v in sources(got)}
    print(time.strftime("%H:%M"), d, "pushed," + (f" BUT WITHOUT {sorted(lost)}" if lost else f" with all {len(sources(want))} sources"), flush=True)
    return not lost


if __name__ == "__main__":
    sys.exit(0 if all([push(d, sys.argv[1]) for d in sys.argv[2:]]) else 1)
