"""Unattended v8 training babysitter: watches a Kaggle kernel and, when it ends before the student is
fully trained (9 h session limit, crash), downloads its output and pushes a resume kernel
(make_resume.py). Stops when the training log says DONE, or after MAX_RESUMES resumes.

Usage: orchestrator.py nitayke/modesty-v8-all2
"""
import glob
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.abspath(os.path.join(HERE, ".."))
KAGGLE = os.path.join(ML, ".venv", "Scripts", "kaggle.exe")
PY = os.path.join(ML, ".venv", "Scripts", "python.exe")
LOGF = os.path.join(ML, "out", "kaggle", "orchestrator.log")
TARGET_EPOCHS = 18
MAX_RESUMES = 4
POLL = 300


def log(msg):
    line = time.strftime("%F %T ") + msg
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(args, **kw):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=1800, **kw)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def status(ref):
    out = sh([KAGGLE, "kernels", "status", ref]).splitlines()
    return out[-1] if out else "ERR empty"


def wait_end(ref):
    last = None
    while True:
        s = status(ref)
        if s != last:
            log(f"{ref}: {s}")
            last = s
        if "COMPLETE" in s or "ERROR" in s or "CANCEL" in s:
            return s
        time.sleep(POLL)


def download(ref):
    d = os.path.join(ML, "out", "kaggle", "orch_" + ref.split("/")[1])
    os.makedirs(d, exist_ok=True)
    for attempt in range(3):
        o = sh([KAGGLE, "kernels", "output", ref, "-p", d])
        log(f"download {ref} attempt {attempt + 1}: {o[-200:]}")
        if glob.glob(os.path.join(d, "**", "*"), recursive=True):
            break
        time.sleep(60)
    return d


def epochs_done(d):
    n = 0
    for f in glob.glob(os.path.join(d, "*.log")):
        txt = open(f, encoding="utf-8", errors="replace").read()
        eps = [int(x) for x in re.findall(r'\\?"epoch\\?": (\d+)', txt)]
        if eps:
            n = max(n, max(eps) + 1)
    return n


def log_has_done(d):
    return any("V8 ALL-IN-ONE DONE" in open(f, encoding="utf-8", errors="replace").read()
               for f in glob.glob(os.path.join(d, "*.log")))


def push(src, slug, left, full):
    cmd = [PY, "-I", os.path.join(HERE, "make_resume.py"), "--src", src, "--slug", slug, "--epochs-left", str(left)]
    if full:
        cmd.append("--full")
    for attempt in range(3):
        o = sh(cmd)
        log(f"push {slug} (left={left}, full={full}) attempt {attempt + 1}: {o[-300:]}")
        if "successfully pushed" in o:
            return True
        time.sleep(120)
    return False


def update_state(d):
    """Put the newest last.pt next to the labels in the private dataset, so the next kernel can --init from it."""
    import shutil
    st = os.path.join(ML, "out", "kaggle", "v8_state")
    ck = glob.glob(os.path.join(d, "**", "last.pt"), recursive=True)
    if not ck:
        return False
    shutil.copy(ck[0], os.path.join(st, "last.pt"))
    for attempt in range(3):
        o = sh([KAGGLE, "datasets", "version", "-p", ".", "-m", "last.pt " + time.strftime("%F %T")], cwd=st)
        log(f"dataset version attempt {attempt + 1}: {o[-200:]}")
        if "successfully" in o.lower() or "version" in o.lower() and "error" not in o.lower():
            break
        time.sleep(60)
    time.sleep(600)  # let Kaggle process the new dataset version before a kernel mounts it
    return True


def main():
    cur = sys.argv[1]
    total = 0
    for n in range(1, MAX_RESUMES + 2):
        t0 = time.time()
        wait_end(cur)
        ran_min = (time.time() - t0) / 60
        time.sleep(120)  # let Kaggle finish saving the output
        d = download(cur)
        done_now = epochs_done(d)
        total += done_now
        has_ckpt = bool(glob.glob(os.path.join(d, "**", "last.pt"), recursive=True))
        log(f"{cur} ended after {ran_min:.0f} min: epochs this run {done_now}, total {total}/{TARGET_EPOCHS}, last.pt={has_ckpt}, done={log_has_done(d)}")
        if log_has_done(d) or total >= TARGET_EPOCHS:
            log(f"TRAINING FINISHED in {cur}. Output: {d}")
            return
        if n > MAX_RESUMES:
            log("GIVING UP: too many resumes")
            return
        if ran_min < 20 and done_now == 0:
            log("GIVING UP: kernel failed within 20 min, needs a human look at " + d)
            return
        update_state(d)
        slug = f"modesty-v8-r{3 + n}"
        if not push("nitayke/modesty-v8-state", slug, max(1, TARGET_EPOCHS - total), full=False):
            log("GIVING UP: push failed 3 times")
            return
        cur = "nitayke/" + slug
        time.sleep(90)


main()
