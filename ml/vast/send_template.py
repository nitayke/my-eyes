"""Free Kaggle CPU jobs: send the training inputs that are attached to them to one rented machine (ml/vast), so that no Kaggle token is ever on that machine. The key opens only that machine and dies with it.
Written by ml/vast/make_send.py into ml/out/vast/sendK (never into git). Several jobs side by side, each its own share: one job's connection falls from 40 MB a second to 1 after about 20 GB (28 Dec 2026).
What the teachers need goes first; a file that is there in full is not sent again."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HOST, PORT, KEY, SKIP, FIRST, SHARE, SHARES = __WHERE__
T0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # noqa: E731
if sh("which rsync ssh").returncode:
    print(sh("apt-get update -qq; apt-get install -y -qq rsync openssh-client 2>&1 | tail -2").stdout, flush=True)
open("/tmp/k", "w").write(KEY)
os.chmod("/tmp/k", 0o600)
SSH = f"ssh -i /tmp/k -p {PORT} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=20 -c aes128-gcm@openssh.com"
files = []
for d, _, fs in os.walk("/kaggle/input", followlinks=True):
    for f in fs:
        p = os.path.relpath(os.path.join(d, f), "/kaggle/input")
        if not any(s in p for s in SKIP):
            files.append((os.path.getsize(f"/kaggle/input/{p}"), p))
first = lambda p: any(f"/{s}/" in p for s in FIRST)  # noqa: E731
files.sort(key=lambda x: (-x[0], x[1]))
size, total = dict((p, s) for s, p in files), sum(s for s, _ in files)
r = sh(f"{SSH} root@{HOST} \"cd /kaggle/input && find . -type f -not -path './new/*' -printf '%s %P\\n'\"")
have = {l.split(" ", 1)[1]: int(l.split(" ", 1)[0]) for l in r.stdout.splitlines() if l[:1].isdigit() and " " in l}
print(len(files), "files,", round(total / 1e9, 1), "GB; there already:", sum(have.get(p) == s for s, p in files), flush=True)
mine = {True: [], False: []}
for part in (True, False):  # every job makes the same shares from the same whole list
    load = [0] * SHARES
    for s, p in files:
        if first(p) == part:
            k = load.index(min(load))
            load[k] += s
            if k == SHARE and have.get(p) != s:
                mine[part].append(p)
print("mine:", {k: (len(v), round(sum(size[p] for p in v) / 1e9, 2)) for k, v in mine.items()}, flush=True)


def send(p):
    lst = f"/tmp/l{abs(hash(p))}"
    open(lst, "w").write(p)
    for t in range(8):
        r = sh(f"rsync -LW --size-only --inplace --timeout=60 --files-from={lst} -e '{SSH}' /kaggle/input/ root@{HOST}:/kaggle/input/")
        if r.returncode == 0:
            return size[p]
        print(f"{p}, try {t}: {r.returncode} {r.stdout[-200:]}", flush=True)
        time.sleep(5)
    return None


for part, flag in ((True, "FIRST"), (False, "SENT")):
    done = 0
    with ThreadPoolExecutor(6) as ex:
        for i, s in enumerate(ex.map(send, mine[part])):
            if s is None:
                sys.exit("not everything arrived")
            done += s
            if i % 10 == 9:
                print(f"{flag}: {i + 1} files, {done / 1e9:.1f} GB at {time.time() - T0:.0f} s", flush=True)
    print(flag, "done:", sh(f"{SSH} root@{HOST} 'echo {len(files)} {total} > /kaggle/{flag}_{SHARE}'").stdout, f"{time.time() - T0:.0f} s", flush=True)
