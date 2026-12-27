"""Free Kaggle CPU job: sends the training inputs that are attached to it to one rented machine (ml/vast), so that no Kaggle token is ever on that machine. The key opens only that machine and dies with it.
Written by ml/vast/make_send.py into ml/out/vast/send (never into git)."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HOST, PORT, KEY, SKIP = __WHERE__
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
files.sort(reverse=True)
print(len(files), "files,", round(sum(s for s, _ in files) / 1e9, 1), "GB; the largest:", [(p.split("/")[-2:], round(s / 1e6)) for s, p in files[:4]], flush=True)
N = 12
parts, load = [[] for _ in range(N)], [0] * N
for s, p in files:  # the largest first, always to the emptiest part
    k = load.index(min(load))
    parts[k].append(p)
    load[k] += s


def send(k):
    open(f"/tmp/l{k}", "w").write("\n".join(parts[k]))
    for t in range(6):
        r = sh(f"rsync -LW --inplace --partial --timeout=90 --files-from=/tmp/l{k} -e '{SSH}' /kaggle/input/ root@{HOST}:/kaggle/input/")
        if r.returncode == 0:
            print(f"part {k}: {load[k] / 1e9:.1f} GB at {time.time() - T0:.0f} s", flush=True)
            return True
        print(f"part {k}, try {t}: {r.returncode} {r.stdout[-300:]}", flush=True)
        time.sleep(10)
    return False


with ThreadPoolExecutor(N) as ex:
    ok = list(ex.map(send, range(N)))
if not all(ok):
    sys.exit("not everything arrived")
r = sh(f"{SSH} root@{HOST} 'cd /kaggle/input && find . -type f | wc -l && du -sb . | cut -f1 && echo {len(files)} {sum(s for s, _ in files)} > /kaggle/SENT'")
print("there now:", r.stdout.split(), "sent:", len(files), sum(s for s, _ in files), f"in {time.time() - T0:.0f} s", flush=True)
