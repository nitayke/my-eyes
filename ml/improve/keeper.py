"""Free Kaggle CPU job: copies the weights and logs of one rented machine into its own output every 5 minutes, so that nothing is lost when the user's PC is closed. When the training is over and everything is here it tells
the machine (KEPT), which then ends itself. Written by ml/improve/train.py; the key opens only that machine."""
import os
import subprocess
import time

HOST, PORT, KEY = __WHERE__
T0, OUT = time.time(), "/kaggle/working/out"
sh = lambda c: subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # noqa: E731
if sh("which rsync ssh").returncode:
    sh("apt-get update -qq; apt-get install -y -qq rsync openssh-client")
open("/tmp/k", "w").write(KEY)
os.chmod("/tmp/k", 0o600)
os.makedirs(OUT, exist_ok=True)
SSH = f"ssh -i /tmp/k -p {PORT} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=20"
good, last = time.time(), 0
while time.time() - T0 < __SECONDS__:
    end = sh(f"{SSH} root@{HOST} 'cat /root/out/END'")  # asked for before the copy: what is copied then is complete
    r = sh(f"rsync -a --timeout=120 --exclude=state.pt --exclude='*fp16*' --exclude='*.part' -e '{SSH}' root@{HOST}:/root/out/ {OUT}/")
    if r.returncode == 0:
        good = time.time()
        if end.returncode == 0 and end.stdout.strip():
            print("over, exit", end.stdout.strip(), sh(f"{SSH} root@{HOST} 'touch /root/out/KEPT'").stdout, flush=True)
            break
    elif time.time() - good > 2400:
        print("the machine does not answer any more:", r.stdout[-300:], flush=True)
        break
    if time.time() - last > 1800:
        last = time.time()
        print(f"{(time.time() - T0) / 60:.0f} min", r.returncode, sh(f"find {OUT} -type f | wc -l; du -sm {OUT}").stdout.split(), flush=True)
    time.sleep(300)
os.remove("/tmp/k")
