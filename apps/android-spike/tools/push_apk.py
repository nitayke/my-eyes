"""Install an APK over a weak Wi-Fi link: 2 MB parts, each checked by md5 on the phone, with reconnects and retries; then joined, checked and installed.

A single `adb push` of the 69 MB spike APK died three times on 24 Dec 2026 ("failed to read stat response"); in parts it took 133 s without a failure.
Parts that are already on the phone are not sent again, so an interrupted run goes on where it stopped.

    python tools/push_apk.py [APK] [--serial 192.168.68.138:5555] [--no-install]

HyperOS may ask to approve the installation: warn the user first. Afterwards check `dumpsys accessibility | grep "Enabled services"`.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ADB = os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe")
APK = Path(__file__).resolve().parents[1] / "app/build/outputs/apk/spike/debug/app-spike-debug.apk"
PART, PARTS, DST = 2 << 20, "/data/local/tmp/parts", "/data/local/tmp/spike.apk"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("apk", nargs="?", type=Path, default=APK)
    ap.add_argument("--serial", default="192.168.68.138:5555")
    ap.add_argument("--no-install", action="store_true")
    a = ap.parse_args()

    def adb(*cmd, t=25):
        try:
            r = subprocess.run([ADB, "-s", a.serial, *cmd], capture_output=True, text=True, timeout=t)
            return r.returncode, (r.stdout + r.stderr).strip()
        except subprocess.TimeoutExpired:
            return -1, "timeout"

    def connect():
        """True when the phone answers again."""
        if ":" not in a.serial:
            return adb("get-state")[0] == 0
        try:
            subprocess.run([ADB, "disconnect", a.serial], capture_output=True, timeout=15)
            return "connected" in subprocess.run([ADB, "connect", a.serial], capture_output=True, text=True, timeout=20).stdout
        except subprocess.TimeoutExpired:
            return False

    data = a.apk.read_bytes()
    parts = [data[i:i + PART] for i in range(0, len(data), PART)]
    names = [f"p{i:03d}" for i in range(len(parts))]
    md5 = [hashlib.md5(p).hexdigest() for p in parts]
    say(f"{len(data) >> 20} MB in {len(parts)} parts")
    while not connect():
        time.sleep(3)
    adb("shell", f"mkdir -p {PARTS}")
    there = dict(reversed(line.split()) for line in adb("shell", f"cd {PARTS} && md5sum p* 2>/dev/null", t=40)[1].splitlines() if len(line.split()) == 2)
    left, fails = [i for i in range(len(parts)) if there.get(names[i]) != md5[i]], 0
    say(len(parts) - len(left), "already there")
    with tempfile.TemporaryDirectory() as tmp:
        while left:
            i = left[0]
            src = os.path.join(tmp, names[i])
            Path(src).write_bytes(parts[i])
            ok = adb("push", src, f"{PARTS}/{names[i]}", t=40)[0] == 0 and md5[i] in adb("shell", f"md5sum {PARTS}/{names[i]}", t=15)[1]
            os.remove(src)
            if ok:
                left.pop(0)
                say(f"part {i + 1} ok, {len(left)} left")
                continue
            fails += 1
            say(f"part {i + 1} failed")
            if fails > 200:
                sys.exit("the phone does not hold the connection")
            left.append(left.pop(0))
            while not connect():
                time.sleep(3)
    for _ in range(10):
        if hashlib.sha256(data).hexdigest() in adb("shell", f"cat {PARTS}/p* > {DST} && sha256sum {DST}", t=60)[1]:
            break
        connect()
    else:
        sys.exit("the joined file is not the same")
    adb("shell", f"rm -r {PARTS}")
    say("the whole file is on the phone, checksum equal,", fails, "failures on the way")
    if not a.no_install:
        say("install:", adb("shell", f"pm install -r {DST}", t=120)[1])
        adb("shell", f"rm -f {DST}")


if __name__ == "__main__":
    main()
