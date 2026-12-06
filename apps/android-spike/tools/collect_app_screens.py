"""Collects full-resolution phone screens + candidate photo boxes for the PhotoRegions benchmark (app screens).

For each step: wait for the scroll to settle, dump the UI tree (uiautomator: class names and bounds only, no text
is kept), take a screencap (PNG, 1080x2460 on the Redmi 13), then swipe. Candidate "true photos" = image/video
views (ImageView, TextureView, SurfaceView, VideoView, ...) >= 128 px on both sides. They are candidates only:
review them on a contact sheet before using them as ground truth (some apps draw photos in custom views).

Run with our accessibility service OFF, or screencap also captures our covers. Output stays under
tools/build/app_bench/ (gitignored: these are the user's screens; never commit or upload them).

    ml/.venv/Scripts/python apps/android-spike/tools/collect_app_screens.py <serial> <name> <steps> [--url URL | --pkg PKG]
Appends to tools/build/app_bench/candidates.jsonl: {"file", "app", "photos": [[l, t, r, b], ...]}.
"""
import argparse
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET

ADB = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")
OUT = os.environ.get("APP_BENCH_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "app_bench")
IMAGE_CLASSES = re.compile(r"(ImageView|TextureView|SurfaceView|VideoView|PlayerView|Image)$")
MIN_SIDE = 128


def adb(serial, *args, binary=False):
    r = subprocess.run([ADB, "-s", serial, *args], capture_output=True)
    return r.stdout if binary else r.stdout.decode("utf-8", "replace")


def boxes(serial):
    adb(serial, "shell", "uiautomator", "dump", "/sdcard/ui_bench.xml")
    xml = adb(serial, "exec-out", "cat", "/sdcard/ui_bench.xml")
    out = []
    try:
        root = ET.fromstring(xml[xml.find("<"):])
    except ET.ParseError:
        return None
    for n in root.iter("node"):
        if not IMAGE_CLASSES.search(n.get("class", "")):
            continue
        m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", n.get("bounds", ""))
        if m:
            l, t, r, b = map(int, m.groups())
            if r - l >= MIN_SIDE and b - t >= MIN_SIDE:
                out.append([l, t, r, b])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial"); ap.add_argument("name"); ap.add_argument("steps", type=int)
    ap.add_argument("--url"); ap.add_argument("--pkg")
    ap.add_argument("--settle", type=float, default=1.5)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.url:
        adb(a.serial, "shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", a.url, "com.android.chrome")
        time.sleep(4)
    elif a.pkg:
        adb(a.serial, "shell", "monkey", "-p", a.pkg, "-c", "android.intent.category.LAUNCHER", "1")
        time.sleep(4)
    with open(os.path.join(OUT, "candidates.jsonl"), "a", encoding="utf-8", newline="\n") as meta:
        for s in range(a.steps):
            time.sleep(a.settle)
            b = boxes(a.serial)
            png = adb(a.serial, "exec-out", "screencap", "-p", binary=True)
            name = f"{a.name}_{s:02d}.png"
            open(os.path.join(OUT, name), "wb").write(png)
            meta.write(json.dumps({"file": name, "app": a.name, "photos": b}) + "\n")
            print(name, "boxes", None if b is None else len(b), flush=True)
            adb(a.serial, "shell", "input", "swipe", "540", "1900", "540", "900", "400")


if __name__ == "__main__":
    main()
