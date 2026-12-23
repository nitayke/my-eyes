"""Master out/raw.mp4 into out/promo_v2.mp4 (video stream copied untouched).

Measured, then a plain gain to -14 LUFS with a true-peak limiter at about -1.5 dBTP (social platforms' level), after a light limiter for stray SFX peaks.
No compressor: the quiet moment under the ad and the drop when the cover lands are the point of the soundtrack.
Prints loudness per second for checking.
Usage: python scripts/master.py [in.mp4 out.mp4]   (from docs/play/video-remotion; needs ffmpeg on PATH)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"
SRC, DST = (Path(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (OUT / "raw.mp4", OUT / "promo_v2.mp4")
TARGET = "I=-14:TP=-1:LRA=20"
LIMIT = "alimiter=limit=0.7:attack=2:release=60:level=false"

probe = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(SRC), "-vn", "-af",
                        f"{LIMIT},loudnorm={TARGET}:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
m = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])
gain = -14 - float(m["input_i"])
print("before:", m["input_i"], "LUFS, peak", m["input_tp"], "dBTP, LRA", m["input_lra"], "-> gain", round(gain, 1), "dB")
AF = f"{LIMIT},volume={gain:.2f}dB,aresample=192000,alimiter=limit=0.84:attack=1:release=50:level=false,aresample=48000"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(SRC), "-c:v", "copy", "-af", AF,
                "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(DST)], check=True)

log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(DST), "-vn",
                      "-af", "ebur128=metadata=1,ametadata=print:key=lavfi.r128.M:file=-", "-f", "null", "-"],
                     capture_output=True, text=True).stdout
sec: dict[int, list[float]] = {}
t = 0.0
for line in log.splitlines():
    if m := re.search(r"pts_time:([\d.]+)", line):
        t = float(m.group(1))
    elif m := re.search(r"r128\.M=(-?[\d.]+)", line):
        sec.setdefault(int(t), []).append(float(m.group(1)))
print("momentary loudness per second (LUFS):")
print(" ".join(f"{s}:{sum(v) / len(v):.1f}" for s, v in sorted(sec.items())))
