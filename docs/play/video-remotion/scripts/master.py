"""Even out the soundtrack of out/raw.mp4 into out/promo.mp4 (video stream copied untouched).

A gentle compressor tames the SFX peaks, then loudnorm brings the whole film to -16 LUFS with a narrow
loudness range, so quiet and busy parts sound about equally loud. Prints loudness per second for checking.
Usage: python scripts/master.py   (from docs/play/video-remotion; needs ffmpeg on PATH)
"""
import re
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"
AF = "acompressor=threshold=-24dB:ratio=3:attack=5:release=250:makeup=2,loudnorm=I=-16:LRA=5:TP=-1.5"

subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "raw.mp4"), "-c:v", "copy", "-af", AF,
                "-ar", "48000", "-c:a", "aac", "-b:a", "192k", str(OUT / "promo.mp4")], check=True)

log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(OUT / "promo.mp4"), "-vn",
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
