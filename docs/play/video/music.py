"""Synthesize the promo soundtrack (27 s, 44.1 kHz) into out/music.wav and mux it with out/promo_silent.mp4.

Cues follow promo.html: calm pad while scrolling, a tense low hit when the ad pops (6.6 s), a rewind whoosh (10.4 s),
a chime when the app covers the photo (12.6 s), brighter pad + plucks after that, a resolve on the end card (22.8 s).
Usage: ml/.venv/Scripts/python docs/play/video/music.py
"""
import subprocess
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
SR, T = 44100, 27.0
t = np.arange(int(SR * T)) / SR
mix = np.zeros_like(t)


def note(f):  # MIDI note -> Hz
    return 440 * 2 ** ((f - 69) / 12)


def env(start, dur, a=.02, r=.3):
    e = np.zeros_like(t)
    i0, i1 = int(start * SR), min(len(t), int((start + dur + r) * SR))
    x = t[i0:i1] - start
    e[i0:i1] = np.clip(x / a, 0, 1) * np.where(x > dur, np.exp(-(x - dur) / max(r, 1e-3) * 4), 1)
    return e


def pad(start, dur, notes, vol):
    e = env(start, dur, a=.6, r=.8)
    for n in notes:
        f = note(n)
        mix[:] += vol * e * (np.sin(2 * np.pi * f * t) + .3 * np.sin(2 * np.pi * f * 2.003 * t)
                             + .25 * np.sin(2 * np.pi * f * .997 * t))


def pluck(start, n, vol=.12):
    f = note(n)
    i0 = int(start * SR)
    x = t[i0:] - start
    mix[i0:] += vol * np.exp(-x * 5) * (np.sin(2 * np.pi * f * x) + .4 * np.sin(4 * np.pi * f * x) * np.exp(-x * 8))


def chime(start, vol=.25):
    i0 = int(start * SR)
    x = t[i0:] - start
    for f, d in [(1318.5, 2.5), (1975.5, 1.8), (2637, 1.2)]:
        mix[i0:] += vol * np.exp(-x * (3 / d)) * np.sin(2 * np.pi * f * x) / 1.6


# act 1: calm pad Am - F - C - G (2 s each)
for i, ch in enumerate([[57, 60, 64], [53, 57, 60], [48, 55, 64]]):
    pad(.3 + i * 2.1, 2.0, ch, .035)
# ad pops: low hit + dissonant drone
i0 = int(6.6 * SR)
x = t[i0:] - 6.6
mix[i0:] += .5 * np.exp(-x * 2.5) * np.sin(2 * np.pi * 55 * x * (1 - .1 * np.clip(x, 0, 1)))
pad(6.7, 3.4, [45, 46, 52], .03)
# rewind whoosh: filtered noise with a falling sweep
rng = np.random.default_rng(1)
i0, i1 = int(10.3 * SR), int(11.2 * SR)
n = rng.standard_normal(i1 - i0)
k = np.linspace(40, 4, i1 - i0).astype(int)
sm = np.array([n[max(0, j - kk):j + 1].mean() for j, kk in enumerate(k)])
mix[i0:i1] += .5 * sm * np.hanning(i1 - i0)
# act 2: bright C - G - Am - F with plucks, chime at the cover
for i, ch in enumerate([[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60], [60, 64, 67]]):
    pad(11.2 + i * 2.3, 2.2, ch, .03)
arp = [72, 76, 79, 76]
s = 11.4
while s < 22.4:
    pluck(s, arp[int((s - 11.4) / .38) % 4] - (5 if 13.7 < s < 16 else 0), .07)
    s += .38
chime(12.6)
chime(16.4, .15)
# end card: resolve
pad(22.8, 3.4, [48, 55, 60, 64, 67], .03)
chime(23.3, .2)
pluck(23.3, 60, .15)

mix *= np.clip((T - t) / 1.2, 0, 1)  # fade out
mix = np.tanh(mix * 1.4) * .8
pcm = (mix * 32767).astype(np.int16)
with wave.open(str(OUT / "music.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())

subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "promo_silent.mp4"), "-i", str(OUT / "music.wav"),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(OUT / "eynay_promo.mp4")], check=True)
print("wrote", OUT / "eynay_promo.mp4")
