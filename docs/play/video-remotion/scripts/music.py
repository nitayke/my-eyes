"""Synthesize the promo music bed (28 s, 44.1 kHz stereo) into public/music.wav.

No samples, no copyrighted material: pads, plucks, a soft kick/hat pulse and a tape-stop, all generated here.
Cue times (seconds) follow src/timeline.ts (30 fps): ad pops 6.87, rewind 10.2-11.6, protected feed 11.6,
features 20.4, end card 24.0.
Usage (from the repo root): ml/.venv/Scripts/python docs/play/video-remotion/scripts/music.py
"""
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "public" / "music.wav"
SR, T = 44100, 28.0
N = int(SR * T)
t = np.arange(N) / SR
L = np.zeros(N)
R = np.zeros(N)
rng = np.random.default_rng(7)

AD, RW0, RW1, END = 6.87, 10.2, 11.6, 24.0
BEAT = 0.6  # 100 BPM in act 2


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def add(sig, i0, pan=0.0):
    i1 = min(N, i0 + len(sig))
    sig = sig[: i1 - i0]
    L[i0:i1] += sig * (1 - pan) * 0.5 ** 0.5 * 1.2
    R[i0:i1] += sig * (1 + pan) * 0.5 ** 0.5 * 1.2


def pad(start, dur, notes, vol, bright=1.0):
    n = int((dur + 1.2) * SR)
    x = np.arange(n) / SR
    e = np.clip(x / 0.7, 0, 1) * np.where(x > dur, np.exp(-(x - dur) * 3.5), 1)
    for k, m in enumerate(notes):
        f = hz(m)
        for det, pan in ((0.996, -0.6), (1.004, 0.6)):
            s = np.sin(2 * np.pi * f * det * x) + 0.25 * bright * np.sin(2 * np.pi * 2 * f * det * x)
            add(vol * e * s, int(start * SR), pan)


def pluck(start, m, vol, pan=0.0):
    f = hz(m)
    n = int(1.4 * SR)
    x = np.arange(n) / SR
    s = np.exp(-x * 4.5) * (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) * np.exp(-x * 9))
    add(vol * s, int(start * SR), pan)


def kick(start, vol):
    n = int(0.45 * SR)
    x = np.arange(n) / SR
    f = 48 + 90 * np.exp(-x * 30)
    add(vol * np.exp(-x * 9) * np.sin(2 * np.pi * np.cumsum(f) / SR), int(start * SR))


def hat(start, vol, pan):
    n = int(0.08 * SR)
    s = rng.standard_normal(n)
    s = np.diff(s, prepend=0) * np.exp(-np.arange(n) / SR * 60)
    add(vol * s, int(start * SR), pan)


# act 1: calm, slightly hazy  (Am - F - C)
for i, ch in enumerate([[57, 60, 64], [53, 57, 60], [48, 55, 64]]):
    pad(0.0 + i * 2.2, 2.3, ch, 0.05, 0.6)
for i, m in enumerate([76, 72, 69, 72, 76, 79, 76, 72, 69, 72, 76]):
    pluck(0.3 + i * 0.6, m, 0.055, (-0.4, 0.4)[i % 2])

# the ad: sub drop + uneasy cluster drone that swells until the rewind
n = int(3.4 * SR)
x = np.arange(n) / SR
add(0.42 * np.exp(-x * 1.6) * np.sin(2 * np.pi * 52 * x * (1 - 0.08 * np.clip(x, 0, 1))), int(AD * SR))
pad(AD + 0.05, RW0 - AD - 0.2, [45, 46, 52, 53], 0.022, 1.4)

# tape-stop: everything before the rewind slows down and pitches down over 0.4 s
i0, i1 = int(RW0 * SR), int((RW0 + 0.4) * SR)
for ch in (L, R):
    seg = ch[i0 - int(0.6 * SR):i0].copy()
    speed = np.linspace(1, 0.05, i1 - i0)
    pos = np.clip(np.cumsum(speed), 0, len(seg) - 1).astype(int)
    ch[i0:i1] = seg[pos] * np.linspace(1, 0, i1 - i0)
    ch[i1:int(RW1 * SR)] *= 0.08

# act 2: bright, steady pulse (C - G - Am - F, 2 bars each)
prog = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]
s = RW1
k = 0
while s < END - 0.1:
    ch = prog[k % 4]
    pad(s, BEAT * 4 - 0.1, ch, 0.026)
    for b in range(4):
        tb = s + b * BEAT
        if tb >= END - 0.05:
            break
        kick(tb, 0.32 if b % 2 == 0 else 0.22)
        hat(tb + BEAT / 2, 0.05, (-0.5, 0.5)[b % 2])
        arp = [ch[0] + 12, ch[1] + 12, ch[2] + 12, ch[1] + 12]
        pluck(tb, arp[b], 0.05, -0.35)
        pluck(tb + BEAT / 2, arp[(b + 2) % 4] + 12, 0.025, 0.35)
    s += BEAT * 4
    k += 1

# end card: open resolve
pad(END, 4.0, [48, 55, 60, 64, 67, 71], 0.028)
kick(END, 0.35)
for i, m in enumerate([72, 76, 79, 84]):
    pluck(END + 0.15 + i * 0.18, m, 0.06, (-0.5, 0.5)[i % 2])

# simple stereo room: two short delays
for ch, d in ((L, 0.083), (R, 0.117)):
    k = int(d * SR)
    ch[k:] += 0.22 * ch[:-k].copy()

fade = np.clip((T - t) / 1.5, 0, 1) * np.clip(t / 0.3, 0, 1)
st = np.stack([L, R], axis=1) * fade[:, None]
st = np.tanh(st * 1.5) * 0.7
pcm = (st * 32767).astype("<i2")
with wave.open(str(OUT), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", OUT)
