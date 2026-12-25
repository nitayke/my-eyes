"""Synthesize the promo soundtrack (100 BPM, 48 kHz stereo) into public/music.wav.

No samples, no vocals, no licences: everything is generated here. Cue times come from src/cues.json (beats), the same
file the picture uses, so hits land on the cut by construction.

  act 1  soft electric piano, light beat       everyday scrolling
  the ad the music sinks under a low-pass and slows down; sub hit, uneasy drone, reversed swell, a breath of silence
  lock   the full groove opens on the exact frame the cover lands: drums, side-chained bass, wide chords, arpeggio
  chips  drums thin out and build              end card: open C major with a bell motif
Usage (from the repo root): ml/.venv/Scripts/python docs/play/video-remotion/scripts/music.py [cues.json out.wav]
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parent.parent
CUES, WAV = (Path(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (ROOT / "src" / "cues.json", ROOT / "public" / "music.wav")
CUE = json.loads(CUES.read_text(encoding="utf-8"))
SR = 48000
BEAT = 60 / CUE["bpm"]
N = int(CUE["total"] * BEAT * SR)
AD, LOCK, CHIPS, PUSH, END = (CUE[k] for k in ("ad", "lock", "chips", "pushBack", "end"))
rng = np.random.default_rng(7)


def bus():
    return np.zeros((2, N + 4 * SR))


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def tt(sec):
    return np.arange(int(sec * SR)) / SR


def filt(x, kind, fc, order=2):
    return sosfilt(butter(order, fc, kind, fs=SR, output="sos"), x)


def put(dst, sig, beat, vol=1.0, pan=0.0):
    """sig: mono or (2, n). Equal-power pan for mono."""
    i = int(round(beat * BEAT * SR))
    if sig.ndim == 1:
        a = (pan + 1) * np.pi / 4
        sig = np.stack([sig * np.cos(a), sig * np.sin(a)]) * 1.2
    n = min(sig.shape[1], dst.shape[1] - i)
    dst[:, i:i + n] += vol * sig[:, :n]


def adsr(n, a, r, hold):
    x = np.arange(n) / SR
    return np.clip(x / a, 0, 1) * np.where(x > hold, np.exp(-(x - hold) / r), 1)


# ---------- instruments ----------
def epiano(m, dur):
    x = tt(dur + 1.0)
    f = hz(m)
    mod = np.sin(2 * np.pi * f * x) * 1.1 * np.exp(-x * 3.5) + 0.35 * np.sin(2 * np.pi * 14 * f * x) * np.exp(-x * 22)
    s = np.sin(2 * np.pi * f * x + mod) * np.exp(-x * 1.5) * adsr(len(x), 0.004, 0.18, dur)
    trem = 0.18 * np.sin(2 * np.pi * 4.2 * x)
    return np.stack([s * (1 + trem), s * (1 - trem)])


def saw(f, x, ph):
    # band-limited enough: additive up to 9 kHz
    k = np.arange(1, max(2, int(min(9000 / f, 40))))
    return (np.sin(2 * np.pi * np.outer(k * f, x) + np.outer(k, [ph])) / k[:, None]).sum(0) * 0.6


def superpad(notes, beats, cutoff, attack=0.02):
    x = tt(beats * BEAT + 0.5)
    out = np.zeros((2, len(x)))
    for m in notes:
        for c, det in ((0, 0.9955), (1, 1.0045), (0, 1.0018), (1, 0.9982)):
            out[c] += saw(hz(m) * det, x, rng.uniform(0, 6.28))
    out = filt(filt(out, "low", cutoff), "high", 180)
    return out * adsr(len(x), attack, 0.12, beats * BEAT) / len(notes)


def bass(m, dur):
    x = tt(dur + 0.08)
    f = hz(m)
    # harmonics matter: phone speakers do not play the fundamental
    s = np.sin(2 * np.pi * f * x) + 0.55 * np.sin(4 * np.pi * f * x) + 0.4 * np.sin(6 * np.pi * f * x) * np.exp(-x * 5) + 0.22 * np.sin(8 * np.pi * f * x) * np.exp(-x * 8)
    return np.tanh(1.3 * s) * adsr(len(x), 0.006, 0.03, dur)


def bell(m, dur=1.6):
    x = tt(dur)
    f = hz(m)
    return np.exp(-x * 4) * np.sin(2 * np.pi * f * x + 1.6 * np.exp(-x * 7) * np.sin(2 * np.pi * 3.5 * f * x)) * np.clip(x / 0.002, 0, 1)


def pluck(m, bright=1.0):
    x = tt(0.55)
    s = saw(hz(m), x, 0.3)
    lo, hi = filt(s, "low", 900), filt(s, "low", 4200)
    e = np.exp(-x * 16)
    return (lo * (1 - e) + hi * e * bright) * np.exp(-x * 8) * np.clip(x / 0.002, 0, 1)


def kick(punch=1.0):
    x = tt(0.42)
    f = 50 + 120 * np.exp(-x * 42) + 500 * np.exp(-x * 300)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 8.5)
    click = filt(rng.standard_normal(len(x)), "band", [1800, 6000]) * np.exp(-x * 260) * 0.6
    return np.tanh(1.8 * punch * (s + click)) * 0.8


def clap():
    x = tt(0.35)
    n = filt(rng.standard_normal((2, len(x))), "band", [900, 6500])
    e = sum(np.where(x >= d, np.exp(-(x - d) * k), 0) for d, k in ((0, 220), (0.011, 220), (0.022, 24)))
    return n * e * 0.55


def hat(open_=False):
    x = tt(0.25 if open_ else 0.07)
    return filt(rng.standard_normal(len(x)), "high", 7500, 4) * np.exp(-x * (16 if open_ else 75))


def reverse_swell(beats):
    x = tt(beats * BEAT)
    p = x / x[-1]
    n = filt(rng.standard_normal((2, len(x))), "band", [500, 7000])
    tone = sum(saw(hz(m), x, 0.2) for m in (57, 60, 64)) * 0.25
    return (n * 0.5 + filt(tone, "low", 2500)) * p ** 3.2


def sub_drop():
    x = tt(1.7)
    f = 44 + 70 * np.exp(-x * 5)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return np.tanh(2.2 * s) * np.exp(-x * 2.1) * np.clip(x / 0.003, 0, 1)


# ---------- act 1 ----------
act1, drums1 = bus(), bus()
for i, ch in enumerate([[57, 64, 67, 72], [53, 60, 64, 69], [48, 55, 64, 71]]):
    start = i * 4
    for at, d, v in ((0, 1.6, 1), (1.75, 0.6, 0.55), (2.5, 1.3, 0.75)):
        if start + at < AD:
            for k, m in enumerate(ch):
                put(act1, epiano(m, d * BEAT), start + at + k * 0.012, 0.085 * v)
    if start < AD:
        put(act1, bass(ch[0] - 12 if ch[0] > 50 else ch[0], 1.4 * BEAT), start, 0.13)
        put(act1, bass(ch[0] - 12 if ch[0] > 50 else ch[0], 0.8 * BEAT), start + 2.5, 0.10)
for at, m in ((1, 76), (1.5, 79), (3, 84), (4.5, 81), (5.5, 79), (7, 76), (7.5, 72), (9, 74), (9.5, 76)):
    put(act1, bell(m), at, 0.045, 0.45 * (-1) ** int(at * 2))
for q in range(2, AD):
    put(drums1, kick(0.7), q, 0.30 if q % 2 == 0 else 0)
    put(drums1, clap(), q, 0.13 if q % 2 else 0)
    put(drums1, hat(), q + 0.5, 0.07, 0.3)
    put(drums1, hat(), q + 0.27, 0.03, -0.3)

# ---------- the ad ----------
ad = bus()
hold = LOCK - AD
put(ad, sub_drop(), AD, 0.62)
x = tt((hold - 0.25) * BEAT)
p = x / x[-1]
drone = np.stack([sum(saw(hz(m) * d, x, 1.0 + m) for m in (45, 46, 52)) for d in (0.997, 1.003)])
drone = filt(drone, "low", 420) + 0.5 * filt(drone, "band", [420, 1500]) * p ** 2
put(ad, drone * np.clip(x / 0.5, 0, 1) * (0.45 + 0.55 * p) * (0.8 + 0.2 * np.sin(2 * np.pi * 5 * p * x)), AD, 0.105)
put(ad, reverse_swell(3.2), LOCK - 3.35, 0.34)

# ---------- the groove ----------
chords, arp, low, drums = bus(), bus(), bus(), bus()
prog = [(LOCK, 4, 48, [60, 64, 67, 72]), (LOCK + 4, 4, 43, [59, 62, 67, 74]), (LOCK + 8, 4, 45, [60, 64, 69, 72]),
        (LOCK + 12, 2, 41, [60, 65, 69, 72]), (LOCK + 14, 4, 45, [60, 64, 69, 76]), (LOCK + 18, 4, 41, [57, 60, 65, 72]),
        (LOCK + 22, 4, 43, [59, 62, 67, 74])]
assert prog[-1][0] + prog[-1][1] == END
for start, ln, root, ch in prog:
    thin = start >= PUSH
    cut = 2300 if not thin else 1100 + 500 * (start - PUSH) / 4
    put(chords, superpad(ch, ln - 0.06, cut), start, 0.30 if not thin else 0.24)
    for k in range(ln * 2):  # off-beat bass
        q = start + k / 2
        if not thin or k % 2 == 0:
            put(low, bass(root + (12 if k % 4 == 3 else 0), 0.42 * BEAT), q, 0.25)
    for k in range(ln * 4):
        q = start + k / 4
        note = ch[[0, 2, 1, 3, 2, 1, 3, 2][k % 8]] + 12
        put(arp, pluck(note, 1.0 if not thin else 0.6), q, (0.11 if k % 4 == 0 else 0.075) * (0.8 if thin else 1), (-0.55, 0.55)[k % 2])
beats_on = np.arange(LOCK, END)
for q in beats_on:
    build = q >= END - 4
    put(drums, kick(), q, 0.0 if build and q >= END - 1 else (0.60 if q < PUSH else 0.42))
    if (q - LOCK) % 2 == 1:
        put(drums, clap(), q, 0.40 if q < PUSH else 0.24)
    put(drums, hat(True), q + 0.5, 0.10)
    for h in (0.25, 0.75):
        put(drums, hat(), q + h + 0.02, 0.06, 0.35)
for k in range(12):  # roll into the end card
    put(drums, clap(), END - 3 + k / 4, 0.05 + 0.02 * k)
put(ad, reverse_swell(2), END - 2.05, 0.22)
for at in (LOCK, END):  # crash
    x = tt(2.2)
    put(drums, filt(rng.standard_normal((2, len(x))), "high", 4500) * np.exp(-x * 2.6), at, 0.16)

# hook over the main groove
hook = bus()
for at, m in ((0, 79), (0.75, 76), (1.5, 84), (3, 83), (4, 79), (4.75, 74), (5.5, 83), (7, 81), (8, 84), (8.75, 81), (9.5, 88), (11, 86), (12, 84), (13, 81)):
    put(hook, bell(m, 1.4), LOCK + at, 0.13, 0.15)

# ---------- end card ----------
end = bus()
put(end, kick(1.1), END, 0.62)
put(end, superpad([48, 55, 60, 64, 67, 74], CUE["total"] - END - 1.5, 2600), END, 0.42)
put(end, bass(36 + 12, 2.6), END, 0.24)
for i, m in enumerate((72, 76, 79, 84, 88)):
    put(end, bell(m, 2.6), END + 1 + i * 0.5, 0.13, (-0.4, 0.4)[i % 2])
put(end, bell(91, 3.0), END + 4, 0.08)

# ---------- mix ----------
n_all = N + 4 * SR
beat_t = np.arange(n_all) / SR / BEAT
phase = beat_t % 1
duck = np.where((beat_t >= LOCK) & (beat_t < END), 1 - 0.55 * np.exp(-phase * 5.5), 1.0)


def reverb(x, sec, wet, pre=0.02):
    t = tt(sec)
    ir = rng.standard_normal((2, len(t))) * np.exp(-t * 6.9 / sec)
    ir = filt(filt(ir, "low", 6000), "high", 250)
    ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    y = np.stack([fftconvolve(x[c], ir[c])[:n_all] for c in (0, 1)])
    d = int(pre * SR)
    return x + wet * np.pad(y, ((0, 0), (d, 0)))[:, :n_all]


def delay(x, beats, fb, wet):
    d = int(beats * BEAT * SR)
    out, tap = x.copy(), x
    for k in range(1, 5):
        tap = np.pad(tap, ((0, 0), (d, 0)))[::-1, :n_all] * (fb if k > 1 else wet)
        out = out + tap
    return out


act1 += 0.9 * filt(act1, "high", 900, 1)
first = reverb(act1, 1.4, 0.35) + reverb(drums1, 0.6, 0.12)
# under the ad the first act sinks: it slows down (tape) and goes dark
i0, ln = int(AD * BEAT * SR), int(1.3 * BEAT * SR)
src = first[:, i0 - int(1.0 * BEAT * SR):i0 + ln].copy()
pos = np.cumsum(np.linspace(1, 0.12, ln)).astype(int)
stop = filt(src[:, np.clip(pos, 0, src.shape[1] - 1)], "low", 900) * np.linspace(1, 0, ln) ** 1.3
edge = int(0.004 * SR)
stop[:, :edge] *= np.linspace(0, 1, edge)
first[:, i0 - edge:i0] *= np.linspace(1, 0, edge)
first[:, i0:] = 0
first[:, i0:i0 + ln] += stop

groove = reverb(delay(arp, 0.75, 0.45, 0.35), 1.6, 0.30) * duck + reverb(chords, 2.0, 0.35) * duck + low * duck
groove += reverb(delay(hook, 0.75, 0.4, 0.3), 2.2, 0.4) * (0.6 + 0.4 * duck) + reverb(drums, 0.7, 0.10)
tension = reverb(ad, 2.4, 0.35)
# a breath of silence right before the lock
gap0, gap1 = int((LOCK - 0.16) * BEAT * SR), int(LOCK * BEAT * SR)
tension[:, gap0:gap1] *= np.linspace(1, 0, gap1 - gap0) ** 4
i = int(END * BEAT * SR)
groove[:, i:] *= np.exp(-np.arange(n_all - i) / SR * 3.5)
mix = (first * 1.25 + tension + groove + reverb(end, 2.8, 0.45))[:, :N]
mix = filt(mix, "high", 28)
# tilt towards the presence range: most viewers listen on a phone speaker
mix = mix + 0.55 * filt(mix, "high", 1500, 1) + 0.5 * filt(mix, "high", 5000, 1) - 0.2 * filt(mix, "low", 140, 1)
t = np.arange(N) / SR
mix *= np.clip((N / SR - t) / 1.2, 0, 1) * np.clip(t / 0.02, 0, 1)
mix = np.tanh(mix * 1.15 / np.percentile(np.abs(mix), 99.9)) * 0.8

with wave.open(str(WAV), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype("<i2").tobytes())
print("wrote music.wav", N / SR, "s")
