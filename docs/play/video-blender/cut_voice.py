"""Cut the spoken pieces of voice_modal.py (out/voice/a0.wav ...) into the sentences compose.py places: out/voice/v*.wav."""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

V = Path(__file__).resolve().parent / "out/voice"
CUT = {"a": [("v1", None), ("v2", "ולפעמים")], "b": [("v3", None), ("v3b", "רק")], "c": [("v4", None), ("v5", "ה"), ("v5b", "שום")], "d": [("v7", None)]}
FIT = {"v4": 1.5, "v7": 3.95}  # wanted length (s): the pace changes, the pitch does not
for g, parts in CUT.items():
    x, sr = sf.read(V / f"{g}0.wav")
    words = json.loads((V / f"{g}0.json").read_text(encoding="utf-8"))["words"]
    win = int(.02 * sr)
    env = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, "same"))
    edges, i = [0], 0
    for _, first in parts[1:]:
        i = next(k for k in range(i + 1, len(words)) if words[k][0].strip().startswith(first) and (first != "ה" or "לסנן" in words[k - 1][0]))
        lo, hi = int((words[i][1] - .22) * sr), int((words[i][1] + .12) * sr)
        edges.append(lo + int(np.argmin(env[lo:hi])))  # the quietest moment around the boundary
    edges.append(len(x))
    for (name, _), a, b in zip(parts, edges, edges[1:]):
        y, e = x[a:b], env[a:b]
        on = np.flatnonzero(e > .02 * env.max())
        y = y[max(0, on[0] - int(.03 * sr)):on[-1] + int(.10 * sr)].copy()
        # pauses inside a sentence: at most a quarter of a second
        quiet = np.sqrt(np.convolve(y ** 2, np.ones(win) / win, "same")) < .025 * env.max()
        keep, run = np.ones(len(y), bool), 0
        for q in range(len(y)):
            run = run + 1 if quiet[q] else 0
            keep[q] = run < .25 * sr
        y = y[keep]
        n = int(.012 * sr)
        y[:n] *= np.linspace(0, 1, n)
        y[-n * 3:] *= np.linspace(1, 0, n * 3)
        y *= .1 / np.sqrt(np.mean(y[np.abs(y) > .01] ** 2))  # same loudness for every sentence
        sf.write(V / f"{name}.wav", np.clip(y, -.95, .95), sr)
        if name in FIT:
            tmp = V / "tmp.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(V / f"{name}.wav"), "-af", f"atempo={len(y) / sr / FIT[name]:.3f}", str(tmp)], check=True)
            tmp.replace(V / f"{name}.wav")
        print(name, f"{sf.info(V / f'{name}.wav').duration:.2f}s")
