"""Moves the value of black that a finished student sees, inside its weights file (only the buffers `mean` and `std` change; the app and the canvas stay as they are).

Why (24 Dec 2026): f30a was trained in bfloat16. There the normalized black of the letterbox, -2.1183 / -2.0360 / -1.8047, is rounded to -2.125 / -2.03125 / -1.8047, and since the
padding is always exactly this colour, the net learned that very value. In float32 (this PC, the phone) black is .005 away, one early channel falls off a cliff there, and wide photos (their
padding is below them) scored 1-2 logits too low: distance from the teachers on clean photos 61.5 instead of 36.5. f29f (trained in float16 on a T4) does not care: 48.4 at any black.
Black goes to its rounded value plus --move (-0.03 = the middle of the flat range, -.006 to -.1), white to its rounded value.
--test: distance from the teachers for a range of values, on the pictures of a file with x (uint8 canvases), t (teachers' logits) and ar (w / h).

    python ml/fix_black.py ml/out/f30/f30a_final_fp16.pt ml/out/f30/f30b.pt [--move -0.03] [--test ml/out/f30/clean_exam.npz]
"""
import argparse
import os

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_student as ts  # noqa: E402


def round16(v):
    return v.to(torch.bfloat16).to(torch.float32)


MEAN, STD = ts.MEAN.float().flatten(), ts.STD.float().flatten()
BLACK, WHITE = round16(-MEAN / STD), round16((1 - MEAN) / STD)


def buffers(move):
    """mean and std that turn 0 into BLACK + move and 1 into WHITE."""
    b = BLACK + move
    s = 1 / (WHITE - b)
    return (-b * s).view(1, 3, 1, 1), s.view(1, 3, 1, 1)


def distance(net, x, p):
    with torch.inference_mode():
        q = torch.cat([net(x[k:k + 30].float() / 255)[:, :6] for k in range(0, len(x), 30)]).numpy().clip(1e-4, 1 - 1e-4)
    return 1000 * (p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--move", type=float, default=-0.03)
    ap.add_argument("--test", default="")
    a = ap.parse_args()
    if a.test:
        d = np.load(a.test)
        x, ar, p = torch.from_numpy(d["x"]), d["ar"], (1 / (1 + np.exp(-d["t"]))).clip(1e-4, 1 - 1e-4)
        net = ts.load_net(a.src).float().eval()
        kl = distance(net, x, p)
        print(f"as it is: distance {kl.mean():.1f}, w/h < 1.4 {kl[ar < 1.4].mean():.1f}, wider {kl[ar >= 1.4].mean():.1f}", flush=True)
        for move in sorted({-0.1, -0.05, -0.012, 0.0, 0.012, a.move}):
            net.mean, net.std = buffers(move)
            kl = distance(net, x, p)
            print(f"black moved by {move:+.3f}: distance {kl.mean():.1f}, w/h < 1.4 {kl[ar < 1.4].mean():.1f}, wider {kl[ar >= 1.4].mean():.1f}", flush=True)
    sd = torch.load(a.src, map_location="cpu")
    sd["mean"], sd["std"] = buffers(a.move)
    torch.save(sd, a.dst)
    print("mean", sd["mean"].flatten().tolist(), "std", sd["std"].flatten().tolist(), "->", a.dst)


if __name__ == "__main__":
    main()
