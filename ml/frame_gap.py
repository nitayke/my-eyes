"""WRONG LEAD, kept as a warning (28 Dec 2026): the cover log shows that at least three of these were judged whole; the saved 512 px file was the difference (apps/android-spike/CLAUDE.md). With ~60 views one always fits.

Which picture did the app judge? The 7 needless covers of 27 Dec 2026 where the model is right on the saved picture and the phone covered anyway.
A report keeps the six scores of the phone, so every way in which the judged frame could differ (cut by an edge, shifted box, dimmed, blurred, a loading placeholder, mid-animation) is tried on
the saved picture, and the one whose six scores come nearest to the phone's is printed. Only scores are read, nobody looks at a picture.

    python ml/frame_gap.py            # ~1 minute
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import real_use as ru  # noqa: E402  (sets the letterbox mode)

ts = ru.ts
IDS = "121119-91b7 121709-53c1 122017-1b57 123908-2315 123937-9afa 164730-03d8 232441-4d7b".split()
KEYS = ("woman", "casual", "reveal", "man", "nude", "strong")


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def soft(x, k):
    """A small version stretched to full size: a placeholder that is still loading."""
    h, w = x.shape[1:]
    y = F.interpolate(x[None], size=(max(2, h // k), max(2, w // k)), mode="area")
    return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)[0]


def ways(x):
    h, w = x.shape[1:]
    yield "as saved", x
    for f in (.03, .06, .1, .15, .2, .25, .3, .4, .5, .6, .7):
        yield f"cut bottom {f:.0%}", x[:, :h - int(h * f)]
        yield f"cut top {f:.0%}", x[:, int(h * f):]
        if f <= .3:
            yield f"cut both {f:.0%}", x[:, int(h * f / 2):h - int(h * f / 2)]
            yield f"cut left {f:.0%}", x[:, :, int(w * f):]
            yield f"cut right {f:.0%}", x[:, :, :w - int(w * f)]
    for a in (.3, .5, .7, .85):
        yield f"dim to {a}", x * a
        yield f"faded to white {a}", x * a + 1 - a
    for k in (2, 4, 8, 16):
        yield f"blurred 1/{k}", soft(x, k)
    for s in (.5, .7, .85):   # mid-animation: the photo smaller inside the same box, on black
        y = torch.zeros_like(x)
        z = F.interpolate(x[None], size=(int(h * s), int(w * s)), mode="bilinear", align_corners=False, antialias=True)[0]
        t, l = (h - z.shape[1]) // 2, (w - z.shape[2]) // 2
        y[:, t:t + z.shape[1], l:l + z.shape[2]] = z
        yield f"shrunk to {s}", y


def main():
    torch.set_num_threads(max(4, (os.cpu_count() or 8) // 2))
    net = ts.load_net("ml/out/f31/f31g.pt").eval()
    rows = {r["id"][9:]: r for r in json.load(open("ml/out/improve/reports.json", encoding="utf-8"))}
    for i in IDS:
        r = rows[i]
        x = ts.to_tensor(Image.open(r["file"]).convert("RGB"))
        names, views = [], []
        for n, y in ways(x):
            h, w = y.shape[1:]
            dx, dy = int(w * .12), int(h * .12)
            names.append(n)
            views += [ru.as_the_phone(y), ru.as_the_phone(y[:, dy:h - dy, dx:w - dx])]
        with torch.inference_mode():
            z = torch.cat([net(torch.stack(views[k:k + 32]))[:, :6] for k in range(0, len(views), 32)]).numpy().reshape(-1, 2, 6)
        phone = np.array([r["scores"][k] for k in KEYS])
        one_look = all(float(np.float16(v)) == v for v in phone)   # the GPU answers in half precision; a mean of two looks does not land on such a value
        got = lo(z[:, 0]) if one_look else lo(z).mean(1)
        d = np.abs(got - np.clip(lo(phone), -8, 8)).mean(1)
        p = 1 / (1 + np.exp(-got))
        print(f"\n{i} {r['pkg'].split('.')[-1]} box {r['box']} {'one look' if one_look else 'two looks'}; phone " + " ".join(f"{k} {v:.3f}" for k, v in zip(KEYS, phone)))
        for k in [0] + [int(k) for k in np.argsort(d)[:4] if k]:
            print(f"  {names[k]:22s} distance {d[k]:.2f}  " + " ".join(f"{v:.3f}" for v in p[k]))


if __name__ == "__main__":
    main()
