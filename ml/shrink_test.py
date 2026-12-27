"""How the app shrinks a photo for the model: one bilinear step (until 27 Dec 2026, up to 0.6.4 as installed then) against halving steps (commit 4613cf1, `Modesty.fillTile`).
The 396 regions of real use (ml/real_use.py; only scores are read), full-size pixels, both views and the app's own rule. Each region is also cut a few pixels to the side:
the app scans a photo again and again, and one cut over the threshold is enough for a cover.

    python ml/shrink_test.py f31g=ml/out/f31/f31g.pt@ml/out/f31/f31g.json f31v9h=ml/out/f31/f31v9h.pt@ml/out/f31/f31v9h.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import real_use as ru  # noqa: E402  (sets the letterbox mode)
from calibrate_app import KEYS, clamp, cover  # noqa: E402
from second_look import views  # noqa: E402

ts = ru.ts
JITTER = ((0, 0), (3, 1), (-2, 4), (5, -3), (-4, -2))


def halving(c):
    """fillTile since 4613cf1: to 4x or 2x the final size in one bilinear step, then halves (exact 2x2 means)."""
    k = 320 / max(c.shape[1:])
    h, w = max(1, int(c.shape[1] * k)), max(1, int(c.shape[2] * k))
    side, y = max(c.shape[1:]), c[None]
    for m in ((4, 2, 1) if side > 1280 else (2, 1) if side > 640 else (1,)):
        y = F.interpolate(y, size=(h * m, w * m), mode="bilinear", align_corners=False, antialias=False)
    x = torch.zeros(3, 320, 320)
    x[:, :h, :w] = y[0]
    return x


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    rows = ru.regions()
    side = np.array([max(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]) for r in rows])
    keep = side > 253
    small = side <= 302
    judge = (ru.rule(ru.mean_teacher([r["teachers"] for r in rows]), small) & keep)[keep]
    rows, small, side = [r for r, k in zip(rows, keep) if k], small[keep], side[keep]
    print(f"{len(rows)} regions, longer side: median {np.median(side):.0f}, over 640 px {(side > 640).sum()}, over 1280 px {(side > 1280).sum()}; the teachers cover {judge.sum()} at level 2")
    for v in sys.argv[1:]:
        name, v = v.split("=", 1)
        ckpt, f = v.split("@")
        s = json.load(open(f, encoding="utf-8"))
        look, margin = s["thresholds"]["look_inset"], s["thresholds"]["look_margin"]
        th = clamp(dict(balanced={k: s["thresholds"][k] for k in KEYS}, **s["presets"]))
        net, Z, last = ts.load_net(ckpt).eval(), {}, None
        for r in rows:
            if r["file"] != last:
                full, last = ts.to_tensor(Image.open(r["file"]).convert("RGB")), r["file"]
            H, W = full.shape[1:]
            for way, f in (("one step", ru.as_the_phone), ("halving", halving)):
                x = []
                for jx, jy in JITTER:
                    x0, y0, x1, y1 = r["box"]
                    x0, x1, y0, y1 = max(0, x0 + jx), min(W, x1 + jx), max(0, y0 + jy), min(H, y1 + jy)
                    dx, dy = int((x1 - x0) * look), int((y1 - y0) * look)
                    x += [f(full[:, y0:y1, x0:x1]), f(full[:, y0 + dy:y1 - dy, x0 + dx:x1 - dx])]
                with torch.inference_mode():
                    Z.setdefault(way, []).append(net(torch.stack(x))[:, :6].numpy().reshape(len(JITTER), 2, 6))
        for mode, t in th.items():
            for way, z in Z.items():
                z = np.array(z)
                C = {k: [] for k in (1, 2, 3)}
                for j in range(len(JITTER)):
                    x = views(cover, z[:, j, 0], z[:, j, 1], small, t, margin)[0]
                    for k in C:
                        C[k].append(np.asarray(cover(x[k], small, k, t)))
                c = np.array(C[2])
                print(f"{name:7s} {mode:8s} {way:8s} level 2, one look: found {(c[0] & judge).sum()} of {judge.sum()}, needless {(c[0] & ~judge).sum()} | any of {len(JITTER)} cuts: found {(c.any(0) & judge).sum()}, "
                      f"needless {(c.any(0) & ~judge).sum()} | answers that change with the cut {(c.any(0) & ~c.all(0)).sum()} | level 1 covers {C[1][0].sum()}, any {np.array(C[1]).any(0).sum()} | level 3 {C[3][0].sum()}, any {np.array(C[3]).any(0).sum()}")
        a, b = np.array(Z["one step"]), np.array(Z["halving"])
        lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        for i, n in ((4, "nude"), (5, "strong")):
            print(f"{name:7s} {n:6s} moves with the cut (log-odds, sd): one step {lo(a[:, :, 0, i]).std(1).mean():.2f}, halving {lo(b[:, :, 0, i]).std(1).mean():.2f}; over 640 px: "
                  f"{lo(a[side > 640][:, :, 0, i]).std(1).mean():.2f}, {lo(b[side > 640][:, :, 0, i]).std(1).mean():.2f}; one step higher on average by {(lo(a[:, :, 0, i]) - lo(b[:, :, 0, i]))[~judge].mean():+.2f} on what the teachers leave open")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
