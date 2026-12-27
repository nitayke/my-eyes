"""A photo map and the phone model together, on the user's 118 full-size screens (ml/real_use.py): what the app would cover with each map, and how much of it the teachers call needless.
PC only; nobody looks at the screens, only counts are printed.

    python ml/map_real_use.py ml/out/f31/f31g.pt@ml/out/app_assets_062/modesty_320.json cellmap_ph5_last@0.25 ml/out/map_full/map100.pt@0.3 ...

Regions: photo_regions.find_regions fed by the map, without the ones the app never asks about (both sides <= 92 dp). Judges: the older five teachers of real_use.py, on every crop that any map covers at
strict; level 2 by the app's own rule, level 3 when their casual or reveal is >= .5. "found": the distinct photos that the teachers cover, of all maps together, of which this map's covers hide at least half.
"""
import glob
import json
import os
import sys
import time
from collections import Counter

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "apps/android-spike/tools"]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import cellmap as cm  # noqa: E402
import real_use as ru  # noqa: E402
import train_student as ts  # noqa: E402
from calibrate_app import KEYS, clamp, cover  # noqa: E402
from photo_regions import find_regions  # noqa: E402
from second_look import views  # noqa: E402

AVATAR, SMALL = 253, 302  # 92 and 110 dp on the Redmi


def share(a, b):
    """How much of box a lies in box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def same(a, b):
    """Two cuts of one photo: they share half of all they show."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i) >= .5


def side_strip(q, view):
    """The edge of the next photo in a carousel (PhotoPlace.isSideStrip): the app covers it only for nudity."""
    w = q[2] - q[0]
    return ((q[0] <= view[0] + 8) != (q[2] >= view[2] - 8)) and w < .2 * (view[2] - view[0]) and q[3] - q[1] >= 2 * w


def main():
    t0 = time.time()
    out = sys.argv.pop(sys.argv.index("--out") + 1) if "--out" in sys.argv else ""  # every region with its scores (numbers only), to ask why
    sys.argv = [v for v in sys.argv if v != "--out"]
    torch.set_num_threads(4)
    cm.set_down(4)
    ckpt, side = sys.argv[1].split("@")
    side = json.load(open(side, encoding="utf-8"))
    T = side["thresholds"]
    th = clamp(dict(balanced={k: T[k] for k in KEYS}, **side["presets"]))
    specs = sys.argv[2:]
    maps = {s: cm.from_ck(torch.load(n if n.endswith(".pt") else f"ml/out/{n}/best.pt", map_location="cpu")) for s, n in ((s, s.split("@")[0]) for s in specs)}
    app = {r["file"]: "whatsapp" if "whatsapp" in r["pkg"] else r["pkg"].split(".")[-1] for r in ru.regions()}
    files = sorted(app)
    net = ts.load_net(ckpt).eval()
    boxes, rows, first, near, cells = {s: 0 for s in specs}, [], [], [], {s: 0.0 for s in specs}  # rows: (map, screen, box); one crop that several maps find is scored once
    known, strip = {}, []
    with torch.inference_mode():
        for k, f in enumerate(files):
            full = np.asarray(Image.open(f).convert("RGB"))
            l, t, r, b = c = cm.content_of(full.shape[1], full.shape[0])
            sub = np.ascontiguousarray(full[t:b:4, l:r:4][: (b - t) // 4, : (r - l) // 4])
            gh, gw = sub.shape[0] // 8, sub.shape[1] // 8
            x = None
            for s in specs:
                on = cm.predict(maps[s], sub).max(0)[:gh, :gw] >= float(s.split("@")[1])
                cells[s] += on.mean() / len(files)
                for q in find_regions(full, c, on):
                    q = tuple(int(v) for v in q[:4])
                    if max(q[2] - q[0], q[3] - q[1]) <= AVATAR:
                        continue
                    boxes[s] += 1
                    if (k, q) not in known:
                        x = ts.to_tensor(Image.fromarray(full)) if x is None else x
                        dx, dy = int((q[2] - q[0]) * T["look_inset"]), int((q[3] - q[1]) * T["look_inset"])
                        z = net(torch.stack([ru.as_the_phone(x[:, q[1]:q[3], q[0]:q[2]]), ru.as_the_phone(x[:, q[1] + dy:q[3] - dy, q[0] + dx:q[2] - dx])]))[:, :6].tolist()
                        known[(k, q)] = len(first)
                        first.append(z[0])
                        strip.append(side_strip(q, c))
                        near.append(z[1])
                    rows.append((s, k, q))
    crops = sorted(known, key=known.get)
    small = np.array([max(q[2] - q[0], q[3] - q[1]) <= SMALL for _, q in crops])
    a, b = np.array(first), np.array(near)
    C = {m: {lv: cover(v, small, lv, th[m]) for lv, v in views(cover, a, b, small, th[m], T["look_margin"])[0].items()} for m in th}
    strip, bare = np.array(strip), [np.where(np.isin(np.arange(6), (0, 3, 4)), v, 0) for v in (a, b)]  # a side strip: nudity only
    N = {m: cover(views(cover, *bare, small, th[m], T["look_margin"])[0][2], small, 2, th[m]) for m in th}
    C = {m: {lv: np.where(strip, N[m], v) for lv, v in C[m].items()} for m in th}
    asked = np.flatnonzero(C["strict"][3])
    print(f"{len(files)} screens, {len(crops)} different crops, {len(asked)} for the teachers; {time.time() - t0:.0f} s", flush=True)
    for s in specs:
        n = Counter(app[files[k]] for m, k, _ in rows if m == s)
        print(f"{s:36s} regions by app: " + ", ".join(f"{a} {v}" for a, v in n.most_common(8)))
    Z = []
    for n in ru.T:
        big = ts.load_teacher(sorted(glob.glob(f"ml/out/{n}*/**/ft_last.pt", recursive=True) + glob.glob(f"ml/out/**/{n}/ft_last.pt", recursive=True))[0])
        with torch.inference_mode():
            pics, last, full = [], None, None
            for i in asked:
                k, q = crops[i]
                if k != last:
                    full, last = Image.open(files[k]).convert("RGB"), k
                pics.append(ts.to_tensor(full.crop(q).resize((224, 224), Image.BICUBIC)))
            Z.append(np.concatenate([big((torch.stack(pics[j:j + 16]) - .5) / .5)[:, :6].numpy() for j in range(0, len(pics), 16)]))
        del big
    t = 1 / (1 + np.exp(-(np.clip(np.array(Z), -7.6, 7.6) * (ru.W / ru.W.sum(0))[:, None]).sum(0)))
    yes = {2: np.zeros(len(crops), bool), 3: np.zeros(len(crops), bool)}
    yes[2][asked] = ru.rule(t, small[asked])
    yes[3][asked] = yes[2][asked] | ((t[:, 0] >= .3) & (t[:, 1:3].max(1) >= .5))
    for lv in (2, 3):
        photos = []  # the distinct photos that the teachers cover, whatever map found them; the smallest crop of each
        for i in sorted(np.flatnonzero(yes[lv]), key=lambda i: (crops[i][1][2] - crops[i][1][0]) * (crops[i][1][3] - crops[i][1][1])):
            if not any(k == crops[i][0] and (share(q, crops[i][1]) > .5 or share(crops[i][1], q) > .5) for k, q in photos):
                photos.append(crops[i])
        for m in ("strict", "balanced", "relaxed"):
            for s in specs:
                mine = [(k, q) for n, k, q in rows if n == s and C[m][lv][known[(k, q)]]]
                bad = sum(not any(k == g and same(q, w) and yes[lv][known[(g, w)]] for g, w in known) for k, q in mine)  # by place: the teachers' answer changes with a hair's breadth of the cut (27 Dec 2026)
                hid = sum(any(k == g and share(q, w) >= .5 for g, w in mine) for k, q in photos)
                print(f"level {lv} {m:9s} {s:36s} regions {boxes[s]:4d} (cells {cells[s]:.1%}) covers {len(mine):3d}, needless {bad:2d}, found {hid:3d} of {len(photos)}")
    if out:
        json.dump([dict(map=s, screen=k, app=app[files[k]], box=q, strip=bool(strip[i]), first=[round(float(v), 4) for v in a[i]], near=[round(float(v), 4) for v in b[i]],
                        teachers=[round(float(v), 4) for v in t[list(asked).index(i)][:6]] if i in set(asked) else None, covers={m: [bool(C[m][lv][i]) for lv in (2, 3)] for m in C}, yes=[bool(yes[lv][i]) for lv in (2, 3)])
                   for s, k, q in rows for i in (known[(k, q)],)], open(out, "w", encoding="utf-8", newline="\n"))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
