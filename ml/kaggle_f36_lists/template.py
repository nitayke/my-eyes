"""Free Kaggle CPU job (written by make.py): the lists of f36: which new pictures stay out and which are drawn more often. Numbers and file names only, nobody looks at a picture (30 Dec 2026).
Women (ml/kaggle_women; the phone model f34m answered them there, the two v9 teachers in ml/kaggle_women_teach). Drawings (ml/kaggle_draw): only the leak check, their lists are drop34/more34.
"""
import base64, collections, glob, io, json, os, sys, zipfile
import numpy as np
FILES = __FILES__
IN, OUT = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working")
z = zipfile.ZipFile(io.BytesIO(base64.b85decode(FILES)))
have = {n: z.read(n) for n in z.namelist()}
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
base = lambda p: os.path.basename(str(p).replace("\\", "/"))  # noqa: E731
sig = lambda x: 1 / (1 + np.exp(-np.asarray(x, dtype="float64")))  # noqa: E731


def files(name, n):
    f = sorted(glob.glob(f"{IN}/**/{name}", recursive=True))
    if len(f) != n:
        sys.exit(f"{name}: {len(f)} files, {n} expected: {f}")
    return f


# 1. The drawings against the locked test: both hashes, without the colours of ml/test_leak.py (this drops a little more, never less)
t = dict(np.load(io.BytesIO(have["test.npz"])))  # dict(): an open .npz unpacks an array anew at every look
drop, n = set(json.loads(have["drop36.json"])), 0
for f in files("draw_sigs.npz", 4):
    s = dict(np.load(f))
    paths, near = s["paths"], 0
    for i in range(len(paths)):
        c = np.flatnonzero(POP[t["d64"] ^ s["h64"][i]].sum(1) <= 8)
        if len(c) and (POP[t["d256"][c] ^ s["h256"][i]].sum(1) <= 32).any():
            drop.add(base(paths[i]))
            near += 1
    n += len(paths)
    print(f, len(paths), "drawings,", near, "near-copies of a test picture are out", flush=True)

# 2. The women: f34m's answers beside the teachers'
W, C, R, M, N, G = range(6)
own = {}
for f in files("women_scores.npz", 5):
    s = dict(np.load(f))
    own.update(zip(map(base, s["paths"]), s["own"]))
names, src, T = [], [], []
for f in files("rows.npz", 5):
    d, s = os.path.dirname(f), np.load(f)
    a = [np.load(f"{d}/teacher_{k}.npy") for k in ("ft19x6_lp1v9_raw", "lp2v9")]
    assert all(len(v) == len(s["names"]) for v in a), d
    use = ~np.char.startswith(s["part"].astype(str), "womenheld")
    names += s["names"][use].tolist()
    src += s["src"][use].tolist()
    T.append(((a[0] + a[1]) / 2)[use])
T, S = sig(np.concatenate(T)), np.stack([own[v] for v in names]).astype("float64")
if S.min() < 0 or S.max() > 1:
    S = sig(S)
src, out0 = np.array(src), np.array([v in drop for v in names])
print(len(names), "women pictures to train on; shapes", T.shape, S.shape, "on the leak list", int(out0.sum()), flush=True)
two, three = lambda v: np.maximum(v[:, G], v[:, N]), lambda v: np.maximum(v[:, C], v[:, R])  # noqa: E731
wrong = (two(T) > .5) & (two(S) < .15) & ~out0  # three of four of these are the teachers' mistakes (ml/improve/LESSONS.md): out
live = ~out0 & ~wrong
ZONES = __ZONES__  # names of the outputs after the six main ones
zone = lambda n: T[:, 6 + ZONES.index(n)]  # noqa: E731
lone = (zone("z_belly") > .5) & (np.stack([zone(n) for n in ("z_swim", "z_breast", "z_thigh_up", "z_shoulder", "z_chest")]).max(0) < .5) & (T[:, W] > .5) & (T[:, N] < .5)  # train_long.lone_belly: level 2 is open there
needless = ~lone & (two(S) > .098) & (two(T) < .15) & live  # f34m covers it at level 2 (the app's bar), the teachers do not. With .25 instead there were too few: 714 of men, modest women and nobody
woman = T[:, W] > .5
border = needless & woman & (three(T) > .3)  # clothing of level 3 only
border |= live & ~lone & woman & (T[:, G] > .3) & (T[:, G] < .7)  # and the pictures at the line between the two levels, on both sides
other = needless & ~border  # men, modest women, nobody
third = live & ~border & ~other & woman & (np.abs(three(T) - three(S)) > .3)  # level 3: the two disagree
rest = live & ~border & ~other & ~third
more, w = json.loads(have["more34.json"]), np.ones(len(names))
w[border], w[other], w[third] = 6.0, 8.0, 3.0  # level 2 first (user, 29 Dec 2026)
tot = w[live].sum()
print("a bare belly alone:", int((lone & live).sum()), "pictures, f34m covers", int((lone & live & (two(S) > .098)).sum()), "of them at level 2; any bare belly", int(((zone("z_belly") > .5) & live).sum()), "; their share of the women views", f"{w[lone & live].sum() / tot:.1%}")
print("only the teachers call it exposed: out", int(wrong.sum()))
for k, m in dict(border=border, other=other, third=third, rest=rest).items():
    print(f"{k}: {int(m.sum())} pictures, x{w[m][0] if m.any() else 0:.1f}, {w[m].sum() / tot:.1%} of the women views,", dict(collections.Counter(src[m].tolist()).most_common(6)))
print("of `other`: men", int((other & (T[:, M] > .5)).sum()), "women", int((other & woman).sum()), "neither", int((other & ~woman & (T[:, M] <= .5)).sum()))
print("needless at level 2 by f34m's own bar .098:", int(((two(S) > .098) & (two(T) < .15) & live).sum()), "; the teachers cover", int(((two(T) > .5) & live).sum()), "of", int(live.sum()))
drop |= {v for v, k in zip(names, wrong) if k}
more.update({v: round(float(x), 2) for v, x, k in zip(names, w, live) if k and x != 1})
for k, v in {"drop36.json": sorted(drop), "more36.json": {k: v for k, v in more.items() if k not in drop}}.items():
    json.dump(v, open(f"{OUT}/{k}", "w"))
    print(k, len(v))
for k in ("drop.json", "minors.json", "drop34.json"):
    open(f"{OUT}/{k}", "wb").write(have[k])
    print(k, len(json.loads(have[k])))
print("done", flush=True)
