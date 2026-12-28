"""Where does the phone model cover a modest woman and its teachers do not, on pictures that nobody trained on? (28 Dec 2026, before f36.) The held-out social pictures (ml/kaggle_social, `socheld`) lie in ml/out/f36/held.

    ml/.venv/Scripts/python ml/held_errors.py student            # the phone model on all of them (one process)
    ml/.venv/Scripts/python ml/held_errors.py teacher K          # teacher K (0-2) on those that it covers at level 3 (three processes side by side)
    ml/.venv/Scripts/python ml/held_errors.py report             # counts, and the list of its mistakes -> ml/out/f36/held/wrong.json
"""
import io
import json
import os
import sys

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

D, MODEL = "ml/out/f36/held", "ml/out/f34/f34m"
TEACH = (("ft19x6_lp1v9_raw", .4), ("ft20", .3), ("lp2v9", .3))
W, C, R, M, N, G = range(6)


def sig(v):
    """The teachers answer in logits (load_teacher)."""
    return 1 / (1 + np.exp(-v))


def rows():
    return json.load(open(f"{D}/rows_socheld.json", encoding="utf-8"))


def pictures(rs):
    from PIL import Image
    with open(f"{D}/socheld_0.bin", "rb") as f:
        for r in rs:
            f.seek(r["img"][1])
            yield Image.open(io.BytesIO(f.read(r["img"][2]))).convert("RGB")


def covered(s, level=3):
    from calibrate_app import cover
    j = json.load(open(MODEL + ".json", encoding="utf-8"))
    return cover(s, np.zeros(len(s), bool), level, j["thresholds"])


def main():
    what, rs = sys.argv[1], rows()
    if what != "report":
        import torch
        import train_student as ts
        torch.set_num_threads(5)
    if what == "student":
        net, out = ts.load_net(MODEL + ".pt").eval(), []
        import real_use as ru
        with torch.inference_mode():
            for im in pictures(rs):
                out.append(net(ru.as_the_phone(ts.to_tensor(im))[None])[0].double().numpy())
        np.save(f"{D}/student.npy", np.array(out))
    elif what == "teacher":
        name = TEACH[int(sys.argv[2])][0]
        pick = np.flatnonzero(covered(np.load(f"{D}/student.npy")[:, :6]))
        net, out = ts.load_teacher(f"ml/out/improve/teacher_{name}.pt"), []
        size = next(m for m in net.modules() if hasattr(m, "size")).size
        ims = list(pictures([rs[i] for i in pick]))
        with torch.inference_mode():
            for i in range(0, len(ims), 8):
                x = torch.stack([ts.to_tensor(im.resize((size, size), 3)) for im in ims[i:i + 8]])
                out.append(net((x - .5) / .5).double().numpy())
        np.savez(f"{D}/teacher_{name}.npz", at=pick, z=np.concatenate(out))
    else:
        s = np.load(f"{D}/student.npy")
        t = {n: np.load(f"{D}/teacher_{n}.npz") for n, _ in TEACH}
        at = t["ft20"]["at"]
        z = sum(w * sig(t[n]["z"]) for n, w in TEACH)
        top = z[:, [C, R, N, G]].max(1)
        g = np.array([r["src"][7:] for r in rs])
        print(f"{len(rs)} pictures, {len(at)} covered at level 3 (balanced); the teachers: clearly not (< .15) {int((top < .15).sum())}, rather not (.15-.5) {int(((top >= .15) & (top < .5)).sum())}, yes {int((top >= .5).sum())}")
        for k in sorted(set(g)):
            m = g[at] == k
            print(f"  {k}: {int((g == k).sum())} pictures, covered {int(m.sum())}, against the teachers {int((m & (top < .5)).sum())}, of these a woman {int((m & (top < .5) & (z[:, W] > .5)).sum())}")
        bad = [dict(i=int(a), path=rs[a]["path"], p_child=rs[a]["p_child"], own=s[a, :6].round(3).tolist(), teacher=q.round(3).tolist()) for a, q, v in zip(at, z, top) if v < .5]
        json.dump(bad, open(f"{D}/wrong.json", "w", encoding="utf-8", newline="\n"))


if __name__ == "__main__":
    main()
