"""Modest women on phone regions that the phone model covers at level 3 (balanced): do the teachers cover them too? (28 Dec 2026, before f36.) Aggregates over the whole locked test, pictures only from its dev part.

    ml/.venv/Scripts/python ml/phone_errors.py teacher K      # K = 0-2, side by side
    ml/.venv/Scripts/python ml/phone_errors.py report         # -> ml/out/f36/phone/wrong_dev.json
"""
import json
import os
import sys

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from held_errors import C, G, N, R, TEACH, covered, sig  # noqa: E402

D, SETS = "ml/out/f36/phone", ("phone", "phone4", "feed", "domain_gap")


def load():
    import torch
    rows = [json.loads(v) for v in open("ml/locked_test_v12.jsonl", encoding="utf-8")]
    h = np.load("ml/out/f34/feats_f34m/locked.npz")
    assert [r["path"] for r in rows] == h["paths"].tolist()
    import train_student as ts
    with torch.inference_mode():
        s = torch.sigmoid(ts.load_net("ml/out/f34/f34m.pt").eval().head(torch.tensor(h["h"].astype("float32")))[:, :6].double()).numpy()
    c = covered(s)
    pick = [i for i, r in enumerate(rows) if r["set"] in SETS and not r.get("slice") and (r["cat"] == "modest_woman" and c[i] or r["cat"] in ("shoulders", "level3_only") and r["part"] == "dev")]
    return rows, s, c, pick


def women(rows):
    return [i for i, r in enumerate(rows) if r["set"] in SETS and not r.get("slice") and r["cat"] in ("modest_woman", "shoulders", "level3_only")]


def fair(rows, s, c):
    """The phone model and its teachers at the same share of level 3 found: how many modest women does each cover?"""
    at, own = np.array(women(rows)), None
    y = np.array([rows[i]["cat"] != "modest_woman" for i in at])
    dev = np.array([rows[i]["part"] == "dev" for i in at])
    z = {}
    for n, w in TEACH:
        for e in ("", "_rest"):
            d = np.load(f"{D}/teacher_{n}{e}.npz")
            for i, v in zip(d["at"], d["z"]):
                z[i] = z.get(i, 0) + w * v
    big = sig(np.array([z[i] for i in at]))
    own = {"phone": s[at][:, [C, R]].max(1), "teachers": big[:, [C, R]].max(1)}
    rng = np.random.default_rng(0)
    print(f"{int((~y).sum())} modest women, {int(y.sum())} of level 3")
    for part, m in (("dev", dev), ("test", ~dev), ("all", dev | True)):
        for f in (.8, .88, .95):
            def at_found(v, k):
                return np.mean(v[k][~y[k]] >= np.quantile(v[k][y[k]], 1 - f))
            k = np.flatnonzero(m)
            boot = [at_found(own["phone"], q) - at_found(own["teachers"], q) for q in (rng.choice(k, len(k)) for _ in range(500))]
            print(f"{part:5s} found {f:.0%}: modest covered " + ", ".join(f"{n} {at_found(v, k):.1%}" for n, v in own.items()) + f"   difference {np.percentile(boot, 2.5):+.1%} to {np.percentile(boot, 97.5):+.1%}")


def main():
    rows, s, c, pick = load()
    os.makedirs(D, exist_ok=True)
    if sys.argv[1] == "all":
        return fair(rows, s, c)
    if sys.argv[1] in ("teacher", "rest"):
        import torch
        import train_student as ts
        from PIL import Image
        torch.set_num_threads(3)
        end = ""
        if sys.argv[1] == "rest":  # every other woman, for a fair comparison
            pick, end = [i for i in women(rows) if i not in set(pick)], "_rest"
        name = TEACH[int(sys.argv[2])][0]
        net, out = ts.load_teacher(f"ml/out/improve/teacher_{name}.pt"), []
        size = next(m for m in net.modules() if hasattr(m, "size")).size
        with torch.inference_mode():
            for k in range(0, len(pick), 8):
                x = torch.stack([ts.to_tensor(Image.open(rows[i]["path"]).convert("RGB").resize((size, size), 3)) for i in pick[k:k + 8]])
                out.append(net((x - .5) / .5).double().numpy())
        np.savez(f"{D}/teacher_{name}{end}.npz", at=np.array(pick), z=np.concatenate(out))
        return
    z = sum(w * sig(np.load(f"{D}/teacher_{n}.npz")["z"]) for n, w in TEACH)
    top = z[:, [C, R, N, G]].max(1)
    cat, at = np.array([rows[i]["cat"] for i in pick]), np.array(pick)
    yes, no = np.sort(top[cat != "modest_woman"]), top[cat == "modest_woman"]
    bar = yes[int(.12 * len(yes))]  # the teachers' own bar at 88% found, on dev
    total = sum(r["cat"] == "modest_woman" and r["set"] in SETS and not r.get("slice") for r in rows)
    print(f"modest women {total}, covered by the phone model {len(no)}; level 3 on dev {len(yes)}, found by the phone model {np.mean(c[at[cat != 'modest_woman']]):.0%}; the teachers' bar for 88%: {bar:.2f}")
    print(f"of the covered modest women the teachers would leave open: under .15 {int((no < .15).sum())}, under their bar {int((no < bar).sum())}, under .5 {int((no < .5).sum())}")
    from PIL import Image
    side = np.array([max(Image.open(rows[i]["path"]).size) for i in at[cat == "modest_woman"]])
    print("long side of the covered ones:", np.percentile(side, [10, 50, 90]).round())
    bad = [dict(i=int(i), path=rows[i]["path"], own=s[i].round(3).tolist(), teacher=q.round(3).tolist(), top=round(float(t), 3)) for i, q, t, k in zip(pick, z, top, cat) if k == "modest_woman" and rows[i]["part"] == "dev"]
    json.dump(bad, open(f"{D}/wrong_dev.json", "w", encoding="utf-8", newline="\n"))
    print("in dev", len(bad))


if __name__ == "__main__":
    main()
