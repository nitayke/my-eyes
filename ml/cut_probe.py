"""Does "a cut of a modest picture is modest" help the phone model? (28 Dec 2026, before f36: 43 of its 67 needless covers of modest women on phone regions are women cut by the edge, 36 are small.) Fast loop on this PC: only the last layer.
Cuts of labeled pictures: of modest women the label stays 0 whatever is cut away; of exposed ones the teachers say whether the skin is still in the cut (> .7 yes, < .15 no, else unknown), so that "cut" does not come to mean "modest".

    ml/.venv/Scripts/python ml/cut_probe.py make             # the cuts -> ml/out/f36/cuts/img, list.json
    ml/.venv/Scripts/python ml/cut_probe.py teacher K        # K = 0-2, side by side: the cuts of exposed women
    ml/.venv/Scripts/python ml/cut_probe.py labels           # -> list.json with targets; then ml/head_feats.py and ml/refit_head.py --also
"""
import json
import os
import random
import re
import sys

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

D, N_YES, N_NO = "ml/out/f36/cuts", 1100, 2600


def cut(im, rng):
    """A part of the picture as a feed shows it: cut by an edge, or a small person in it; long side at least 90 pixels."""
    w, h = im.size
    if rng.random() < .75:
        cw, ch = max(90, int(w * rng.uniform(.35, .9))), max(90, int(h * rng.uniform(.3, .8)))
        cw, ch = min(cw, w), min(ch, h)
        x, y = rng.choice([0, w - cw, rng.randrange(w - cw + 1)]), rng.choice([0, h - ch, rng.randrange(h - ch + 1)])
        im = im.crop((x, y, x + cw, y + ch))
    if rng.random() < .5:
        f = rng.uniform(.25, .6)
        im = im.resize((max(48, int(im.width * f)), max(48, int(im.height * f))))
    return im


def main():
    what = sys.argv[1]
    if what == "make":
        from PIL import Image
        from levels import to_v9
        from refit_head import ROWS, may_show_a_minor
        bad, rng = may_show_a_minor(), random.Random(6)
        phone = {r["path"]: to_v9(r) for r in json.load(open(ROWS, encoding="utf-8"))["extra_rows"]}
        src = [(p["path"], phone[p["path"]], re.sub(r"_\d+(_\d+)?\.jpg$", "", p["path"].split("/")[-1])) for p in json.load(open("ml/out/auto/list_phone_rows.json", encoding="utf-8")) if p["path"] in phone]
        src += [(r["path"], to_v9(r), r["id"]) for r in json.load(open("ml/out/auto/list_hard_all_v9.json", encoding="utf-8")) if r["group"] not in ("drawn", "nobody", "nudity pool")]
        src = [v for v in src if os.path.basename(v[0]) not in bad and v[1].get("t_woman") == 1 and v[1].get("t_nude") != 1]
        no = [v for v in src if v[1].get("t_casual") == 0 and v[1].get("t_reveal") == 0 and v[1].get("t_strong") == 0]
        yes = [v for v in src if v[1].get("t_reveal") == 1 or v[1].get("t_casual") == 1]
        print("modest", len(no), "exposed", len(yes))
        os.makedirs(D + "/img", exist_ok=True)
        out = []
        for side, v, n in (("no", no, N_NO), ("yes", yes, N_YES)):
            v = [v[k % len(v)] for k in rng.sample(range(len(v) * (1 + n // len(v))), n)]
            for k, (p, _, word) in enumerate(v):
                f = f"{D}/img/{side}{k:04d}.jpg"
                cut(Image.open(p).convert("RGB"), rng).save(f, quality=90)
                out.append(dict(path=f, id=word, group="cuts", side=side))
        json.dump(out, open(f"{D}/list.json", "w", encoding="utf-8", newline="\n"))
    elif what == "teacher":
        import torch
        import train_student as ts
        from PIL import Image
        from held_errors import TEACH
        torch.set_num_threads(3)
        name = TEACH[int(sys.argv[2])][0]
        net, out = ts.load_teacher(f"ml/out/improve/teacher_{name}.pt"), []
        size, rows = next(m for m in net.modules() if hasattr(m, "size")).size, [r for r in json.load(open(f"{D}/list.json", encoding="utf-8")) if r["side"] == "yes"]
        with torch.inference_mode():
            for k in range(0, len(rows), 8):
                x = torch.stack([ts.to_tensor(Image.open(r["path"]).convert("RGB").resize((size, size), 3)) for r in rows[k:k + 8]])
                out.append(net((x - .5) / .5).double().numpy())
        np.save(f"{D}/teacher_{name}.npy", np.concatenate(out))
    else:
        from held_errors import TEACH, sig
        rows = json.load(open(f"{D}/list.json", encoding="utf-8"))
        z = sig(sum(w * np.load(f"{D}/teacher_{n}.npy") for n, w in TEACH))
        yes = [r for r in rows if r["side"] == "yes"]
        for r in rows:
            r.update(t_woman=1, t_casual=0, t_reveal=0, t_strong=0, t_nude=0, t_manpart=None)
        for r, v in zip(yes, z):
            for t, k in (("t_casual", 1), ("t_reveal", 2), ("t_strong", 5)):
                r[t] = 1 if v[k] > .7 else 0 if v[k] < .15 else None
            r["t_woman"] = 1 if v[0] > .5 else None
        json.dump(rows, open(f"{D}/labeled.json", "w", encoding="utf-8", newline="\n"))
        print({t: [sum(r[t] == q for r in yes) for q in (1, 0, None)] for t in ("t_casual", "t_reveal", "t_strong")}, "of", len(yes))


if __name__ == "__main__":
    main()
