"""Phone models on the user's real use, next to the locked test (PC only; nobody looks at the pictures, only scores are read):
1. 834 photo regions of 118 full-size screens (routine captures), fed as the phone feeds them, with the five teachers as judges; 438 of them are profile pictures and icons that the app never asks the model about
   (both sides <= 92 dp, FilterService.isAvatarSized) and are left out of every count since 27 Dec 2026: one of them, on 17 screens, had been two thirds of the needless covers at strict;
2. the user's false-cover reports that have an image.
Every model at the app's thresholds, and at its own thresholds that keep as many of the teachers' covers as the reference (one shift in log-odds for all thresholds).

    python ml/real_use.py f30=ml/out/f30/last_ema.pt [--ref=f29f]
    python ml/real_use.py --new-reports        # after ml/collector_ingest.py --pull: the five teachers score the new ones (~1 minute)
    python ml/real_use.py --app f30b=ml/out/f30/f30b.pt@ml/out/app_assets_beta8/modesty_320.json f30c=ml/out/f30/f30c.pt@SIDECAR      # whole versions of the app: the model, its own
                                               # thresholds and its second view (look_inset), at every level and sensitivity
"""
import glob
import json
import os
import sys
import time

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402

OUT = "ml/out/real_use"
REF = "ml/out/f29_kaggle/feat/last_ema.pt"
T = ("ft8", "ft10", "ft11", "ft12", "ft13")
W = np.array([[1, 1, 1, 1, 1, 1]] + [[1, 2, 2, 1, 1, 1]] * 4, float)
ROWS, TEACH = "ml/out/reports_all_rows.json", "ml/out/reports_all_scores.json"


def regions():
    """The frozen list (24 Dec 2026): boxes of the app's finder on full-size screens and the teachers' logits."""
    f = f"{OUT}/regions.json"
    if not os.path.exists(f):
        rows = sum((json.load(open(f"ml/out/sharp_{k}.json")) for k in range(3)), [])
        z = {n: json.load(open(f"ml/out/usage_{n}.json")) for n in T}
        where = {n[:-4]: f"ml/data/routine_screens/{i}/{n}" for i in ("1648e67e", "7b7e2664") for n in os.listdir(f"ml/data/routine_screens/{i}")}
        os.makedirs(OUT, exist_ok=True)
        json.dump([dict(file=where[r["id"]], box=r["box"], pkg=r["pkg"], teachers={n: z[n][k] for n in T}) for k, r in enumerate(rows)], open(f, "w"))
    return json.load(open(f))


def new_reports():
    """ROWS and TEACH: every report with an image, and the teachers' logits for it."""
    rows = []
    for d in ("dev_1648e67e", "dev_fp_test", "dev_7b7e2664"):
        for r in map(json.loads, open(f"ml/data/collector/{d}/index.jsonl", encoding="utf-8")):
            f = f"ml/data/{r['path']}" if r.get("path") else ""
            f = f if os.path.exists(f) and f else f"ml/data/collector/{d}/{r['id']}.jpg"
            if os.path.exists(f):
                rows.append(dict(r, file=f))
    kept = json.load(open(TEACH)) if os.path.exists(TEACH) else {}
    for n in T:
        todo = [r["file"] for r in rows if n not in kept.get(r["file"], {})]
        if not todo:
            continue
        net = ts.load_teacher(sorted(glob.glob(f"ml/out/{n}*/**/ft_last.pt", recursive=True) + glob.glob(f"ml/out/**/{n}/ft_last.pt", recursive=True))[0])
        with torch.inference_mode():
            for f in todo:
                x = ts.to_tensor(Image.open(f).convert("RGB").resize((224, 224), Image.BICUBIC))[None]
                kept.setdefault(f, {})[n] = [round(float(v), 3) for v in net((x - 0.5) / 0.5)[0, :6]]
        del net
        print(f"{n}: {len(todo)} new reports", flush=True)
    json.dump(kept, open(TEACH, "w"))
    json.dump(rows, open(ROWS, "w"))
    print(len(rows), "reports with an image")


def mean_teacher(rows):
    z = np.array([[r[n] for n in T] for r in rows]).transpose(1, 0, 2)
    return 1 / (1 + np.exp(-(np.clip(z, -7.6, 7.6) * (W / W.sum(0))[:, None]).sum(0)))


def as_the_phone(c):
    """Canvas.drawBitmap with FILTER_BITMAP: one bilinear sample per output pixel, no antialiasing."""
    k = 320 / max(c.shape[1:])
    h, w = max(1, int(c.shape[1] * k)), max(1, int(c.shape[2] * k))
    x = torch.zeros(3, 320, 320)
    x[:, :h, :w] = F.interpolate(c[None], size=(h, w), mode="bilinear", align_corners=False, antialias=False)[0]
    return x


def scores(name, ckpt, rows, reports):
    """Six outputs on both sets, kept in OUT (delete the file to score again)."""
    f = f"{OUT}/{name}.json"
    d = json.load(open(f)) if os.path.exists(f) else dict(ckpt=ckpt, regions=[], reports={})
    if isinstance(d["reports"], list):  # the format until 24 Dec 2026
        d["reports"] = {q["file"]: v for q, v in zip(reports, d["reports"])}
    todo = [q["file"] for q in reports if q["file"] not in d["reports"]]
    if todo or not d["regions"]:
        net, last, full = ts.load_net(d["ckpt"] if d["regions"] else ckpt).eval(), None, None
        with torch.inference_mode():
            for k in range(0, 0 if d["regions"] else len(rows), 16):
                x = []
                for r in rows[k:k + 16]:
                    if r["file"] != last:
                        full, last = ts.to_tensor(Image.open(r["file"]).convert("RGB")), r["file"]
                    x0, y0, x1, y1 = r["box"]
                    x.append(as_the_phone(full[:, y0:y1, x0:x1]))
                d["regions"] += net(torch.stack(x))[:, :6].tolist()
            for q in todo:
                d["reports"][q] = net(ts.to_tensor(ts.letterbox(Image.open(q).convert("RGB")))[None])[0, :6].tolist()
        json.dump(d, open(f, "w"))
    return np.array(d["regions"]), np.array([d["reports"][q["file"]] for q in reports])


def second(name, ckpt, rows, reports, inset):
    """The six outputs for the inner view of every region and report (ml/second_look.py), kept in OUT."""
    from second_look import inner
    f = f"{OUT}/{name}_inner{round(100 * inset)}.json"
    d = json.load(open(f)) if os.path.exists(f) else dict(ckpt=ckpt, regions=[], reports={})
    todo = [q["file"] for q in reports if q["file"] not in d["reports"]]
    if todo or not d["regions"]:
        net, last, full = ts.load_net(ckpt).eval(), None, None
        with torch.inference_mode():
            for k in range(0, 0 if d["regions"] else len(rows), 16):
                x = []
                for r in rows[k:k + 16]:
                    if r["file"] != last:
                        full, last = ts.to_tensor(Image.open(r["file"]).convert("RGB")), r["file"]
                    x0, y0, x1, y1 = r["box"]
                    dx, dy = int((x1 - x0) * inset), int((y1 - y0) * inset)
                    x.append(as_the_phone(full[:, y0 + dy:y1 - dy, x0 + dx:x1 - dx]))
                d["regions"] += net(torch.stack(x))[:, :6].tolist()
            for q in todo:
                d["reports"][q] = net(ts.to_tensor(ts.letterbox(inner(Image.open(q).convert("RGB"), inset)))[None])[0, :6].tolist()
        json.dump(d, open(f, "w"))
    return np.array(d["regions"]), np.array([d["reports"][q["file"]] for q in reports])


def app_versions(models, rows, reports, small, small_r, judge, judge_r, seen):
    """models: {name: checkpoint@sidecar}. What each version of the app covers; the teachers (level 2) judge."""
    from calibrate_app import KEYS, clamp, cover
    from second_look import views
    for name, v in models.items():
        ckpt, side = v.split("@")
        side = json.load(open(side, encoding="utf-8"))
        look, margin = side["thresholds"].get("look_inset", 0), side["thresholds"].get("look_margin", 1.5)
        th = clamp(dict(balanced={k: side["thresholds"][k] for k in KEYS}, **side["presets"]))
        first, near = scores(name, ckpt, rows, reports), second(name, ckpt, rows, reports, look) if look else (None, None)
        for mode, t in th.items():
            (xs, close), (xr, close_r) = views(cover, first[0], near[0], small, t, margin), views(cover, first[1], near[1], small_r, t, margin)
            c, cr = {k: cover(x, small, k, t) & seen for k, x in xs.items()}, {k: cover(x, small_r, k, t) for k, x in xr.items()}
            print(f"{name:8s} {mode:9s} level 1: covers {c[1].sum():3d} regions, {cr[1].sum():2d} reports | level 2: covers {c[2].sum():3d}, of the teachers' {(c[2] & judge).sum():3d} of {(judge & seen).sum()}, needless "
                  f"{(c[2] & ~judge).sum():2d}; reports {cr[2].sum():2d}, needless {(cr[2] & ~judge_r).sum():2d} | level 3: covers {c[3].sum():3d} regions, {cr[3].sum():2d} reports"
                  + (f" | looked at twice at level 2: {close[2][seen].mean():.0%} of the regions, {close_r[2].mean():.0%} of the reports" if look else ""))


def rule(s, small, shift=0.0, th=(0.05, 0.15, 0.265, 0.6)):
    """ModestyThresholds.coverKind at level 2; shift moves all its thresholds in log-odds."""
    a, b, c, d = (1 / (1 + np.exp(-(np.log(t / (1 - t)) + shift))) for t in th)
    return np.where(s[:, 0] >= 0.3, s[:, 4] >= a, s[:, 4] >= b) | ((s[:, 0] >= 0.4) & (s[:, 5] >= np.where(small, d, c)))


def main():
    t0, ref, models = time.time(), "f29f", {"f29f": REF}
    torch.set_num_threads(4)
    if "--new-reports" in sys.argv:
        return new_reports()
    for v in sys.argv[1:]:
        if v.startswith("--ref="):
            ref = v[6:]
        elif v != "--app":
            n, c = v.split("=", 1)
            models[n] = c
    rows = regions()
    reports, kept = json.load(open(ROWS)), json.load(open(TEACH))
    side = np.array([max(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]) for r in rows])
    seen = side > 253  # 92 dp on the Redmi: smaller regions are skipped by the app
    small, small_r = side <= 302, np.array([max(q["box"][2] - q["box"][0], q["box"][3] - q["box"][1]) <= 302 for q in reports])  # in the phone's pixels; the files are half as large
    t, t_r = mean_teacher([r["teachers"] for r in rows]), mean_teacher([kept[q["file"]] for q in reports])
    judge, judge_r = rule(t, small) & seen, rule(t_r, small_r)
    print(f"{seen.sum()} regions of real use, the teachers cover {judge.sum()} (small ones {judge[small].sum()} of {(small & seen).sum()}); {len(reports)} reports, the teachers cover {judge_r.sum()}")
    if "--app" in sys.argv:
        return app_versions({n: c for n, c in models.items() if "@" in c}, rows, reports, small, small_r, judge, judge_r, seen)
    S = {n: scores(n, c, rows, reports) for n, c in models.items()}
    goal = (rule(S[ref][0], small) & judge).sum()
    for n, (s, r) in S.items():
        def line(shift):
            c, cr = rule(s, small, shift) & seen, rule(r, small_r, shift)
            return f"covers {c.sum()}, of the teachers' {(c & judge).sum()}, needless {(c & ~judge).sum()} (small {(c & ~judge & small).sum()}) | reports {cr.sum()}, needless {(cr & ~judge_r).sum()}"
        same = max((d for d in np.arange(-4, 4.01, 0.05) if (rule(s, small, d) & judge).sum() >= goal), default=-4.0)
        near = 1000 * (t * np.log(np.clip(t, 1e-4, 1) / np.clip(s, 1e-4, 1)) + (1 - t) * np.log(np.clip(1 - t, 1e-4, 1) / np.clip(1 - s, 1e-4, 1))).mean(1)
        print(f"{n:10s} app's thresholds: {line(0.0)}\n{'':10s} keeping {goal} of the teachers' covers (thresholds {same:+.2f}): {line(same)}\n{'':10s} distance from the teachers: small {near[small & seen].mean():.1f}, larger {near[~small].mean():.1f}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
