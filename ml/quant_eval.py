"""Post-training quantization (PTQ) experiment: does INT8 hurt the student? (6 Dec 2026)

Three steps, two venvs (the convert venv has TensorFlow, the ml venv has torch + dataset code):
    ml/.venv/Scripts/python ml/quant_eval.py rows        # manifest: eval rows + calibration rows
    apps/android-spike/.venv-convert/Scripts/python ml/quant_eval.py convert   # build variants, score all rows
    ml/.venv/Scripts/python ml/quant_eval.py report      # metrics vs FP32, paired bootstrap CIs

Starts from the onnx2tf saved_model in ml/out/export/tflite (run export_tflite.py first; it is the model in the
app's assets). Variants: fp32, fp16 (onnx2tf files), drq (int8 weights, float activations), int8 (full
integer, float I/O, calibrated on real training crops: never on test rows).
Inputs: letterbox 320 (top-left paste), RGB / 255, NHWC, exactly as train_student.letterbox + to_tensor.
"""
import json
import os
import sys
import time

import numpy as np

WORK = os.path.abspath("ml/out/quant")
EXPORT = os.path.abspath("ml/out/export/tflite")
PHONE = "apps/android-spike/tools/build/label_set"
TH = "apps/android-spike/app/src/main/assets/modesty_320.json"
SIZE = 320
N_CAL = 400


def letterbox_arr(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((SIZE, SIZE))
    canvas = Image.new("RGB", (SIZE, SIZE))
    canvas.paste(im, (0, 0))
    return np.asarray(canvas, dtype=np.float32) / 255


def rows_step():
    import glob
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dataset import build, feed_test, nude_test
    from levels import targets
    keep = lambda r: {k: r.get(k) for k in ("path", "t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude",  # noqa: E731
                                            "t_strong", "group")}
    sets = dict(dev=[keep(r) for r in feed_test(part="dev")], nude=[keep(r) for r in nude_test(part="dev")])
    phone = []
    for l in open(f"{PHONE}/labels_v4.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        a = json.loads(l)
        t = targets(a)
        if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
            t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
        if t is not None:
            phone.append(dict(path=f"{PHONE}/img/{a['id']}.jpg", **t))
    sets["phone"] = phone
    test = {r["path"] for s in sets.values() for r in s}
    pool = [r["path"] for r in build() if r["path"] not in test]
    rng = np.random.default_rng(0)
    sets["cal"] = [dict(path=p) for p in rng.choice(pool, N_CAL, replace=False).tolist()]
    os.makedirs(WORK, exist_ok=True)
    json.dump(sets, open(f"{WORK}/rows.json", "w", newline="\n"))
    print({k: len(v) for k, v in sets.items()}, "| calibration from", len(pool), "training rows")


def convert_step():
    import tensorflow as tf
    sets = json.load(open(f"{WORK}/rows.json"))
    cal = [letterbox_arr(r["path"]) for r in sets["cal"]]

    def rep():
        for x in cal:
            yield [x[None]]

    paths = dict(fp32=f"{EXPORT}/modesty_float32.tflite", fp16=f"{EXPORT}/modesty_float16.tflite")
    for name in ("drq", "int8"):
        c = tf.lite.TFLiteConverter.from_saved_model(EXPORT)
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        if name == "int8":
            c.representative_dataset = rep
            c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        paths[name] = f"{WORK}/modesty_{name}.tflite"
        open(paths[name], "wb").write(c.convert())
    eval_rows = [r for k in ("dev", "nude", "phone") for r in sets[k]]
    xs = {}
    for r in eval_rows:
        if r["path"] not in xs:
            xs[r["path"]] = letterbox_arr(r["path"])
    out = {}
    for name, p in paths.items():
        it = tf.lite.Interpreter(model_path=p, num_threads=1)
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        ops = sorted({d["op_name"] for d in it._get_ops_details()})
        S, t0 = {}, time.time()
        for path, x in xs.items():
            it.set_tensor(i["index"], x[None])
            it.invoke()
            S[path] = it.get_tensor(o["index"])[0].astype(float).tolist()
        ms = (time.time() - t0) / len(xs) * 1000
        out[name] = S
        print(f"{name}: {os.path.getsize(p) // 1024} KB, out {o['shape']}, PC 1-thread {ms:.0f} ms/img, in {i['dtype'].__name__}, "
              f"ops {len(ops)}: {' '.join(ops)}", flush=True)
    json.dump(out, open(f"{WORK}/scores.json", "w", newline="\n"))


def _auc(s, y):
    r = np.empty(len(s))
    r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def _fpr_at(s, y, recall):
    pos = np.sort(s[y])
    thr = pos[int(np.floor((1 - recall) * len(pos) + 1e-9))]
    return float((s[~y] >= thr).mean())


def report():
    sets = json.load(open(f"{WORK}/rows.json"))
    S = json.load(open(f"{WORK}/scores.json"))
    th = json.load(open(TH))["thresholds"]
    T = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"]
    rng = np.random.default_rng(0)
    lines = [f"# PTQ experiment, student in assets ({json.load(open(TH)).get('model')}), {time.strftime('%Y-%m-%d %H:%M')}"]

    def mat(name, rows):
        return np.array([S[name][r["path"]][:6] for r in rows])

    def lab(rows, t):
        return np.array([np.nan if r.get(t) is None else r[t] for r in rows], float)

    allp = list(S["fp32"])
    ref = np.array([S["fp32"][p][:6] for p in allp])
    for name in S:
        if name == "fp32":
            continue
        d = np.abs(np.array([S[name][p][:6] for p in allp]) - ref)
        lines.append(f"{name}: |score - fp32| mean {d.mean():.4f}, p99 {np.quantile(d, .99):.4f}, max {d.max():.3f} "
                     f"(first 6 outputs, {len(allp)} images)")

    def level_scores(P, rows, lv):
        if lv == "L1":
            return lab(rows, "t_nude"), P[:, 4]
        if lv == "L2":
            return np.fmax(lab(rows, "t_reveal"), lab(rows, "t_nude")), np.maximum(P[:, 2], P[:, 4])
        if lv == "L2s":
            return np.fmax(lab(rows, "t_strong"), lab(rows, "t_nude")), np.maximum(P[:, 5], P[:, 4])

    def app_cov2(P):
        return ((np.maximum(P[:, 2], P[:, 4]) >= th["t_reveal"]) | (P[:, 1] >= th["t_casual_at_l2"])
                | (P[:, 4] >= th["t_nude"]) | (P[:, 5] >= th["t_strong"]))

    cases = [("dev", "L1"), ("dev", "L2"), ("dev", "L2s"), ("nude", "L1"), ("phone", "L2"), ("phone", "L2s")]
    for setn, lv in cases:
        rows = sets[setn]
        y0, _ = level_scores(mat("fp32", rows), rows, lv)
        m = ~np.isnan(y0)
        y = y0[m].astype(bool)
        lines.append(f"\n## {setn} {lv}: {y.sum()} positives / {(~y).sum()} negatives")
        lines.append("| model | AUC | dAUC vs fp32 [95% CI] | FPR@95 | FPR@98 | app-threshold recall | app-threshold false covers |")
        lines.append("|---|---|---|---|---|---|---|")
        s32 = level_scores(mat("fp32", rows), rows, lv)[1][m]
        idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
        for name in S:
            P = mat(name, rows)
            s = level_scores(P, rows, lv)[1][m]
            cov = (app_cov2(P) if lv.startswith("L2") else P[:, 4] >= th["t_nude"])[m]
            ds = [_auc(s[k], y[k]) - _auc(s32[k], y[k]) for k in idx if 0 < y[k].sum() < len(k)]
            ci = f"{np.mean(ds):+.4f} [{np.quantile(ds, .025):+.4f}, {np.quantile(ds, .975):+.4f}]" if name != "fp32" else "-"
            lines.append(f"| {name} | {_auc(s, y):.4f} | {ci} | {_fpr_at(s, y, .95):.1%} | {_fpr_at(s, y, .98):.1%} | "
                         f"{cov[y].mean():.1%} ({cov[y].sum()}/{y.sum()}) | {cov[~y].mean():.1%} |")
    txt = "\n".join(lines)
    open(f"{WORK}/report.md", "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    dict(rows=rows_step, convert=convert_step, report=report)[sys.argv[1]]()
