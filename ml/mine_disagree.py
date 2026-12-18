"""Mine student-teacher disagreements on fresh Open Images photos for the f15 distillation pack.

f13_ema covers ~3x more modest women than its teacher ft8 (ml/RUNS.md, 18 Dec 2026 field FP analysis): the teacher
is right there, the student did not learn it. This script finds such images in unlabeled photos and writes them as
soft-label rows (ft8's 15 outputs, no hard labels, so never boosted) for the next student run.

Stages (each resumable; state lives in OUT):
  1. download: N fresh OI ids (human-verified Woman / Man, no swimwear/lingerie/children labels, not already anywhere
     in ml/data), polite: 4 threads, a short pause per request, exponential backoff on 429/5xx/SlowDown, max side 512.
  2. gate: strict SigLIP child gate (thr 0.10); anything that may show a minor is deleted unviewed.
  3. score: f13_ema (training letterbox) and the ft8 teacher (224, whole image) on every survivor -> scores.jsonl.
  4. pick: disagreements in BOTH directions (student over-covers / under-covers) -> pack.json + list for the shard.

    ml/.venv/Scripts/python -I ml/mine_disagree.py --n-woman 15000 --n-man 5000
"""
import argparse
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "ml/data/oi_disagree"
STUDENT = "ml/out/f13_mv4s_ta_f11_ft8_30ep/best_ema.pt"
TEACHER = "ml/out/ft8/ft_last.pt"
ALL_OUT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong",
           "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]
SAMPLE_W = 3.0  # sampler weight per pack row (train_student `sample_w`): ~2% of an epoch for the 1,879 f15 rows
_lock = threading.Lock()
_stats = {"ok": 0, "miss": 0, "small": 0, "retry": 0}


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def _write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def fetch(item, pause):
    split, iid, kind = item
    p = f"{OUT}/img/{iid}.jpg"
    if os.path.exists(p):
        return dict(id=iid, kind=kind, path=p)
    url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{iid}.jpg"
    delay = 2.0
    for attempt in range(6):
        time.sleep(pause)
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if min(im.size) < 160:
                with _lock:
                    _stats["small"] += 1
                return None
            im.thumbnail((512, 512))
            im.save(p, quality=88)
            with _lock:
                _stats["ok"] += 1
            return dict(id=iid, kind=kind, path=p)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                with _lock:
                    _stats["miss"] += 1
                return None
            # 429 / 5xx (S3 SlowDown is 503): back off and retry
        except Exception:
            pass
        with _lock:
            _stats["retry"] += 1
        time.sleep(delay + random.random())
        delay = min(delay * 2, 60)
    return None


def stage_download(n_woman, n_man, seed, threads, pause):
    import mine_oi_modest as m
    os.makedirs(f"{OUT}/img", exist_ok=True)
    pick_p = f"{OUT}/picked.jsonl"
    pick = _jsonl(pick_p)
    if not pick:
        seen = m.existing_ids()
        cands = m.collect_candidates(seen)
        rng = random.Random(seed)
        w = [c for c in cands if c[2] == "woman_modest"]
        mm = [c for c in cands if c[2] == "man_dressed"]
        rng.shuffle(w)
        rng.shuffle(mm)
        pick = [dict(split=s, id=i, kind=k) for s, i, k in w[:n_woman] + mm[:n_man]]
        _write_jsonl(pick_p, pick)
    items = [(r["split"], r["id"], r["kind"]) for r in pick]
    print(f"download: {len(items)} picked ids, {threads} threads, pause {pause}s", flush=True)
    got, t0 = [], time.time()
    with ThreadPoolExecutor(threads) as ex:
        for k, r in enumerate(ex.map(lambda it: fetch(it, pause), items)):
            if r:
                got.append(r)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(items)} done, kept {len(got)}, {_stats}, {(k + 1) / (time.time() - t0):.1f}/s",
                      flush=True)
    _write_jsonl(f"{OUT}/downloaded.jsonl", got)
    print(f"download done: {len(got)} images ({_stats})", flush=True)


def stage_gate():
    import fetch_commons as fc
    rows = [r for r in _jsonl(f"{OUT}/downloaded.jsonl") if os.path.exists(r["path"])]
    kept = []
    for k in range(0, len(rows), 2000):  # in chunks, so progress shows and memory stays small
        kept += fc.child_gate(rows[k:k + 2000], thr=0.10)
        print(f"  gate {min(k + 2000, len(rows))}/{len(rows)}, kept {len(kept)}", flush=True)
    _write_jsonl(f"{OUT}/gated.jsonl", kept)


def stage_score():
    import torch
    import torchvision.transforms as T
    import train_student
    from transformers import SiglipVisionModel
    torch.set_num_threads(os.cpu_count() or 8)
    rows = [r for r in _jsonl(f"{OUT}/gated.jsonl") if os.path.exists(r["path"])]
    done = {r["id"]: r for r in _jsonl(f"{OUT}/scores.jsonl")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"score: {len(rows)} gated, {len(done)} already scored, {len(todo)} to do", flush=True)
    if not todo:
        return
    os.environ["OUTPUTS"] = "zones"
    train_student.SIZE = 320
    net = train_student.load_net(STUDENT)
    net.eval()

    class Net(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    sd = torch.load(TEACHER, map_location="cpu")
    sd = sd.get("model", sd)
    tnet = Net(sd["head.weight"].shape[0])
    tnet.load_state_dict(sd)
    tnet.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    t0 = time.time()
    with open(f"{OUT}/scores.jsonl", "a", encoding="utf-8", newline="\n") as f, torch.no_grad():
        for k in range(0, len(todo), 32):
            part = todo[k:k + 32]
            ims = [Image.open(r["path"]).convert("RGB") for r in part]
            ps = net(torch.stack([train_student.to_tensor(train_student.letterbox(im)) for im in ims])).numpy()
            pt = torch.sigmoid(tnet(torch.stack([tf(im) for im in ims]))).numpy()
            for r, a, b in zip(part, ps, pt):
                f.write(json.dumps(dict(r, s=[round(float(v), 4) for v in a[:6]],
                                        t=[round(float(v), 4) for v in b[:len(ALL_OUT)]])) + "\n")
            f.flush()
            n = k + len(part)
            if n % 640 < 32:
                print(f"  scored {n}/{len(todo)} ({n / (time.time() - t0):.1f} img/s)", flush=True)


def stage_pick(margin):
    W, N, S = 0, 4, 5
    rows = _jsonl(f"{OUT}/scores.jsonl")
    over, under, other = [], [], []
    for r in rows:
        s, t = r["s"], r["t"]
        if s[W] >= 0.4 and s[S] >= 0.30 and t[S] <= 0.15:
            over.append(r)          # student covers what the teacher calls modest (the field FPs)
        elif (t[S] >= 0.5 and s[S] < 0.30) or (t[N] >= 0.3 and s[N] < 0.12):
            under.append(r)         # student misses what the teacher calls revealing / nude (keep recall)
        elif max(abs(s[S] - t[S]), abs(s[N] - t[N]), abs(s[W] - t[W])) >= margin:
            other.append(r)
    pick = over + under + other
    pack = [dict(path=r["path"], trusted=False, pure_teacher=True, sample_w=SAMPLE_W, **{f"soft_{k}": r["t"][j] for j, k in enumerate(ALL_OUT)})
            for r in pick]
    json.dump(pack, open(f"{OUT}/pack.json", "w", encoding="utf-8"))
    print(f"pick: {len(rows)} scored -> over {len(over)}, under {len(under)}, other |diff|>={margin} {len(other)}; "
          f"pack {len(pack)} rows -> {OUT}/pack.json", flush=True)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-woman", type=int, default=15000)
    ap.add_argument("--n-man", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1515)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pause", type=float, default=0.15, help="seconds each thread sleeps before every request")
    ap.add_argument("--margin", type=float, default=0.35)
    ap.add_argument("--stages", default="download,gate,score,pick")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out
    st = a.stages.split(",")
    if "download" in st:
        stage_download(a.n_woman, a.n_man, a.seed, a.threads, a.pause)
    if "gate" in st:
        stage_gate()
    if "score" in st:
        stage_score()
    if "pick" in st:
        stage_pick(a.margin)


if __name__ == "__main__":
    main()
