"""Kaggle CPU job (no GPU quota), ~6.5 h per part: a seventh Open Images subset for the long distillation (f31), after ml/kaggle_oi_fetch6: every hosted photo that is left
and shows a woman or a man, and more pictures without people. f30a showed that more DIFFERENT pictures are what the student lacks. Picked by boxes and labels; skips fetch1-6.
Child rule: out on any child label or box (human-verified, or machine conf >= 0.3); then the SigLIP gate runs here, on every photo: p_child >= 0.1 is thrown away
unviewed and never leaves this kernel. No teacher scores: in the long training the teachers score every view online.
Output: oi7p<part>_*.tar (images under oi/, max side 448), oi7p<part>_meta.jsonl (every id that was handled, so later fetches skip it), soft_labels_oi7_p<part>.json (rows).
Written per part by ml/kaggle_oi_fetch7/make_parts.py.
"""
import csv
import glob
import io
import json
import random
import os
import tarfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

PART, NPARTS = 3, 4
BASE = "https://storage.googleapis.com/openimages/v7/"
BOXES = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
HOSTED = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
OUT, TMP = "/kaggle/working", "/kaggle/tmp_oi"
MIN_CONF, ANY_CONF = 0.7, 0.3
MAX_MIN = 390
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager", "child model", "play", "playground", "school", "kindergarten",
         "birth", "childbirth", "pregnancy", "family", "son", "daughter", "sibling"}
PEOPLE = {"person", "woman", "man", "human body", "human", "human leg", "human arm", "human head", "human face", "lady", "model", "fashion model", "gentleman",
          "bride", "groom", "people", "crowd", "human hair", "human hand", "human mouth", "human eye", "human nose", "human ear", "human foot", "selfie",
          "portrait", "face", "facial expression", "hairstyle", "long hair", "skin", "clothing", "dress", "beard", "smile", "chest", "abdomen", "thigh", "leg",
          "muscle", "arm", "hand", "finger", "neck", "shoulder", "swimwear", "bikini", "lingerie", "undergarment", "sports", "dance", "performance", "team", "event"}
GROUPS = [("women", 130000), ("men", 110000), ("nobody", 60000)]  # filled in order; "nobody": no label or box of a person, a body part or clothes at all


def lines(url):
    for attempt in range(4):  # the big file is read once from start to end; a broken connection starts it again
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                f = io.TextIOWrapper(r, encoding="utf-8")
                next(f)
                yield from f
            return
        except (OSError, urllib.error.URLError) as e:
            print("reading again:", type(e).__name__, flush=True)
            time.sleep(10)


class Gate:
    """Zero-shot SigLIP, child / adult / no people, as in every other fetch."""

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        name = "google/siglip-base-patch16-224"
        self.model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
        self.feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output
        prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
        with torch.inference_mode():
            t = self.feats(self.model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        self.t, self.scale = t / t.norm(dim=-1, keepdim=True), float(self.model.logit_scale.exp())

    def __call__(self, blobs):
        out = []
        with torch.inference_mode():
            for k in range(0, len(blobs), 32):
                x = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)) for b in blobs[k:k + 32]])
                e = self.feats(self.model.get_image_features(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5))
                out.append(torch.softmax(e / e.norm(dim=-1, keepdim=True) @ self.t.T * self.scale, -1)[:, 0].numpy())
        return np.concatenate(out) if out else np.zeros(0)


def main():
    t0 = time.time()
    torch.set_num_threads(os.cpu_count())
    gate = Gate()  # first: without it there is nothing to download
    os.makedirs(TMP, exist_ok=True)
    urllib.request.urlretrieve(BASE + "oidv7-class-descriptions.csv", f"{TMP}/desc.csv")
    desc = {mid: name.lower() for mid, name in csv.reader(open(f"{TMP}/desc.csv", encoding="utf-8"))}
    by_name = defaultdict(set)
    for mid, n in desc.items():
        by_name[n].add(mid)
    mids = lambda names: set().union(*(by_name[n] for n in names if n in by_name))  # noqa: E731
    child, people = mids(CHILD), mids(PEOPLE)
    woman, man = mids({"woman", "lady", "bride", "fashion model"}), mids({"man", "gentleman", "person", "human body", "human face", "human head", "people"})
    print("child labels", len(child), "| not in Open Images:", sorted(x for x in CHILD if x not in by_name), "| people labels", len(people), "woman", len(woman), "man", len(man), flush=True)
    bad, somebody, women, men = set(), set(), set(), set()
    for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
        iid, _, mid, conf = line.rstrip("\n").split(",")
        if conf == "1":
            if mid in child:
                bad.add(iid)
            elif mid in people:
                somebody.add(iid)
                (women if mid in woman else men if mid in man else somebody).add(iid)
    print("human child images", len(bad), "human people images", len(somebody), f"{time.time() - t0:.0f} s", flush=True)
    for k, line in enumerate(lines(BOXES)):
        iid, _, mid, _ = line.split(",", 3)
        if mid in child:
            bad.add(iid)
        elif mid in people:
            somebody.add(iid)
            (women if mid in woman else men if mid in man else somebody).add(iid)
        if k % 5_000_000 == 0:
            print("boxes", k, "women", len(women), "men", len(men), "child", len(bad), f"{time.time() - t0:.0f} s", flush=True)
    hosted = {line.split(",", 1)[0] for line in lines(HOSTED)}
    print("hosted photos", len(hosted), f"{time.time() - t0:.0f} s", flush=True)
    sample = set()
    few = {f"{k:02x}" for k in range(48, 112)}  # ids are random hex numbers: 64 of 256 endings = 25% of the hosted photos (fetch6: the first 48)
    for k, line in enumerate(lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv")):
        iid, _, mid, conf = line.rstrip("\n").split(",")
        c = float(conf)
        if c < ANY_CONF or iid not in hosted:
            continue
        if iid[-2:] in few:
            sample.add(iid)
        if mid in child:
            bad.add(iid)
        elif mid in people:
            somebody.add(iid)
            if c >= MIN_CONF:
                (women if mid in woman else men if mid in man else somebody).add(iid)
        if k % 20_000_000 == 0:
            print("machine rows", k, "women", len(women), "men", len(men), f"{time.time() - t0:.0f} s", flush=True)
    seen = {json.loads(l)["id"] for p in glob.glob("/kaggle/input/**/oi*_meta.jsonl", recursive=True) for l in open(p)}
    print("already fetched", len(seen), "child-dropped", len(bad), "with people", len(somebody), "sample for nobody", len(sample), flush=True)
    if len(seen) < 550000:
        raise SystemExit("the lists of the earlier fetches are missing")
    rng, pick, taken = random.Random(7), [], set()
    for g, n in GROUPS:
        cand = women if g == "women" else men if g == "men" else [i for i in sample if i not in somebody]
        cand = sorted(i for i in cand if i in hosted and i not in bad and i not in seen and i not in taken)  # sorted: every part must draw the same list
        got = rng.sample(cand, min(n, len(cand)))
        taken.update(got)
        pick += [(i, g) for i in got]
        print(f"group {g}: candidates {len(cand)}, picked {len(got)}", flush=True)
    rng.shuffle(pick)
    pick = pick[PART::NPARTS]
    print(f"part {PART} of {NPARTS}: {len(pick)} images, {time.time() - t0:.0f} s, first {pick[0]}", flush=True)
    errors, kept = Counter(), Counter()

    def dl(item):
        iid, g = item
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(URL.format(iid), timeout=30).read()
                im = Image.open(io.BytesIO(data))
                im.draft("RGB", (896, 896))
                im = im.convert("RGB")
                im.thumbnail((448, 448))
                b = io.BytesIO()
                im.save(b, "JPEG", quality=88)
                return iid, g, b.getvalue()
            except urllib.error.HTTPError as e:
                err = f"http{e.code}"
                if e.code == 404:
                    break
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            time.sleep(2 ** attempt + random.random())
        errors[err] += 1
        return iid, g, None

    name = f"oi7p{PART}"
    rows, dropped, n, shard = [], Counter(), 0, 0
    with open(f"{OUT}/{name}_meta.jsonl", "w") as meta, ThreadPoolExecutor(48) as ex:
        for k in range(0, len(pick), 3000):
            got = [x for x in ex.map(dl, pick[k:k + 3000]) if x[2] is not None]
            p = gate([x[2] for x in got])
            with tarfile.open(f"{OUT}/{name}_{shard:03d}.tar", "w") as tf:
                for (iid, g, data), pc in zip(got, p):
                    meta.write(json.dumps(dict(id=iid, group=g)) + "\n")
                    if not pc < 0.1:
                        dropped[g] += 1
                        continue
                    ti = tarfile.TarInfo(f"oi/{iid}.jpg")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                    rows.append(dict(path=f"/kaggle/tmp/oi/{iid}.jpg", src="oi_big_" + g, trusted=False, p_child=round(float(pc), 4)))
                    kept[g] += 1
                    n += 1
            shard += 1
            json.dump(rows, open(f"{OUT}/soft_labels_oi7_p{PART}.json", "w"))
            print("asked", min(k + 3000, len(pick)), "kept", n, "child gate", sum(dropped.values()), "errors", dict(errors), f"{time.time() - t0:.0f} s", flush=True)
            if time.time() - t0 > MAX_MIN * 60:
                print("time limit", flush=True)
                break
    print("done", n, "images in", shard, "shards", dict(kept), "child gate", dict(dropped), "errors", dict(errors), flush=True)


main()
