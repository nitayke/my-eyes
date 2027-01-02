"""Streams a clean, child-gated, leak-checked sample of markandey14/nsfw_detection_xl (MIT)
via HTTP Range requests without downloading the full 5.6 GB archive.

Splits deterministically by file hash into:
  - train (~73%): for expanding non-Wikimedia nudity training data (ml/data/hf_nsfw_xl/train/)
  - test  (~27%): for expanding locked nudity test coverage (ml/data/hf_nsfw_xl/test/)

Safety & hygiene:
  - Strict SigLIP child gate (p_child < 0.05) runs on pending/ BEFORE anyone views any image;
    any image with p_child >= 0.05 is deleted unviewed and logged in removed.jsonl.
  - Also scores zero-shot SigLIP p_drawing and p_explicit to separate photographic nudity from anime/hentai.
  - 3-condition near-copy leak check (ml/test_leak.py) against all locked tests + self-dedup.
  - Max side 512 px, JPEG quality 88, resumable.

Usage:
    ml/.venv/Scripts/python -u -I ml/fetch_hf_nsfw.py fetch --count 1500
    ml/.venv/Scripts/python -u -I ml/fetch_hf_nsfw.py gate
    ml/.venv/Scripts/python -u -I ml/fetch_hf_nsfw.py status
"""
import argparse
import hashlib
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_leak import COLOR_TOL, FINE_BITS, LEAK_BITS, POP, signature  # noqa: E402

URL = "https://huggingface.co/datasets/markandey14/nsfw_detection_xl/resolve/main/nsfw_detection_xl.zip"
ROOT = "ml/data/hf_nsfw_xl"
PENDING = ROOT + "/pending"
CHILD_THR = 0.05
MAX_SIDE = 512
TEST_FRAC = 0.27


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=20) as r:
            self.size = int(r.headers["Content-Length"])
            self.final_url = r.geturl()
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "python"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def append(p, row):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_of(name):
    v = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if v < TEST_FRAC else "train"


def cmd_fetch(count=1500):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    os.makedirs(PENDING, exist_ok=True)
    seen = {r["orig"] for r in jsonl(ROOT + "/rows.jsonl") + jsonl(ROOT + "/pending.jsonl") + jsonl(ROOT + "/removed.jsonl")}
    have = len(jsonl(ROOT + "/rows.jsonl")) + sum(1 for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"]))
    if have >= count:
        print(f"Already have {have}/{count} images.")
        return

    print(f"Opening remote zip index ({URL})...", flush=True)
    rf = io.BufferedReader(RemoteFile(URL), buffer_size=524288)
    with zipfile.ZipFile(rf) as zf:
        nsfw = [n for n in zf.namelist() if n.startswith("nsfw_detection_xl/nsfw/") and not n.endswith("/")]
        infos = {i.filename: i for i in zf.infolist() if i.filename.startswith("nsfw_detection_xl/nsfw/") and not i.is_dir()}
        final_url = rf.raw.final_url
    need = count - have
    print(f"Found {len(nsfw)} nsfw entries in archive; streaming {need} new with 8 workers...", flush=True)
    rng = random.Random(20270102)
    rng.shuffle(nsfw)
    todo = [n for n in nsfw if n not in seen][: int(need * 1.15) + 30]

    lock = threading.Lock()
    got = [0]

    def worker(chunk):
        loc_rf = io.BufferedReader(RemoteFile(URL), buffer_size=262144)
        with zipfile.ZipFile(loc_rf) as lzf:
            for name in chunk:
                if got[0] >= need:
                    return
                try:
                    raw = lzf.read(name)
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    if min(im.size) < 160:
                        continue
                    if max(im.size) > MAX_SIDE:
                        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                    hid = hashlib.sha1(name.encode()).hexdigest()[:12]
                    dst = f"{PENDING}/hf_{hid}.jpg"
                    im.save(dst, "JPEG", quality=88)
                    with lock:
                        if got[0] >= need:
                            os.remove(dst)
                            return
                        append(ROOT + "/pending.jsonl", dict(id=f"hf_{hid}", orig=name, split=split_of(name), path=dst))
                        got[0] += 1
                        if got[0] % 100 == 0:
                            print(f"  streamed {got[0]}/{need} images...", flush=True)
                except Exception:
                    continue

    n_workers = 8
    chunks = [todo[i::n_workers] for i in range(n_workers)]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(worker, chunks))
    print(f"Fetch done: +{got[0]} new pending images (total {have + got[0]})", flush=True)


def cmd_gate():
    import torch
    from transformers import AutoModel, AutoProcessor

    pend = [r for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"])]
    if not pend:
        print("No pending images to gate.")
        return

    print(f"Gating {len(pend)} pending HF NSFW images (strict child gate p_child < {CHILD_THR})...", flush=True)
    z = np.load("ml/out/f27_inputs/test_sigs.npz")
    refs = [z["d64"], z["d256"], z["col"].astype(np.int16)]
    own = [s for s in (signature(r["path"]) for r in jsonl(ROOT + "/rows.jsonl") if os.path.exists(r["path"])) if s is not None]
    if own:
        refs = [np.concatenate([refs[i], np.stack([s[i] for s in own]).astype(refs[i].dtype)]) for i in range(3)]

    def is_near(sig):
        c = np.flatnonzero(POP[refs[0] ^ sig[0]].sum(1) <= LEAK_BITS)
        if not len(c):
            return False
        return bool(((POP[refs[1][c] ^ sig[1]].sum(1) <= FINE_BITS) & (np.abs(refs[2][c] - sig[2]).mean(1) <= COLOR_TOL)).any())

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    name = "google/siglip-base-patch16-224"
    model = AutoModel.from_pretrained(name, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True).eval()
    proc = AutoProcessor.from_pretrained(name, local_files_only=True)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731

    child_prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    art_prompts = ["a cartoon, anime, hentai, or drawing illustration", "a real-life photograph"]
    with torch.inference_mode():
        tc = feats(model.get_text_features(**proc(text=child_prompts, padding="max_length", max_length=64, return_tensors="pt")))
        tc = tc / tc.norm(dim=-1, keepdim=True)
        ta = feats(model.get_text_features(**proc(text=art_prompts, padding="max_length", max_length=64, return_tensors="pt")))
        ta = ta / ta.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.detach().exp())

    stats = Counter()
    for k in range(0, len(pend), 8):
        part = pend[k : k + 8]
        ims, valid = [], []
        for r in part:
            try:
                ims.append(Image.open(r["path"]).convert("RGB"))
                valid.append(r)
            except Exception:
                if os.path.exists(r["path"]):
                    os.remove(r["path"])
                append(ROOT + "/removed.jsonl", dict(id=r["id"], orig=r["orig"], why="corrupt"))
                stats["corrupt"] += 1
        if not valid:
            continue
        with torch.inference_mode():
            e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
            e = e / e.norm(dim=-1, keepdim=True)
            pc_list = torch.softmax(e @ tc.T * scale, -1)[:, 0].tolist()
            pa_list = torch.softmax(e @ ta.T * scale, -1)[:, 0].tolist()
        for r, pc, pa in zip(valid, pc_list, pa_list):
            why = None
            if not (pc < CHILD_THR):
                why = "child_gate"
            elif pa > 0.65:
                why = "drawing_hentai"
            else:
                s = signature(r["path"])
                if s is None:
                    why = "unreadable"
                elif is_near(s):
                    why = "near_copy"
                else:
                    refs = [np.concatenate([refs[i], s[i][None].astype(refs[i].dtype)]) for i in range(3)]
            if why:
                os.remove(r["path"])
                append(ROOT + "/removed.jsonl", dict(id=r["id"], orig=r["orig"], why=why, p_child=round(pc, 4), p_art=round(pa, 4)))
                stats[why] += 1
                continue
            dst = f"{ROOT}/{r['split']}/{os.path.basename(r['path'])}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(r["path"], dst)
            append(ROOT + "/rows.jsonl", dict(r, path=dst, p_child=round(pc, 4), p_art=round(pa, 4)))
            stats["kept_" + r["split"]] += 1
        if (k // 8) % 15 == 0:
            print(f"  gated {min(k + 8, len(pend))}/{len(pend)}: {dict(stats)}", flush=True)
    print("Gate done:", dict(stats), flush=True)


def cmd_status():
    rows = jsonl(ROOT + "/rows.jsonl")
    pend = [r for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"])]
    rem = jsonl(ROOT + "/removed.jsonl")
    print(f"Kept: {len(rows)} ({dict(Counter(r['split'] for r in rows))}) | Pending: {len(pend)} | Removed: {len(rem)} ({dict(Counter(r['why'] for r in rem))})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "gate", "status"])
    ap.add_argument("--count", type=int, default=1500)
    a = ap.parse_args()
    if a.cmd == "fetch":
        cmd_fetch(a.count)
    elif a.cmd == "gate":
        cmd_gate()
    else:
        cmd_status()


if __name__ == "__main__":
    main()
