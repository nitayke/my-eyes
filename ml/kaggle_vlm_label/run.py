"""Kaggle GPU job: VLM (Qwen2.5-VL-7B, 4-bit) yes/no probabilities for the images the fine-tuned
teacher is unsure about, so the student can learn from ensemble labels on the hard cases.

Why: on the test set the ensemble (fine-tuned teacher + VLM) cut level-2 "annoying" covers at 98%
recall from 17% to 7% (ml/vlm_eval.py, 3 Dec 2026). The VLM is slow (~4 s/image naive), so here:
(1) only uncertain images are labeled; (2) the image + prompt prefix is encoded ONCE per image and
the 5 questions reuse its KV cache (checked against the uncached path on the first images);
(3) both T4s run a worker each.
Inputs: modesty-ft-label (soft_labels_big.json), modesty-oi-fetch (OI shards), modesty-train-data.
Output: vlm_labels.json {path: {question: p}}
"""
import copy
import glob
import json
import os
import subprocess
import sys
import tarfile
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate",
                "bitsandbytes"], check=False)
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from PIL import Image  # noqa: E402

N_MAX = int(os.environ.get("N_MAX", 12000))
# Hard GPU budget (Kaggle free quota is ~30 h/week): each worker stops and saves after this long,
# most uncertain images first, so a slow run still returns the most useful labels.
MAX_SECONDS = 100 * 60
OUT = "/kaggle/working"
NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
SCOPE = ("Consider only adult people large enough to see their clothing (ignore tiny avatars, icons, "
         "and people smaller than about 1/6 of the image height). ")
Q = {  # identical to ml/kaggle_vlm (the version measured on the test set)
    "woman": "Is an adult woman visible (more than a tiny figure)?",
    "reveal": SCOPE + "Does any woman show bare shoulders, cleavage, a bare belly or bare upper thighs, "
                      "or wear a bikini, swimsuit, lingerie or underwear?",
    "casual": SCOPE + "Does any woman show bare upper arms (short or no sleeves), or wear a skirt, dress or "
                      "shorts that ends at or above the knee, or show bare shoulders, cleavage, belly or thighs?",
    "nude": "Is any person nude, with exposed female breasts or nipples, genitals or buttocks?",
    "manpart": SCOPE + "Is any man shirtless, or in swim trunks or underwear?",
}
KEYS = list(Q)


def root_dir():
    lab = glob.glob("/kaggle/input/**/test_public.json", recursive=True)[0]
    base = os.path.dirname(lab)
    return next(r for r in [base] + glob.glob("/kaggle/input/**/", recursive=True)
                if os.path.isdir(os.path.join(r, "ml", "data")))


def select():
    rows = json.load(open(glob.glob("/kaggle/input/**/soft_labels_big.json", recursive=True)[0]))
    def unsure(r):
        if r.get("t_reveal") is not None and r.get("t_casual") is not None:
            return False  # trusted labels already
        s = [r.get("soft_t_reveal", 0), r.get("soft_t_casual", 0), r.get("soft_t_nude", 0)]
        return r.get("soft_t_woman", 0) > 0.2 and any(0.05 < v < 0.95 for v in s)
    pick = [r for r in rows if unsure(r)]
    # most uncertain first (reveal closest to 0.5)
    pick.sort(key=lambda r: abs(r.get("soft_t_reveal", 0) - 0.5))
    print("unsure rows", len(pick), "of", len(rows), flush=True)
    return [r["path"] for r in pick[:N_MAX]]


def worker(rank, paths, root):
    os.chdir(root)
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    dev = f"cuda:{rank}"
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(NAME, quantization_config=q, device_map=dev).eval()
    proc = AutoProcessor.from_pretrained(NAME, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]

    def p_of(logits):
        lp = torch.log_softmax(logits.float(), -1)
        py, pn = lp[..., yes].exp().sum(-1), lp[..., no].exp().sum(-1)
        return (py / (py + pn + 1e-9)).cpu().numpy()

    def texts():
        return [proc.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": Q[k] + " Answer only yes or no."}]}],
            tokenize=False, add_generation_prompt=True) for k in KEYS]

    T = texts()

    def naive(im):
        x = proc(text=T, images=[im] * len(KEYS), return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            return p_of(model(**x).logits[:, -1])

    def cached(im):
        enc = [proc(text=[t], images=[im], return_tensors="pt") for t in T]
        ids = [e["input_ids"][0] for e in enc]
        n = 0
        while all(len(i) > n for i in ids) and all(i[n] == ids[0][n] for i in ids):
            n += 1
        e0 = enc[0]
        with torch.no_grad():
            pre = model(input_ids=e0["input_ids"][:, :n].to(dev), attention_mask=e0["attention_mask"][:, :n].to(dev),
                        pixel_values=e0["pixel_values"].to(dev), image_grid_thw=e0["image_grid_thw"].to(dev),
                        use_cache=True)
            rope = getattr(model.model, "rope_deltas", None) if hasattr(model, "model") else getattr(model, "rope_deltas", None)
            out = []
            for i in ids:
                pkv = copy.deepcopy(pre.past_key_values)
                if hasattr(model, "model") and rope is not None:
                    model.model.rope_deltas = rope
                suf = i[n:][None].to(dev)
                L = len(i)
                o = model(input_ids=suf, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev),
                          past_key_values=pkv, use_cache=True, cache_position=torch.arange(n, L, device=dev),
                          image_grid_thw=e0["image_grid_thw"].to(dev))
                out.append(p_of(o.logits[0, -1]))
        import numpy as np
        return np.array(out)

    use_cache = True
    res, t0 = {}, time.time()
    for k, p in enumerate(paths):
        if time.time() - t0 > MAX_SECONDS:
            print(f"[gpu{rank}] time budget reached after {k} images", flush=True)
            break
        try:
            im = Image.open(p).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        if k < 8 and use_cache:  # verify the cached path against the plain one
            try:
                a, b = naive(im), cached(im)
                d = float(abs(a - b).max())
                print(f"[gpu{rank}] check {k}: max diff {d:.4f}", flush=True)
                if d > 0.03:
                    use_cache = False
                    print(f"[gpu{rank}] cache path disagrees, using the plain path", flush=True)
                s = a
            except Exception as e:  # noqa: BLE001
                use_cache = False
                print(f"[gpu{rank}] cache path failed ({str(e)[:200]}), using the plain path", flush=True)
                s = naive(im)
        else:
            s = cached(im) if use_cache else naive(im)
        res[p] = {q: round(float(v), 4) for q, v in zip(KEYS, s)}
        if k % 250 == 0:
            print(f"[gpu{rank}] {k}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/vlm_part{rank}.json", "w"))
    json.dump(res, open(f"{OUT}/vlm_part{rank}.json", "w"))
    print(f"[gpu{rank}] done {len(res)} {time.time() - t0:.0f}s", flush=True)


def main():
    root = root_dir()
    os.chdir(root)
    os.makedirs("/kaggle/tmp/oi", exist_ok=True)
    for t in sorted(glob.glob("/kaggle/input/**/oi_*.tar", recursive=True)):
        with tarfile.open(t) as tf:
            tf.extractall("/kaggle/tmp")
    paths = [p for p in select() if os.path.exists(p)]
    n = torch.cuda.device_count()
    print("gpus", n, "images", len(paths), flush=True)
    if n > 1:
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=worker, args=(r, paths[r::n], root)) for r in range(n)]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
    else:
        worker(0, paths, root)
    res = {}
    for f in glob.glob(f"{OUT}/vlm_part*.json"):
        res.update(json.load(open(f)))
    json.dump(dict(model=NAME, scores=res), open(f"{OUT}/vlm_labels.json", "w"))
    print("total", len(res), flush=True)


if __name__ == "__main__":
    main()
