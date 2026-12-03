"""Kaggle GPU experiment: can an open VLM replace Gemini as the labeler / teacher?

Scores the TEST set only (test_public.json in modesty-train-data) with an open VLM. Instead of
generating text, each question is answered by the probability of the "yes" token:
p = P(yes) / (P(yes) + P(no)) on the first answer token. Questions follow the visible-skin
prompt v2 (ml/label_gemini.py). Output: vlm_scores.json {path: {question: p}}; compare locally
against the SigLIP-base teacher on the same rows (ml/vlm_eval.py).
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate",
                "bitsandbytes"], check=False)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

OUT = "/kaggle/working"
SCOPE = ("Consider only adult people large enough to see their clothing (ignore tiny avatars, icons, "
         "and people smaller than about 1/6 of the image height). ")
Q = {
    "woman": "Is an adult woman visible (more than a tiny figure)?",
    "reveal": SCOPE + "Does any woman show bare shoulders, cleavage, a bare belly or bare upper thighs, "
                      "or wear a bikini, swimsuit, lingerie or underwear?",
    "casual": SCOPE + "Does any woman show bare upper arms (short or no sleeves), or wear a skirt, dress or "
                      "shorts that ends at or above the knee, or show bare shoulders, cleavage, belly or thighs?",
    "nude": "Is any person nude, with exposed female breasts or nipples, genitals or buttocks?",
    "manpart": SCOPE + "Is any man shirtless, or in swim trunks or underwear?",
}


def find_root():
    lab = glob.glob("/kaggle/input/**/test_public.json", recursive=True)[0]
    base = os.path.dirname(lab)
    root = next(r for r in [base] + glob.glob("/kaggle/input/**/", recursive=True)
                if os.path.isdir(os.path.join(r, "ml", "data")))
    return base, root


def load_model():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.device_count(), flush=True)
    for name, kw in (("Qwen/Qwen2.5-VL-7B-Instruct", "4bit"), ("Qwen/Qwen2.5-VL-3B-Instruct", "fp16")):
        try:
            if kw == "4bit":
                from transformers import BitsAndBytesConfig
                q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
                m = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, quantization_config=q, device_map="cuda:0")
            else:
                m = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda:0")
            proc = AutoProcessor.from_pretrained(name, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)
            proc.tokenizer.padding_side = "left"
            print("model", name, kw, flush=True)
            return name, m.eval(), proc
        except Exception as e:  # noqa: BLE001
            print("load failed", name, str(e)[:300], flush=True)
    raise SystemExit("no model")


def main():
    base, root = find_root()
    os.chdir(root)
    test = json.load(open(os.path.join(base, "test_public.json")))
    print("test rows", len(test), flush=True)
    name, model, proc = load_model()
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    keys = list(Q)
    out, t0 = {}, time.time()
    for i, r in enumerate(test):
        try:
            im = Image.open(r["path"]).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        texts = []
        for k in keys:
            msg = [{"role": "user", "content": [{"type": "image"},
                                                {"type": "text", "text": Q[k] + " Answer only yes or no."}]}]
            texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        with torch.no_grad():
            x = proc(text=texts, images=[im] * len(keys), return_tensors="pt", padding=True).to("cuda:0")
            logits = model(**x).logits[:, -1].float()
        lp = torch.log_softmax(logits, -1)
        py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1)
        p = (py / (py + pn + 1e-9)).cpu().numpy()
        out[r["path"]] = {k: round(float(v), 4) for k, v in zip(keys, p)}
        if i % 100 == 0:
            print(i, len(test), f"{time.time() - t0:.0f}s", out[r["path"]], flush=True)
    json.dump(dict(model=name, scores=out), open(f"{OUT}/vlm_scores.json", "w"))
    print("done", len(out), f"{time.time() - t0:.0f}s", flush=True)


main()
