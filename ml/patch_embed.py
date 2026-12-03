"""SigLIP-base patch tokens (before the pooling head), 14x14 avg-pooled to 7x7 = 49 tokens of 768,
for every training and test row. Input for an attention-pooling teacher head (ml/attn_head.py)
that can look at the part of the region where the person is, instead of one global vector.

    ml/.venv/Scripts/python ml/patch_embed.py      -> ml/out/patch_siglip.npy (fp16) + patch_paths.json
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build, feed_test, nude_test  # noqa: E402
from teacher import MODEL  # noqa: E402

OUT = "ml/out/patch_siglip.npy"


def main():
    from transformers import AutoProcessor, SiglipVisionModel
    paths = list(dict.fromkeys([r["path"] for r in build()] + [r["path"] for r in feed_test() + nude_test()]))
    torch.set_num_threads(8)
    model, proc = SiglipVisionModel.from_pretrained(MODEL).eval(), AutoProcessor.from_pretrained(MODEL)
    arr = np.lib.format.open_memmap(OUT + ".part", mode="w+", dtype=np.float16, shape=(len(paths), 49, 768))
    with torch.no_grad():
        for k in range(0, len(paths), 32):
            ims = []
            for p in paths[k:k + 32]:
                try:
                    ims.append(Image.open(p).convert("RGB"))
                except Exception:  # noqa: BLE001
                    ims.append(Image.new("RGB", (224, 224)))
            h = model(**proc(images=ims, return_tensors="pt")).last_hidden_state  # [b, 196, 768]
            h = h.view(-1, 14, 14, 768).permute(0, 3, 1, 2)
            h = torch.nn.functional.avg_pool2d(h, 2).flatten(2).transpose(1, 2)  # [b, 49, 768]
            arr[k:k + len(ims)] = h.numpy().astype(np.float16)
            if k % 1600 == 0:
                print(k, len(paths), flush=True)
    arr.flush()
    del arr
    os.replace(OUT + ".part", OUT)
    json.dump(paths, open("ml/out/patch_paths.json", "w"))
    print("done", len(paths))


if __name__ == "__main__":
    main()
