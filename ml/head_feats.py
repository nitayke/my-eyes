"""What the head of a phone model gets (mean + max of the last feature map) and its logits, for lists of pictures: the input of ml/refit_head.py. About 25 ms a picture on this PC.

    ml/.venv/Scripts/python ml/head_feats.py ml/out/f30/f30b.pt ml/out/f30/feats_f30b phone=LIST.json hard=LIST.json locked locked:0.12      # LIST = [{"path": ...}, ...]; locked = the locked test; :0.12 = the inner view
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402
from locked_test import MANIFEST  # noqa: E402
from second_look import inner  # noqa: E402


def main():
    ckpt, out = sys.argv[1:3]
    torch.set_num_threads(4)
    net = ts.load_net(ckpt).eval().to(memory_format=torch.channels_last)
    os.makedirs(out, exist_ok=True)
    for spec in sys.argv[3:]:
        name, _, lst = spec.partition("=")
        name, _, inset = name.partition(":")
        if name == "locked":
            paths = [json.loads(line)["path"] for line in open(MANIFEST, encoding="utf-8")]
        else:
            paths = [r["path"] for r in json.load(open(lst, encoding="utf-8"))]
        dst = f"{out}/{name}{'_inner' + str(round(100 * float(inset))) if inset else ''}.npz"
        t0, hs, zs = time.time(), [], []

        def one(p):
            im = Image.open(p).convert("RGB")
            return ts.to_u8(ts.letterbox(inner(im, float(inset)) if inset else im))

        with torch.inference_mode(), ThreadPoolExecutor(4) as ex:
            for k in range(0, len(paths), 48):
                x = torch.stack(list(ex.map(one, paths[k:k + 48]))).float() / 255
                z, h = net(x.to(memory_format=torch.channels_last), logits=True, return_feat=True)
                hs.append(h.numpy())
                zs.append(z.numpy())
                if k % 1920 == 0:
                    print(name, inset, k, "of", len(paths), f"{time.time() - t0:.0f} s", flush=True)
        np.savez(dst, h=np.concatenate(hs).astype("float16"), z=np.concatenate(zs).astype("float32"), paths=np.array(paths))
        print("written:", dst, flush=True)


if __name__ == "__main__":
    main()
