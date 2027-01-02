"""Free Kaggle GPU job (make.py writes run.py): every picture of our training packs, scored by the phone models (whole picture and the app's 12% inner view) and by the three teachers. Only names and scores come out.
For `--more`: what the phone model still gets wrong, in both directions (covers that the teachers clearly do not, and misses), 2 Jan 2027."""
import base64
import glob
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile

CODE = __CODE__
NETS, PACKS, MAX_MIN = __PLAN__
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
T0, ROOT = time.time(), "/kaggle/input"
for mod in ("timm", "transformers"):
    if subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod])
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall("/tmp/app")
sys.path.insert(0, "/tmp/app")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402

MIX = {"ft19x6_lp1v9_raw": .4, "ft20": .3, "lp2v9": .3}


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def one(name):
    hits = [f for f in glob.glob(f"{ROOT}/**/{name}", recursive=True)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows, size):
        self.rows, self.size = rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        d, (f, o, n) = self.rows[k][:2]
        try:
            with open(f"{d}/{f}", "rb") as h:
                h.seek(o)
                im = Image.open(io.BytesIO(h.read(n)))
                im.draft("RGB", (self.size, self.size))
                im = im.convert("RGB")
            w, h = im.size
            x, y = int(w * .12), int(h * .12)
            return k, ts.to_u8(ts.letterbox(im)), ts.to_u8(ts.letterbox(im.crop((x, y, w - x, h - y)))), ts.to_u8(im.resize((self.size,) * 2, Image.BICUBIC))
        except Exception:  # noqa: BLE001
            z = torch.zeros(3, 320, 320, dtype=torch.uint8)
            return -1, z, z, torch.zeros(3, self.size, self.size, dtype=torch.uint8)


def main():
    rows = []
    for p in PACKS:
        f = one(f"rows_{p}.json")
        q = [(os.path.dirname(f), v["img"], os.path.basename(v["path"].replace("\\", "/")), p) for v in json.load(open(f)) if v.get("img")]
        say(p, len(q))
        rows += q
    np.random.default_rng(0).shuffle(order := np.arange(len(rows)))
    rows = [rows[k] for k in order]
    q = np.load(one("teacher_heads_v10.npz"))
    gpus = [torch.device(f"cuda:{k}") for k in range(torch.cuda.device_count())]
    sets = []
    for g in gpus:
        t = {n: ts.load_teacher(one(f"teacher_{n}.pt")).float().eval().to(g) for n in MIX}
        sets.append(([ts.load_net(one(f)).eval().to(g) for f in NETS], t, {k: torch.tensor(np.asarray(q[k]), dtype=torch.float32, device=g) for k in q.files if q[k].dtype.kind == "f"}))
    sizes = {n: v.size for n, v in sets[0][1].items()}
    say(len(rows), "pictures,", len(gpus), "GPUs, teachers look at", sizes)
    size = max(sizes.values())
    out, lock = np.full((len(rows), 2 * len(NETS) + 1, 4), np.nan, dtype=np.float16), threading.Lock()  # W, R, N, strong; the teachers last
    it = iter(torch.utils.data.DataLoader(Rows(rows, size), batch_size=96, num_workers=4, prefetch_factor=6))
    count = [0]

    @torch.inference_mode()
    def work(g, part):
        nets, teach, h = part
        while (time.time() - T0) / 60 < MAX_MIN:
            with lock:
                b = next(it, None)
            if b is None:
                return
            k, a, c, t = b[0], *(v.to(g) for v in b[1:])
            r = []
            with torch.autocast("cuda", dtype=torch.float16):
                for net in nets:
                    r += [torch.sigmoid(net(v.float() / 255, logits=True).float())[:, [0, 2, 4, 5]] for v in (a, c)]
                z, ask = 0, dict(belly=0, thigh=0)
                for n, w in MIX.items():
                    x = t.float() if sizes[n] == size else torch.nn.functional.interpolate(t.float(), size=(sizes[n],) * 2, mode="bicubic", antialias=True).clamp(0, 255)
                    e = teach[n].enc(pixel_values=(x / 255 - .5) / .5).pooler_output
                    z = z + w * teach[n].head(e).float().clamp(-7.6, 7.6)
                    u = torch.nn.functional.normalize(e.float(), dim=1) * h["scale"]
                    for m in ask:
                        ask[m] = ask[m] + (u @ h[f"{m}_{n}_w"] + h[f"{m}_{n}_b"]) / len(MIX)
            s = torch.stack([z[:, 6], z[:, 7]] + [h[f"{m}_cal"][0] * v.float() + h[f"{m}_cal"][1] for m, v in ask.items()]).amax(0)
            r.append(torch.sigmoid(torch.stack([z[:, 0], z[:, 2], z[:, 4], s], 1)))
            r, k = torch.stack(r, 1).cpu().numpy(), k.numpy()
            out[k[k >= 0]] = r[k >= 0]
            count[0] += len(k)
            if count[0] // 96 % 300 == 5:
                say(count[0], f"{count[0] / (time.time() - T0):.0f} a second")
    th = [threading.Thread(target=work, args=v) for v in zip(gpus, sets)]
    [t.start() for t in th]
    [t.join() for t in th]
    ok = ~np.isnan(out[:, -1, 0])
    np.savez_compressed("/kaggle/working/scores.npz", s=out[ok], names=np.array([r[2] for r in rows])[ok], pack=np.array([r[3] for r in rows])[ok], nets=np.array(NETS))
    say("done", int(ok.sum()), "of", len(rows))
    os._exit(0)


if __name__ == "__main__":
    main()
