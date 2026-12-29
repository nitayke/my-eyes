"""Free Kaggle CPU job (written by make.py): the two quick teachers of guide v9 answer every new picture of ml/kaggle_women once, whole picture (29 Dec 2026).
For f36: which of them lie at the border between level 2 and level 3, how many each source has, and which should be drawn more often. Numbers only, nobody looks at a picture. No GPU hours: ~200 pictures a minute for one teacher.
"""
import base64, glob, io, json, os, sys, time, zipfile
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", TOKENIZERS_PARALLELISM="false")
CODE, PACK, TEACH, SKIP = __WHAT__
IN, OUT = "/kaggle/input", "/kaggle/working"
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall("/tmp/app")
sys.path.insert(0, "/tmp/app")
import numpy as np, torch
from PIL import Image
import train_student as ts
SKIP = set(SKIP)
rows, t0 = [], time.time()
for part in (f"women{PACK}", f"womenheld{PACK}"):
    f = glob.glob(f"{IN}/**/rows_{part}.json", recursive=True)[0]
    rows += [(os.path.dirname(f), r, part) for r in json.load(open(f)) if os.path.basename(r["path"]) not in SKIP]
LIMIT = int(os.environ.get("LIMIT", "0"))
rows = rows[:LIMIT or None]
print(len(rows), "pictures", flush=True)
np.savez_compressed(f"{OUT}/rows.npz", names=np.array([os.path.basename(r["path"]) for _, r, _ in rows]), src=np.array([r["src"] for _, r, _ in rows]), part=np.array([p for _, _, p in rows]))
torch.set_num_threads(os.cpu_count())


class Pictures(torch.utils.data.Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return len(rows)

    def __getitem__(self, i):
        d, r, _ = rows[i]
        with open(f"{d}/{r['img'][0]}", "rb") as f:
            f.seek(r["img"][1])
            im = Image.open(io.BytesIO(f.read(r["img"][2]))).convert("RGB")
        return ts.to_u8(im.resize((self.size, self.size), Image.BICUBIC))


for name in TEACH:
    net = ts.load_teacher(glob.glob(f"{IN}/**/teacher_{name}.pt", recursive=True)[0]).float().eval()
    size = next(m for m in net.modules() if hasattr(m, "size")).size
    out = []
    with torch.inference_mode():
        for k, x in enumerate(torch.utils.data.DataLoader(Pictures(size), batch_size=32, num_workers=1)):
            out.append(net((x.float() / 255 - .5) / .5).float().numpy())
            if k % 100 == 0:
                print(name, k * 32, round((time.time() - t0) / 60, 1), "min", flush=True)
            if k % 300 == 299:
                np.save(f"{OUT}/teacher_{name}.part.npy", np.concatenate(out))
    np.save(f"{OUT}/teacher_{name}.npy", np.concatenate(out).astype("float32"))
    if os.path.exists(f"{OUT}/teacher_{name}.part.npy"):
        os.remove(f"{OUT}/teacher_{name}.part.npy")
print("done", flush=True)
