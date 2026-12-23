"""Kaggle CPU job (no GPU quota): shrink a teacher checkpoint 4x for a slow download. Weights become int8 per output row, 1-D tensors stay float32.
Checks itself: the shrunk model against the original and against the GPU's soft labels on 200 real phone regions. ml/unpack_q8.py rebuilds ft_last.pt."""
import glob, json, os, random, tarfile, time
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel

t0 = time.time(); torch.set_num_threads(4); OUT = "/kaggle/working"
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])


class Net(torch.nn.Module):
    def __init__(s, n):
        super().__init__()
        s.enc = SiglipVisionModel(SiglipVisionConfig.from_pretrained("google/siglip-base-patch16-224"))
        s.head = torch.nn.Linear(s.enc.config.hidden_size, n)

    def forward(s, x):
        return s.head(s.enc(pixel_values=x).pooler_output)


def pack(sd):
    out = {}
    for k, v in sd.items():
        v = v.float().numpy()
        if v.ndim < 2:
            out[k] = v
            continue
        f = v.reshape(len(v), -1); sc = np.maximum(np.abs(f).max(1), 1e-12) / 127
        out[k + "|q"] = np.round(f / sc[:, None]).astype(np.int8).reshape(v.shape); out[k + "|s"] = sc.astype(np.float32)
    return out


def unpack(z):
    sd = {}
    for k in z:
        if k.endswith("|q"):
            q = z[k]; sd[k[:-2]] = torch.from_numpy((q.reshape(len(q), -1).astype(np.float32) * z[k[:-2] + "|s"][:, None]).reshape(q.shape))
        elif not k.endswith("|s"):
            sd[k] = torch.from_numpy(np.array(z[k]))
    return sd


for s in glob.glob("/kaggle/input/**/*.shard", recursive=True):
    with tarfile.open(s) as tf:
        tf.extractall("/tmp/root")
os.chdir("/tmp/root")
for ck in sorted(glob.glob("/kaggle/input/**/ft_last.pt", recursive=True)):
    name = [p for p in ck.split("/") if p.startswith(("modesty-teacher", "ft1"))][-1].replace("modesty-teacher-", "")
    sd = torch.load(ck, map_location="cpu"); sd = sd.get("model", sd); z = pack(sd); np.savez_compressed(f"{OUT}/{name}_q8.npz", **z)
    a, b = Net(sd["head.weight"].shape[0]).eval(), Net(sd["head.weight"].shape[0]).eval()
    print(name, "load:", a.load_state_dict(sd, strict=False), b.load_state_dict(unpack(dict(np.load(f"{OUT}/{name}_q8.npz"))), strict=False), f"{os.path.getsize(f'{OUT}/{name}_q8.npz') / 1e6:.0f} MB", flush=True)
    lab = glob.glob(os.path.dirname(ck) + f"/**/soft_labels_{name}.json", recursive=True) + glob.glob(os.path.dirname(os.path.dirname(ck)) + f"/soft_labels_{name}.json")
    rows = [r for r in json.load(open(lab[0], encoding="utf-8")) if "/phone_train/" in r["path"]]; json.dump({r["path"]: {k: v for k, v in r.items() if k.startswith("soft_")} for r in rows}, open(f"{OUT}/phone_rows_{name}.json", "w"))
    rows = [r for r in rows if os.path.exists(r["path"])]; random.Random(0).shuffle(rows); rows = rows[:200]; P = []
    with torch.inference_mode():
        for r in rows:
            x = TF(Image.open(r["path"]).convert("RGB"))[None]; P.append((torch.sigmoid(a(x))[0].numpy(), torch.sigmoid(b(x))[0].numpy()))
    A, B = np.array([p[0] for p in P]), np.array([p[1] for p in P]); keys = [k for k in ("soft_t_woman", "soft_t_casual", "soft_t_reveal", "soft_t_manpart", "soft_t_nude", "soft_t_strong")]; G = np.array([[r[k] for k in keys] for r in rows], float)
    print(name, len(rows), "images | shrunk against original: mean", np.abs(A - B).mean().round(5), "max", np.abs(A - B).max().round(4), "| original on this CPU against the GPU labels: mean", np.abs(A[:, :6] - G).mean().round(5), "max", np.abs(A[:, :6] - G).max().round(4), "| shrunk against the GPU labels: mean", np.abs(B[:, :6] - G).mean().round(5), "max", np.abs(B[:, :6] - G).max().round(4), f"| {(time.time() - t0) / 60:.1f} min", flush=True)
