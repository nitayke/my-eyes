"""Score the locked test with a teacher checkpoint without freezing this PC: low priority, few threads, ~0.6 GB, saved every 100 images
(run again to continue), waits when free memory is under 0.35 GB. The images never leave the PC. ~35 min for all 5,849 with 4 threads.

    ml/.venv/Scripts/python ml/score_teacher.py ft10 ml/out/ft10_kaggle/ft_last.pt [THREADS]   -> ml/out/locked_v6_scores_ft10.json
    ml/.venv/Scripts/python ml/score_teacher.py soup1 a.pt+b.pt+c.pt [THREADS]                   -> one network with their averaged weights
    ml/.venv/Scripts/python ml/score_teacher.py soup2p25 "ft11*3+ft13*3+lp2_raw*2" [THREADS]     -> the same with names and weights (ml/merge_teachers.py); "lp2" alone = a public network with its linear layer
    ml/.venv/Scripts/python ml/score_teacher.py --check ml/out/ft8/ft_last.pt [THREADS]        -> same loader on 12 images against the ft8 cache

The rows that decide (phone + phone4 dev, then phone4 test) come first. Set HF_HUB_OFFLINE=1. The rows are those of the newest locked version whose files are all here (v7); the caches keep their v6 names,
because every reader looks a score up by the image's sha1. The input size (224, 320 ...) comes from the checkpoint's own table of positions; SigLIP and SigLIP 2 base are the same network."""
import ctypes, glob, json, os, re, sys, time
name, ckpt, th = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.environ["OMP_NUM_THREADS"] = str(th); sys.path.insert(0, "ml")
import torch, torchvision.transforms as T
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel
torch.set_num_threads(th); k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = ctypes.c_void_p; k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)
class MS(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("tp", "ap", "tf", "af", "tv", "av", "ax")]
def free_gb():
    m = MS(); m.n = ctypes.sizeof(m); k32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap / 2**30
class Net(torch.nn.Module):
    def __init__(s, n, size):
        super().__init__(); s.enc = SiglipVisionModel(SiglipVisionConfig.from_pretrained("google/siglip-base-patch16-224", image_size=size)); s.head = torch.nn.Linear(s.enc.config.hidden_size, n)
    def forward(s, x):
        v = s.enc(pixel_values=x).pooler_output
        return s.head(v if unit is None else v / v.norm(dim=-1, keepdim=True) * unit)  # unit: ml/probe_teacher.py
def weights(p):
    v = torch.load(p, map_location="cpu", mmap=True); return v.get("model", v)
if not ckpt.endswith(".pt"):
    import merge_teachers as mt
    sd = mt.mean(ckpt, lambda n: mt.load(mt.WHERE[n]) if n in mt.WHERE else mt.public(n, mt.HEADS))
else: sd = weights(ckpt.split("+")[0])
if "+" in ckpt and ckpt.endswith(".pt"):  # a.pt+b.pt: one network with the average of their weights (only for networks fine-tuned from the same start)
    sd = {k: v.float().clone() if v.is_floating_point() else v for k, v in sd.items()}; n = len(ckpt.split("+"))
    for p in ckpt.split("+")[1:]:
        for k, v in weights(p).items():
            if v.is_floating_point(): sd[k] += v
    sd = {k: v / n if v.is_floating_point() else v for k, v in sd.items()}
sd = dict(sd); unit = sd.pop("unit", None)
size = 16 * round(next(v for k, v in sd.items() if k.endswith("position_embedding.weight")).shape[0] ** .5)
with torch.device("meta"): net = Net(sd["head.weight"].shape[0], size)
miss = net.load_state_dict(sd, strict=False, assign=True); assert not miss.unexpected_keys, miss.unexpected_keys[:3]
for k in miss.missing_keys: assert k.endswith("position_ids"), k
for m in net.modules():  # position_ids is a buffer that is not in the file
    if hasattr(m, "position_ids") and m.position_ids is not None and m.position_ids.is_meta: m.position_ids = torch.arange(m.num_positions).expand((1, -1))
net.float().eval(); tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
def score(p):
    with torch.inference_mode(): return [round(float(v), 4) for v in torch.sigmoid(net(tf(Image.open(p).convert("RGB"))[None]))[0][:6].numpy().round(3)]
version = max(int(re.search(r"_v(\d+)\.jsonl", f)[1]) for f in glob.glob("ml/locked_test_v*.jsonl"))
rows = [json.loads(l) for l in open(f"ml/locked_test_v{version}.jsonl", encoding="utf-8")]; CHK = sorted(rows, key=lambda r: (r["set"] != "phone4", r["part"] != "dev"))[::490]
rows.sort(key=lambda r: ({"phone4": 0, "phone": 0}.get(r["set"], 1), r["part"] != "dev"))  # the decision rows first: phone + phone4 dev, phone4 test, then the rest
if name == "--check":
    ref = json.load(open("ml/out/locked_v5_scores_ft8.json")); t = time.time(); d = [max(abs(a - b) for a, b in zip(score(r["path"]), ref[r["sha1"]])) for r in CHK]
    print(f"input {size} | max difference from the cached ft8 scores on {len(d)} images: {max(d):.4f} | {(time.time() - t) / len(d):.2f} s per image | free RAM {free_gb():.2f} GB"); sys.exit()
only = os.environ.get("ROWS", "")  # ROWS=dev: the dev part only; ROWS=phone-dev: its phone regions, enough for level 2 (8 minutes for a teacher with 224 input)
rows = [r for r in rows if not only or r["part"] == "dev" and ("phone" not in only or r["set"].startswith("phone"))]
cache = f"ml/out/locked_v6_scores_{name}.json"
if os.environ.get("LIST"):  # LIST=a.json: any pictures ([{"path"}]) instead of the locked test -> a_NAME.json beside it, by path
    rows, cache = [dict(r, sha1=r["path"]) for r in json.load(open(os.environ["LIST"], encoding="utf-8"))], os.environ["LIST"].replace(".json", f"_{name}.json")
have = json.load(open(cache)) if os.path.exists(cache) else {}; todo = [r for r in rows if r["sha1"] not in have]; t = time.time()
def save(): json.dump(have, open(cache + ".tmp", "w")); os.replace(cache + ".tmp", cache)
for k, r in enumerate(todo, 1):
    have[r["sha1"]] = score(r["path"])
    if k % 100 == 0:
        save(); w = 0
        while free_gb() < 0.35 and w < 40: time.sleep(15); w += 1
    if k % 500 == 0: print(f"{k} of {len(todo)} | {k / (time.time() - t):.1f} per s | free RAM {free_gb():.2f} GB", flush=True)
save(); print(f"done: {len(have)} scores, {(time.time() - t) / 60:.0f} min", flush=True)
