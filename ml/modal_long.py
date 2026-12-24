"""The long training of the phone model on Modal (paid GPU, inside the free credit of the month; the user's OK of 24 Dec 2026: up to $8).

    modal run ml/modal_long.py::sync                  # Kaggle -> volume, in the cloud (this PC's uplink is slow)
"""
import glob
import json
import os
import subprocess
import time

import modal

app = modal.App("my-eyes-long")
vol = modal.Volume.from_name("my-eyes-data")
auth = modal.Secret.from_name("kaggle-auth")
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("kaggle", "six", "pillow", "numpy")
P = "/data/packs"
DATASETS = ["f16-inputs", "f19-inputs", "f21-inputs", "ft10-inputs", "f27-inputs", "oi34-labels"]
KERNELS = ["teacher-ft10", "teacher-ft11", "teacher-ft12", "oi-fetch3", "oi-fetch4", "oi-fetch5-p0", "oi-fetch5-p1", "oi-fetch5-p2", "oi-fetch5-p3", "oi5-gate"]


def _size(d):
    return sum(os.path.getsize(f) for f in glob.glob(f"{d}/**/*", recursive=True) if os.path.isfile(f))


@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=5400, cpu=2.0, memory=4096)
def sync(datasets: str = ",".join(DATASETS), kernels: str = ",".join(KERNELS), force: bool = False):
    """Every dataset and kernel output into its own folder of the volume, six at a time. A folder with `.done` is skipped."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()

    def one(job):
        kind, name = job
        dst = f"{P}/{name.replace('-', '_')}"
        if os.path.exists(f"{dst}/.done") and not force:
            return f"{name}: here already, {_size(dst) / 1e6:.0f} MB"
        os.makedirs(dst, exist_ok=True)
        cmd = ["kaggle", "datasets", "download", "-d", f"nitayke/modesty-{name}", "-p", dst, "--unzip"] if kind == "d" else ["kaggle", "kernels", "output", f"nitayke/modesty-{name}", "-p", dst]
        for k in range(3):
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode == 0:
                break
            time.sleep(20)
        if r.returncode:
            return f"{name}: FAILED {r.stdout[-300:]}"
        open(f"{dst}/.done", "w").write("ok\n")
        return f"{name}: {_size(dst) / 1e6:.0f} MB in {len(glob.glob(dst + '/**/*', recursive=True))} files, {time.time() - t0:.0f} s"

    jobs = [("d", n) for n in datasets.split(",") if n] + [("k", n) for n in kernels.split(",") if n]
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)
    vol.commit()
    for d in sorted(glob.glob(f"{P}/*")):
        print(f"{os.path.basename(d):16s} {_size(d) / 1e6:8.0f} MB", [os.path.basename(f) for f in sorted(glob.glob(d + "/*"))][:9], flush=True)


L = "/data/long"
SHARDS = ["train_bin", "phone_synth", "zone_labels", "ft8_packs", "f16_inputs", "f19_inputs", "f21_inputs"]
TARS = ["oi_fetch", "oi_fetch2", "oi_fetch3", "oi_fetch4", "oi_fetch5_p0", "oi_fetch5_p1", "oi_fetch5_p2", "oi_fetch5_p3"]


def _one(name):
    hits = glob.glob(f"{P}/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def _load(f):
    return json.load(open(f, encoding="utf-8"))


@app.function(image=cpu_image, volumes={"/data": vol}, timeout=5400, cpu=6.0, memory=16384)
def pack(name: str = "base"):
    """The rows of f29 (ml/kaggle_f29/run.py) with the bytes of their images in a few big files: a GPU container copies ~21 GB in a minute instead of
    unpacking 400,000 files. `rows_<name>.json`: every row has img = [file, offset, length]. name = oi6: only the photos of ml/kaggle_oi_fetch6."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    os.makedirs(L, exist_ok=True)
    if name == "base":
        rows = _load(_one("soft_labels_ft10.json"))
        f16 = {r["path"] for r in _load(f"{P}/f16_inputs/pack.json")}
        for r in rows:
            if r["path"] in f16:
                r["sample_w"] = 1.0
        extra = sorted(glob.glob(f"{P}/oi34_labels/soft_labels_oi[34]_p*.json")) + [_one("soft_labels_oi5.json")]
        dirs = [(d, "*.shard", "") for d in SHARDS] + [(d, "*.tar", "/kaggle/tmp/") for d in TARS]
    else:
        rows, extra = [], sorted(glob.glob(f"{P}/oi_fetch6_p*/soft_labels_oi6_p*.json"))
        dirs = [(f"oi_fetch6_p{k}", "*.tar", "/kaggle/tmp/") for k in range(4)]
    have, base_n = {r["path"] for r in rows}, len(rows)
    for f in extra:
        for r in _load(f):
            if r["path"] not in have:
                have.add(r["path"])
                rows.append(r)
    gone = set(_load(_one("zone_labels.json"))["drop"])
    minor = set(_load(_one("ft10_extra.json"))["drop"])  # guide v6: may show a minor
    n, k = len(rows), sum(r["path"] in minor for r in rows)
    rows = [r for r in rows if r["path"] not in gone and r["path"] not in minor]
    print(f"{base_n} rows + {n - base_n} from {[os.path.basename(f) for f in extra]}; {k} that may show a minor are out; {len(rows)} left, {time.time() - t0:.0f} s", flush=True)
    if name == "base" and k < 200:
        raise SystemExit("the drop list did not match the paths")
    need = {r["path"] for r in rows}
    jobs = [(a, pre) for d, pat, pre in dirs for a in sorted(glob.glob(f"{P}/{d}/{pat}"))]

    def one(job):
        src, pre = job
        out = f"{name}_{os.path.basename(os.path.dirname(src))}_{os.path.basename(src).split('.')[0]}.bin"
        where, off, tmp = {}, 0, f"/tmp/{out}"
        with tarfile.open(src) as tf, open(tmp, "wb") as f:
            for m in tf:
                key = pre + m.name.lstrip("./")
                if m.isfile() and key in need and key not in where:
                    b = tf.extractfile(m).read()
                    f.write(b)
                    where[key] = [out, off, len(b)]
                    off += len(b)
        if off:
            subprocess.run(["cp", tmp, f"{L}/{out}"], check=True)
        os.remove(tmp)
        return where

    where = {}
    with ThreadPoolExecutor(8) as ex:
        for job, w in zip(jobs, ex.map(one, jobs)):
            for key, v in w.items():
                where.setdefault(key, v)
            print(f"{time.time() - t0:5.0f} s {os.path.basename(job[0])}: {len(w)} images", flush=True)
    out = [dict(r, img=where[r["path"]]) for r in rows if r["path"] in where]
    miss = [r["path"] for r in rows if r["path"] not in where]
    print(f"{len(out)} rows with an image, {len(miss)} without:", miss[:5], flush=True)
    json.dump(out, open(f"{L}/rows_{name}.json", "w", encoding="utf-8"))
    vol.commit()
    size = sum(os.path.getsize(f) for f in glob.glob(f"{L}/{name}_*.bin"))
    print(f"{size / 1e9:.1f} GB, {sum('/phone_train/' in r['path'] for r in out)} real phone regions, {time.time() - t0:.0f} s", flush=True)


# ---- training ----
CODE = ["train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"]
GPU, LIMIT_MIN, CORES, MEM = os.environ.get("LONG_GPU", "A100-40GB"), int(os.environ.get("LONG_MIN", "40")), float(os.environ.get("LONG_CORES", "12")), int(os.environ.get("LONG_MEM", "32"))
RATE = {"A100-40GB": 2.19, "H100": 4.29, "L40S": 1.99, "A10G": 0.99, "L4": 0.74, "T4": 0.54}  # $ an hour
TEACHERS = {"ft8": ("ft8/ft_last.pt", "1:1"), "ft10": ("teacher_ft10/ft_last.pt", "1:2"), "ft11": ("teacher_ft11/ft_last.pt", "1:2"), "ft12": ("teacher_ft12/ft12/ft_last.pt", "1:2"), "ft13": ("teacher_ft12/ft13/ft_last.pt", "1:2")}
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "timm", "transformers", "pillow", "numpy", "scipy", "scikit-learn")
    .run_commands("python -c \"from transformers import SiglipVisionConfig as C; C.from_pretrained('google/siglip-base-patch16-224'); import timm; timm.create_model('mobilenetv4_conv_small', pretrained=True)\"")
)
gpu_image = gpu_image.env(dict(LONG_GPU=GPU, LONG_CORES=str(CORES), LONG_MEM=str(MEM), LONG_MIN=str(LIMIT_MIN), OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1"))  # the container reads this file again
if modal.is_local():
    for f in CODE:
        gpu_image = gpu_image.add_local_file(f"ml/{f}", remote_path=f"/app/{f}")


@app.function(image=gpu_image, gpu=GPU, volumes={"/data": vol}, timeout=60 * LIMIT_MIN, cpu=CORES, memory=1024 * MEM, max_containers=1)
def train(runs: str, packs: str = "base"):
    """runs = JSON list of {"name": ..., option of ml/train_long.py: value}, one after the other in this container; "teachers": "ft8,ft10". Results: /data/runs/<name>."""
    import sys
    import threading
    t0 = time.time()
    assert sum(1.1 * float(r.get("minutes", 0)) + 2 for r in json.loads(runs)) < LIMIT_MIN, "LONG_MIN is too short for these runs"
    rate = RATE[GPU.split(":")[0]] * int(GPU.partition(":")[2] or 1) + 0.0473 * CORES + 0.008 * MEM
    os.makedirs("/tmp/packs", exist_ok=True)
    files = [f for p in packs.split(",") for f in sorted(glob.glob(f"{L}/{p}_*.bin"))]
    subprocess.run("xargs -P 12 -I{} cp {} /tmp/packs/", shell=True, input="\n".join(files), text=True, check=True)
    print(f"[{time.time() - t0:.0f} s] {len(files)} files, {sum(os.path.getsize(f) for f in glob.glob('/tmp/packs/*')) / 1e9:.1f} GB here; cpus {os.cpu_count()}, {subprocess.run('nvidia-smi -L; df -h /tmp /dev/shm | cat', shell=True, stdout=subprocess.PIPE, text=True).stdout}", flush=True)
    stop = threading.Event()

    def keep():  # checkpoints and logs can be fetched while it trains
        while not stop.wait(60):
            vol.commit()
    threading.Thread(target=keep, daemon=True).start()
    json.dump([os.path.basename(p) for p in _load(_one("ft8_extra.json")).get("boost", {})], open("/tmp/boost_ids.json", "w"))
    for run in json.loads(runs):
        run = dict(run)
        name, names = run.pop("name"), run.pop("teachers", "ft8,ft10,ft11,ft12,ft13").split(",")
        out = f"/data/runs/{name}"
        os.makedirs(out, exist_ok=True)
        if run.get("resume") and os.path.exists(f"{out}/last_ema.pt"):  # this container replaces one that was taken away
            print(f"{name}: finished before", flush=True)
            continue
        init = run.pop("init", "f29f_last_ema.pt")
        init = init if init == "imagenet" or init.startswith("/") else _one(init)
        cmd = [sys.executable, "/app/train_long.py", "--rows", ",".join(f"{L}/rows_{p}.json" for p in packs.split(",")), "--packs", "/tmp/packs", "--out", out, "--init", init,
               "--teacher", ",".join(f"{P}/{TEACHERS[n][0]}" for n in names), "--teacher-w", ",".join(TEACHERS[n][1] for n in names), "--fonts", f"{P}/f27_inputs", "--boost-ids", "/tmp/boost_ids.json", "--tmp", "/tmp"]
        for k, v in dict(dict(workers=max(2, int(2 * CORES) - 3)), **run).items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        print(f"[{(time.time() - t0) / 60:.1f} min] run {name}:", " ".join(cmd[1:]), flush=True)
        with open(f"{out}/run.log", "a" if run.get("resume") else "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, env=dict(os.environ, OUTPUTS="zones", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", PYTHONHASHSEED="0"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                if "Loading weights" in line:
                    continue
                f.write(line)
                f.flush()
                print(f"{name} | {line}", end="", flush=True)
            p.wait()
        print(f"[{(time.time() - t0) / 60:.1f} min] {name}: exit {p.returncode}; about ${(time.time() - t0) / 3600 * rate:.2f} so far", flush=True)
        vol.commit()
    stop.set()


@app.function(image=gpu_image, volumes={"/data": vol}, timeout=1200, cpu=4.0, memory=16384)
def check():
    """A few steps on the CPU with the real rows and two of the big files: finds bugs for a cent."""
    import sys
    os.makedirs("/tmp/packs", exist_ok=True)
    rows = _load(f"{L}/rows_base.json")
    keep = {r["img"][0] for r in rows if "/phone_train/" in r["path"]} | {rows[0]["img"][0], [r for r in rows if "/kaggle/" in r["path"]][0]["img"][0]}
    rows = [r for r in rows if r["img"][0] in keep]
    for r in [r for r in rows if "/phone_train/" not in r["path"]][:60]:  # as if they came from public app screens
        r["path"] = "/x/app_screens/" + os.path.basename(r["path"])
    json.dump([r["path"] for r in rows[100:140]], open("/tmp/drop.json", "w"))
    print(len(rows), "rows in", sorted(keep), flush=True)
    json.dump(rows, open("/tmp/rows.json", "w"))
    for f in keep:
        subprocess.run(["cp", f"{L}/{f}", "/tmp/packs/"], check=True)
    json.dump([], open("/tmp/boost_ids.json", "w"))
    cmd = [sys.executable, "/app/train_long.py", "--rows", "/tmp/rows.json", "--packs", "/tmp/packs", "--out", "/tmp/out", "--init", _one("f29f_last_ema.pt"), "--teacher", f"{P}/{TEACHERS['ft8'][0]},{P}/{TEACHERS['ft11'][0]}",
           "--teacher-w", "1:1,1:2", "--fonts", f"{P}/f27_inputs", "--boost-ids", "/tmp/boost_ids.json", "--steps", "6", "--bs", "8", "--fresh-bs", "8", "--buffer", "56", "--reuse", "1.5", "--prio", "0.6", "--workers", "3",
           "--warm", "2", "--saves", "2", "--log-every", "2", "--held", "1", "--held-public", "40", "--mix", "0.3", "--center", "1", "--same-jitter", "1", "--feat-end", "0.2", "--tmp", "/tmp", "--same-view", "1",
           "--phone-min", "150", "--strata", "0.35,0.2", "--soft-pos", "1,1,1,1,3,3", "--patch", "5", "--patch-from", "0,1", "--out-weight", "1,0.7,1,0.3,1.5,2", "--resume", "1", "--drop", "/tmp/drop.json", "--app-share", "0.1", "--phone-share", "0.2"]
    env = dict(os.environ, OUTPUTS="zones", LETTERBOX="stretch", CANVAS_SHAPE="1.25", PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")
    print("exit", subprocess.run(cmd, env=dict(env, LONG_STOP="1")).returncode, "(3 = the test took the machine away after the first save)", flush=True)
    print("exit", subprocess.run(cmd, env=env).returncode, sorted(os.listdir("/tmp/out")), flush=True)
    two = [c.replace("/tmp/out", "/tmp/two") for c in cmd]  # one curve over two sessions: pause, then go on in another folder from the state of the first
    two[two.index("--steps") + 1] = "24"
    print("exit", subprocess.run(two + ["--pause", "0.01"], env=env).returncode, sorted(os.listdir("/tmp/two")), flush=True)
    only = cmd + ["--exam-only", "/tmp/two/ema_20.pt,/tmp/out/last_ema.pt", "--exam-sets", "public", "--exam-cut", "24", "--exam-on-train", "1"]
    print("exit", subprocess.run([c.replace("/tmp/out", "/tmp/only") if c == "/tmp/out" else c for c in only], env=env).returncode, "exam only", flush=True)
    three = [c.replace("/tmp/two", "/tmp/three") for c in two]
    print("exit", subprocess.run(three + ["--state", "/tmp/two/state.pt"], env=env).returncode, sorted(os.listdir("/tmp/three")), flush=True)


@app.function(image=gpu_image, volumes={"/data": vol}, timeout=1200, cpu=4.0, memory=16384)
def shapes(run: str = "f30a", n: int = 420):
    """Distance of a finished run from two teachers by the shape of the photo, with the pictures and the code of the training machine; a few photos and all answers are kept for the PC."""
    import sys
    import random
    os.environ.update(OUTPUTS="zones", LOOK_FONTS=f"{P}/f27_inputs")
    sys.path.insert(0, "/app")
    import numpy as np
    import torch
    import PIL
    import train_long as tl
    import train_student as ts
    print("LETTERBOX", ts.LETTERBOX, "size", ts.SIZE, "torch", torch.__version__, "pillow", PIL.__version__, flush=True)
    torch.set_num_threads(4)
    rows = [r for r in _load(f"{L}/rows_base.json") if r["img"][0] == "base_oi_fetch_oi_000.bin"]
    random.Random(4).shuffle(rows)
    data = tl.Views(rows, L, 0.0, 0.0, 0, same=True)
    ims = [data.open(i) for i in range(1500)]
    wide = [i for i, im in enumerate(ims) if im.width / im.height >= 1.4][:n // 3]
    rest = [i for i, im in enumerate(ims) if im.width / im.height < 1.4][:n - len(wide)]
    idx = wide + rest
    views = [data[i] for i in idx]
    nets = {k: ts.load_net(f).eval() for k, f in (("f29f", _one("f29f_last_ema.pt")), (run, f"/data/runs/{run}/last_ema.pt"))}
    teach = [ts.load_teacher(f"{P}/{TEACHERS[k][0]}").eval() for k in ("ft8", "ft11")]
    out, sig = {}, lambda z: 1 / (1 + np.exp(-z))
    with torch.inference_mode():
        for name, x, xt in (("clean", torch.stack([ts.to_u8(ts.letterbox(ims[i])) for i in idx]), torch.stack([ts.to_u8(ims[i].resize((224, 224), 3)) for i in idx])),
                            ("views", torch.stack([v[0] for v in views]), torch.stack([v[3] for v in views]))):
            t = np.mean([torch.cat([m.head(m.enc(pixel_values=(xt[i:i + 16].float() / 255 - .5) / .5).pooler_output)[:, :6].clamp(-7.6, 7.6) for i in range(0, len(xt), 16)]).numpy() for m in teach], 0)
            out[f"{name}_t"] = t
            for k, m in nets.items():
                out[f"{name}_{k}"] = torch.cat([m(x[i:i + 32].float() / 255, logits=True)[:, :6] for i in range(0, len(x), 32)]).numpy()
            wh = np.array([ims[i].size for i in idx], float) if name == "clean" else np.array([v[4].tolist() for v in views], float)
            out[f"{name}_ar"] = ar = wh[:, 0] / wh[:, 1]
            lit = (x.amax(1) > 12)
            box = np.array([[int(v.any(0).nonzero().max()) + 1, int(v.any(1).nonzero().max()) + 1] for v in lit])
            p = np.clip(sig(t), 1e-4, 1 - 1e-4)
            for a, b in ((0, .8), (.8, 1.25), (1.25, 1.4), (1.4, 1.6), (1.6, 1.9), (1.9, 99)):
                m = (ar >= a) & (ar < b)
                if m.sum() > 4:
                    kl = {k: 1000 * (p * np.log(p / np.clip(sig(out[f"{name}_{k}"]), 1e-4, 1 - 1e-4)) + (1 - p) * np.log((1 - p) / np.clip(1 - sig(out[f"{name}_{k}"]), 1e-4, 1)))[m].mean() for k in nets}
                    print(f"{name} w/h {a:4.2f}-{b:5.2f} n {m.sum():3d} KL", {k: round(float(v), 1) for k, v in kl.items()}, "p(woman): teachers", round(float(p[m, 0].mean()), 3), {k: round(float(sig(out[f"{name}_{k}"])[m, 0].mean()), 3) for k in nets},
                          "| photo on the canvas, median", np.median(box[m], 0).tolist(), flush=True)
    buf, keep = [], idx[:60] + rest[:40]
    for i in keep:
        f, off, k = data.loc[i]
        buf.append(open(os.path.join(L, data.files[f]), "rb").read()[off:off + k] if False else np.memmap(os.path.join(L, data.files[f]), np.uint8, "r")[off:off + k].tobytes())
    at = [idx.index(i) for i in keep]
    np.savez("/data/runs/shape_probe.npz", jpg=np.array(buf, dtype=object), **{k: v[at] for k, v in out.items() if k.startswith("clean")})
    vol.commit()


# ---- removing images from the big Kaggle dataset ----
@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=5400, cpu=4.0, memory=8192, ephemeral_disk=524288)
def clean(paths: str, push: bool = False):
    """Finds the images of the JSON list `paths` (repo paths) in every pack of the volume. push: `modesty-train-bin` is written again without them and replaces all its versions on Kaggle."""
    import shutil
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    want = set(json.loads(paths))
    t0 = time.time()

    def look(f):
        try:
            with tarfile.open(f) as tf:
                return f, [m.name for m in tf if m.name in want or m.name.lstrip("./") in want]
        except tarfile.TarError as e:
            return f, repr(e)
    files = sorted(f for f in glob.glob(f"{P}/**/*", recursive=True) if f.endswith((".shard", ".tar")))
    with ThreadPoolExecutor(8) as ex:
        found = dict(ex.map(look, files))
    print(f"{time.time() - t0:.0f} s, {len(files)} archives; with images of the list:", {f: v for f, v in found.items() if v}, flush=True)
    for f in glob.glob(f"{P}/**/*.json", recursive=True):
        text = open(f, encoding="utf-8").read()
        hits = [w for w in want if json.dumps(w)[1:-1] in text or w in text]
        if hits:
            print(f"{f}: named {len(hits)} times", flush=True)
    base = f"{P}/train_bin"
    print({os.path.basename(f): os.path.getsize(f) for f in sorted(glob.glob(base + "/*"))}, flush=True)
    if not push:
        return
    tmp = "/tmp/modesty-train-bin"
    os.makedirs(tmp, exist_ok=True)
    gone = 0
    for f in sorted(glob.glob(base + "/*")):
        out = f"{tmp}/{os.path.basename(f)}"
        if isinstance(found.get(f), list) and found[f]:
            with tarfile.open(f) as a, tarfile.open(out, "w") as b:
                for m in a:
                    if m.name in want or m.name.lstrip("./") in want:
                        gone += 1
                        continue
                    b.addfile(m, a.extractfile(m) if m.isfile() else None)
        else:
            shutil.copyfile(f, out)
    for f in (f"{tmp}/test_public.json", f"{tmp}/soft_labels.json"):
        rows = _load(f)
        left = [r for r in rows if r["path"] not in want]
        json.dump(left, open(f, "w"))
        print(f"{time.time() - t0:.0f} s: {gone} images out; {os.path.basename(f)} {len(rows)} -> {len(left)}", flush=True)
    for f in sorted(glob.glob(f"{L}/rows_*.json")):  # the training packs: the picture's bytes are overwritten
        rows = _load(f)
        bad = [r for r in rows if any(r["path"].endswith(w) for w in want)]
        for r in bad:
            name, off, n = r["img"]
            with open(f"{L}/{name}", "r+b") as h:
                h.seek(off)
                h.write(bytes(n))
        if bad:
            json.dump([r for r in rows if r not in bad], open(f, "w"))
        print(f"{os.path.basename(f)}: {len(bad)} rows out", flush=True)
    vol.commit()
    json.dump({"id": "nitayke/modesty-train-bin", "title": "modesty-train-bin", "licenses": [{"name": "other"}]}, open(f"{tmp}/dataset-metadata.json", "w"))
    r = subprocess.run(["kaggle", "datasets", "version", "-p", "modesty-train-bin", "-m", "39 test images removed", "-d"], cwd="/tmp", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.returncode, r.stdout[-1500:], flush=True)
    if r.returncode == 0:
        for f in sorted(glob.glob(tmp + "/*")):
            if not f.endswith("dataset-metadata.json"):
                shutil.copyfile(f, f"{base}/{os.path.basename(f)}")
        vol.commit()
        print("the volume's copy is clean too", {os.path.basename(f): os.path.getsize(f) for f in sorted(glob.glob(base + "/*"))}, flush=True)
