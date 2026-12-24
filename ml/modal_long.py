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
gpu_image = gpu_image.env(dict(LONG_GPU=GPU, LONG_CORES=str(CORES), LONG_MEM=str(MEM), OUTPUTS="zones", HF_HUB_OFFLINE="1"))  # the container reads this file again
if modal.is_local():
    for f in CODE:
        gpu_image = gpu_image.add_local_file(f"ml/{f}", remote_path=f"/app/{f}")


@app.function(image=gpu_image, gpu=GPU, volumes={"/data": vol}, timeout=60 * LIMIT_MIN, cpu=CORES, memory=1024 * MEM, max_containers=1)
def train(runs: str, packs: str = "base"):
    """runs = JSON list of {"name": ..., option of ml/train_long.py: value}, one after the other in this container; "teachers": "ft8,ft10". Results: /data/runs/<name>."""
    import sys
    import threading
    t0 = time.time()
    rate = RATE[GPU] + 0.0473 * CORES + 0.008 * MEM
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
        init = run.pop("init", "f29f_last_ema.pt")
        init = init if init == "imagenet" or init.startswith("/") else _one(init)
        cmd = [sys.executable, "/app/train_long.py", "--rows", ",".join(f"{L}/rows_{p}.json" for p in packs.split(",")), "--packs", "/tmp/packs", "--out", out, "--init", init,
               "--teacher", ",".join(f"{P}/{TEACHERS[n][0]}" for n in names), "--teacher-w", ",".join(TEACHERS[n][1] for n in names), "--fonts", f"{P}/f27_inputs", "--boost-ids", "/tmp/boost_ids.json", "--tmp", "/tmp"]
        for k, v in dict(dict(workers=max(2, int(2 * CORES) - 3)), **run).items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        print(f"[{(time.time() - t0) / 60:.1f} min] run {name}:", " ".join(cmd[1:]), flush=True)
        with open(f"{out}/run.log", "w", encoding="utf-8") as f:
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
    print(len(rows), "rows in", sorted(keep), flush=True)
    json.dump(rows, open("/tmp/rows.json", "w"))
    for f in keep:
        subprocess.run(["cp", f"{L}/{f}", "/tmp/packs/"], check=True)
    json.dump([], open("/tmp/boost_ids.json", "w"))
    cmd = [sys.executable, "/app/train_long.py", "--rows", "/tmp/rows.json", "--packs", "/tmp/packs", "--out", "/tmp/out", "--init", _one("f29f_last_ema.pt"), "--teacher", f"{P}/{TEACHERS['ft8'][0]},{P}/{TEACHERS['ft11'][0]}",
           "--teacher-w", "1:1,1:2", "--fonts", f"{P}/f27_inputs", "--boost-ids", "/tmp/boost_ids.json", "--steps", "6", "--bs", "8", "--fresh-bs", "8", "--buffer", "56", "--reuse", "1.5", "--prio", "0.6", "--workers", "3",
           "--warm", "2", "--saves", "2", "--log-every", "2", "--held", "1", "--held-public", "40", "--mix", "0.3", "--center", "1", "--same-jitter", "1", "--feat-end", "0.2", "--tmp", "/tmp"]
    subprocess.run(cmd, env=dict(os.environ, OUTPUTS="zones", PYTHONUNBUFFERED="1"))
