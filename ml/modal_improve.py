"""A training of ml/improve/specs on Modal (the free credit of the month): the same job file as on VAST, the packs come from Kaggle straight to Modal's volume, nothing passes through this PC.

    modal run --detach ml/modal_improve.py::fetch --spec ml/improve/specs/f38.json        # CPU, cents: every kernel and dataset of the spec into /data/k (skips what is there)
    modal deploy ml/modal_improve.py                                                     # first: `go` and `later` start the deployed functions. `run --detach` was cancelled 80 s after the client closed (1 Jan 2027). Not while a training runs
    modal run ml/modal_improve.py::later --spec ml/improve/specs/f38.json --name f38a --wait-for f38-lists   # waits for a Kaggle dataset, then fetches and trains
    modal run ml/modal_improve.py::go --spec ml/improve/specs/f38.json --name f38a --seed 0 --hours 4
The job ends by itself (--hours over all its restarts, not for each), goes on from its last save when Modal moves it, and leaves its weights on the volume (/data/runs/<name>) and as the private Kaggle dataset `modesty-<name>-out`, so the PC may be closed. To stop: modal app stop my-eyes-improve
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import modal

app = modal.App("my-eyes-improve")
vol = modal.Volume.from_name("my-eyes-data")
auth = modal.Secret.from_name("kaggle-auth")
K, GPU, CORES, MEM = "/data/k", "L40S", 12.0, 40
RATE = 1.99 + 0.0473 * CORES + 0.008 * MEM  # $ an hour (ml/CLAUDE.md, Modal)
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("kaggle", "six")
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "timm==1.0.30", "transformers==5.20.2", "pillow", "numpy", "scipy", "scikit-learn", "sentencepiece", "protobuf", "kaggle", "six")
    .run_commands("python -c \"from transformers import SiglipVisionConfig as C; [C.from_pretrained(n) for n in ('google/siglip-base-patch16-224', 'google/siglip2-base-patch16-224', 'google/siglip2-base-patch16-384')]\"")
)


@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=5400, cpu=2.0, memory=4096, ephemeral_disk=524288)
def pull(kernels: list, datasets: list, again: list):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()

    def one(job):
        kind, name = job
        dst = f"{K}/{name}"
        if os.path.exists(f"{dst}/.done") and name not in again:
            return f"{name}: here already"
        tmp = f"/tmp/{name}"
        cmd = ["kaggle", "datasets", "download", "-d", f"nitayke/modesty-{name}", "-p", tmp, "--unzip"] if kind == "d" else ["kaggle", "kernels", "output", f"nitayke/modesty-{name}", "-p", tmp]
        for _ in range(3):
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode == 0:
                break
            time.sleep(20)
        if r.returncode:
            return f"{name}: FAILED {r.stdout[-300:]}"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(tmp, dst)
        open(f"{dst}/.done", "w").write("ok\n")
        n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(dst) for f in fs)
        shutil.rmtree(tmp)
        return f"{name}: {n / 1e9:.2f} GB, {time.time() - t0:.0f} s"

    bad = 0
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(one, [("k", n) for n in kernels] + [("d", n) for n in datasets]):
            print(line, flush=True)
            bad += "FAILED" in line
    vol.commit()
    if bad:
        raise RuntimeError(f"{bad} sources are missing")


@app.function(image=gpu_image, gpu=GPU, volumes={"/data": vol}, secrets=[auth], timeout=6 * 3600, cpu=CORES, memory=1024 * MEM, max_containers=1, ephemeral_disk=524288)
def train(job: str, name: str, sources: list, hours: float):
    t0, out, keep = time.time(), f"/root/out/{name}", f"/data/runs/{name}"
    os.makedirs(keep, exist_ok=True)
    os.makedirs("/kaggle/input", exist_ok=True)
    spent = json.load(open(f"{keep}/spent.json")) if os.path.exists(f"{keep}/spent.json") else 0
    if os.path.exists(f"{keep}/FINISHED") or spent > hours * 3600:
        print("finished before, or its time is over:", round(spent), "s", flush=True)
        return
    for f in glob.glob("/kaggle/input/*"):  # a second training in the same container finds the links of the first
        os.unlink(f)
    for s in sources:  # only the sources of this spec: the template looks for file names everywhere below /kaggle/input
        os.symlink(f"{K}/{s}", f"/kaggle/input/{s}")
    if os.path.isdir(f"{keep}/out"):
        shutil.copytree(f"{keep}/out", out)
        print("going on from", sorted(os.listdir(out)), flush=True)
    os.makedirs("/root/out", exist_ok=True)
    open("/tmp/job.py", "w").write(job)
    log = open(f"{keep}/run.log", "a", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "/tmp/job.py"], env=dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", GUIDE="v9", HF_HUB_OFFLINE="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def save():
        log.flush()
        if os.path.isdir(out):
            os.makedirs(f"{keep}/out", exist_ok=True)
            for f in os.listdir(out):
                a, b = f"{out}/{f}", f"{keep}/out/{f}"
                if os.path.isfile(a) and (not os.path.exists(b) or os.path.getmtime(a) > os.path.getmtime(b)) and time.time() - os.path.getmtime(a) > 5:
                    shutil.copyfile(a, b + ".part")
                    os.replace(b + ".part", b)
        json.dump(spent + time.time() - t0, open(f"{keep}/spent.json", "w"))
        vol.commit()

    def watch():
        while p.poll() is None:
            time.sleep(60)
            try:
                save()
            except Exception as e:  # noqa: BLE001
                print("save:", repr(e)[:200], flush=True)
            if spent + time.time() - t0 > hours * 3600:
                print("THE TIME IS OVER", flush=True)
                p.kill()
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    for line in p.stdout:
        log.write(line)
        print(line, end="", flush=True)
    code = p.wait()
    time.sleep(6)
    save()
    dollars = (spent + time.time() - t0) / 3600 * RATE
    print(f"exit {code}; {(spent + time.time() - t0) / 3600:.2f} h, about ${dollars:.2f}", flush=True)
    d = "/tmp/up"
    os.makedirs(d)
    for f in glob.glob(f"{keep}/out/*"):
        if os.path.basename(f) != "state.pt" and os.path.getsize(f) < 2e8:
            shutil.copy(f, d)
    log.close()
    shutil.copy(f"{keep}/run.log", d)
    slug = f"modesty-{name}-out"
    json.dump(dict(title=slug, id=f"nitayke/{slug}", licenses=[dict(name="other")]), open(f"{d}/dataset-metadata.json", "w"))
    r = subprocess.run(["kaggle", "datasets", "create", "-p", "."], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-300:], flush=True)
    if code == 0:
        open(f"{keep}/FINISHED", "w").write("ok\n")
    vol.commit()


def read(spec):
    sys.path.insert(0, "ml/improve")
    import train as improve
    return improve, improve.spec(spec)


@app.local_entrypoint()
def fetch(spec: str, again: str = ""):
    _, s = read(spec)
    pull.remote(s["kernels"], s["datasets"], [v for v in again.split(",") if v])


@app.local_entrypoint()
def go(spec: str, name: str, seed: int = 0, hours: float = 4.0, steps: int = 0):
    improve, s = read(spec)
    if s["files"]:
        sys.exit("files of this PC do not go to Modal: put them into a dataset of the spec")
    s["run"]["workers"] = int(2 * CORES) - 3
    if steps:
        s["run"]["steps"] = steps
    f = improve.one_job(s, name, seed, copy=True)
    print(f"{name}: at most {hours} h = ${hours * RATE:.2f}")
    c = modal.Function.from_name("my-eyes-improve", "train").spawn(open(f, encoding="utf-8").read(), name, s["kernels"] + s["datasets"], hours)
    print("call", c.object_id)


@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=12 * 3600, cpu=0.125, memory=256)
def pilot(job: str, name: str, kernels: list, datasets: list, hours: float, wait_for: str):
    """Waits until the dataset `wait_for` is on Kaggle (made last, when all the packs are ready), brings what is missing and trains. So the PC may be closed before the packs are ready."""
    t0 = time.time()
    while time.time() - t0 < 6 * 3600:
        r = subprocess.run(["kaggle", "datasets", "status", f"nitayke/modesty-{wait_for}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if "ready" in r.stdout.lower():
            break
        time.sleep(120)
    else:
        print("the lists never came", flush=True)
        return
    print(f"{wait_for} is there after {(time.time() - t0) / 60:.0f} min", flush=True)
    pull.remote(kernels, datasets, [])
    train.remote(job, name, kernels + datasets, hours)



CAP = 20.0  # $ for all the jobs of the queue together (user, 1 Jan 2027); what f38a cost before is not in it


@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=3600, cpu=0.25, memory=512)
def one_of_queue(j: dict):
    pull.remote(j["kernels"], j["datasets"], j.get("again", []))
    c = train.spawn(j["job"], j["name"], j["kernels"] + j["datasets"], j["hours"])
    vol.reload()
    json.dump(dict(call=c.object_id), open(f"/data/queue/{j['name']}.call", "w"))
    vol.commit()


@app.function(image=cpu_image, volumes={"/data": vol}, secrets=[auth], timeout=600, cpu=0.125, memory=256, max_containers=1, schedule=modal.Period(minutes=15))
def tick():
    """Every 15 minutes while the app is deployed: new jobs (and stops) in the private Kaggle dataset `modesty-modal-jobs`, so that a training can be started without the PC (ml/modal_queue.py writes it).
    job_<name>.json starts a training once; stop_<name> cancels it. The sum of what ran and of what running jobs may still use stays under CAP."""
    os.makedirs("/data/queue", exist_ok=True)
    d = "/tmp/jobs"
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run(["kaggle", "datasets", "download", "-d", "nitayke/modesty-modal-jobs", "-p", d, "--unzip"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        print("no jobs:", r.stdout[-200:], flush=True)
        return
    used = 0.0
    for f in glob.glob("/data/queue/*.json"):
        q = json.load(open(f))
        s = f"/data/runs/{q['name']}/spent.json"
        over = os.path.exists(f"/data/runs/{q['name']}/FINISHED") or os.path.exists(f"/data/queue/{q['name']}.stopped")
        used += (json.load(open(s)) / 3600 if over and os.path.exists(s) else 0.0 if over else q["hours"] + .1) * RATE + .1
    for f in sorted(glob.glob(f"{d}/**/stop_*", recursive=True)):
        n = os.path.basename(f)[5:].split(".")[0]
        if os.path.exists(f"/data/queue/{n}.call") and not os.path.exists(f"/data/queue/{n}.stopped"):
            modal.FunctionCall.from_id(json.load(open(f"/data/queue/{n}.call"))["call"]).cancel(terminate_containers=True)
            open(f"/data/queue/{n}.stopped", "w").write("ok")
            print("stopped", n, flush=True)
    for f in sorted(glob.glob(f"{d}/**/job_*.json", recursive=True)):
        j = json.load(open(f))
        if not j["name"].isalnum() or os.path.exists(f"/data/queue/{j['name']}.json"):
            continue
        cost = (j["hours"] + .1) * RATE + .1
        if used + cost > CAP:
            print(f"{j['name']}: refused, ${used:.2f} used and ${cost:.2f} asked", flush=True)
            continue
        used += cost
        json.dump(dict(name=j["name"], hours=j["hours"]), open(f"/data/queue/{j['name']}.json", "w"))
        vol.commit()
        one_of_queue.spawn(j)
        print(f"{j['name']}: started, at most ${cost:.2f}", flush=True)
    print(f"reserved or used: ${used:.2f} of {CAP}", flush=True)
    vol.commit()


@app.local_entrypoint()
def later(spec: str, name: str, wait_for: str, seed: int = 0, hours: float = 4.0):
    improve, s = read(spec)
    if s["files"]:
        sys.exit("files of this PC do not go to Modal: put them into a dataset of the spec")
    s["run"]["workers"] = int(2 * CORES) - 3
    f = improve.one_job(s, name, seed, copy=True)
    print(f"{name}: at most {hours} h = ${hours * RATE:.2f}")
    c = modal.Function.from_name("my-eyes-improve", "pilot").spawn(open(f, encoding="utf-8").read(), name, s["kernels"], s["datasets"], hours, wait_for)
    print("call", c.object_id)
