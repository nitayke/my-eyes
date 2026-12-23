"""Probe of Kaggle's free TPU machine (24 Dec 2026; 20 h a week, separate from the GPU hours, never used until now): versions, CPUs, RAM, how fast the
image workers run, and how fast the phone model trains next to SigLIP-size teachers. Random weights and random images only: nothing of ours is here."""
import multiprocessing as mp
import os
import subprocess
import sys
import time

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def sh(c, t=600):
    p = subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=t)
    return p.stdout.strip()


BENCH = '''
import os, sys, time
import torch, torch.nn.functional as F
import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp


def run(index):
    import timm
    dev = xm.xla_device()
    me = xr.global_ordinal()
    say = lambda *a: print(*a, flush=True) if me == 0 else None
    say("devices", xr.world_size(), "| local", xr.addressable_device_count(), "|", xm.xla_real_devices([dev]), "| torch", torch.__version__, "xla", torch_xla.__version__)
    torch.manual_seed(me)
    net = timm.create_model("mobilenetv4_conv_small", pretrained=False, num_classes=15).to(dev)
    tea = [timm.create_model("vit_base_patch16_siglip_224", pretrained=False, num_classes=15).to(dev).eval() for _ in range(3)]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for bs, nt in ((96, 0), (96, 1), (96, 3), (192, 3), (384, 3)):
        x = torch.randint(0, 255, (bs, 3, 320, 320), dtype=torch.uint8).to(dev)
        xt = torch.randint(0, 255, (bs, 3, 224, 224), dtype=torch.uint8).to(dev)
        t0 = time.time()
        for step in range(30):
            if step == 8:
                xm.wait_device_ops()
                comp, t0 = time.time() - t0, time.time()
            with torch.no_grad(), torch.autocast("xla", dtype=torch.bfloat16):
                v = (xt.float() / 255 - 0.5) / 0.5
                y = torch.sigmoid(sum(t(v).float() for t in tea[:nt])) if nt else torch.full((bs, 15), 0.3, device=dev)
            with torch.autocast("xla", dtype=torch.bfloat16):
                z = net((x.float() / 255 - 0.45) / 0.225)
            loss = F.binary_cross_entropy_with_logits(z.float(), y)
            opt.zero_grad()
            loss.backward()
            xm.optimizer_step(opt)
            xm.mark_step()
        xm.wait_device_ops()
        sec = (time.time() - t0) / 22
        say(f"batch {bs} per chip, {nt} teachers: first 8 steps {comp:.0f} s, then {1000 * sec:.0f} ms a step = {bs * xr.world_size() / sec:.0f} views per s on all chips, loss {loss.item():.3f}")


if __name__ == "__main__":
    xmp.spawn(run, args=())
'''


def view(k):
    """About what one training view costs a worker: decode, crop, 320 px box, the teacher's 224 px view."""
    import io
    import random

    import numpy as np
    from PIL import Image
    global JPG
    if "JPG" not in globals():
        r = np.random.default_rng(0)
        JPG = []
        for i in range(8):
            b = io.BytesIO()
            Image.fromarray(r.integers(0, 255, (30, 24, 3), dtype=np.uint8)).resize((256, 320), Image.BICUBIC).save(b, "JPEG", quality=88)
            JPG.append(b.getvalue())
    rng = random.Random(k)
    im = Image.open(io.BytesIO(JPG[k % 8])).convert("RGB")
    s = rng.uniform(0.6, 1.0)
    im = im.crop((0, 0, int(256 * s), int(320 * s)))
    xt = np.asarray(im.resize((224, 224), Image.BICUBIC))
    if rng.random() < 0.4:
        b = io.BytesIO()
        im.save(b, "JPEG", quality=60)
        im = Image.open(b).convert("RGB")
    c = Image.new("RGB", (320, 320))
    c.paste(im, (0, 0))
    return int(np.asarray(c)[0, 0, 0]) + int(xt[0, 0, 0])


if __name__ == "__main__":
    log("python", sys.version.split()[0], "| cpus", os.cpu_count(), "usable", len(os.sched_getaffinity(0)))
    log(sh("grep -E 'MemTotal|MemAvailable' /proc/meminfo; lscpu | grep -E 'Model name|Thread|Socket|Core'"))
    log(sh("df -h /tmp /kaggle/working /dev/shm 2>/dev/null | cat"))
    log("env names:", sorted(k for k in os.environ if any(t in k for t in ("TPU", "XLA", "PJRT", "JAX"))))  # names only
    log(sh("pip list 2>/dev/null | grep -i -E '^(torch|jax|flax|timm|transformers|libtpu|tensorflow|keras|pillow|numpy|tpu)'"))
    if "version" not in sh("python -c 'import timm; print(\"version\", timm.__version__)'"):
        log("installing timm:", sh("pip install -q timm 2>&1 | tail -2"))
    n = 40000
    for w in sorted({8, len(os.sched_getaffinity(0)) // 2, len(os.sched_getaffinity(0))}):
        with mp.Pool(w) as p:
            p.map(view, range(w * 4))
            t = time.time()
            p.map(view, range(n if w > 8 else 4000), chunksize=50)
            log(f"{w} workers: {(n if w > 8 else 4000) / (time.time() - t):.0f} views per s")
    open("/kaggle/working/bench.py", "w").write(BENCH)
    log("bench:\n" + sh("cd /kaggle/working && PJRT_DEVICE=TPU python bench.py 2>&1 | tail -60", 900))
