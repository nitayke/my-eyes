"""Second probe of Kaggle's free TPU machine (26 Dec 2026; 20 h a week, separate from the GPU hours; 224 CPU threads, 396 GB of memory, 8 chips). The first one (24 Dec) ended before the first step: the image sets
TPU_PROCESS_ADDRESSES=local, and torch_xla only fills in what is missing. How fast: the teachers' networks alone and together, one training step of the phone model next to them, and a large network in JAX.
Random weights and random pictures only: nothing of ours is here. Every part runs by itself, so one failure does not end the rest.
On a machine without a TPU (kernel modesty-tpu-probe-cpu, free) the same code runs with tiny networks: finds the errors without the long TPU queue."""
import os
import subprocess
import sys
import time

T0, SMALL = time.time(), "ISTPUVM" not in os.environ and "TPU_WORKER_ID" not in os.environ


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


TORCH = '''
import os, sys, time
os.environ.pop("TPU_PROCESS_ADDRESSES", None)  # "local" in this image; torch_xla's own value has one address for every chip
SMALL = bool(os.environ.get("SMALL"))
import torch, torch.nn.functional as F
import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
import torch_xla.debug.metrics as met
import torch_xla.distributed.xla_multiprocessing as xmp


def run(index):
    import timm
    dev, me, world = xm.xla_device(), xr.global_ordinal(), xr.world_size()
    t_all = time.time()
    say = lambda *a: print(f"  {time.time() - t_all:4.0f}s", *a, flush=True) if me == 0 else None
    say("chips", world, "| local", xr.addressable_device_count(), "|", xm.xla_real_devices([dev]), "| torch", torch.__version__, "xla", torch_xla.__version__)
    torch.manual_seed(me)
    made = {"B at 224": ("vit_base_patch16_siglip_224", 224), "B at 320": ("vit_base_patch16_siglip_224", 320), "L at 256": ("vit_large_patch16_siglip_256", 256)}
    tea = {k: (timm.create_model(n, pretrained=False, num_classes=15, img_size=s, **(dict(depth=1) if SMALL else {})).to(dev).eval(), s) for k, (n, s) in made.items()}
    compiled = lambda: (met.metric_data("CompileTime") or [0])[0]
    amp = lambda: torch.autocast("xla", dtype=torch.bfloat16)

    def timed(name, bs, step, n=2 if SMALL else 16, warm=6):
        try:
            t0 = time.time()
            for k in range(warm + n):
                if k == warm:
                    xm.wait_device_ops()
                    first, t0 = time.time() - t0, time.time()
                step()
                xm.mark_step()
            xm.wait_device_ops()
            sec = (time.time() - t0) / n
            say(f"{name}, batch {bs} a chip: {1000 * sec:.0f} ms = {bs * world / sec:.0f} views a second on all chips (start {first:.0f} s, graphs {compiled()}, memory {None if SMALL else xm.get_memory_info(dev)})")
        except Exception as e:
            say(name, bs, "failed:", str(e)[:300])

    for k, (net, s) in tea.items():
        for bs in (1, 2) if SMALL else (64, 256):
            x = torch.randint(0, 255, (bs, 3, s, s), dtype=torch.uint8).to(dev)
            keep = [torch.zeros((), device=dev)]

            def step():
                with torch.no_grad(), amp():
                    keep[0] = keep[0] + net((x.float() / 255 - 0.5) / 0.5).float().mean()
            timed(k, bs, step)
    net = timm.create_model("mobilenetv4_conv_small", pretrained=False, num_classes=15).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for names, sizes in (((), (128, 512)), (("B at 224", "B at 320"), (64, 128, 256)), (("B at 224", "B at 320", "L at 256"), (64, 128, 256))):
        for bs in (1, 2) if SMALL else sizes:
            x = torch.randint(0, 255, (bs, 3, 320, 320), dtype=torch.uint8).to(dev)
            small = {s: torch.randint(0, 255, (bs, 3, s, s), dtype=torch.uint8).to(dev) for s in (224, 256)}
            small[320] = x

            def step():
                with torch.no_grad(), amp():
                    y = sum(torch.sigmoid(tea[n][0]((small[tea[n][1]].float() / 255 - 0.5) / 0.5).float()) for n in names) / max(1, len(names)) if names else torch.full((bs, 15), 0.3, device=dev)
                with amp():
                    z = net((x.float() / 255 - 0.45) / 0.225)
                loss = F.binary_cross_entropy_with_logits(z.float(), y)
                opt.zero_grad()
                loss.backward()
                xm.optimizer_step(opt)
            timed("training step of the phone model + " + (" + ".join(names) or "no teacher"), bs, step)
    t0, n = time.time(), 0
    while time.time() - t0 < (1 if SMALL else 8):  # pictures from the computer's memory to the chips, all processes at once
        torch.randint(0, 255, (256, 3, 320, 320), dtype=torch.uint8).to(dev)
        xm.mark_step()
        n += 256
    xm.wait_device_ops()
    say(f"made and sent {n * world / (time.time() - t0):.0f} pictures of 320 px a second")


if __name__ == "__main__":
    xmp.spawn(run, args=())
'''

JAX = '''
import os, time
os.environ.pop("TPU_PROCESS_ADDRESSES", None)
import jax, jax.numpy as jnp
print("  jax", jax.__version__, "devices", jax.devices(), flush=True)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
mesh = Mesh(jax.devices(), ("d",))
put = lambda v, s: jax.device_put(v, NamedSharding(mesh, s))
D, HEADS, DEPTH, SIDE = 1024, 16, 1 if os.environ.get("SMALL") else 24, 16
k = jax.random.PRNGKey(0)
w = dict(patch=jax.random.normal(k, (768, D)) * .02, pos=jnp.zeros((SIDE * SIDE, D)),
         qkv=jax.random.normal(k, (DEPTH, D, 3 * D)) * .02, out=jax.random.normal(k, (DEPTH, D, D)) * .02, up=jax.random.normal(k, (DEPTH, D, 4 * D)) * .02, down=jax.random.normal(k, (DEPTH, 4 * D, D)) * .02)
w = jax.tree.map(lambda v: put(v.astype(jnp.bfloat16), P()), w)


def norm(x):
    x = x.astype(jnp.float32)
    return ((x - x.mean(-1, keepdims=True)) / (x.var(-1, keepdims=True) + 1e-6) ** .5).astype(jnp.bfloat16)


@jax.jit
def fwd(w, x):
    b = x.shape[0]
    x = x.reshape(b, SIDE, 16, SIDE, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, SIDE * SIDE, 768).astype(jnp.bfloat16) / 127.5 - 1
    x = x @ w["patch"] + w["pos"]

    def block(x, l):
        q, key, v = jnp.split((norm(x) @ l["qkv"]).reshape(b, -1, HEADS, 3 * D // HEADS), 3, -1)
        x = x + jax.nn.dot_product_attention(q, key, v).reshape(b, -1, D) @ l["out"]
        return x + jax.nn.gelu(norm(x) @ l["up"]) @ l["down"], None
    x, _ = jax.lax.scan(block, x, {n: w[n] for n in ("qkv", "out", "up", "down")})
    return x.mean((1, 2))


for bs in (1, 2) if os.environ.get("SMALL") else (64, 256):
    x = put(jnp.zeros((bs * jax.device_count(), SIDE * 16, SIDE * 16, 3), jnp.uint8), P("d"))
    fwd(w, x).block_until_ready()
    t0 = time.time()
    for _ in range(16):
        y = fwd(w, x)
    y.block_until_ready()
    print(f"  L at 256 in JAX, batch {bs} a chip: {16 * bs * jax.device_count() / (time.time() - t0):.0f} views a second on all chips", flush=True)
'''


def part(name, code, seconds):
    path = f"/kaggle/working/{name}.py"
    open(path, "w").write(code)
    log(name)
    try:
        p = subprocess.run([sys.executable, path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=seconds)
        out = [v for v in p.stdout.splitlines() if "process_state" not in v]
        print("\n".join(out[-70:]), flush=True)
        log(name, "ended with", p.returncode)
    except subprocess.TimeoutExpired as e:
        print(str(e.stdout)[-3000:], flush=True)
        log(name, "took too long")


if __name__ == "__main__":
    if SMALL:
        for c in ("install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu", "install -q torch_xla==2.8.0 timm", "uninstall -q -y torchaudio"):
            log(subprocess.run(f"{sys.executable} -m pip {c} 2>&1 | tail -2", shell=True, stdout=subprocess.PIPE, text=True).stdout)
        os.environ.update(SMALL="1", PJRT_DEVICE="CPU", CPU_NUM_DEVICES="1", TPU_PROCESS_ADDRESSES="local")
    log("cpus", len(os.sched_getaffinity(0)), "|", {k: v for k, v in os.environ.items() if k.startswith(("TPU_", "PJRT", "CLOUD_TPU"))})
    print(subprocess.run("pip list 2>/dev/null | grep -i -E '^(torch|jax|flax|timm|transformers|libtpu)'", shell=True, stdout=subprocess.PIPE, text=True).stdout, flush=True)
    part("with_torch", TORCH, 1200)
    part("with_jax", JAX, 400)
