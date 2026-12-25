"""Render the film on Modal (paid GPU inside the free monthly credit; user's OK of 25 Dec 2026, at most $1.5 for the whole video).

  modal run docs/play/video-blender/render_modal.py --stills 40,150,210            # quick look
  modal run docs/play/video-blender/render_modal.py --pct 34 --samples 12 --step 2 --name draft
  modal run docs/play/video-blender/render_modal.py --name full --chunks 5         # everything
If the connection drops: modal volume get enay-film-out film_FIRST_LAST_100.mp4 (use `modal run --detach`).
Each machine encodes its own piece as nearly lossless H.264, so no frames travel to this PC.
"""
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
GPU, RATE = "A10G", 1.29  # $/h: GPU .99 + 4 cores .19 + 12 GiB .10
app = modal.App("enay-film")
vol = modal.Volume.from_name("enay-film-out", create_if_missing=True)  # every piece is kept here too: this PC's network drops
image = (modal.Image.debian_slim(python_version="3.13")
         .apt_install("ffmpeg", "libx11-6", "libxi6", "libxxf86vm1", "libxfixes3", "libxrender1", "libxkbcommon0", "libgl1", "libegl1", "libsm6", "libice6", "libxext6", "libgomp1")
         .pip_install("bpy==5.3.1", extra_index_url="https://download.blender.org/pypi/")
         .env({"NVIDIA_DRIVER_CAPABILITIES": "all"}))
if modal.is_local():
    image = image.add_local_dir(HERE / "tex", "/film/tex").add_local_file(HERE / "scene.py", "/film/scene.py").add_local_file(HERE / "cues.json", "/film/cues.json")


@app.function(image=image, gpu=GPU, cpu=4.0, memory=12288, timeout=900, retries=0, volumes={"/out": vol})
def render(frames: list, samples: int, pct: int, stills: bool, step: int = 1):
    import os
    import subprocess
    import sys
    t00 = time.time()
    sys.path.insert(0, "/film")
    import bpy
    import scene as S
    sc, cam = S.build(samples, pct)
    pr = bpy.context.preferences.addons["cycles"].preferences
    kind = None
    for k in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = k
            pr.get_devices()
            if any(d.type == k for d in pr.devices):
                kind = k
                break
        except TypeError:
            continue
    for d in pr.devices:
        d.use = d.type == kind
    if not kind:
        raise SystemExit("no GPU device")
    sc.cycles.device = "GPU"
    try:
        sc.cycles.denoiser = "OPTIX" if kind == "OPTIX" and not stills else "OPENIMAGEDENOISE"
        sc.cycles.denoising_use_gpu = True
    except (TypeError, AttributeError) as e:
        print("denoiser:", e)
    S.key(cam, frames)
    print(f"{kind}, scene ready in {time.time() - t00:.0f} s, {len(frames)} frames", flush=True)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 5
    os.makedirs("/tmp/f", exist_ok=True)
    ts = []
    for i, f in enumerate(frames):
        t = time.time()
        sc.frame_set(f)
        for fn in S.VALS:
            fn(f / S.FPS)
        S.focus(cam, f / S.FPS)
        sc.render.filepath = f"/tmp/f/{i:05d}.png"
        bpy.ops.render.render(write_still=True)
        ts.append(time.time() - t)
        if i % 25 == 24:
            print(f"{i + 1}/{len(frames)} {sum(ts) / len(ts):.2f} s/frame", flush=True)
    if stills:
        out = {f: open(f"/tmp/f/{i:05d}.png", "rb").read() for i, f in enumerate(frames)}
    else:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(S.FPS / step), "-i", "/tmp/f/%05d.png", "-c:v", "libx264", "-preset", "medium", "-crf", "13", "-pix_fmt", "yuv420p", "/tmp/o.mp4"], check=True)
        out = open("/tmp/o.mp4", "rb").read()
        open(f"/out/film_{frames[0]:04d}_{frames[-1]:04d}_{pct}.mp4", "wb").write(out)
        vol.commit()
    return out, sorted(ts)[len(ts) // 2], time.time() - t00, kind


@app.local_entrypoint()
def main(stills: str = "", samples: int = 64, pct: int = 100, step: int = 1, chunks: int = 1, name: str = "still", first: int = 0, last: int = 634):
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    spent = 0.0
    if stills:
        o, med, total, kind = render.remote([int(x) for x in stills.split(",")], samples, pct, True)
        for f, b in o.items():
            (out / f"{name}_{f:04d}.png").write_bytes(b)
        spent = total
        print(f"{kind}: {med:.2f} s/frame, {total:.0f} s")
    else:
        fr = list(range(first, last, step))
        n = -(-len(fr) // chunks)
        parts = [fr[i:i + n] for i in range(0, len(fr), n)]
        lst = []
        for i, (b, med, total, kind) in enumerate(render.starmap([(p, samples, pct, False, step) for p in parts])):
            (out / f"{name}_{i}.mp4").write_bytes(b)
            lst.append(f"file '{name}_{i}.mp4'\n")
            spent += total
            print(f"part {i}: {len(b) / 1e6:.1f} MB, {med:.2f} s/frame, {total:.0f} s", flush=True)
        (out / f"{name}.txt").write_text("".join(lst), newline="\n")
    print(f"about ${spent / 3600 * RATE:.3f}")
