"""Writes ml/kaggle_ft14/feats/p0..p4 from run.py: the teachers' rows are put together as in the training (without the hard pictures, which are on the PC), and a PUBLIC network turns every fifth of them into
vectors, on free CPUs (about an hour). For ml/probe_teacher.py, which fits the never fine-tuned teachers.

    ml/.venv/Scripts/python ml/kaggle_ft14/make_feats.py google/siglip2-base-patch16-224
    for k in 0 1 2 3 4: cd ml/kaggle_ft14/feats/p$k && kaggle kernels push -p . -t 14400        # -> nitayke/modesty-probe-feats-p$k: feats.npz (paths, emb)
"""
import json
import os
import sys

HERE, PARTS = "ml/kaggle_ft14", 5
src = open(f"{HERE}/run.py", encoding="utf-8").read()


def sub(s, a, b):
    if s.count(a) != 1:
        raise SystemExit(f"{s.count(a)} x {a[:80]}")
    return s.replace(a, b)


src = sub(src, "import gc\nimport glob\nimport json\nimport os\n", 'import gc\nimport glob\nimport json\nimport os\nos.environ["DRY"] = "1"  # written by ml/kaggle_ft14/make_feats.py from run.py\n')
src = sub(src, "    hard = hard_rows(root)\n", "    hard = []\n")
src = sub(src, "    import multiprocessing as mp\n", '''    from concurrent.futures import ThreadPoolExecutor
    from transformers import AutoImageProcessor, SiglipVisionModel
    torch.set_num_threads(4)
    net, proc = SiglipVisionModel.from_pretrained(MODEL).eval(), AutoImageProcessor.from_pretrained(MODEL)
    paths = sorted({r["path"] for r in rows})[PART::PARTS]
    out, t0 = [], time.time()
    load = lambda p: proc(images=Image.open(p).convert("RGB"), return_tensors="pt")["pixel_values"][0]  # noqa: E731
    with torch.inference_mode(), ThreadPoolExecutor(3) as ex:
        for i in range(0, len(paths), 32):
            out.append(net(pixel_values=torch.stack(list(ex.map(load, paths[i:i + 32])))).pooler_output.numpy().astype("float16"))
            if i // 32 % 40 == 1:
                print(f"[{(time.time() - T0) / 60:5.1f} min] {i} of {len(paths)}, {(i + 32) / (time.time() - t0):.1f} a second", flush=True)
    np.savez(f"{OUT}/feats.npz", paths=np.array(paths), emb=np.concatenate(out), model=MODEL)
    print("done", len(paths), f"at {(time.time() - T0) / 60:.0f} min", flush=True)
    return
    import multiprocessing as mp
''')
meta = json.load(open(f"{HERE}/kernel-metadata.json"))
meta.update(enable_gpu=False, kernel_sources=["nitayke/modesty-oi-fetch", "nitayke/modesty-oi-fetch2"])
meta.pop("machine_shape", None)
for k in range(PARTS):
    d = f"{HERE}/feats/p{k}"
    os.makedirs(d, exist_ok=True)
    s = sub(src, 'T0 = time.time()\n', f'T0 = time.time()\nMODEL, PART, PARTS = {sys.argv[1]!r}, {k}, {PARTS}\n')
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    meta.update(id=f"nitayke/modesty-probe-feats-p{k}", title=f"modesty-probe-feats-p{k}")
    json.dump(meta, open(f"{d}/kernel-metadata.json", "w", newline="\n"), indent=2)
print("written:", f"{HERE}/feats/p0..p{PARTS - 1}")
