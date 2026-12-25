"""Writes ml/kaggle_ft14/check/ from run.py: the same job on a free CPU, to be pushed whenever the lists or run.py change. It puts all the rows together, opens pictures of every kind, and then sends every teacher
through the whole training code with 48 pictures (about 25 minutes).

    ml/.venv/Scripts/python ml/kaggle_ft14/make_check.py
    cd ml/kaggle_ft14/check && kaggle kernels push -p . -t 7200        # -> nitayke/modesty-ft14-check
"""
import json
import os

HERE = "ml/kaggle_ft14"
s = open(f"{HERE}/run.py", encoding="utf-8").read()


def sub(a, b):
    global s
    if s.count(a) != 1:
        raise SystemExit(f"{s.count(a)} x {a[:80]}")
    s = s.replace(a, b)


sub("import gc\nimport glob\nimport json\nimport os\n", 'import gc\nimport glob\nimport json\nimport os\nos.environ["DRY"] = "1"  # written by ml/kaggle_ft14/make_check.py from run.py\n')
sub("    import multiprocessing as mp\n", '''    import collections
    share, src = collections.Counter(), collections.Counter(r.get("src") or "-" for r in rows if r.get("new"))
    for r, v in zip(rows, w / w.sum()):
        share[("new: " if r.get("new") else "") + (r.get("src") or "-")] += v
    print("share of the training views by source:", {k: round(v, 3) for k, v in share.most_common(25)}, "| new rows:", dict(src), flush=True)
    gone = [r["path"] for r in rows if not os.path.exists(r["path"])]
    print("rows without an image:", len(gone), gone[:5], flush=True)
    for r in random.Random(1).sample(hard, min(400, len(hard))):
        Image.open(r["path"]).convert("RGB")
    ds = TrainDS(rows, 320)
    for i in random.Random(2).sample(range(len(rows)), 300):
        x, y = ds[i]
        assert x.shape == (3, 320, 320) and y.shape == (len(TARGETS),)
    print(f"the data is fine, at {(time.time() - T0) / 60:.0f} min; now every teacher on 48 pictures", flush=True)
    global BS, PER_EPOCH
    BS, PER_EPOCH = 16, 48
    torch.nn.Module.cuda = torch.Tensor.cuda = lambda self, *a, **k: self
    torch.cuda.set_device = lambda d: None
    pick = random.Random(3).sample([i for i, r in enumerate(rows) if r.get("new")], 24) + random.Random(4).sample([i for i, r in enumerate(rows) if not r.get("new")], 24)
    for gpu, runs in enumerate(RUNS):
        train_all(gpu, [(n, m, z, dict(o, epochs=1)) for n, m, z, o in runs], [rows[i] for i in pick], w[pick], test[:12])
    done = {n: round(os.path.getsize(f"{OUT}/{n}/ft_last.pt") / 1e6) for g in RUNS for n, *_ in g}
    print("saved, MB:", done, f"at {(time.time() - T0) / 60:.0f} min", flush=True)
    for n in done:
        os.remove(f"{OUT}/{n}/ft_last.pt")
    json.dump(dict(rows=len(rows), hard=len(hard), done=done), open(f"{OUT}/status.json", "w"))
    return
    import multiprocessing as mp
''')
os.makedirs(f"{HERE}/check", exist_ok=True)
open(f"{HERE}/check/run.py", "w", encoding="utf-8", newline="\n").write(s)
m = json.load(open(f"{HERE}/kernel-metadata.json"))
m.update(id="nitayke/modesty-ft14-check", title="modesty-ft14-check", enable_gpu=False)
m.pop("machine_shape", None)
json.dump(m, open(f"{HERE}/check/kernel-metadata.json", "w", newline="\n"), indent=2)
print("written:", f"{HERE}/check")
