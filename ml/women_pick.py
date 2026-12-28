"""Which of the new pictures (ml/kaggle_women) are worth a label for the teachers: close calls of level 3, for an outside labeler (28 Dec 2026).

    ml/.venv/Scripts/python ml/women_pick.py pool [N]     # candidates by the phone model -> ml/out/f36/label/pool.json + the free CPU job ml/kaggle_women/pick that cuts them out of the packs and asks the teachers (too slow on this PC)
    ml/.venv/Scripts/python ml/kaggle_push.py 14400 ml/kaggle_women/pick     # then: kaggle kernels output nitayke/modesty-women-pick -p ml/out/f36/label
    ml/.venv/Scripts/python ml/women_pick.py choose [N]   # -> ml/out/f36/label/list.json, the most useful first, for ml/label_round.py

Somebody will look at these pictures, so the gate is the strict one of look.tar (p_child < .03, teenager < .4, nothing exposed), not the one for training. Near-copies of the locked test are out (drop36.json, ml/leak_sigs.py).
"""
import base64
import collections
import glob
import io
import json
import os
import sys
import zipfile

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from held_errors import C, G, N, R, TEACH, sig  # noqa: E402

SRC, OUT, W = "ml/out/f36/women", "ml/out/f36/label", 0
JOB = '''"""Written by ml/women_pick.py: cuts the candidates out of the packs and lets the three teachers of guide v9 answer them."""
import base64, glob, io, json, os, sys, tarfile, time, zipfile
os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
WANT, TEACH, CODE = json.loads(%r), %r, %r
IN, OUT, TMP = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working"), os.environ.get("HP_TMP", "/tmp")
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall(TMP + "/app")
sys.path.insert(0, TMP + "/app")
import numpy as np, torch
from PIL import Image
import train_student as ts
got, t0 = {}, time.time()
for f in sorted(glob.glob(IN + "/**/rows_women[0-9].json", recursive=True)):
    for r in json.load(open(f)):
        if r["path"].split("/")[-1] in WANT:
            b, at, size = r["img"]
            with open(os.path.join(os.path.dirname(f), b), "rb") as h:
                h.seek(at)
                got[r["path"].split("/")[-1]] = h.read(size)
print(len(got), "of", len(WANT), "pictures", flush=True)
assert set(got) == set(WANT)
with tarfile.open(OUT + "/pool.tar", "w") as tf:
    for n in WANT:
        t = tarfile.TarInfo(n)
        t.size = len(got[n])
        tf.addfile(t, io.BytesIO(got[n]))
torch.set_num_threads(os.cpu_count())
for name in TEACH:
    net, out = ts.load_teacher(glob.glob(IN + "/**/teacher_" + name + ".pt", recursive=True)[0]), []
    size = next(m for m in net.modules() if hasattr(m, "size")).size
    with torch.inference_mode():
        for k in range(0, len(WANT), 16):
            x = torch.stack([ts.to_tensor(Image.open(io.BytesIO(got[n])).convert("RGB").resize((size, size), 3)) for n in WANT[k:k + 16]])
            out.append(net((x - .5) / .5).double().numpy())
            if k %% 320 == 0:
                print(name, k, round((time.time() - t0) / 60, 1), "min", flush=True)
    np.save(OUT + "/teacher_" + name + ".npy", np.concatenate(out))
print("done", flush=True)
'''


def pool(n):
    drop, part, rng = set(json.load(open(f"{SRC}/drop36.json", encoding="utf-8"))), collections.defaultdict(list), np.random.default_rng(36)
    jobs = sorted(glob.glob(f"{SRC}/p[0-9]"))
    for d in jobs:
        with np.load(f"{d}/women_scores.npz") as f:  # each access to a packed file unpacks it again: read every array once
            z = {k: f[k] for k in f.files}
        own, gate = z["own"], z["gate"]
        v = own[:, [C, R]].max(1)
        ok = ~z["held"] & (own[:, W] >= .5) & (v >= .1) & (v <= .93) & (gate[:, 0] < .03) & (gate[:, 2] < .4) & (own[:, [G, N]].max(1) < .3)
        for i in np.flatnonzero(ok):
            if str(z["paths"][i]) not in drop:
                part[str(z["group"][i])[:4]].append((str(z["paths"][i]).split("/")[-1], round(float(v[i]), 3)))
    left, take = n, []
    for k, g in enumerate(sorted(part, key=lambda g: len(part[g]))):  # small sets give what they have, the rest share equally
        q = min(len(part[g]), left // (len(part) - k))
        take += [dict(name=part[g][i][0], group=g, own=part[g][i][1]) for i in rng.choice(len(part[g]), q, replace=False)]
        left -= q
    os.makedirs(OUT, exist_ok=True)
    json.dump(take, open(f"{OUT}/pool.json", "w", encoding="utf-8", newline="\n"))
    J, b = "ml/kaggle_women/pick", io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"):
            z.write(f"ml/{f}", f)
    os.makedirs(J, exist_ok=True)
    open(f"{J}/run.py", "w", encoding="utf-8", newline="\n").write(JOB % (json.dumps([r["name"] for r in take]), [n for n, _ in TEACH], base64.b85encode(b.getvalue()).decode()))
    s = "modesty-women-pick"
    json.dump(dict(id=f"nitayke/{s}", title=s, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-teachers-v9"], competition_sources=[],
                   kernel_sources=[f"nitayke/modesty-women-{os.path.basename(d)}" for d in jobs]), open(f"{J}/kernel-metadata.json", "w", encoding="utf-8", newline="\n"))
    print(len(take), "of", {g: len(v) for g, v in part.items()}, "from", len(jobs), "jobs")


def choose(n):
    rows = json.load(open(f"{OUT}/pool.json", encoding="utf-8"))
    z = np.stack([np.load(f"{OUT}/teacher_{name}.npy") for name, _ in TEACH])
    w = np.array([w for _, w in TEACH])
    t, each = sig(np.tensordot(w, z, 1))[:, [C, R]].max(1), sig(z)[:, :, [C, R]].max(2)
    spread = each.max(0) - each.min(0)
    use = 1 - 2 * np.abs(t - .45) + spread  # near the teachers' bar, or they do not agree with each other
    order, seen, out = np.argsort(-use), collections.Counter(), []
    for i in order:  # no set gives more than a sixth
        if seen[rows[i]["group"]] < n / 6 and len(out) < n:
            seen[rows[i]["group"]] += 1
            out.append(dict(path=f"{OUT}/img/{rows[i]['name']}", group=rows[i]["group"], teacher=round(float(t[i]), 3), spread=round(float(spread[i]), 3), own=rows[i]["own"]))
    json.dump(out, open(f"{OUT}/list.json", "w", encoding="utf-8", newline="\n"))
    print(len(out), dict(seen), "teachers' answer", np.percentile([r["teacher"] for r in out], [5, 25, 50, 75, 95]).round(2), "spread", np.percentile([r["spread"] for r in out], [5, 50, 95]).round(2))


GUIDE = """# Task for Antigravity: label {n} pictures with subagents (you coordinate, you do not label)

Folder: `{d}`. There are {k} parts, `batch_01.txt` to `batch_{k:02d}.txt`; each one gets its answers in `labels_<NAME>.jsonl`. The rules for the labelers are in `TASK.md` there.
The pictures are public photos of adults in ordinary clothes. The question is only which skin is visible: many are close calls, so accuracy matters more than speed. Do not use a "Lite" model.

1. Work in the order of the numbers: the first parts are the most useful. It is fine to stop after any finished part.
2. Skip a part whose labels file already has every id of its batch file exactly once.
3. Give each remaining part to its own new subagent with a fresh context, up to 5 at a time. Its whole prompt:
   `Read {d}\\TASK.md and follow it exactly. Your part is <NAME>.`
   Use a model that really views images, the strongest one that the quota allows. Never give one subagent two parts.
4. When a subagent ends with lines missing, start a new one with the same prompt: it continues.
5. Check every finished part: valid JSON, every id exactly once, the exact keys. Then give a new subagent 5 random ids of it: it views only those pictures and says whether `seen` describes each. If one does not match,
   rename the file to `labels_<NAME>.bad.jsonl` and run the part again. If two parts fail this way, STOP and report.
6. Never write or edit label lines yourself, never let a subagent label with a script, and do not open `map.json` or any file outside this folder, except `docs/labeling-guide.md`, which `TASK.md` names, and the pictures that the batch files list (a few lie in another folder).
7. When the quota runs low, start no new parts, let the running ones finish, and report.

Report: parts done, parts left, lines written, `unreadable`, `skip`, parts that failed.
"""


def second():
    """A second look at every "exposed" answer of r1 (its "no" was good, its "yes" was not), with 49 of the "no" mixed in. The pictures that the main session judged itself (check.json) come first: part 01 tells how good the labeler is."""
    rows, first = json.load(open(f"{OUT}/r1/rows.json", encoding="utf-8")), {r["path"] for r in json.load(open(f"{OUT}/check.json", encoding="utf-8"))}
    yes = [r for r in rows if r["t_casual"] == 1 or r["t_reveal"] == 1]
    no = [r for r in rows if not (r["t_casual"] == 1 or r["t_reveal"] == 1)]
    rng = np.random.default_rng(29)
    rest = [r for r in no if r["path"] not in first]
    take = yes + [r for r in no if r["path"] in first] + [rest[i] for i in rng.choice(len(rest), 49 - sum(r["path"] in first for r in no), replace=False)]
    take = [take[i] for i in rng.permutation(len(take))]
    take.sort(key=lambda r: r["path"] not in first)
    json.dump([dict(path=r["path"], group=r["group"]) for r in take], open(f"{OUT}/list2.json", "w", encoding="utf-8", newline="\n"))
    print(len(take), "pictures,", len(first), "of them judged by the main session")


def handoff(r="r1"):
    d = os.path.abspath(f"{OUT}/{r}")
    k = len(glob.glob(f"{d}/batch_*.txt"))
    n = sum(1 for f in glob.glob(f"{d}/batch_*.txt") for _ in open(f, encoding="utf-8"))
    open(f"{d}/ANTIGRAVITY.md", "w", encoding="utf-8", newline="\n").write(GUIDE.format(n=n, d=d, k=k))
    print(f"{d}: {k} parts, {n} pictures with the controls")


if __name__ == "__main__":
    a = sys.argv
    {"pool": lambda: pool(int(a[2]) if len(a) > 2 else 4000), "choose": lambda: choose(int(a[2]) if len(a) > 2 else 800), "second": second, "handoff": lambda: handoff(*a[2:3])}[a[1]]()
