"""The pack of drawings (draw0 of f34, built on a rented machine and gone with it) again, as four free Kaggle CPU jobs: packs draw0-draw3 (29 Dec 2026).
    python ml/kaggle_draw/make.py      # draw.py of `ml/vast/make_jobs.py draw` (DRAW=path) -> ml/kaggle_draw/p0-p3
Same files in the same order and the same random choice, so that the names on drop34.json and more34.json fit. Without the teachers: they answer in the training. Where they helped the child gate, the phone model's bar is lower instead (.02 for .05).
"""
import json
import os

HERE, PARTS = os.path.dirname(os.path.abspath(__file__)), 4
SRC = open(os.environ.get("DRAW", f"{HERE}/../out/vast/draw.py"), encoding="utf-8").read()


def job(k):
    s = SRC
    for a, b in (
        ('OUT, TMP = os.environ.get("HP_ROOT", "/kaggle/input"), os.environ.get("HP_OUT", "/kaggle/working"), os.environ.get("HP_TMP", "/tmp")', 'OUT, TMP = "/kaggle/input", "/kaggle/working", "/root/tmp0"  # this folder is part of the random choice in blobs()\nos.makedirs(TMP, exist_ok=True)'),
        ("mine = list(range(len(self.files)))[info.id::info.num_workers] if info else list(range(len(self.files)))", f"mine = list(range({k}, len(self.files), {PARTS}))\n        mine = mine[info.id::info.num_workers] if info else mine"),
        ('    names, weights = zip(*(t.split("=") for t in TEACHERS.split(",")))\n', ""),
        ('    big = tl.Teachers([teacher(n) for n in names], ",".join(weights), far, False, nude_mix=.15)\n', "    torch.set_num_threads(4)\n"),
        ('one("new/f31v9h.pt")', 'one("f34m_raw.pt")'),
        ("Pictures(files, big.view)", "Pictures(files, 224)"),
        ("a, b = ex.submit(near, xs, xt), ex.submit(lambda v: big(v.to(far), True)[0].float().cpu().numpy(), xt)", "a = ex.submit(near, xs, xt)"),
        ("(S, H, P), T = a.result(), b.result()", "S, H, P = a.result()"),
        ("max(T[i, G], T[i, N], S[i, G], S[i, N]) >= .05", "max(S[i, G], S[i, N]) >= .02"),
        ('("h", H[i].astype("float16")), ("teacher", T[i]), ', ""),
        ('side = "no" if S[i, G] > .25 and T[i, G] < .15 else "yes" if S[i, G] < .15 and T[i, G] > .5 else None', "side = None"),
        ('teacher=K["teacher"].astype("float32"), ', ""),
        ('os.environ.get("WORKERS", "4")', '"3"'),
    ):
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    s = s.replace('"draw0"', f'"draw{k}"').replace('"drawheld"', f'"drawheld{k}"').replace("rows_draw0", f"rows_draw{k}")
    a, e = s.index('    S, T, g = K["own"]'), s.index('    say("done"')  # the comparison with the teachers
    s = s[:a] + '    for g, v in sorted(tally.items()):\n        say(g, dict(v))\n' + s[e:]
    a = s.index("PLAN, LIMIT, MAX_MIN = ")
    e = s.index("\n", a)
    line = s[a:e]
    assert ", 0, 40)" in line
    s = s[:a] + line.replace(", 0, 40)", ", int(os.environ.get('LIMIT', '0')), 600)") + s[e:]
    return s


for k in range(PARTS):
    s = job(k)
    compile(s, "run.py", "exec")
    os.makedirs(f"{HERE}/p{k}", exist_ok=True)
    open(f"{HERE}/p{k}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    n = f"modesty-draw-p{k}"
    json.dump(dict(id=f"nitayke/{n}", title=n, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-f34-state"], competition_sources=[],
                   kernel_sources=[]), open(f"{HERE}/p{k}/kernel-metadata.json", "w", encoding="utf-8", newline="\n"), indent=1)
