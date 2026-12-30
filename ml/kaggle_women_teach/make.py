"""Writes the five jobs of ml/kaggle_women_teach (p0-p4) from template.py.    python ml/kaggle_women_teach/make.py FLAGGED.json   (names that must not be read at all)"""
import base64, io, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"):
        z.write(f"{HERE}/../{f}", f)
code, skip = base64.b85encode(b.getvalue()).decode(), json.load(open(sys.argv[1]))
for k in range(5):
    d = f"{HERE}/p{k}"
    os.makedirs(d, exist_ok=True)
    s = open(f"{HERE}/template.py", encoding="utf-8").read().replace("__WHAT__", repr((code, k, ("ft19x6_lp1v9_raw", "lp2v9"), skip)))
    compile(s, "run.py", "exec")
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    n = f"modesty-women-teach-p{k}"
    json.dump(dict(id=f"nitayke/{n}", title=n, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-teachers-v9"], competition_sources=[],
                   kernel_sources=[f"nitayke/modesty-women-p{k}"]), open(f"{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n"), indent=1)
