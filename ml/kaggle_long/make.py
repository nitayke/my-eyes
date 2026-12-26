"""Builds the Kaggle job of the long training (free T4 x2) from the same trainer that runs on Modal: ml/train_long.py on one GPU, the five teachers on the other.
All of ml/'s code that it needs is inside run.py (a kernel is one file), the images come from the kernels `modesty-long-pack-*` (ml/kaggle_long_pack), start weights from `modesty-f31-inputs`.

    python ml/kaggle_long/make.py '{"name": "f31a", "minutes": 500, "init": "f30a.pt", ...}'      # options of train_long.py, as for ml/modal_long.py::train
    cd ml/kaggle_long && kaggle kernels push -p . -t 32400
    python ml/kaggle_long/make.py '{"name": "exam", "exam_only": "f30a.pt", "exam_cut": 500, "save_exam": "/kaggle/working/exam.pt"}' exam-held   # a free CPU job in the folder exam-held
"kernels": [...] adds kernel sources (packs, new teachers, the earlier session whose state.pt goes on), "datasets": [...] private datasets; "gpu": 1 keeps the GPU for a job in a folder of its own.
"""
import base64
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["kaggle_long/probe.py", "merge_teachers.py", "train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"]
run = json.loads(sys.argv[1])
more, sets, gpu = run.pop("kernels", []), run.pop("datasets", []), run.pop("gpu", 0)
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in CODE:
        z.write(os.path.join(HERE, "..", f), os.path.basename(f))
s = open(os.path.join(HERE, "template.py"), encoding="utf-8").read()
for k, v in (("__RUN__", repr(run)), ("__CODE__", repr(base64.b85encode(b.getvalue()).decode()))):
    assert s.count(k) == 1, k
    s = s.replace(k, v)
out = HERE
if len(sys.argv) > 2:
    out = os.path.join(HERE, sys.argv[2])
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(HERE, "kernel-metadata.json")))
    meta.update(id=f"nitayke/modesty-{sys.argv[2]}", title=f"modesty-{sys.argv[2]}", enable_gpu=bool(gpu), kernel_sources=meta["kernel_sources"] + [f"nitayke/modesty-{k}" for k in more],
                dataset_sources=meta["dataset_sources"] + [f"nitayke/modesty-{k}" for k in sets])
    if not gpu:
        meta.pop("machine_shape", None)
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w", newline="\n"), indent=2)
open(os.path.join(out, "run.py"), "w", encoding="utf-8", newline="\n").write(s)
print("run.py:", len(s) // 1000, "KB", run)
