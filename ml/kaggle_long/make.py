"""Builds the Kaggle job of the long training (free T4 x2) from the same trainer that runs on Modal: ml/train_long.py on one GPU, the five teachers on the other.
All of ml/'s code that it needs is inside run.py (a kernel is one file), the images come from the kernels `modesty-long-pack-*` (ml/kaggle_long_pack), start weights from `modesty-f31-inputs`.

    python ml/kaggle_long/make.py '{"name": "f31a", "minutes": 500, "init": "f30a.pt", ...}'      # options of train_long.py, as for ml/modal_long.py::train
    cd ml/kaggle_long && kaggle kernels push -p . -t 32400
"""
import base64
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"]
run = json.loads(sys.argv[1])
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in CODE:
        z.write(os.path.join(HERE, "..", f), f)
s = open(os.path.join(HERE, "template.py"), encoding="utf-8").read()
for k, v in (("__RUN__", repr(run)), ("__CODE__", repr(base64.b85encode(b.getvalue()).decode()))):
    assert s.count(k) == 1, k
    s = s.replace(k, v)
open(os.path.join(HERE, "run.py"), "w", encoding="utf-8", newline="\n").write(s)
print("run.py:", len(s) // 1000, "KB", run)
