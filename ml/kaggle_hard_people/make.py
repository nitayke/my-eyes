"""Writes run.py of the Kaggle job in template.py with the code of ml/ that it needs (a kernel is one file).

    python ml/kaggle_hard_people/make.py [minutes]
    cd ml/kaggle_hard_people && kaggle kernels push -p . -t 18000
"""
import base64
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "phone_look.py"):
        z.write(os.path.join(HERE, "..", f), f)
s = open(os.path.join(HERE, "template.py"), encoding="utf-8").read()
for k, v in (("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("__MAX_MIN__", sys.argv[1] if len(sys.argv) > 1 else "240")):
    assert s.count(k) == 1, k
    s = s.replace(k, v)
open(os.path.join(HERE, "run.py"), "w", encoding="utf-8", newline="\n").write(s)
print("run.py:", len(s) // 1000, "KB")
