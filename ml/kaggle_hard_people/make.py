"""Writes run.py of the Kaggle job in template.py with the code of ml/ that it needs (a kernel is one file).

    python ml/kaggle_hard_people/make.py [minutes]              # men, beaches, women, empty beaches, heads, arms -> ml/kaggle_hard_people/run.py
    python ml/kaggle_hard_people/make.py [minutes] limbs        # legs and arms only (guide v7) -> ml/kaggle_limbs/run.py
    python ml/kaggle_hard_people/make.py [minutes] apps         # regions of app screens (its own template.py) -> ml/kaggle_hard_apps/run.py
    python ml/kaggle_hard_people/make.py [minutes] women2       # more women, at levels 2 and 3 -> ml/kaggle_hard_women2/run.py
    python ml/kaggle_hard_people/make.py [minutes] more         # things without a person, more men -> ml/kaggle_hard_more/run.py
    cd ml/kaggle_hard_people && kaggle kernels push -p . -t 18000
"""
import base64
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLANS = dict(  # group: scored by the phone model, scored by the teacher, for a labeler
    people=dict(tiny=(20000, 2500, 1200), empty=(15000, 1200, 150), women=(50000, 2500, 800), heads=(9000, 2500, 500), arms=(6000, 1500, 300), men=(45000, 5000, 1200)),
    limbs=dict(legs=(20000, 5000, 1000), arms=(12000, 3000, 400)),
    women2=dict(women2=(40000, 8000, 1600)),
    more=dict(nobody=(170000, 7000, 1500), men2=(80000, 7000, 1500)),
    apps=dict(suspicious=8000, others=1500, unsure=700, sure=250, cold=60))
plan = sys.argv[2] if len(sys.argv) > 2 else "people"
out = HERE if plan == "people" else os.path.join(HERE, "..", dict(limbs="kaggle_limbs", women2="kaggle_hard_women2", apps="kaggle_hard_apps", more="kaggle_hard_more")[plan])
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "phone_look.py"):
        z.write(os.path.join(HERE, "..", f), f)
s = open(os.path.join(out if plan == "apps" else HERE, "template.py"), encoding="utf-8").read()
for k, v in (("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("__MAX_MIN__", sys.argv[1] if len(sys.argv) > 1 else "240"), ("__PLAN__", repr(PLANS[plan]))):
    assert s.count(k) == 1, k
    s = s.replace(k, v)
open(os.path.join(out, "run.py"), "w", encoding="utf-8", newline="\n").write(s)
print(plan, "run.py:", len(s) // 1000, "KB")
