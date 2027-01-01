"""Puts a training into the queue that `tick` of ml/modal_improve.py reads on Modal, without the PC and without a Modal key here (the private Kaggle dataset `modesty-modal-jobs`).

    python ml/modal_queue.py SPEC.json NAME HOURS DIR [--seed 0] [--steps N]      # writes DIR/job_NAME.json; then `kaggle datasets create -p DIR` or `version`
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve"))
import train as improve  # noqa: E402

ap = argparse.ArgumentParser()
for v in ("spec", "name", "hours", "dir"):
    ap.add_argument(v)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--again", default="", help="sources to fetch again")
a = ap.parse_args()
s = improve.spec(a.spec)
assert not s["files"], "files of a PC do not go to Modal: put them into a dataset of the spec"
s["run"]["workers"] = 21  # 2 x CORES - 3 of ml/modal_improve.py
if a.steps:
    s["run"]["steps"] = a.steps
job = open(improve.one_job(s, a.name, a.seed, copy=True), encoding="utf-8").read()
os.makedirs(a.dir, exist_ok=True)
json.dump(dict(name=a.name, hours=float(a.hours), job=job, kernels=s["kernels"], datasets=s["datasets"], again=[v for v in a.again.split(",") if v]), open(f"{a.dir}/job_{a.name}.json", "w"))
json.dump(dict(title="modesty-modal-jobs", id="nitayke/modesty-modal-jobs", licenses=[dict(name="other")]), open(f"{a.dir}/dataset-metadata.json", "w"))
print(a.name, a.hours, "h")
