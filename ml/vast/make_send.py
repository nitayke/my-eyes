"""python ml/vast/make_send.py HOST PORT KEYFILE [JOBS] -> ml/out/vast/send0..: Kaggle jobs that send the inputs of the teachers' and the phone model's trainings to that machine.
Push: ml/.venv/Scripts/python ml/kaggle_push.py 5400 ml/out/vast/send0 ml/out/vast/send1 ..."""
import json
import os
import sys

T, S = json.load(open("ml/kaggle_ft14/kernel-metadata.json")), json.load(open("ml/kaggle_long/long-f33mix0/kernel-metadata.json"))
SKIP = [".log", "/state.pt", "ft_scores", "look.tar", "__results__", "soc_scores", "/ema_"]
FIRST = [s.split("/")[1] for s in T["dataset_sources"] + T["kernel_sources"] if "ft11" not in s] + ["modesty-teacher-ft14"]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
for k in range(n):
    s = open("ml/vast/send_template.py", encoding="utf-8").read().replace("__WHERE__", repr((sys.argv[1], int(sys.argv[2]), open(sys.argv[3]).read(), SKIP, FIRST, k, n)))
    os.makedirs(f"ml/out/vast/send{k}", exist_ok=True)
    open(f"ml/out/vast/send{k}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-pack-copy{k}"
    json.dump(dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                   dataset_sources=sorted(set(T["dataset_sources"]) | set(S["dataset_sources"])), competition_sources=[], kernel_sources=sorted(set(T["kernel_sources"]) | set(S["kernel_sources"]))), open(f"ml/out/vast/send{k}/kernel-metadata.json", "w", newline="\n"), indent=2)
print(f"ml/out/vast/send0..{n - 1}:", sys.argv[1], sys.argv[2])
