"""python ml/vast/make_send.py HOST PORT -> ml/out/vast/send: the Kaggle job that sends the inputs of the teachers' and the phone model's trainings to that machine. Push: ml/.venv/Scripts/python ml/kaggle_push.py 5400 ml/out/vast/send"""
import json
import os
import sys

T, S = json.load(open("ml/kaggle_ft14/kernel-metadata.json")), json.load(open("ml/kaggle_long/long-f33mix0/kernel-metadata.json"))
SKIP = [".log", "/state.pt", "ft_scores", "look.tar", "__results__", "soc_scores", "/ema_"]
s = open("ml/vast/send_template.py", encoding="utf-8").read().replace("__WHERE__", repr((sys.argv[1], int(sys.argv[2]), open("ml/out/vast/key_send").read(), SKIP)))
os.makedirs("ml/out/vast/send", exist_ok=True)
open("ml/out/vast/send/run.py", "w", encoding="utf-8", newline="\n").write(s)
slug = "modesty-pack-copy"
json.dump(dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
               dataset_sources=sorted(set(T["dataset_sources"]) | set(S["dataset_sources"])), competition_sources=[], kernel_sources=sorted(set(T["kernel_sources"]) | set(S["kernel_sources"]))), open("ml/out/vast/send/kernel-metadata.json", "w", newline="\n"), indent=2)
print("ml/out/vast/send:", sys.argv[1], sys.argv[2])
