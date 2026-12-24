"""Writes the kernels of ml/kaggle_long_pack/run.py: `modesty-long-pack-base`, `-oi6`, `-oi7` and `-oi8`.

    python ml/kaggle_long_pack/make_parts.py && cd ml/kaggle_long_pack/base && kaggle kernels push -p . -t 7200
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
N = "nitayke/modesty-"
SOURCES = {
    "base": (["train-bin", "phone-synth", "zone-labels", "ft8-packs", "f16-inputs", "f19-inputs", "f21-inputs", "ft10-inputs", "oi34-labels"],
             ["oi-fetch", "oi-fetch2", "oi-fetch3", "oi-fetch4", "oi-fetch5-p0", "oi-fetch5-p1", "oi-fetch5-p2", "oi-fetch5-p3", "oi5-gate", "teacher-ft10"]),
    "oi6": (["zone-labels", "ft10-inputs"], ["oi-fetch6-p0", "oi-fetch6-p1", "oi-fetch6-p2", "oi-fetch6-p3"]),
    "oi7": (["zone-labels", "ft10-inputs", "commons3b-out"], ["commons3"]),
    "oi8": (["zone-labels", "ft10-inputs"], ["oi-fetch7-p0", "oi-fetch7-p1", "oi-fetch7-p2", "oi-fetch7-p3"]),
}
code = open(f"{HERE}/run.py", encoding="utf-8").read()
for k, (data, kernels) in SOURCES.items():
    os.makedirs(f"{HERE}/{k}", exist_ok=True)
    open(f"{HERE}/{k}/run.py", "w", encoding="utf-8", newline="\n").write(code.replace('PACK = "base"\n', f'PACK = "{k}"\n', 1))
    json.dump(dict(id=f"{N}long-pack-{k}", title=f"modesty-long-pack-{k}", code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                   dataset_sources=[N + d for d in data], competition_sources=[], kernel_sources=[N + s for s in kernels]), open(f"{HERE}/{k}/kernel-metadata.json", "w", newline="\n"), indent=2)
    print(k, len(data), "datasets,", len(kernels), "kernels")
