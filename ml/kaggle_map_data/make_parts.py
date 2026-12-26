"""Writes the jobs of ml/kaggle_map_data from template.py: web_check, apps_check (2 minutes each), web, apps0, apps1.

    ml/.venv/Scripts/python ml/kaggle_map_data/make_parts.py
    ml/.venv/Scripts/python ml/kaggle_push.py 3600 ml/kaggle_map_data/web_check ml/kaggle_map_data/apps_check      # then: 21600 ... web apps0 apps1
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
hosts = set()
for d in ("region_bench", "region_bench_web2"):  # the test, and the dev part of the old training pages
    for l in open(os.path.join(HERE, "..", "data", d, "rects.jsonl"), encoding="utf-8"):
        hosts.add(re.sub(r"^(www|m|mobile|he|en)\.", "", re.sub(r"^(www|m|mobile|he|en)\.", "", json.loads(l)["url"].split("//")[-1].split("/")[0].lower())))
tested = {json.loads(l)["app"] for l in open(os.path.join(HERE, "..", "out", "gemini_cells_mv", "labels_checked.jsonl"), encoding="utf-8")}
src = open(f"{HERE}/template.py", encoding="utf-8").read()
for d, part in {"web_check": ("web", 1, sorted(hosts), 30, (0, 1)), "apps_check": ("apps", 2, sorted(tested), 30, (0, 1)), "web": ("web", 17, sorted(hosts), 300, (0, 1)),
                "apps0": ("apps", 9999, sorted(tested), 300, (0, 2)), "apps1": ("apps", 9999, sorted(tested), 300, (1, 2))}.items():
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    s = src.replace("__PART__", repr(part))
    compile(s, "run.py", "exec")
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = "modesty-map-" + d.replace("_", "-")
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                dataset_sources=[], competition_sources=[], kernel_sources=[])
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print(len(hosts), "test hosts,", len(tested), "test apps")
