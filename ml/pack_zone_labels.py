"""Zone and t_strong labels (guide v4) as a small Kaggle dataset, so a zone teacher can train without
re-uploading the image shards: ml/kaggle_ft merges <dataset>/zone_labels.json into its rows when present.

    ml/.venv/Scripts/python ml/pack_zone_labels.py
    cd ml/out/kaggle/zone_labels && kaggle datasets create -p .   (later: datasets version -p . -m "...")
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ALL_TARGETS, build, zone_votes  # noqa: E402

OUT = "ml/out/kaggle/zone_labels"


def main():
    os.makedirs(OUT, exist_ok=True)
    from dataset import ZONE_DIRS
    claude = {}
    for zd in ZONE_DIRS:
        claude.update(zone_votes(zd))
    lab = {}
    for r in build():
        t = {k: r[k] for k in ALL_TARGETS if r.get(k) is not None}
        if any(k.startswith("z_") or k == "t_strong" for k in t):
            lab[r["path"]] = t
    drop = [p for p, t in claude.items() if t is None]
    # Claude-labeled images missing from the modesty-train-bin pack ship here (img_zone.shard) with rows.
    import tarfile
    packed = {r["path"] for r in json.load(open("ml/out/kaggle/data/soft_labels.json"))}
    extra = [p for p, t in claude.items() if t is not None and p not in packed and os.path.exists(p)]
    extra += [r["path"] for r in build() if r["src"] in ("commons2", "nude_synth", "synth_neg", "misalign") and r["path"] not in packed]  # new sources
    with tarfile.open(f"{OUT}/img_zone.shard", "w") as tf:
        for p in extra:
            tf.add(p, arcname=p)
    allrows = {r["path"]: r for r in build()}
    rows = [dict(path=p, src=allrows[p]["src"], trusted=allrows[p]["trusted"],
                 **{k: allrows[p][k] for k in ALL_TARGETS if allrows[p].get(k) is not None})
            for p in extra if p in allrows]  # minors / skip: the teacher must not train on them
    json.dump(dict(labels=lab, drop=drop, extra_rows=rows), open(f"{OUT}/zone_labels.json", "w"))
    print("extra images shipped:", len(rows))
    import shutil
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py"):  # current training code
        shutil.copy(f"ml/{f}", f"{OUT}/{f}")
    json.dump({"title": "modesty-zone-labels", "id": "nitayke/modesty-zone-labels",
               "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
    n = {k: sum(1 for t in lab.values() if t.get(k) == 1) for k in ALL_TARGETS if k.startswith("z_")}
    print(len(lab), "rows with zone labels;", len(claude), "Claude-labeled;", len(drop), "dropped; positives", n)


if __name__ == "__main__":
    main()
