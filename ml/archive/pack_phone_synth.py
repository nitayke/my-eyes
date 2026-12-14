"""Pack ml/data/phone_synth (ml/phone_synth.py) as the small Kaggle dataset nitayke/modesty-phone-synth:
one tar of the crops (arcname = repo path) + phone_synth_labels.jsonl. The crops hold only fragments of
app UI from the templates, never the template photos; uploading them was approved by the user (4 Dec).

    ml/.venv/Scripts/python ml/pack_phone_synth.py && cd ml/out/kaggle_synth && kaggle datasets create -p .
"""
import json
import os
import shutil
import tarfile

SRC, OUT = "ml/data/phone_synth", "ml/out/kaggle_synth"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    rows = [json.loads(l) for l in open(f"{SRC}/labels.jsonl", encoding="utf-8")]
    with tarfile.open(f"{OUT}/img_synth.shard", "w") as tf:
        for r in rows:
            tf.add(r["path"], arcname=r["path"])
    with open(f"{OUT}/phone_synth_labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            r = {k: v for k, v in r.items() if k != "src_path"}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"title": "modesty-phone-synth", "id": "nitayke/modesty-phone-synth", "licenses": [{"name": "other"}]},
              open(f"{OUT}/dataset-metadata.json", "w"))
    print(f"packed {len(rows)} crops")


if __name__ == "__main__":
    main()
