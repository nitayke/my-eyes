"""Pack a soft-label row list (e.g. ml/mine_disagree.py pack.json) for modal_train.py `--extra-pack NAME`.

Writes ml/out/NAME/pack.json + ml/out/NAME/NAME.shard (a plain tar of the images under their repo-relative paths,
which train_student_gpu unpacks into its root). Upload with:
    ml/.venv/Scripts/modal volume put my-eyes-data ml/out/NAME packs/NAME

    ml/.venv/Scripts/python -I ml/pack_extra.py ml/data/oi_disagree/pack.json f15_pack
"""
import json
import os
import sys
import tarfile


def main(src, name):
    rows = json.load(open(src, encoding="utf-8"))
    out = f"ml/out/{name}"
    os.makedirs(out, exist_ok=True)
    missing = [r["path"] for r in rows if not os.path.exists(r["path"])]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}")
    with tarfile.open(f"{out}/{name}.shard", "w") as tf:
        for r in rows:
            tf.add(r["path"], arcname=r["path"].replace("\\", "/"))
    json.dump(rows, open(f"{out}/pack.json", "w", encoding="utf-8"))
    mb = os.path.getsize(f"{out}/{name}.shard") / 1e6
    print(f"{name}: {len(rows)} rows, shard {mb:.0f} MB -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
