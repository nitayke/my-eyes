"""Active learning on the Kaggle Open Images pool: pick the photos the big teacher is least sure
about, download them locally from the public Open Images bucket (max side 512) for Gemini labeling.

    ml/.venv/Scripts/python -I ml/active_oi.py ml/out/teacher_big/soft_labels_big.json 600 ml/data/active3
    GEMINI_API_KEY=... ml/.venv/Scripts/python -I ml/label_gemini.py ml/data/active3/img \
        --out ml/data/active3/labels_gemini_v2.jsonl --model gemini-3.5-flash-lite --prompt-version 2
dataset.build() then adds them as trusted rows. Only rows that passed the teacher's child gate.
"""
import io
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


def main(labels, n, out):
    # Skip images Gemini already labeled (earlier active rounds) and, before sending anything to
    # Gemini, anything with even a small child score (Gemini also marks minors; this saves money).
    have = set()
    for d in ("ml/data/active3", "ml/data/active4"):
        if os.path.isdir(f"{d}/img"):
            have |= {f.rsplit(".", 1)[0] for f in os.listdir(f"{d}/img")}
    rows = [r for r in json.load(open(labels)) if r["src"] in ("oi_big_people", "oi_big_skin")
            and r.get("p_child", 0) < 0.1 and os.path.basename(r["path"]).rsplit(".", 1)[0] not in have]
    print("candidates", len(rows), flush=True)
    unc = sorted(rows, key=lambda r: min(abs(r["soft_t_reveal"] - 0.5), abs(r["soft_t_casual"] - 0.5),
                                         abs(r["soft_t_woman"] - 0.5)))
    random.seed(0)
    pick = unc[: n * 2 // 3] + random.sample(unc[n * 2 // 3:], n - n * 2 // 3)  # + some random for calibration
    os.makedirs(f"{out}/img", exist_ok=True)

    def get(r):
        iid = os.path.basename(r["path"]).rsplit(".", 1)[0]
        p = f"{out}/img/{iid}.jpg"
        if not os.path.exists(p):
            try:
                im = Image.open(io.BytesIO(urllib.request.urlopen(URL.format(iid), timeout=30).read())).convert("RGB")
                im.thumbnail((512, 512))
                im.save(p, quality=88)
            except Exception:  # noqa: BLE001
                return 0
        return 1

    with ThreadPoolExecutor(16) as ex:
        print("downloaded", sum(ex.map(get, pick)), "of", len(pick))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
