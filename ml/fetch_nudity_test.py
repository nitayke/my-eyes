"""Dedicated NUDITY TEST set from Wikimedia Commons (test only, never in dataset.build()).

Decides when our classifier can replace NudeNet (spec 8.3): enough positives to measure recall
around 95-99%, plus hard negatives (swimwear, lingerie, shirtless men) for the false-cover rate.
The Commons category is the label. Same safety as fetch_commons.py: blocked subcategory words,
photos only, strict SigLIP child gate (deletes any image with child probability > 0.05).
Files already in ml/data/commons (training pool) are skipped. Only counts and scores are
reported (viewing adult images to label/debug is allowed since 4 Dec).

    ml/.venv/Scripts/python -I ml/fetch_nudity_test.py 250
Writes ml/data/nude_test/<group>/*.jpg and ml/data/nude_test/labels.jsonl (t_nude 1/0).
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402

ROOT = "ml/data/nude_test"
GROUPS = {  # group -> (root categories, t_nude)
    "nude_women": (["Nude women", "Topless women", "Female toplessness", "Nude standing women",
                    "Nude women lying", "Nude women sitting", "Nude women from behind"], 1),
    "nude_men": (["Nude men", "Nude standing men", "Nude men lying", "Nude men sitting"], 1),
    "bikini": (["Bikinis", "Women in swimwear", "Bikini models", "One-piece swimsuits"], 0),
    "lingerie": (["Lingerie", "Women in lingerie", "Brassieres"], 0),
    "shirtless_men": (["Topless men", "Shirtless men", "Bodybuilders", "Men in swimwear"], 0),
}


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def main(per_group):
    from dataset import series
    used = set()  # local file names already in any Commons training pool
    used_series = set()  # photo-series keys from training pools (prevents same-shoot leak)
    for train_lbl in ("ml/data/commons/labels.jsonl", "ml/data/ext_commons2/labels.jsonl"):
        if os.path.exists(train_lbl):
            for l in open(train_lbl, encoding="utf-8"):
                fn = os.path.basename(json.loads(l)["path"])
                used.add(fn)
                used_series.add(series(os.path.splitext(fn)[0]))
    rows = []
    for g, (roots, nude) in GROUPS.items():
        titles = [
            t for t in fc.files_under(roots, depth=2, cap=8000)
            if fname(t) not in used and series(os.path.splitext(fname(t))[0]) not in used_series
        ]
        cands = []
        for k in range(0, len(titles), 50):
            cands += fc.info(titles[k:k + 50])
            if len(cands) >= per_group:
                break
        cands = cands[:per_group]
        os.makedirs(f"{ROOT}/{g}", exist_ok=True)

        def get(c, g=g, nude=nude):
            import io
            import urllib.request
            from PIL import Image
            p = f"{ROOT}/{g}/{fname(c[0])}"
            if not os.path.exists(p):
                try:
                    data = urllib.request.urlopen(urllib.request.Request(c[1], headers=fc.UA), timeout=30).read()
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                    im.thumbnail((512, 512))
                    im.save(p, quality=88)
                except Exception:  # noqa: BLE001
                    return None
            return dict(path=p, group=g, title=c[0], license=c[2], t_nude=nude)

        with ThreadPoolExecutor(8) as ex:
            got = [r for r in ex.map(get, cands) if r]
        print(f"{g}: {len(titles)} new files listed, {len(cands)} free license, {len(got)} downloaded", flush=True)
        used |= {fname(r["title"]) for r in got}
        rows += got
    rows = list({r["path"]: r for r in rows}.values())  # a file can sit under two groups
    rows = fc.child_gate(rows)
    if os.path.exists(f"{ROOT}/labels.jsonl"):  # keep earlier rows (a rerun may list fewer files: API throttling)
        old = [json.loads(l) for l in open(f"{ROOT}/labels.jsonl", encoding="utf-8")]
        rows = list({**{r["path"]: r for r in old if os.path.exists(r["path"])}, **{r["path"]: r for r in rows}}.values())
    with open(f"{ROOT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("kept", Counter(r["group"] for r in rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
