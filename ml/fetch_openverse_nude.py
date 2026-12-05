"""Non-Wikimedia adult nudity & implied-nudity pull from Openverse (Flickr and other CC providers).

Excludes Wikimedia Commons completely (`excluded_source="wikimedia"`) and deduplicates against
`ml/data/openverse/meta.jsonl` so every downloaded photo is brand new and outside Wikimedia.

SAFETY (same as fetch_commons.py / fetch_openverse.py):
- Titles/tags matching BLOCK words (child, minor, family, naturist, painting, statue, drawing...) are skipped.
- After download, a strict SigLIP child gate (`thr=0.05`) deletes any image with even a small child score.
- Max side 512px JPEG. Only counts are reported.

    ml/.venv/Scripts/python -I ml/fetch_openverse_nude.py 1000
Writes ml/data/ext_openverse_nude/img/<id>.jpg and ml/data/ext_openverse_nude/meta.jsonl.
"""
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402
import fetch_openverse as fo  # noqa: E402

ROOT = "ml/data/ext_openverse_nude"
QUERIES = [
    "fine art nude", "artistic nude", "black and white nude", "nude studio",
    "female nude photography", "male nude photography", "figure study photography",
    "nude torso", "nude silhouette", "bodyscape", "topless portrait",
    "topless sunbather", "topless woman beach", "implied nude photography",
    "glamour nude", "boudoir nude", "nude back woman", "bare breasts",
    "naked body photography", "nude figure model", "nude outdoor portrait",
    "nude artistic portrait", "topless model studio", "sensual nude photography",
    "nude couple photography", "lingerie boudoir", "sheer lingerie",
]


def main(target=1000):
    os.makedirs(f"{ROOT}/img", exist_ok=True)
    seen = set()
    for p in ("ml/data/openverse/meta.jsonl", f"{ROOT}/meta.jsonl"):
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                seen.add(json.loads(l)["id"])
    print(f"already seen Openverse IDs: {len(seen)}", flush=True)

    cands = fo.candidates("nude_ext", target, True, QUERIES, seen)
    print(f"candidates found: {len(cands)}", flush=True)

    def get(c):
        p = f"{ROOT}/img/{c['id']}.jpg"
        if not os.path.exists(p):
            try:
                data = urllib.request.urlopen(urllib.request.Request(c["url"], headers=fo.UA), timeout=30).read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((512, 512))
                if min(im.size) < 128:
                    return None
                im.save(p, quality=88)
            except Exception:  # noqa: BLE001
                return None
        return dict(c, path=p)

    with ThreadPoolExecutor(6) as ex:
        got = [r for r in ex.map(get, cands) if r]
    print(f"downloaded: {len(got)}", flush=True)

    if got:
        kept = fc.child_gate(got, thr=0.05)
    else:
        kept = []
    print(f"kept after strict SigLIP child gate (thr=0.05): {len(kept)}", flush=True)

    old = [json.loads(l) for l in open(f"{ROOT}/meta.jsonl", encoding="utf-8")] if os.path.exists(f"{ROOT}/meta.jsonl") else []
    merged = list({r["id"]: r for r in old + kept if os.path.exists(r.get("path", f"{ROOT}/img/{r['id']}.jpg"))}.values())
    with open(f"{ROOT}/meta.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total in {ROOT}/meta.jsonl: {len(merged)}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
