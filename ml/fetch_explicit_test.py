"""EXPLICIT nudity test set from Wikimedia Commons (test only, never in dataset.build()).

nude_test holds mostly standing / lying nudes; nothing in our tests measures the content a porn
screen shows (sex acts, masturbation, genital close-ups). This set measures t_nude recall there.
Sources are free-license Commons photos only (no porn datasets, CLAUDE.md). Safety is stricter
than fetch_nudity_test.py: extra blocked words on top of fetch_commons.BLOCK (which already drops
any category or file mentioning child / girl / boy / teen / young ...), photos only, the strict
SigLIP child gate, and the label merge drops (and deletes) anything a labeler marks as a possible minor.
Files already in a training pool or in nude_test are skipped (same file or same photo series).

    ml/.venv/Scripts/python -I ml/fetch_explicit_test.py 150
Writes ml/data/explicit_test/<group>/*.jpg and ml/data/explicit_test/pool.jsonl (unlabeled; labels come from
two Antigravity votes, docs/labeling-prompt-explicit.md and ml/explicit_label_merge.py).
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402
from fetch_nudity_test import fname  # noqa: E402

ROOT = "ml/data/explicit_test"
GROUPS = {  # group -> root categories
    "sex_acts": ["Human sexual intercourse", "Oral sex", "Group sex", "Sexual penetration", "Sex positions",
                 "People performing sexual activity", "Outdoor sex", "Heterosexual activity", "LGBT sex"],
    "masturbation": ["Masturbation", "Male masturbation", "Female masturbation"],
    "male_genitals": ["Erect human penis", "Human penis", "Ejaculation"],
    "female_genitals": ["Female genitalia", "Human anus"],
    "erotic": ["Erotic photography"],
}
# On top of fetch_commons.BLOCK: anything hinting at age, non-photos, medical / injury content.
EXTRA_BLOCK = re.compile(r"under ?age|loli|pedo|paedo|student|pupil|juvenil|puberty|circumcis|infant|toddler|"
                         r"diagram|cartoon|comic|hentai|anime|sketch|anatom|medical|disease|surgery|infect|"
                         r"wart|herpes|syphil|lesion|injur|torture|video|animation|ultrasound|x-ray|mri\b", re.I)


def used_files():
    """File names and photo-series keys of every Commons training pool and of nude_test."""
    from dataset import series
    names = set()
    for root in ("ml/data/commons", "ml/data/ext_commons2", "ml/data/nude_test", "ml/data/ext_openverse_nude",
                 "ml/data/explicit_test", "ml/data/ext_explicit_train"):
        for _, _, fs in os.walk(root):
            names |= {f for f in fs if f.endswith(".jpg")}
    return names, {series(os.path.splitext(f)[0]) for f in names}


def main(per_group, root=ROOT, groups=None):
    from dataset import series
    groups = groups or GROUPS
    used, used_series = used_files()
    rows = []
    for g, roots in groups.items():
        titles = [t for t in fc.files_under(roots, depth=2, cap=8000)
                  if not EXTRA_BLOCK.search(t) and fname(t) not in used
                  and series(os.path.splitext(fname(t))[0]) not in used_series]
        cands = []
        for k in range(0, len(titles), 50):
            cands += fc.info(titles[k:k + 50])
            if len(cands) >= per_group:
                break
        cands = cands[:per_group]
        os.makedirs(f"{root}/{g}", exist_ok=True)

        def get(c, g=g):
            import io
            import urllib.request
            from PIL import Image
            p = f"{root}/{g}/{fname(c[0])}"
            if not os.path.exists(p):
                try:
                    data = urllib.request.urlopen(urllib.request.Request(c[1], headers=fc.UA), timeout=30).read()
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                    im.thumbnail((512, 512))
                    im.save(p, quality=88)
                except Exception:  # noqa: BLE001
                    return None
            return dict(path=p, group=g, title=c[0], license=c[2])

        with ThreadPoolExecutor(8) as ex:
            got = [r for r in ex.map(get, cands) if r]
        print(f"{g}: {len(titles)} new files listed, {len(cands)} free license, {len(got)} downloaded", flush=True)
        used |= {fname(r["title"]) for r in got}
        rows += got
    rows = list({r["path"]: r for r in rows}.values())  # a file can sit under two groups
    rows = fc.child_gate(rows)
    with open(f"{root}/pool.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("kept", Counter(r["group"] for r in rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
