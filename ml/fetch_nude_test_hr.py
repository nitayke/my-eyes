"""High-resolution copy of the nudity TEST set (ml/data/nude_test, max side 512) for judging larger model inputs.

Re-downloads the SAME Commons files (by title) at max side 1600, so phone-resolution layouts
(ml/make_screen_test_hr.py, 1080x2460 like the Redmi 13) keep the detail a 448/512 px model could use.
Same safety as fetch_nudity_test.py: the strict SigLIP child gate (fetch_commons.child_gate) runs again on
the new files and deletes any flagged one. Files that fail to download are skipped. Test only.

    ml/.venv/Scripts/python -I ml/fetch_nude_test_hr.py
Writes ml/data/nude_test_hr/<group>/*.jpg and labels.jsonl (nude_test fields + src512 = the old path).
"""
import io
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402

SRC = "ml/data/nude_test/labels.jsonl"
ROOT = "ml/data/nude_test_hr"
SIDE = 1600
REQ = 1280  # a standard Commons thumbnail width (w.wiki/GHai; others get 429). Enough: no layout pastes wider than
            # 1080 px, and portraits at width 1280 keep a long side well above 1600 before the local downscale


def urls(titles):
    d = fc.api(action="query", prop="imageinfo", titles="|".join(titles), iiprop="url|size", iiurlwidth=REQ)
    out = {}
    norm = {n["to"]: n["from"] for n in d.get("query", {}).get("normalized", [])}
    for p in d.get("query", {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        u = ii.get("thumburl") or ii.get("url")
        if u:
            out[norm.get(p["title"], p["title"])] = u
    return out


EXTS = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")


def find_titles(rows):
    """Older nude_test rows have no "title": recover it from the local name (fetch_nudity_test.fname maps every
    non-word char to "_", cuts at 80 chars and forces .jpg). Try stem + common extensions, then full-text search;
    accept a title only if fname(title) gives back exactly the local name."""
    from fetch_nudity_test import fname
    want = {os.path.basename(r["path"]): r for r in rows}
    found = {}
    cands = [("File:" + os.path.splitext(n)[0] + e, n) for n in want for e in EXTS]
    for k in range(0, len(cands), 50):
        d = fc.api(action="query", titles="|".join(t for t, _ in cands[k:k + 50]))
        ok = {p["title"] for p in d.get("query", {}).get("pages", {}).values() if "missing" not in p}
        for t in ok:
            if fname(t) in want:
                found.setdefault(fname(t), t)
    for n in [n for n in want if n not in found]:
        q = os.path.splitext(n)[0].replace("_", " ")
        d = fc.api(action="query", list="search", srnamespace=6, srlimit=20, srsearch=q)
        for s in d.get("query", {}).get("search", []):
            if fname(s["title"]) == n:
                found[n] = s["title"]
                break
    for n, t in found.items():
        want[n]["title"] = t
    print(f"recovered titles for {len(found)} of {len(want)} rows without one", flush=True)


def get(r, url):
    p = f"{ROOT}/{r['group']}/{os.path.basename(r['path'])}"
    if not os.path.exists(p):
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers=fc.UA), timeout=60).read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((SIDE, SIDE), Image.LANCZOS)
                im.save(p, quality=92)
                time.sleep(2)  # polite: Commons answers 429 to bursts
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    print("fail", ascii(r["title"]), type(e).__name__, str(e)[:80], flush=True)
                    return None
                time.sleep(60 * 2 ** attempt)  # 429: Commons throttles per IP for minutes
    return {**r, "path": p, "src512": r["path"]}


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    find_titles([r for r in rows if "title" not in r])
    print("no title (skipped):", Counter(r["group"] for r in rows if "title" not in r), flush=True)
    rows = [r for r in rows if "title" in r]
    for g in {r["group"] for r in rows}:
        os.makedirs(f"{ROOT}/{g}", exist_ok=True)
    u = {}
    for step in (50, 20, 5):  # a whole batch is lost when the API call fails (throttling): retry smaller
        left = [r["title"] for r in rows if r["title"] not in u]
        for k in range(0, len(left), step):
            u.update(urls(left[k:k + step]))
            time.sleep(0.5)
    print(f"{len(u)} of {len(rows)} titles resolved", flush=True)
    todo = [(r, u[r["title"]]) for r in rows if r["title"] in u]
    with ThreadPoolExecutor(int(os.environ.get("COMMONS_THREADS", "1"))) as ex:
        got = [x for x in ex.map(lambda a: get(*a), todo) if x]
    print(f"downloaded {len(got)} of {len(rows)}", flush=True)
    got = fc.child_gate(got)
    with open(f"{ROOT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in got:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sizes = sorted(max(Image.open(r["path"]).size) for r in got)
    print("kept", Counter(r["group"] for r in got), "max-side p10/p50 =", sizes[len(sizes) // 10], sizes[len(sizes) // 2],
          "below 1080:", sum(s < 1080 for s in sizes))


if __name__ == "__main__":
    main()
