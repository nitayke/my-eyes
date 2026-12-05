"""Freely licensed Wikimedia Commons photos by category: the category is the (human) label, so no
Gemini is needed. Used for adult nudity (so the student can replace NudeNet), topless men and
swimwear.

SAFETY: minors must never enter the data. (1) Subcategories whose names suggest children,
families or naturism are skipped. (2) Paintings, statues and drawings are skipped (photos only).
(3) After download a strict SigLIP child gate deletes any image with even a small child score.
Only counts and scores are reported (viewing adult images to label/debug is allowed since 4 Dec).

    ml/.venv/Scripts/python -I ml/fetch_commons.py 700
    COMMONS_ROOT=ml/data/ext_commons2 ml/.venv/Scripts/python -I ml/fetch_commons.py 1500   # disjoint second pull
Writes ml/data/commons/<group>/*.jpg (max side 512) and ml/data/commons/labels.jsonl.
"""
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("COMMONS_ROOT", "ml/data/commons")  # ext_commons2: a second, disjoint pull
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "research-dataset-builder/0.1 (offline classifier training)"}
GROUPS = {  # group -> (root categories, v2-style labels)
    "nude_women": (["Nude women", "Topless women", "Female toplessness", "Nude standing women", "Nude women lying",
                    "Nude women sitting"], dict(women="nude", men="none")),
    "nude_men": (["Nude men", "Nude standing men", "Nude men lying", "Nude men sitting"], dict(women="none", men="nude")),
    "topless_men": (["Topless men", "Bodybuilders"], dict(women="none", men="partial")),
    "bikini": (["Bikinis"], dict(women="revealing", men="none")),
}
BLOCK = re.compile(r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|"
                   r"son\b|daughter|mother|father|pregnan|paint|sculpt|statue|drawing|illustrat|art\b|artwork|"
                   r"engraving|fresco|mosaic|relief|lithograph|print|manuscript|icon", re.I)
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? ?[0-9.]*)", re.I)


def api(**kw):
    kw.update(format="json")
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(kw), headers=UA), timeout=30))
        except Exception:  # noqa: BLE001
            time.sleep(2 ** attempt)
    return {}


def members(cat, kind):
    out, cont = [], {}
    while True:
        d = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype=kind, cmlimit=500, **cont)
        out += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            return out
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}


def files_under(roots, depth=2, cap=4000):
    seen_c, files, frontier = set(), [], [(r, 0) for r in roots]
    while frontier and len(files) < cap:
        cat, d = frontier.pop(0)
        if cat in seen_c or BLOCK.search(cat):
            continue
        seen_c.add(cat)
        files += [f for f in members(cat, "file") if not BLOCK.search(f)]
        if d < depth:
            frontier += [(c.split(":", 1)[1], d + 1) for c in members(cat, "subcat")]
    return list(dict.fromkeys(files))


def info(titles):
    d = api(action="query", prop="imageinfo", titles="|".join(titles), iiprop="url|mime|extmetadata", iiurlwidth=512)
    out = []
    for p in d.get("query", {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        if ii.get("mime") in ("image/jpeg", "image/png") and OK_LICENSE.match(lic) and ii.get("thumburl"):
            out.append((p["title"], ii["thumburl"], lic))
    return out


def fname(title):
    return re.sub(r"[^\w.-]", "_", title.split(":", 1)[1])[:80].rsplit(".", 1)[0] + ".jpg"


def main(per_group):
    rows = []
    # Never train on the dedicated nudity TEST set (ml/fetch_nudity_test.py).
    test = set()
    for d, _, fs in os.walk("ml/data/nude_test"):
        test |= {f for f in fs if f.endswith(".jpg")}
    if ROOT != "ml/data/commons":  # a second pull: also skip every file of the first (its holdout is a test set)
        for d, _, fs in os.walk("ml/data/commons"):
            test |= {f for f in fs if f.endswith(".jpg")}
    for g, (roots, lab) in GROUPS.items():
        titles = [t for t in files_under(roots, cap=8000) if fname(t) not in test]
        cands = []
        for k in range(0, len(titles), 50):
            cands += info(titles[k:k + 50])
            if len(cands) >= per_group:
                break
        cands = cands[:per_group]
        os.makedirs(f"{ROOT}/{g}", exist_ok=True)

        def get(c, g=g):
            p = f"{ROOT}/{g}/{fname(c[0])}"
            if not os.path.exists(p):
                try:
                    im = Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(c[1], headers=UA), timeout=30).read())).convert("RGB")
                    im.thumbnail((512, 512))
                    im.save(p, quality=88)
                except Exception:  # noqa: BLE001
                    return None
            return dict(path=p, group=g, title=c[0], license=c[2], **lab)

        with ThreadPoolExecutor(int(os.environ.get("COMMONS_THREADS", "8"))) as ex:  # 2 if Commons rate-limits
            got = [r for r in ex.map(get, cands) if r]
        print(f"{g}: {len(titles)} files listed, {len(cands)} with free license, {len(got)} downloaded", flush=True)
        rows += got
    rows = list({r["path"]: r for r in rows}.values())  # a file can sit under two groups
    rows = child_gate(rows)
    with open(f"{ROOT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def child_gate(rows, thr=0.05):
    """Strict: delete any image whose SigLIP child probability exceeds `thr`."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL, embed
    x = embed([r["path"] for r in rows])
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    z = (x @ t.T) * float(model.logit_scale.exp())
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    keep = []
    for r, q in zip(rows, p):
        if q[0] > thr:
            if os.path.exists(r["path"]):
                os.remove(r["path"])
        else:
            keep.append(r)
    print(f"child gate: removed {len(rows) - len(keep)} of {len(rows)}")
    return keep


if __name__ == "__main__":
    main(int(sys.argv[1]))
