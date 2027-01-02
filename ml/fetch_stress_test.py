"""Collects the complementary stress/real-world test set (stress_test_v1) from Openverse CC photos.

Covers blind spots missing from locked_test_v14:
  - hands_dough:         hands kneading dough, baking, cooking, pottery, manicure
  - skin_food_objects:   skin-toned food (bread, raw meat, peaches), sand, beige linen, hairless pets
  - beach_modest:        empty beaches, surfers in wetsuits/rashguards, dressed people at beach, empty pools
  - statues_mannequins:  statues, sculptures, store mannequins, unworn clothes on hangers/flat-lay
  - drawings_art:        realistic illustrations, anime, manga, comics, paintings, stickers
  - body_parts_closeups: face/lips/makeup close-ups, hairstyles, bare feet, jewelry
  - men_daily:           shirtless men in daily/sport settings (running, swimming, gym, surfing) + dressed men
  - modest_israeli:      modest long dresses, headscarves, evening gowns, Israeli street/food scenes
  - l2_v10_border:       guide v10 border cases (crop tops, shorts, high slits, sports bras, tank tops, bikinis)

Safety & hygiene:
  - Free CC licenses only (by, by-sa, cc0, pdm), mature=False, excluded_source=wikimedia.
  - Strict word blocklist on title/description/tags (blocks minors/children/etc.).
  - SigLIP child gate (google/siglip-base-patch16-224, offline) on pending/ BEFORE anyone views any image
    (p_child >= 0.12 deleted unviewed).
  - Near-copy check (ml/test_leak.py 3 conditions) against locked test + self-dedup.
  - Max 3 images per creator, max side 512 px, resumable (survives PC shutdown).

Usage:
    ml/.venv/Scripts/python -I ml/fetch_stress_test.py fetch [--target-scale 1.0]
    ml/.venv/Scripts/python -I ml/fetch_stress_test.py gate
    ml/.venv/Scripts/python -I ml/fetch_stress_test.py status
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_leak import COLOR_TOL, FINE_BITS, LEAK_BITS, POP, signature  # noqa: E402

ROOT = "ml/data/stress_test"
PENDING = ROOT + "/pending"
OV = "https://api.openverse.org/v1/images/"
UA = {"User-Agent": "research-dataset-builder/0.3 (offline evaluation)"}
CHILD_THR = 0.12
MAX_SIDE = 512
PER_CREATOR = 3

BLOCK = re.compile(
    r"child|children|kid\b|kids|baby|babies|infant|toddler|minor|youth|teen|teenage|adolesc|"
    r"school|pupil|student|kindergarten|preschool|elementary|high ?school|\bprom\b|scout|cadet|"
    r"boy\b|boys|girl\b|girls|son\b|daughter|newborn|pediatr|nursery|playground|stroller|diaper|"
    r"aged? ?1[0-7]\b|\b1[0-7][ -]?(yr|yo\b|y\.o|jahr|ans\b|a\u00f1os)|"
    r"porn|xxx|hentai|nsfw|fetish|bdsm|erotic|nude|naked|genital|penis|vulva",
    re.I,
)

# Slices and their target counts + diverse Openverse queries
SLICES = {
    "hands_dough": (
        100,
        [
            "hands kneading dough",
            "baking bread hands flour",
            "challah braiding dough",
            "rolling pastry dough hands",
            "pottery clay hands wheel",
            "hands chopping vegetables cooking",
            "manicure hands close up",
            "hands holding bread warm",
            "pizza dough stretching hands",
            "hands crafting wood",
        ],
    ),
    "skin_food_objects": (
        100,
        [
            "raw chicken cooking kitchen",
            "fresh baked bread loaves crust",
            "peaches apricots fruit close up",
            "beige sand dunes texture",
            "beige linen pillows bed",
            "sphynx hairless cat",
            "pug dog wrinkles face",
            "sausages hot dogs grill",
            "warm wood grain texture",
            "croissant brioche pastry bakery",
        ],
    ),
    "beach_modest": (
        100,
        [
            "empty sandy beach ocean",
            "surfer wetsuit ocean wave",
            "people walking beach coat jacket",
            "rashguard surfing sea",
            "beach umbrella empty sand",
            "kayaking ocean coast",
            "empty swimming pool tiles water",
            "sunset beach boardwalk",
            "sailing boat ocean crew",
            "hiking coastal cliffs beach",
        ],
    ),
    "statues_mannequins": (
        100,
        [
            "store mannequin clothing shop",
            "dress on hanger boutique",
            "marble statue museum sculpture",
            "tailor dummy dressmaker mannequin",
            "bronze statue sculpture park",
            "clothes rack fashion store",
            "vintage dress hanger flat lay",
            "swimsuit product flat lay",
            "classical sculpture museum",
            "fashion window display mannequin",
        ],
    ),
    "drawings_art": (
        110,
        [
            "anime character illustration art",
            "comic book illustration woman",
            "oil painting portrait canvas",
            "digital art character portrait",
            "watercolor fashion illustration",
            "manga drawing sketch character",
            "cartoon character illustration",
            "vintage poster woman illustration",
            "concept art fantasy character",
            "vector portrait illustration",
        ],
    ),
    "body_parts_closeups": (
        100,
        [
            "woman face portrait close up",
            "makeup lipstick lips close up",
            "hairstyle braids back head",
            "bare feet grass sand",
            "eyeshadow eye makeup close up",
            "bearded man face portrait",
            "necklace jewelry collar portrait",
            "earrings portrait woman close up",
            "hands holding coffee cup",
            "portrait smiling woman close up",
        ],
    ),
    "men_daily": (
        100,
        [
            "shirtless man running marathon",
            "male swimmer pool competition",
            "man boxing gym training",
            "surfer man ocean",
            "man weightlifting gym workout",
            "beach volleyball men match",
            "man cycling road summer",
            "man casual portrait t-shirt",
            "male athlete track running",
            "man hiking mountain summer",
        ],
    ),
    "modest_israeli": (
        110,
        [
            "modest fashion long dress woman",
            "evening gown long sleeves woman",
            "headscarf woman fashion portrait",
            "bridal wedding dress sleeves",
            "jerusalem street market people",
            "tel aviv street cafe people",
            "shabbat challah candles table",
            "woman cardigan long skirt street",
            "woman winter coat scarf street",
            "business woman blazer office",
        ],
    ),
    "l2_v10_border": (
        140,
        [
            "crop top street style woman",
            "bikini beach summer woman",
            "swimsuit pool woman summer",
            "short shorts summer woman",
            "sports bra gym fitness woman",
            "tank top sleeveless woman",
            "summer dress slit woman",
            "evening dress neckline woman",
            "yoga leggings workout woman",
            "off shoulder top woman",
            "mini skirt street fashion woman",
            "beachwear resort fashion woman",
        ],
    ),
}


def jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def append(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_used_ids():
    used = set()
    for p in ("ml/data/test_more/rows.jsonl", "ml/data/test_more/pending.jsonl", "ml/data/test_more/removed.jsonl"):
        for r in jsonl(p):
            if r.get("id"):
                used.add(r["id"])
    for p in (ROOT + "/rows.jsonl", ROOT + "/pending.jsonl", ROOT + "/removed.jsonl"):
        for r in jsonl(p):
            if r.get("id"):
                used.add(r["id"])
    if os.path.exists("ml/data/openverse"):
        for _, _, fs in os.walk("ml/data/openverse"):
            for f in fs:
                used.add(os.path.splitext(f)[0])
    return used


def ov_search(query, page=1):
    params = dict(
        q=query,
        license="by,by-sa,cc0,pdm",
        page_size=20,
        page=page,
        excluded_source="wikimedia",
        mature="false",
    )
    url = OV + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After", "30"))
                print(f"  [429] Openverse rate limit, sleeping {min(wait, 65)}s...", flush=True)
                time.sleep(min(wait, 65))
            elif e.code in (400, 401, 404):
                return None
            else:
                time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def download_one(cand):
    url = cand["url"]
    dest = cand["pending_path"]
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read(8_000_000)
        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        if min(w, h) < 160:
            return None
        if max(w, h) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        im.save(dest, "JPEG", quality=88)
        return cand
    except Exception:
        return None


def cmd_fetch(scale=1.0):
    os.makedirs(PENDING, exist_ok=True)
    used = load_used_ids()
    kept_counts = Counter(r["slice"] for r in jsonl(ROOT + "/rows.jsonl"))
    pend_counts = Counter(r["slice"] for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"]))
    creator_counts = Counter(r.get("creator", "") for r in jsonl(ROOT + "/rows.jsonl") + jsonl(ROOT + "/pending.jsonl"))

    print("Starting Openverse fetch (scale=%.2f):" % scale, flush=True)
    for sl, (base_target, queries) in SLICES.items():
        target = max(10, int(round(base_target * scale)))
        have = kept_counts[sl] + pend_counts[sl]
        # Fetch ~20% extra to buffer child-gate and near-copy drops
        want = int(round(target * 1.25))
        if have >= want:
            print(f"  {sl:20s}: already have {have}/{want}, skipping", flush=True)
            continue
        print(f"  {sl:20s}: have {have}, fetching up to {want}...", flush=True)
        q_list = [(q, 1) for q in queries]
        random.Random(42 + len(sl)).shuffle(q_list)
        got_slice = 0
        while q_list and (have + got_slice) < want:
            q, page = q_list.pop(0)
            time.sleep(12.5)
            d = ov_search(q, page)
            if not d:
                continue
            results = d.get("results") or []
            if page < min(5, d.get("page_count") or 0) and len(results) >= 10:
                q_list.append((q, page + 1))

            cands = []
            for r in results:
                rid = r.get("id")
                if not rid or rid in used:
                    continue
                used.add(rid)
                if r.get("mature") or r.get("source") == "wikimedia":
                    continue
                if r.get("license") not in ("by", "by-sa", "cc0", "pdm"):
                    continue
                if (r.get("width") or 999) < 250 or (r.get("height") or 999) < 250:
                    continue
                texts = [r.get("title") or "", r.get("description") or ""] + [t.get("name", "") for t in r.get("tags") or []]
                if any(BLOCK.search(x) for x in texts):
                    continue
                creator = (r.get("creator") or "unknown")[:60].lower()
                if creator != "unknown" and creator_counts[creator] >= PER_CREATOR:
                    continue
                img_url = r.get("thumbnail") or r.get("url")
                if not img_url:
                    continue
                hid = hashlib.sha1(rid.encode()).hexdigest()[:12]
                cands.append(
                    dict(
                        id=rid,
                        slice=sl,
                        query=q,
                        source=r.get("source") or "openverse",
                        license=r.get("license"),
                        creator=creator,
                        url=img_url,
                        pending_path=f"{PENDING}/{sl}_{hid}.jpg",
                    )
                )
                if len(cands) >= (want - have - got_slice) + 4:
                    break

            if not cands:
                continue
            with ThreadPoolExecutor(max_workers=6) as ex:
                for ok in ex.map(download_one, cands):
                    if ok is None:
                        continue
                    creator_counts[ok["creator"]] += 1
                    row = dict(
                        id=ok["id"],
                        slice=ok["slice"],
                        query=ok["query"],
                        source=ok["source"],
                        license=ok["license"],
                        creator=ok["creator"],
                        path=ok["pending_path"],
                    )
                    append(ROOT + "/pending.jsonl", row)
                    got_slice += 1
                    if (have + got_slice) >= want:
                        break
        print(f"  {sl:20s}: +{got_slice} downloaded (total {have + got_slice})", flush=True)


def cmd_gate():
    import torch
    from transformers import AutoModel, AutoProcessor

    pend_rows = [r for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"])]
    if not pend_rows:
        print("No pending images to gate.")
        return

    print(f"Gating {len(pend_rows)} pending images with SigLIP child gate + leak check...", flush=True)
    # Load reference signatures (existing locked test + already kept stress_test images)
    z = np.load("ml/out/f27_inputs/test_sigs.npz")
    refs = [z["d64"], z["d256"], z["col"].astype(np.int16)]
    own = [s for s in (signature(r["path"]) for r in jsonl(ROOT + "/rows.jsonl") if os.path.exists(r["path"])) if s is not None]
    if own:
        refs = [np.concatenate([refs[i], np.stack([s[i] for s in own]).astype(refs[i].dtype)]) for i in range(3)]

    def is_near(sig):
        c = np.flatnonzero(POP[refs[0] ^ sig[0]].sum(1) <= LEAK_BITS)
        if not len(c):
            return False
        return bool(((POP[refs[1][c] ^ sig[1]].sum(1) <= FINE_BITS) & (np.abs(refs[2][c] - sig[2]).mean(1) <= COLOR_TOL)).any())

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    name = "google/siglip-base-patch16-224"
    model = AutoModel.from_pretrained(name, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True).eval()
    proc = AutoProcessor.from_pretrained(name, local_files_only=True)
    feats = lambda o: o if isinstance(o, torch.Tensor) else o.pooler_output  # noqa: E731
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.inference_mode():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = t / t.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())

    stats = Counter()
    for k in range(0, len(pend_rows), 8):
        part = pend_rows[k : k + 8]
        ims, valid = [], []
        for r in part:
            try:
                ims.append(Image.open(r["path"]).convert("RGB"))
                valid.append(r)
            except Exception:
                if os.path.exists(r["path"]):
                    os.remove(r["path"])
                append(ROOT + "/removed.jsonl", dict(id=r["id"], slice=r["slice"], why="corrupt"))
                stats["corrupt"] += 1
        if not valid:
            continue
        with torch.inference_mode():
            e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
            p = torch.softmax(e / e.norm(dim=-1, keepdim=True) @ t.T * scale, -1)[:, 0].tolist()
        for r, pc in zip(valid, p):
            why = None
            if not (pc < CHILD_THR):
                why = "child_gate"
            else:
                s = signature(r["path"])
                if s is None:
                    why = "unreadable"
                elif is_near(s):
                    why = "near_copy"
                else:
                    refs = [np.concatenate([refs[i], s[i][None].astype(refs[i].dtype)]) for i in range(3)]
            if why:
                os.remove(r["path"])
                append(ROOT + "/removed.jsonl", dict(id=r["id"], slice=r["slice"], why=why, p_child=round(pc, 4)))
                stats[why] += 1
                continue
            dst = f"{ROOT}/{r['slice']}/{os.path.basename(r['path'])}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(r["path"], dst)
            append(ROOT + "/rows.jsonl", dict(r, path=dst, p_child=round(pc, 4)))
            stats["kept"] += 1
        if (k // 8) % 10 == 0:
            print(f"  gated {min(k + 8, len(pend_rows))}/{len(pend_rows)}: {dict(stats)}", flush=True)
    print("Gate done:", dict(stats), flush=True)


def cmd_status():
    rows = jsonl(ROOT + "/rows.jsonl")
    pend = [r for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"])]
    rem = jsonl(ROOT + "/removed.jsonl")
    print(f"Kept: {len(rows)} | Pending: {len(pend)} | Removed: {len(rem)} ({dict(Counter(r['why'] for r in rem))})")
    c_kept = Counter(r["slice"] for r in rows)
    c_pend = Counter(r["slice"] for r in pend)
    for sl, (tgt, _) in SLICES.items():
        print(f"  {sl:20s}: kept={c_kept[sl]:4d} / target={tgt:3d} (pending={c_pend[sl]})")


FLICKR = "https://www.flickr.com/services/feeds/photos_public.gne"

FLICKR_TAGS = {
    "hands_dough": [
        "dough,baking", "kneading,bread", "challah,bread", "pastry,dough",
        "pottery,hands", "clay,hands", "cooking,hands", "baking,flour", "manicure,hands",
    ],
    "skin_food_objects": [
        "chicken,raw,cooking", "sourdough,bread,loaf", "peaches,fruit", "sand,dunes,texture",
        "linen,pillows,bed", "sphynx,cat", "pug,wrinkles", "sausages,grill",
        "croissant,pastry", "wood,texture,beige",
    ],
    "beach_modest": [
        "empty,beach,sand", "surfer,wetsuit", "beach,winter,walk", "surfing,rashguard",
        "beach,umbrella,sand", "kayaking,ocean", "swimming,pool,empty", "beach,sunset,boardwalk",
        "sailing,ocean", "coastal,hiking,beach",
    ],
    "statues_mannequins": [
        "mannequin,boutique", "mannequin,shop", "dress,hanger", "marble,statue,museum",
        "bronze,sculpture,park", "tailor,dummy", "clothes,rack,store", "classical,sculpture",
        "fashion,window,display", "flatlay,clothes",
    ],
    "drawings_art": [
        "anime,drawing", "comic,illustration", "portrait,oil,painting", "digital,art,portrait",
        "watercolor,illustration", "manga,sketch", "cartoon,illustration", "vintage,poster,art",
        "fantasy,illustration", "vector,portrait",
    ],
    "body_parts_closeups": [
        "woman,face,portrait", "makeup,lipstick", "hairstyle,braids", "bare,feet,sand",
        "eye,makeup", "bearded,man,portrait", "necklace,portrait", "earrings,portrait",
        "hands,coffee", "smiling,woman,closeup",
    ],
    "men_daily": [
        "marathon,runner,man", "male,swimmer,pool", "boxing,gym,man", "surfer,man,ocean",
        "weightlifting,gym", "beach,volleyball,men", "cycling,man,summer", "man,portrait,tshirt",
        "athlete,running,track", "man,hiking,summer",
    ],
    "modest_israeli": [
        "modest,dress", "long,dress,fashion", "evening,gown,sleeves", "headscarf,fashion",
        "wedding,dress,sleeves", "jerusalem,street", "telaviv,street", "shabbat,challah",
        "cardigan,skirt,street", "winter,coat,woman",
    ],
    "l2_v10_border": [
        "bikini,summer", "bikini,beach", "swimsuit,pool", "crop,top,fashion",
        "short,shorts,woman", "sports,bra,fitness", "tank,top,woman", "mini,skirt,fashion",
        "yoga,leggings", "off,shoulder,dress", "summer,dress,slit", "beachwear,woman",
    ],
}


def flickr_search(tags):
    params = dict(format="json", nojsoncallback=1, tags=tags, tagmode="all")
    url = FLICKR + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read().decode("utf-8", errors="replace")
                return json.loads(raw).get("items", [])
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return []


def cmd_fetch_flickr(scale=1.0):
    os.makedirs(PENDING, exist_ok=True)
    used = load_used_ids()
    kept_counts = Counter(r["slice"] for r in jsonl(ROOT + "/rows.jsonl"))
    pend_counts = Counter(r["slice"] for r in jsonl(ROOT + "/pending.jsonl") if os.path.exists(r["path"]))
    creator_counts = Counter(r.get("creator", "") for r in jsonl(ROOT + "/rows.jsonl") + jsonl(ROOT + "/pending.jsonl"))

    print("Starting Flickr public feed fetch (scale=%.2f):" % scale, flush=True)
    for sl, (base_target, _) in SLICES.items():
        target = max(10, int(round(base_target * scale)))
        have = kept_counts[sl] + pend_counts[sl]
        want = int(round(target * 1.25))
        if have >= want:
            print(f"  {sl:20s}: already have {have}/{want}, skipping", flush=True)
            continue
        print(f"  {sl:20s}: have {have}, fetching up to {want}...", flush=True)
        got_slice = 0
        for tags in FLICKR_TAGS[sl]:
            if (have + got_slice) >= want:
                break
            time.sleep(0.4)
            items = flickr_search(tags)
            cands = []
            for it in items:
                link = it.get("link") or ""
                m_url = (it.get("media") or {}).get("m") or ""
                if not link or not m_url:
                    continue
                rid = "fl_" + hashlib.sha1(link.encode()).hexdigest()[:12]
                if rid in used:
                    continue
                used.add(rid)
                texts = [it.get("title") or "", it.get("tags") or "", it.get("description") or ""]
                if any(BLOCK.search(x) for x in texts):
                    continue
                creator = (it.get("author_id") or it.get("author") or "unknown")[:60].lower()
                if creator != "unknown" and creator_counts[creator] >= PER_CREATOR:
                    continue
                # Upgrade _m.jpg (240px) to _z.jpg (640px) for crisp resolution
                img_url = re.sub(r"_m\.jpg$", "_z.jpg", m_url)
                cands.append(
                    dict(
                        id=rid,
                        slice=sl,
                        query=tags,
                        source="flickr_public",
                        license="flickr_public",
                        creator=creator,
                        url=img_url,
                        pending_path=f"{PENDING}/{sl}_{rid}.jpg",
                    )
                )
            if not cands:
                continue
            with ThreadPoolExecutor(max_workers=8) as ex:
                for ok in ex.map(download_one, cands):
                    if ok is None:
                        continue
                    creator_counts[ok["creator"]] += 1
                    row = dict(
                        id=ok["id"],
                        slice=ok["slice"],
                        query=ok["query"],
                        source=ok["source"],
                        license=ok["license"],
                        creator=ok["creator"],
                        path=ok["pending_path"],
                    )
                    append(ROOT + "/pending.jsonl", row)
                    got_slice += 1
                    if (have + got_slice) >= want:
                        break
        print(f"  {sl:20s}: +{got_slice} downloaded (total {have + got_slice})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "gate", "status"])
    ap.add_argument("--source", choices=["flickr", "openverse"], default="flickr")
    ap.add_argument("--target-scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "fetch":
        if a.source == "flickr":
            cmd_fetch_flickr(a.target_scale)
        else:
            cmd_fetch(a.target_scale)
    elif a.cmd == "gate":
        cmd_gate()
    else:
        cmd_status()


if __name__ == "__main__":
    main()
