"""Label public images with Gemini using the agreed exposure classes (docs/ml-modesty-plan.md §4).

Public dataset images, and the developer's OWN phone dumps (allowed by the developer, Dec 2026).
Never images from other users: user builds never upload anything (spec 6.2.2).
The key comes from the GEMINI_API_KEY environment variable and is sent as a header, never in a URL.

    ml/.venv/Scripts/python -I ml/label_gemini.py ml/data/openimages/img --out ml/data/openimages/labels_gemini.jsonl

Results are cached per image (sha1 of the bytes + model + prompt version), so re-runs only label
what is missing. Images with a minor (or unclear age) are kept in the file but marked drop=true.
"""
import argparse
import base64
import glob
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT_VERSION = 1
PROMPT = """You label images for a content filter used by religious users who choose how much to hide.
Look at every person in the image. Answer for the MOST exposed adult woman and the MOST exposed adult man.

women (most exposed woman):
- none: no woman visible (or only too small/blurry to judge)
- modest: none of the categories below apply (e.g. long or elbow sleeves, skirt/pants/dress at or below the knee; long pants count as modest)
- casual: short-sleeved t-shirt or top; or a regular skirt, dress, pants or shorts ending above the knee
- revealing: swimwear; underwear or lingerie; very short shorts or mini skirt; bare midriff / crop top; sleeveless top, tank top or bare shoulders; strapless; deep cleavage / low neckline; see-through clothing
- nude: exposed breasts, genitals or buttocks (full or partial nudity)

men (most exposed man):
- none: no man visible
- dressed: wearing a shirt and pants or shorts
- partial: shirtless; swim trunks; underwear only
- nude: exposed genitals or buttocks

Rules: when between two categories choose the MORE exposed one. Judge only what is visible.
minor: "yes" if any person who looks under 18 appears, "unclear" if you cannot tell for a main person, else "no".
note: at most 12 words describing the deciding garment."""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "women": {"type": "STRING", "enum": ["none", "modest", "casual", "revealing", "nude"]},
        "men": {"type": "STRING", "enum": ["none", "dressed", "partial", "nude"]},
        "minor": {"type": "STRING", "enum": ["no", "yes", "unclear"]},
        "note": {"type": "STRING"},
    },
    "required": ["women", "men", "minor", "note"],
    "propertyOrdering": ["women", "men", "minor", "note"],
}
# v2: objective "which skin is visible" questions; the class is derived in code (derive_v2), so the
# level boundaries can change without relabeling. See docs/ml-modesty-plan.md section 4.
PROMPT_V2 = """You label images for a content filter. Answer factual questions about what is VISIBLE.
Consider only adult people who are large enough to see their clothing (ignore tiny profile avatars,
icons and people smaller than about 1/6 of the image height). For each question answer true if it
holds for ANY such woman (or man, for the men questions).

woman_visible: "none" (no woman, or only tiny ones), "face_only" (a woman is visible but only her face/neck/hair, no clothing below the collarbone), "yes".
nudity: exposed female breasts/nipples, genitals or buttocks.
swimwear_or_underwear: wearing a bikini, swimsuit, bra, lingerie or underwear as visible outerwear.
belly_skin: bare skin of the stomach/midriff is visible.
shoulder_skin: bare shoulders are visible (sleeveless, tank top, spaghetti straps, strapless, off-the-shoulder, one-shoulder).
cleavage: the cleft between the breasts is visible (low or plunging neckline).
upper_thigh_skin: bare thigh skin is visible above mid-thigh (very short shorts, mini skirt, high slit).
upper_arm_skin: bare skin between the shoulder and the elbow is visible (short sleeves or no sleeves).
above_knee: the knee or the thigh is visible (skirt, dress or shorts end at or above the knee).
man_visible: an adult man (large enough) is visible.
man_partial: a man is shirtless, or in swim trunks or underwear.
man_nude: a man's genitals or buttocks are exposed.
minor: "yes" if any person who looks under 18 appears, "unclear" if you cannot tell for a main person, else "no".
note: at most 12 words on the deciding detail."""

BOOLS_V2 = ["nudity", "swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin",
            "upper_arm_skin", "above_knee", "man_visible", "man_partial", "man_nude"]
SCHEMA_V2 = {
    "type": "OBJECT",
    "properties": dict(
        {"woman_visible": {"type": "STRING", "enum": ["none", "face_only", "yes"]}},
        **{b: {"type": "BOOLEAN"} for b in BOOLS_V2},
        minor={"type": "STRING", "enum": ["no", "yes", "unclear"]},
        note={"type": "STRING"},
    ),
    "required": ["woman_visible", *BOOLS_V2, "minor", "note"],
    "propertyOrdering": ["woman_visible", *BOOLS_V2, "minor", "note"],
}


def derive_v2(a):
    """Visible-skin answers -> classes. Level 2 = revealing, level 3 = casual (plan section 4)."""
    if a["woman_visible"] == "none":
        women = "none"
    elif a["nudity"]:
        women = "nude"
    elif any(a[k] for k in ("swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin")):
        women = "revealing"
    elif a["upper_arm_skin"] or a["above_knee"]:
        women = "casual"
    else:
        women = "modest"  # includes face_only
    men = "nude" if a["man_nude"] else "partial" if a["man_partial"] else "dressed" if a["man_visible"] else "none"
    return women, men


PROMPTS = {1: (PROMPT, SCHEMA), 2: (PROMPT_V2, SCHEMA_V2)}
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


def call(model, key, img_bytes, thinking=True, version=1):
    prompt, schema = PROMPTS[version]
    gen = {"responseMimeType": "application/json", "responseSchema": schema, "temperature": 0}
    if thinking:
        gen["thinkingConfig"] = {"thinkingLevel": "low"}
    body = {
        "contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_bytes).decode()}},
            {"text": prompt},
        ]}],
        "generationConfig": gen,
    }
    req = urllib.request.Request(API.format(model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def label_one(path, model, key, version=1):
    data = open(path, "rb").read()
    sha = hashlib.sha1(data).hexdigest()
    thinking = True
    for attempt in range(6):
        try:
            resp = call(model, key, data, thinking, version)
            cands = resp.get("candidates") or []
            usage = resp.get("usageMetadata", {})
            if not cands or "content" not in cands[0]:
                reason = (resp.get("promptFeedback") or {}).get("blockReason") or (cands[0].get("finishReason") if cands else "empty")
                return dict(blocked=str(reason), drop=True, usage=usage), sha
            out = json.loads(cands[0]["content"]["parts"][-1]["text"])
            if version == 2:
                out["women"], out["men"] = derive_v2(out)
            out["drop"] = out.get("minor") != "no"
            out["usage"] = usage
            return out, sha
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 400 and thinking and "thinking" in msg.lower():
                thinking = False  # model without thinking levels
                continue
            if e.code in (429, 500, 503) and attempt < 5:
                time.sleep(2 ** attempt + 1)
                continue
            if e.code == 402:  # prepaid credits depleted: stop everything, write nothing
                print("Gemini credits depleted (402). Stopping.", flush=True)
                os._exit(2)
            return dict(error=f"{e.code} {msg}"), sha  # an API error is not a label: never drop
        except Exception as e:  # noqa: BLE001
            if attempt < 5:
                time.sleep(2 ** attempt)
                continue
            return dict(error=str(e)[:300]), sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3.6-flash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt-version", type=int, default=PROMPT_VERSION, choices=sorted(PROMPTS))
    args = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is not set")
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["id"], r["model"], r["prompt_version"]))
    paths = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    todo = [p for p in paths
            if (os.path.splitext(os.path.basename(p))[0], args.model, args.prompt_version) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(paths)} images, {len(todo)} to label with {args.model}")
    tin = tout = n = 0
    with open(args.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        for p, (res, sha) in zip(todo, ex.map(lambda p: label_one(p, args.model, key, args.prompt_version), todo)):
            res.update(id=os.path.splitext(os.path.basename(p))[0], sha1=sha, model=args.model,
                       prompt_version=args.prompt_version)
            u = res.pop("usage", {}) or {}
            tin += u.get("promptTokenCount", 0)
            tout += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if "error" in res:
                print("error", res["id"], res["error"][:160])
    print(f"labeled {n}; tokens in={tin} out(incl. thinking)={tout}"
          f" (~{tin / max(n, 1):.0f} in / {tout / max(n, 1):.0f} out per image)")


if __name__ == "__main__":
    main()
