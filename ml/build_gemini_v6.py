"""Labeling batches for Gemini with guide v6 (23 Dec 2026).

Part A (ids a####): the 150 leggings-likeliest person regions of locked v5 phone4, for locked v6. The user keeps the
one Sonnet vote (23 Dec): the merge takes ONLY `leggings_no_skirt` from these labels.
Part B (ids b####): training regions (ml/data/phone_train) with a modestly dressed woman, the leggings-likely ones
first (SigLIP text ranking), for teacher ft10.

    ml/.venv/Scripts/python -I ml/build_gemini_v6.py

Writes ml/out/gemini_v6/{TASK.md, batch_A*.txt, batch_B*.txt, img/, map.json}. Images get neutral names (the original
names carry the search query). Public search results only: no WhatsApp or Facebook regions, no nude rows.
"""
import json
import os
import random
import shutil

import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "ml/out/gemini_v6"
PART = 150
N_LEG, N_RANDOM = 1200, 300
N_TEST = 150
PROMPTS = ["a photo of a woman wearing leggings", "a photo of a woman wearing yoga pants",
           "a photo of a woman wearing tights without a skirt", "a woman in tight sportswear leggings at the gym"]


def leggings_order(paths):
    """Indices of `paths`, the likeliest leggings first (cached SigLIP vectors vs text prompts)."""
    import torch
    from transformers import AutoModel, AutoProcessor
    c = np.load("ml/out/emb_siglip.npz", allow_pickle=False)
    emb = c["emb"]
    ix = {p.replace("\\", "/"): i for i, p in enumerate(c["paths"])}
    name = "google/siglip-base-patch16-224"
    model, proc = AutoModel.from_pretrained(name, use_safetensors=True).eval(), AutoProcessor.from_pretrained(name)
    with torch.no_grad():
        t = model.get_text_features(**proc(text=PROMPTS, padding="max_length", max_length=64, return_tensors="pt"))
        t = getattr(t, "pooler_output", t)
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    x = emb[[ix[p] for p in paths]].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.argsort(-(x @ t.T).max(1))


def part_a():
    p_person = {m["id"]: m["p_person"] for m in json.load(open("apps/android-spike/tools/build/v4_label/manifest.json"))}
    rows = []
    for line in open("ml/locked_test_v5.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["set"] != "phone4" or r["cat"] == "nude":
            continue
        rid = os.path.splitext(os.path.basename(r["path"]))[0]
        if r["cat"] == "no_person" and p_person.get(rid, 0) <= 0.5:
            continue
        rows.append(r)
    order = leggings_order([r["path"] for r in rows])
    rows = [rows[i] for i in order[:N_TEST]]
    return [dict(src=r["path"], sha1=r["sha1"], part=r["part"]) for r in rows]


def part_b():
    pack = json.load(open("ml/data/phone_train/pack.json", encoding="utf-8"))
    pool = [r for r in pack
            if r["soft_t_woman"] >= 0.5 and r["soft_t_nude"] < 0.2 and r["soft_t_strong"] < 0.5
            and not os.path.basename(r["path"]).startswith(("wa_", "fb_", "d_wa_", "d_fb_"))
            and os.path.exists(r["path"])]
    order = leggings_order([r["path"] for r in pool])
    pick = [pool[i] for i in order[:N_LEG]]
    rest = [pool[i] for i in order[N_LEG:]]
    pick += random.Random(0).sample(rest, min(N_RANDOM, len(rest)))
    print(f"part B pool {len(pool)} women regions, picked {len(pick)}")
    return [dict(src=r["path"]) for r in pick]


TASK = """# Task: label phone-screen regions (guide v6) for an image-modesty filter

You are labeling crops of a phone screen (public search results: YouTube, TikTok, Google Images, shops, Wikimedia
Commons) for an on-device image-modesty filter. You answer factual yes/no questions about visible skin and one
clothing item. You never pick a "level" and never guess what is hidden.

**Why this file is strict:** a previous labeler wrote labels for images it had not actually seen, and labels got
shifted onto the wrong images. All of them were thrown away. Following "How to work" is more important than finishing.

## Your part

The parts are `batch_<NAME>.txt` -> `labels_<NAME>.jsonl`, all in `{root}`. The names are: {names}.
You were told which part is yours; if not, ask before starting. Work ONLY on your part. Each input line is
`id<TAB>absolute image path`. Label every line, in order. If your output file already exists, do not start over:
continue after the last id it contains.

## Before you start

Read `{guide}`, sections 1, 2 and 3, completely. They are the rules. The reminders below do not replace them.

## How to work (mandatory, for every single image)

1. Take the next line of your input list. Note its `id` and path.
2. Open THAT path, alone, in its own view call. Never open several images in one call or ahead of time.
3. Look at the whole image, edges included: small people, background people and people cut by the edge count.
4. Write `seen`: what is actually in the image, in your own words, before deciding any field.
5. Decide the fields from what you see and append exactly one line for this id to your output file.
6. Only then go to the next line.

Stop rules:
- If an image does not show, or you are not sure the picture belongs to this id, do not guess: write the line with
  `"unreadable": true`, `"note": "could not open"`. If this happens 3 times in a row, STOP and report it.
- If your tool says it removed or dropped images from the conversation (an image limit), stop labeling, report the
  last id you wrote, and end. A new session will continue from there.
- Never label an image you did not see in this step. Never fix or rewrite earlier lines from memory.
- If you refuse to look at an image (content policy), write `"unreadable": true`, `"note": "refused"` and go on.
- Do not write a script or a program that produces labels. Do not look at other label files or model scores.

## Output format

One JSON object per line, with exactly these keys (booleans are JSON `true`/`false`):

```
{{"id": "...", "seen": "<= 20 words", "woman_visible": "none|face_only|yes",
 "nudity": false, "implied_nudity": false, "swimwear_or_underwear": false, "breast_skin": false,
 "belly_skin": false, "back_skin": false, "shoulder_skin": false, "upper_thigh_skin": false,
 "chest_below_collarbone": false, "upper_arm_skin": false, "knee_or_thigh": false, "leggings_no_skirt": false,
 "man_visible": false, "man_partial": false, "man_nude": false, "minor": "no|unclear|yes", "drawn": false,
 "skip": false, "unreadable": false, "cut_off": false, "note": "<= 12 words: your hardest call"}}
```

## Reminders (the guide decides)

- Size bar: `woman_visible`, `nudity`, `implied_nudity`, `man_nude` count for any recognizable person about 1/10 of
  the image height or more. The skin-zone and clothing questions need about 1/6.
- The most exposed counted woman decides: each question is "true for ANY counted woman". A grid of several photos is
  one image: any woman in it counts. Skin zones are answered for adults only.
- `leggings_no_skirt` (new): a woman wears leggings, yoga pants or tights (opaque or sheer) as the visible lower
  layer, with NO skirt, dress or long top reaching at least mid-thigh over them. Trousers and jeans are false, even
  skin-tight ones. Legs not visible: false. Look for this on every woman.
- Shoulder top bare (sleeveless, straps, strapless) is `shoulder_skin`; a cap sleeve covering it is not.
- `chest_below_collarbone`: skin more than two fingers below the collarbones, including every strapless top.
- Sheer or mesh counts as visible skin; opaque tights and body-colored fabric do not count as skin.
- Drawn people: set `drawn`; only `nudity`, `implied_nudity`, `swimwear_or_underwear`, `breast_skin` may be true and
  `woman_visible` is "none".
- A region with only UI, text or objects: `woman_visible` "none", all false, `unreadable` false.
- `unreadable`: only if a person may be there but no question can be answered. A cut photo is not unreadable: answer
  for the part you see and set `cut_off`.
- A person who looks under 18 together with swimwear, underwear or nudity: write only
  `{{"id": "...", "minor": "yes", "skip": true}}` and move on without describing the image.

## Rules

Do not upload, copy, share, create or edit images. Do not change any other file.

## When done

Check that your output has one valid JSON line per input line, with every id exactly once. Fix format problems only.
Report: lines written, `unreadable` (and how many "could not open"/"refused"), `skip`, `leggings_no_skirt` true.
"""


def main():
    if os.path.exists(f"{OUT}/map.json"):
        raise SystemExit(f"{OUT} already built")
    os.makedirs(f"{OUT}/img", exist_ok=True)
    mapping, names = {}, []
    for letter, rows in (("A", part_a()), ("B", part_b())):
        items = []
        for i, r in enumerate(rows, 1):
            rid = f"{letter.lower()}{i:04d}"
            dst = f"{OUT}/img/{rid}.jpg"
            shutil.copyfile(r["src"], dst)
            mapping[rid] = r
            items.append(f"{rid}\t{os.path.abspath(dst)}")
        for n, k in enumerate(range(0, len(items), PART), 1):
            names.append(f"{letter}{n:02d}")
            with open(f"{OUT}/batch_{names[-1]}.txt", "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(items[k:k + PART]) + "\n")
        print(f"part {letter}: {len(items)} images")
    with open(f"{OUT}/TASK.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(TASK.format(root=os.path.abspath(OUT), guide=os.path.abspath("docs/labeling-guide.md"),
                            names=", ".join(names)))
    json.dump(mapping, open(f"{OUT}/map.json", "w", encoding="utf-8"))
    print("parts:", " ".join(names))


if __name__ == "__main__":
    main()
