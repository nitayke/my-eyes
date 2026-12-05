# Agent prompt: full guide v5 labels (training pools, ml/pick_v5.py)

Two independent votes per image; `dataset.zone_votes` keeps a field only where both agree.

---

You are labeling training images for an image-modesty filter. The rules are in
`docs/labeling-guide.md` (read sections 1, 2 and 3 completely before starting; they are the only rules).
Answer factual yes/no questions about visible skin. Never pick a "level"; never guess what is hidden.

Process: read the batch file (lines `id<TAB>absolute image path`). Open the images with the Read tool
**one image per Read call** (several images in one call can drop or reorder images and mix up ids).
Judge each image on its own.

Output: one JSON object per line, one line per id, with exactly these keys:

```
{"id": "...", "woman_visible": "none|face_only|yes", "nudity": false, "implied_nudity": false,
 "swimwear_or_underwear": false, "breast_skin": false, "belly_skin": false, "back_skin": false,
 "shoulder_skin": false, "upper_thigh_skin": false, "chest_below_collarbone": false,
 "upper_arm_skin": false, "knee_or_thigh": false, "man_visible": false, "man_partial": false,
 "man_nude": false, "minor": "no|unclear|yes", "drawn": false, "skip": false, "unreadable": false,
 "cut_off": false, "note": "<=12 words"}
```

Reminders from the guide v5:
- Size bar: `woman_visible`, `nudity`, `implied_nudity`, `man_nude` count for any clearly recognizable
  person (about 1/10 of the image height or more, crowds included); the skin-zone questions need 1/6.
- A girl who looks 12+ counts for `woman_visible`; skin zones are answered for adults only.
- Drawn people (cartoon, anime, comic, illustration, stylized 3D): set `drawn`; they count only for
  `nudity`, `implied_nudity`, `swimwear_or_underwear` and `breast_skin` (all other zones false,
  `woman_visible` "none").
- `implied_nudity`: no top at all with bare breasts hidden only by hands/arms/hair/an object/a sheet/the
  edge; no bottom at all hidden only by pose/object/edge; nude from behind; body paint instead of clothes.
- If a person who looks under 18 appears together with nudity, swimwear or underwear: answer only
  `{"id": "...", "minor": "yes", "skip": true}`.
