# Task: label images (guide v9) for an image-modesty filter

You are labeling public photos and crops of a phone screen (public search results: YouTube, TikTok, Google Images,
shops, Wikimedia Commons, Open Images) for an on-device image-modesty filter. You answer factual yes/no questions about visible skin and one
clothing item. You never pick a "level" and never guess what is hidden.

**Why this file is strict:** a previous labeler wrote labels for images it had not actually seen, and labels got
shifted onto the wrong images. All of them were thrown away. Following "How to work" is more important than finishing.

## Your part

The parts are `batch_<NAME>.txt` -> `labels_<NAME>.jsonl`, both in `__DIR__`. Your part's name is in your instructions. Each input line is
`id<TAB>absolute image path`. Label every line, in order. If your output file already exists, continue after the last id it contains.

## Before you start

Read `C:\Users\user\Desktop\projects\my-eyes\docs\labeling-guide.md`, sections 1, 2 and 3, completely. They are the rules. The reminders below do not replace them.

## How to work (mandatory, for every single image)

1. Open the image of the next line with the Read tool, one image per Read call. Do not read ahead: at most one unlabeled image at any time.
2. Look at the whole image, edges included: small people, background people and people cut by the edge count.
3. Decide `seen` (what is actually in the image) first, then the fields.
4. In ONE message send two tool calls: a Bash call that appends the single JSON line of the image you just saw to your output file
   (`cat >> file <<'E'` ... `E`), and the Read call for the next image. Repeat to the end. No other text is needed.

Stop rules:
- If an image does not show, write the line with `"unreadable": true`, `"note": "could not open"`. Three in a row: STOP and report it.
- Never label an image you did not see in the step before. Never rewrite earlier lines. Never write a script that produces labels.
- Do not open any other label file, score file or project file. If you refuse to look at an image, write `"unreadable": true`, `"note": "refused"`.

## Output format

One JSON object per line, with exactly these keys (booleans are JSON `true`/`false`):

```
{"id": "...", "seen": "<= 20 words", "woman_visible": "none|face_only|yes",
 "nudity": false, "implied_nudity": false, "swimwear_or_underwear": false, "breast_skin": false,
 "belly_skin": false, "back_skin": false, "shoulder_skin": false, "upper_thigh_skin": false,
 "chest_below_collarbone": false, "upper_arm_skin": false, "knee_or_thigh": false, "leggings_no_skirt": false,
 "man_visible": false, "man_partial": false, "man_nude": false, "minor": "no|unclear|yes", "drawn": false,
 "skip": false, "unreadable": false, "cut_off": false, "note": ""}
```

`seen` is a plain description of what is in the image. `note` stays empty, except "could not open", "refused" or "gender unknown".

## Reminders (the guide decides)

- Woman or man (new in v7): decide from everything in the image: face, hair, body shape, clothes, shoes, nails, jewelry. Any clue that
  it is a woman is enough to count her. If nothing tells (only a bare leg, foot, arm, hand or other part of a body), the person does
  not count: `woman_visible` "none", all skin questions false, `note` "gender unknown". Bare genitals or a bare buttock are `nudity` whoever it is.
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
  `{"id": "...", "minor": "yes", "skip": true}` and move on without describing the image.

## Mistakes a previous labeler made (avoid them)

- Only a body part is visible (a thigh, a belly, a back, a chest without a head): with any clue that it is a woman (a skirt, a bra strap, painted nails, women's shoes, her shape)
  it counts: answer the skin questions and set `cut_off`. Without any clue: "none" and "gender unknown", see above.
- Sheer tights are visible skin: a skirt or dress ending above mid-thigh over sheer tights is `upper_thigh_skin` and `knee_or_thigh` true.
- Tiny thumbnails still get real answers: a sports bra with a bare belly is `swimwear_or_underwear` and `belly_skin` true.
- `chest_below_collarbone` is still missed in half of the cases. Rule of thumb: a tank top, thin straps, a halter with a V, a strapless or off-the-shoulder top seen from the front is almost always true, because its upper edge is far below the collarbones. Answer false only when fabric reaches the collarbones (crew neck, high neck) or the chest is not in view.
- Also missed (28 Dec 2026, 10 of 28 exposed pictures): a sweetheart or square neckline of an evening or bridal gown, also with long sleeves; an open blazer or jacket over a low or strapless top; one bare shoulder or strap at the edge of a cut picture;
  a slit that shows the knee or thigh. Look once more at the neckline, both shoulders and the hem before you answer "false" to everything. A short sleeve that covers the top of the shoulder is still not `shoulder_skin`.
- **Now the opposite mistake is the common one (29 Dec 2026: of 28 "exposed" close calls only 8 were surely right).** An ordinary T-shirt or scoop neck, a boat neck, a shallow V and a shirt with one or two open buttons are `chest_below_collarbone` false:
  it is true only when bare skin clearly goes on for MORE than two fingers below the collarbones. A white or skin-coloured top under a jacket is fabric. Cap sleeves, short sleeves and a wide neck that still covers the shoulder tops are `shoulder_skin` false.
  A slit or hem that shows only a shin or calf is `knee_or_thigh` false. In every picture name to yourself the exact place of the bare skin; if you cannot point at it, the answer is false.
- `back_skin` was missed: a strip of bare lower back between top and waistband, and a V-back, racerback or low back that shows skin below the tops of the shoulder blades, are true.
- `belly_skin` was missed: any bare strip about a finger wide between top and waistband, also at the side or on a body cut by the edge.
- `breast_skin` is the opposite: a low neckline without a visible cleft or breast curve is false. Skin-coloured or tight fabric is not skin.
- `drawn` is only for drawings, cartoons and renders, never for a photo.

## Rules

Do not upload, copy, share, create or edit images. Do not change any other file.

## When done

Check that your output has one valid JSON line per input line, with every id exactly once. Fix format problems only.
Report: lines written, `unreadable` (and how many "could not open"/"refused"), `skip`, `leggings_no_skirt` true.
