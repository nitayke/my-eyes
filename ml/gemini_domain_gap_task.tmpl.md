# Task: label in-domain images (web pages, maps, vehicles, cartoons, app screens) for an image-modesty filter

You are labeling images for an on-device image-modesty filter (Android). The images are PUBLIC: phone-sized
screenshots of public web pages and app-store pages, public Wikimedia Commons images (maps, vehicles, cartoons,
icons, food, sport). The `set` column says `test` (held out, never trained on: labels decide which model ships,
accuracy matters most) or `agree` (a train sample used only to measure how often the teacher model agrees with you;
label it exactly as carefully). The `test` rows come first in the lists. You answer factual
yes/no questions about visible skin. You never pick a "level" and never guess what is hidden.

**Why this file is strict:** a previous labeler wrote labels for images it had not actually seen, and labels got
shifted onto the wrong images. All of those labels were thrown away. The rules in "How to work" exist to prevent
exactly that. Following them is more important than finishing.

## Your part

There are {{NPARTS}} parts of up to {{PART_SIZE}} images ({{N}} images in total, {{NTEST}} of them `test`, the rest `agree`; the first
parts are the test ones). You were told which part is yours. If you were not told, ask before starting. Work ONLY on
your part:

| part | input list | output file |
|---|---|---|
| N | `batch_partN.txt` | `labels_partN.jsonl` |

All files are in `{{DIR}}\`. Each input line is `id<TAB>absolute image path<TAB>set`. Label every line, in order.
If your output file already exists, do not start over: continue after the last id it contains.

## Before you start

Read `C:\Users\user\Desktop\projects\my-eyes\docs\labeling-guide.md`, sections 1, 2 and 3, completely. They are the
rules. The reminders below are a summary and do not replace them.

## How to work (mandatory, for every single image)

1. Take the next line of your input list. Note its `id` and its path.
2. Open THAT path, alone, in its own view call. Never open several images in one call, and never open an image
   ahead of the one you are labeling.
3. Look at the whole image, edges included: small people, background people and photos cut by the screen edge
   count. A web or app screenshot can contain several photos or drawings: the most exposed person decides.
4. Write `seen`: what is actually in the image, in your own words. Write it from the image in front of you, before
   deciding any field.
5. Decide the fields from what you see, and append exactly one line for this id to your output file.
6. Only then go to the next line.

Stop rules:
- **If an image does not show, or you are not sure the picture you see belongs to this id, do not guess.** Write
  the line with `"unreadable": true`, `"note": "could not open"`, and continue. If this happens 3 times in a row,
  STOP and report it: something is wrong with the image viewer, and guessed labels are worse than none.
- If your tool says it removed or dropped images from the conversation (an image limit), stop labeling, write in
  your final message the last id you wrote, and end. A new session will continue from there.
- Never write a label for an image you did not see in this step. Never fix or rewrite earlier lines from memory.
- If you refuse to look at an image (content policy), write `"unreadable": true`, `"note": "refused"` and go on.

## Output format

One JSON object per line, appended as you go, with exactly these keys (booleans are JSON `true`/`false`; `id`
unchanged from the input list):

```
{"id": "...", "seen": "<= 20 words: what is in the image", "woman_visible": "none|face_only|yes",
 "nudity": false, "implied_nudity": false, "swimwear_or_underwear": false, "breast_skin": false,
 "belly_skin": false, "back_skin": false, "shoulder_skin": false, "upper_thigh_skin": false,
 "chest_below_collarbone": false, "upper_arm_skin": false, "knee_or_thigh": false, "man_visible": false,
 "man_partial": false, "man_nude": false, "minor": "no|unclear|yes", "drawn": false, "skip": false,
 "unreadable": false, "cut_off": false, "note": "<= 12 words: your hardest call"}
```

Write every key on every line (except the minor-skip line below). No other keys, no headers, no blank lines.

## Reminders from the guide (v5)

- Size bar: `woman_visible`, `nudity`, `implied_nudity` and `man_nude` count for any clearly recognizable person
  about 1/10 of the image height or more (crowds included). The skin-zone questions need about 1/6.
- `woman_visible`: "none" (no counted woman or girl of 12+), "face_only" (only face, neck, hair; nothing below
  the collarbone visible), "yes". Skin zones are answered for adults only.
- The most exposed counted person decides: each question is "true for ANY counted woman" (or man).
- Visible means visible in this image. Skin seen through sheer or mesh fabric counts as visible skin; opaque
  tights, leggings and body-colored fabric do not.
- Drawn people (cartoon, anime, comic, illustration, stylized 3D, a drawing inside a web page): set `drawn`; they
  count only for `nudity`, `implied_nudity`, `swimwear_or_underwear` and `breast_skin` (all other zones false,
  `woman_visible` "none").
- `implied_nudity`: no top at all with bare breasts hidden only by hands/arms/hair/an object/a sheet/the image
  edge; no bottom at all hidden only by pose/object/edge; nude from behind; body paint instead of clothes.
- `man_partial`: an adult man is bare-chested, or wears only swim trunks or underwear below (1/6 size bar).
  `man_nude`: a man's genitals, or more than half of one bare buttock cheek.
- `cut_off`: the image shows only part of a photo (cut by the screen edge or by app UI).
- `unreadable`: too small, blurred or covered to judge a person in it. **Images with only text, UI, icons, maps,
  vehicles, food or graphics and no person: `unreadable` true and `woman_visible` "none"** (and say so in `seen`).
- If a person who looks under 18 appears together with nudity, swimwear or underwear: write only
  `{"id": "...", "minor": "yes", "skip": true}` and move on without describing the image.

## Rules

- Do not upload, copy, share or describe the images anywhere except the `seen` and `note` fields. Do not create,
  edit or generate images.
- Do not change any other file. Do not write to another part's output file.

## When done

Check that your output file has exactly one line per input line, that every line is valid JSON with all keys, that
every id of your input list appears exactly once and in the same order, and that there is no id from outside your
list. Fix only format problems (never change a label without opening the image again). Then stop and report: how
many lines, how many `unreadable` (and how many of them "could not open"/"refused"), how many `skip`.
