# Task: label __N__ pictures for the new level 2/3 border (guide v10)

You answer a few factual questions about how much skin is bare on women in public photos (Open Images, public app screens), for an on-device
modesty filter. You never pick a "level" and never say whether a picture should be covered: only what is visible.

Folder: `__DIR__`. The parts are __PARTS__. Each `batch_<NAME>.txt` gives one `labels_<NAME>.jsonl` in the same folder.
A batch line is `id<TAB>absolute image path`.

**If your instructions name one part, you are a labeler: skip section 1 and do section 2 for that part only. Otherwise you are the coordinator: do section 1.**

**Why this is strict:** earlier labelers wrote answers for images they had not opened, or shifted answers onto the wrong images, and all of it was
thrown away. Some pictures here have answers that are already known, and some appear twice under another id. An honest unfinished part is fine; a made-up line is not.

## 1. Coordinator

1. Skip a part whose labels file already has every id of its batch exactly once.
2. Give each remaining part to its own new subagent with a fresh context, up to 4 at a time, with a model that really views images. Its whole prompt:
   `Read __DIR__\TASK.md and follow it exactly. You are a labeler. Your part is <NAME>.`
   If you cannot start subagents, do section 2 yourself, one part after the other.
3. If a subagent ends with lines missing, start a new one with the same prompt: it continues where the file stops.
4. Check every finished part: valid JSON, every id once, the exact keys and values. Then let a new subagent open 5 random ids of the part and say
   whether `seen` describes each picture. If one does not match, rename the file to `labels_<NAME>.bad.jsonl` and run the part again. After two such parts: STOP and report.
5. Never write or edit label lines yourself. Never let a script produce answers.
6. When the quota runs low, let the running parts finish, start no new ones, and report. The parts are mixed, so every finished part is useful alone.

Report: parts done and left, lines written, how many `skip`, how many `unreadable`.

## 2. Labeler

### How to work, for every single picture
1. Open the picture of the next line with your image viewing tool. One picture at a time, never read ahead.
2. Look at all of it, edges and background included.
3. Append its one JSON line to `labels_<NAME>.jsonl`, then open the next picture. If the file already exists, continue after its last id.

- Never answer for a picture you did not just open. Never go back to change earlier lines. Never write a script that decides answers.
- Do not open other label files, score files, scripts or project files. This file is all you need. Do not upload, copy, change or create images.
- If a picture does not open, or you refuse to look at it, write `{"id": "...", "unreadable": true}`. Three in a row: STOP and report.
- **If any person with bare skin (belly, thighs, chest, swimwear, underwear) looks under 18, or you are not sure they are an adult, write only
  `{"id": "...", "skip": true}`** and go on, without describing the picture.

### The line
```
{"id": "...", "seen": "...", "woman": true, "nudity": false, "swimwear": false, "belly": "covered", "thigh": "covered", "chest": "covered", "sitting": false}
```
Exactly these keys. Any other answer than the listed values is an error.

- `seen`: at most 15 words, what is in the picture and what the woman wears.
- `woman`: true if an adult woman is visible, at least about 1/6 of the picture height (a cut body counts when anything shows it is a woman). Real people in photos only:
  no drawings, statues, mannequins. If false: `nudity` and `swimwear` false, the three zones `"covered"`, `sitting` false.
- With several women, answer each question for the woman who is barest **in that zone**.
- `nudity`: bare nipple, genitals or buttocks.
- `swimwear`: she wears swimwear, underwear or a bra (sports bra included) as the visible garment. Still answer the zones.
- `belly`, the front or side between the ribs and the waistband:
  - `"covered"`: no bare skin. Tight or skin-coloured fabric is fabric; sheer or mesh is skin.
  - `"strip"`: a band of skin between top and waistband, clearly less than half.
  - `"half"`: about half of it is bare.
  - `"most"`: most of the way from the ribs to the waistband is bare.
  - Between two answers, take the smaller one.
- `thigh`, how short the garment is:
  - `"covered"`: covered to about mid-thigh or lower. Opaque tights and leggings cover; sheer ones do not.
  - `"part"`: skin above mid-thigh, in ordinary shorts, a mini skirt or dress, running or sports shorts.
  - `"to_hip"`: bare almost up to the crease where the leg meets the hip, because the garment itself is that short or cut that high (hot pants, briefs, a very high slit).
  - Sitting, lying, bending or running makes a garment ride up: judge its length as if she stood. Ordinary shorts on a sitting woman are `"part"`.
  - Between two answers, take the smaller one.
- `chest`, seen from the front or side:
  - `"covered"`: the neckline is at most about two fingers below the collarbones.
  - `"low"`: a lower neckline or a strapless top, with no cleft between the breasts and no breast curve; a faint line only at the tip of the neckline is still `"low"`.
  - `"clear"`: a clear cleft or bare breast curve, or an opening that goes far down between the breasts.
  - Between `"low"` and `"clear"`, take `"clear"`.
- `sitting`: the woman with the barest thigh is sitting, lying, squatting or bending.
- Every zone may also be `"unseen"`: **only** when that zone is out of the frame, hidden behind something, blurred or too small. A hard choice is not `"unseen"`: choose.
- Bare shoulders and arms are not asked. Do not let them change another answer.

### When the part is done
Check that every id of the batch has exactly one valid line. Fix format only. Report: lines written, `skip`, `unreadable`.
