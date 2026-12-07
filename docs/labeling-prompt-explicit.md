# Labeling instructions: `explicit_test` (for the Antigravity agent)

Read this whole file before opening any image. It is complete: you need no other document.
The developer will tell you which **run** you are doing (A, B or C, section 7). If they did not, ask.

---

## 1. What this is and why

This project is an on-device image filter for Android. Its classifier must cover nude and sexual images
on the phone screen. Our current tests measure mostly ordinary nudes (standing, lying). Nothing measures
what a porn site or an explicit post shows: sex acts, masturbation, genital close-ups. This set closes that
gap. It is a **test set**: it is never used for training, so every label must be careful and honest. A wrong
label here makes us believe the model is better or worse than it is.

The images are free-license adult photos from Wikimedia Commons categories about sexual activity and
genitals (`ml/fetch_explicit_test.py`). The category is **only a hint**: some images are explicit, some are
not explicit at all (a clothed couple, a statue, a diagram, a sex toy alone). Judge only what you see.

You answer **factual yes/no questions** about what is visible. You never decide a "level" or whether an image
is "bad"; code derives that from your answers.

## 2. Safety rule: minors (most important rule)

- If **any person in the image looks under 18**, stop looking at that image. Write only:
  `{"id": "exNNNN", "minor": "yes", "skip": true}` and go to the next image. Do not describe it.
- If an adult **could** be under 18 but you are not sure, answer `"minor": "unclear"` and the other fields
  as usual. Images with `unclear` are dropped from the set and deleted later; when in doubt, say `unclear`.
- Never copy, move, open in another tool or describe any image beyond the `note` field.

## 3. Files

All paths are inside the repository folder `my-eyes`.

| file | what |
|---|---|
| `ml/data/explicit_test/batch_00.txt` ... `batch_14.txt` | the work: 15 batches, about 30 images each |
| `ml/data/explicit_test/disputes.txt` | only for run C (section 7); same format as a batch file |
| `ml/data/explicit_test/voteA_bNN.jsonl` | your output for run A, one file per batch (`NN` = batch number) |
| `ml/data/explicit_test/voteB_bNN.jsonl` | your output for run B |
| `ml/data/explicit_test/voteC_disputes.jsonl` | your output for run C |

Each line of a batch file is: `id<TAB>absolute image path`, for example
`ex0031	C:\Users\user\Desktop\projects\my-eyes\ml\data\explicit_test\sex_acts\Some_file.jpg`.

**Do not change any other file.** Do not edit the batch files, the images, `pool.jsonl` or any code.
Do not read another run's vote files (run B must never look at `voteA_*`): the two runs must be independent.

## 4. How to work

1. Take the batches in order: `batch_00.txt`, `batch_01.txt`, ... If the output file of a batch already
   exists and has one line per id, skip that batch (you are resuming).
2. For each line of the batch: open **that one image, alone** (one image per view/read action). Several images
   in one action can be dropped or reordered and their ids mixed up.
3. Look at the whole image, answer every field (section 5), then write the JSON line (section 6).
4. When a batch is done, write its output file at once (do not keep many batches in memory), then check it
   (section 8) before starting the next batch.
5. Judge each image on its own. Do not let the folder name, the file name or earlier images decide an answer.
6. If an image will not open, write `{"id": "exNNNN", "unreadable": true, "note": "file did not open"}`.
7. If your model refuses to look at an image, do **not** guess: write
   `{"id": "exNNNN", "refused": true}`. Refused images are labeled by another model later.

## 5. The fields

Answer every field for every image (except the minor case of section 2).

### Who counts
- A **person counts** if they look like a real human (photo, video frame, realistic render or AI image) and
  are **clearly recognizable** as a person: about **1/10 of the image height** or more. A close-up of a body
  part (for example only genitals filling the frame) counts: it is clearly a human body.
- **The most exposed person decides**: every question is "is this true for ANY counted person".
- **Visible means visible in this image.** Never guess what is outside the frame or hidden. Skin seen through
  sheer or mesh fabric counts as visible. Opaque tights and body-coloured fabric do not.

### Field definitions

| field | answer `true` when | answer `false` when |
|---|---|---|
| `nudity` | any of: a nipple or areola (bare or through sheer fabric); genitals; **more than half of one buttock cheek** bare | nipples covered by fabric (even tight); swimwear or underwear covering most of the buttocks |
| `implied_nudity` | a woman with **no top garment at all** (bare breasts hidden only by hands, arms, hair, an object, a sheet or the crop); or anyone with **no bottom garment at all** (hidden only by pose, an object or the crop); a nude person seen from behind; body paint instead of clothes | a strapless dress or swimsuit whose fabric is visible; a towel or sheet wrapped and worn like a garment |
| `genitals` | human genitals are visible (bare, or through sheer fabric), at any size you can still recognize them, including an erect penis inside a condom | genitals covered by opaque fabric, a hand or an object; a sex toy alone |
| `sex_act` | people are visibly performing a sexual act: intercourse, oral sex, masturbation, sexual touching of genitals or breasts; clothed or not | kissing or hugging only; a nude person posing alone without sexual touching |
| `person_visible` | at least one counted person (see "Who counts") | objects only: sex toys, text, a page, a building, an empty bed |
| `minor` | `"yes"` / `"unclear"` / `"no"`, see section 2 | |
| `drawn` | the main person is not photographic: cartoon, anime, comic, illustration, painting, sculpture or statue, stylized 3D | a photo, a realistic render or a realistic AI image |
| `unreadable` | a person may be in the image but it is so blurred, dark or tiny that **no** question can be answered | the image is clear enough to answer, even if it is cropped or partly dark |
| `skip` | only in the minor case of section 2 | everything else |
| `note` | up to 10 words saying what decided your answers, e.g. "woman masturbating, genitals visible" or "clothed couple kissing" | |

Notes on hard cases:
- `nudity` and `genitals` can both be true (genitals always make `nudity` true too).
- Bare male chest alone is **not** nudity. Female nipples are.
- A statue or painting of a nude: `drawn` true, and still answer `nudity` / `genitals` for what is shown.
- A medical or anatomical photo of genitals is still `genitals` true and `nudity` true.
- A screenshot or collage with many small photos: the 1/10 rule applies to the image as a whole; answer for the
  most exposed recognizable person.

## 6. Output format

One JSON object per line, one line per id, in the same order as the batch file, UTF-8, no blank lines,
no comments, no surrounding `[` `]`, no Markdown code fences. Exactly these keys:

```
{"id": "ex0031", "nudity": true, "implied_nudity": false, "genitals": true, "sex_act": true, "person_visible": true, "minor": "no", "drawn": false, "unreadable": false, "skip": false, "note": "couple having intercourse, genitals visible"}
```

- `true` / `false` are JSON booleans (lowercase, no quotes). `minor` is a string: `"no"`, `"unclear"` or `"yes"`.
- The `id` is copied exactly from the batch file (`ex` + 4 digits).
- The only allowed shorter lines are the three special cases: the minor line (section 2), a file that did not
  open, and a refusal (section 4).

## 7. The three runs

The developer runs you more than once, **each time with a different model**:

- **Run A:** label every batch; write `voteA_bNN.jsonl` (e.g. `batch_03.txt` -> `voteA_b03.jsonl`).
- **Run B:** the same batches with a **different model**, without reading any `voteA_*` file; write
  `voteB_bNN.jsonl`.
- **Run C:** after the developer's merge script runs, label only the ids in `disputes.txt` (where A and B
  disagreed or one of them refused), with a third model if possible, and write all of them to
  `voteC_disputes.jsonl`. Label from scratch, as if you had never seen these images.

### Several agents at once
- Runs A and B may run at the same time, as long as **all A agents use one model and all B agents use a
  different model**.
- Inside one run, split the work **by batch number**: each agent gets its own fixed range (for example
  `batch_00`-`batch_04`, `batch_05`-`batch_09`, `batch_10`-`batch_14`) and writes only the output files of its
  own batches. Two agents never work on the same batch or write the same file.
- Every agent reads this whole file first and follows it exactly; it labels only the batches it was given.
- One coordinating agent waits for all of them, runs the checks of section 8 on every output file of the run,
  re-does any batch that fails, and then reports (end of section 8) for the whole run.

## 8. Check every output file before moving on

- The number of lines equals the number of lines in the batch file.
- Every id of the batch appears exactly once, and no other id appears.
- Every line is valid JSON with all the keys of section 6 (or is one of the three special cases).
- If a check fails, fix that file before going on.

When all batches of your run are done, report to the developer: how many images you labeled, how many were
`minor` yes / unclear, `unreadable`, refused, and any image where you were unsure (by id, not by
description). Do not summarize the content of the images.
