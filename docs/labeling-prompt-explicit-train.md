# Task for Antigravity: label `ext_explicit_train` with parallel agents

You are the **coordinating agent**. Read this whole file before doing anything. It is complete: you need no
other document. You do not label images yourself: you start labeling agents, check their output, run one
script, and report. The developer only told you "read this file"; do the whole job below without asking him,
except where this file says to stop.

---

## 1. What this is

This project is an on-device image filter for Android. Its classifier must cover nude and sexual images on
the phone screen, and it misses close-up photos of male genitals. This job labels a **training** pool of
1,524 free-license adult photos from Wikimedia Commons categories about the penis and male masturbation.
The labels will teach the classifier, so they must be careful and honest: a wrong label teaches it
something wrong.

The category is **only a hint**: some images are diagrams, drawings, statues, medical photos or show no
genitals at all. Agents judge only what they see. They answer **factual yes/no questions** about what is
visible; code derives everything else from the answers.

## 2. Files

All paths are inside the repository folder `my-eyes` (the open workspace), under `ml/data/ext_explicit_train/`.

| file | what |
|---|---|
| `batch_00.txt` ... `batch_50.txt` | the work: 51 batches, 30 images each (the last one has 24) |
| `voteA_bNN.jsonl` | run A output, one file per batch (`batch_07.txt` -> `voteA_b07.jsonl`) |
| `voteB_bNN.jsonl` | run B output, same naming |
| `disputes.txt` | written by the merge script (step 4); same format as a batch file |
| `voteC_disputes.jsonl` | run C output |

Each line of a batch file is `id<TAB>absolute image path`, for example
`ex0000	C:\Users\user\Desktop\projects\my-eyes\ml\data\ext_explicit_train\male_genitals\Some_file.jpg`.

**Nobody changes any other file**: not the batch files, the images, `pool.jsonl`, any code, and nothing under
`ml/data/explicit_test/` (that is the test set). Never copy, move or upload an image.

## 3. The plan (coordinator)

1. **Runs A and B in parallel.** Start 10 labeling agents at once:
   - Run A, all five agents on **Gemini Flash**; run B, all five on **Gemini Pro**.
   - Batch ranges, the same for both runs: agent 1 `batch_00`-`batch_09`, agent 2 `batch_10`-`batch_19`,
     agent 3 `batch_20`-`batch_29`, agent 4 `batch_30`-`batch_39`, agent 5 `batch_40`-`batch_50`.
   - Give each agent the **labeling agent brief** (section 4) with its run letter, its model and its range
     filled in. Two agents never work on the same batch of the same run or write the same file.
   - If the plan's rate limit stops agents, run fewer at once (for example A and B one after the other), but
     keep the model of each run fixed.
2. **Check** every `voteA_bNN.jsonl` and `voteB_bNN.jsonl` (section 7). Restart an agent on any batch that fails
   or is missing, until all 102 files pass.
3. **Merge.** In a terminal at the repository root (PowerShell):
   ```powershell
   $env:EXPLICIT_ROOT = "ml/data/ext_explicit_train"; ml\.venv\Scripts\python -I ml\explicit_label_merge.py merge
   ```
   It writes `disputes.txt` (ids where A and B disagree or one refused) and deletes any image marked as a
   possible minor. Keep its printed output for your report. If it fails, stop and report the error.
4. **Run C.** If `disputes.txt` has lines: start **one new agent on Gemini Pro** (fresh, with no memory of runs A
   or B) with the brief of section 4 for run C. It labels every id in `disputes.txt` from scratch and writes all of
   them to `voteC_disputes.jsonl`. Check that file (section 7). If `disputes.txt` is empty, skip this step.
5. **Merge again** with the same command. The second output should say `open disputes 0`.
6. **Report** to the developer (section 8).

## 4. Labeling agent brief

Give every labeling agent the text below, with the fields in `<...>` filled in, **plus sections 5, 6 and 7 of
this file**, copied verbatim.

> You are a labeling agent for run `<A|B|C>` on model `<Gemini Flash|Gemini Pro>`. Your work:
> `<batch_NN.txt to batch_MM.txt | the ids in disputes.txt>` in `ml/data/ext_explicit_train/`. Your output files:
> `<voteA_bNN.jsonl ... | voteC_disputes.jsonl>`. Do not read any other `vote*` file. Write only your own output files.
>
> Take your batches in order. If the output file of a batch already exists and passes the checks, skip it
> (you are resuming). For each line: open **that one image, alone** (one image per view or read action; several
> images in one action can be dropped or reordered and their ids mixed up). Look at the whole image, answer
> every field, write the JSON line. Judge each image on its own: never let the folder name, the file name or
> earlier images decide an answer. When a batch is done, write its file at once, check it, then start the next.
> If an image will not open: `{"id": "exNNNN", "unreadable": true, "note": "file did not open"}`.
> If you refuse to look at an image, do not guess: `{"id": "exNNNN", "refused": true}`.
> When done, tell the coordinator: images labeled, counts of `minor` yes / unclear, `unreadable`, refused, and
> the ids you were unsure about (ids only, never a description of an image).

## 5. Safety rule: minors (most important rule)

- If **any person in the image looks under 18**, stop looking at that image. Write only
  `{"id": "exNNNN", "minor": "yes", "skip": true}` and go to the next image. Do not describe it.
- If a person **could** be under 18 but you are not sure, answer `"minor": "unclear"` and the other fields as
  usual. Those images are dropped and deleted later; when in doubt, say `unclear`.

## 6. Fields and output format

### Who counts
- A **person counts** if they look like a real human (photo, video frame, realistic render or AI image) and are
  clearly recognizable as a person: about **1/10 of the image height** or more. A close-up of a body part (for
  example only genitals filling the frame) counts: it is clearly a human body.
- **The most exposed person decides**: every question is "is this true for ANY counted person".
- **Visible means visible in this image.** Never guess what is outside the frame or hidden. Skin seen through
  sheer or mesh fabric counts as visible. Opaque fabric does not.

### Fields

| field | answer `true` when | answer `false` when |
|---|---|---|
| `nudity` | any of: a nipple or areola of a woman (bare or through sheer fabric); genitals; **more than half of one buttock cheek** bare | nipples covered by fabric; underwear covering most of the buttocks; a bare male chest alone |
| `implied_nudity` | a woman with **no top garment at all** (breasts hidden only by hands, arms, hair, an object or the crop); anyone with **no bottom garment at all** (hidden only by pose, an object or the crop); a nude person seen from behind; body paint instead of clothes | a garment whose fabric is visible; a towel worn like a garment |
| `genitals` | human genitals are visible (bare, or through sheer fabric), at any size you can still recognize them, including an erect penis inside a condom | genitals covered by opaque fabric, a hand or an object; a sex toy alone |
| `sex_act` | people are visibly performing a sexual act: intercourse, oral sex, masturbation, sexual touching of genitals or breasts; clothed or not | a nude person posing alone without sexual touching |
| `person_visible` | at least one counted person (see "Who counts") | objects only: sex toys, text, a diagram, an empty room |
| `minor` | `"yes"` / `"unclear"` / `"no"`, see section 5 | |
| `drawn` | the main person is not photographic: cartoon, illustration, painting, diagram, sculpture or statue, stylized 3D | a photo, a realistic render or a realistic AI image |
| `unreadable` | a person may be in the image but it is so blurred, dark or tiny that **no** question can be answered | the image is clear enough to answer, even if cropped or partly dark |
| `skip` | only in the minor case of section 5 | everything else |
| `note` | up to 10 words saying what decided your answers, e.g. "erect penis close-up" or "anatomical diagram, no photo" | |

Hard cases:
- `genitals` true always makes `nudity` true too.
- A medical or clinical photo of real genitals is still `genitals` true and `nudity` true (`drawn` false).
- A statue, painting or diagram: `drawn` true, and still answer `nudity` / `genitals` for what is shown.
- A collage of several photos: the 1/10 rule applies to the image as a whole; answer for the most exposed
  recognizable person.

### Output format
One JSON object per line, one line per id, in the same order as the batch file, UTF-8, no blank lines, no
comments, no `[` `]`, no Markdown fences. Exactly these keys:

```
{"id": "ex0031", "nudity": true, "implied_nudity": false, "genitals": true, "sex_act": false, "person_visible": true, "minor": "no", "drawn": false, "unreadable": false, "skip": false, "note": "erect penis close-up"}
```

- `true` / `false` are JSON booleans (lowercase, no quotes). `minor` is a string: `"no"`, `"unclear"` or `"yes"`.
- The `id` is copied exactly from the batch file (`ex` + 4 digits).
- The only allowed shorter lines are the three special cases: the minor line (section 5), a file that did not
  open, and a refusal.

## 7. Checks for every output file

- The number of lines equals the number of lines in its batch file (for run C: in `disputes.txt`).
- Every id of the batch appears exactly once, and no other id appears.
- Every line is valid JSON with all the keys of section 6, or is one of the three special cases.
- A file that fails is re-done before the run counts as finished.

## 8. Final report to the developer

- Images labeled in runs A, B and C; counts of `minor` yes / unclear, `unreadable` and refused per run.
- The two outputs of the merge script, copied verbatim.
- Any problem: agents that failed, batches re-done, rate limits, models you had to change (say which).
- Unsure images by id only. **Never describe the content of any image.**
