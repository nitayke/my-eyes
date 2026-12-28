---
name: improve
description: One round of improving the modesty model from the user's error reports - pull the reports, find who is to blame, decide on one change, train and judge it with scripts. Use when the user types /improve or asks to improve the model by the reports.
---

# /improve: one round

You are the researcher. Scripts do the work, Haiku looks at pictures, you read two short pages and decide twice. Everything you write to the user is in Hebrew.

**Tokens.** Do not read `ml/RESULTS.md`, `ml/RUNS.md`, code or logs from end to end: search them for one word when a decision needs it. Never look at pictures yourself. Never wait for or poll a job: start it in the
background and end your turn; you are woken once when it ends. `P=ml/.venv/Scripts/python`, `PYTHONUTF8=1`, from the repo root.

An argument: `status` = only say what runs and what the last round decided (`tail -2 ml/improve/rounds.jsonl`). `diagnose` = steps 1-3 only. A number of dollars (`/improve 4`) = the user's yes to one rented training of at most this sum in this round.

## 1. Collect (no tokens)
`$P ml/improve/round.py collect` pulls the reports, asks today's model, the model of that day and the teachers, and says how many pictures still need a description.
It sorts every picture on this PC too, those that no agent may see as well.

## 2. Describe (Haiku, each picture once in its life)
For every folder in `ml/out/improve/describe/` one subagent (`general-purpose`, `model: haiku`, at most 5 at once): "Read ml/improve/DESCRIBE.md and do exactly that for the folder <absolute path> (N pictures). Use only Read and Write. Your final answer
is one line." Then `$P ml/improve/round.py merge`. A wrong control or a missing line: send that folder once more, then go on without it. No folder = skip this step.
Pictures with suspected nudity, those that the child gate stopped, and other people's phones never go to an agent. Do not loosen this to get more descriptions.

## 3. Diagnose (you, once)
Read `ml/improve/LESSONS.md` and the output of `$P ml/improve/round.py brief`. Then choose ONE thing by the largest cause among the NEW reports:

| cause | what to do |
|---|---|
| phone model (the teachers are right) | different pictures of that kind, or a longer training. Never the reported pictures themselves, never a small pack for one kind of error |
| teachers or definition | labels, or a question to the user about the definition. A training of the phone model does not help |
| app (the model is right on the saved picture) | the app's code: which frame, which cut, a kept answer. No training |
| solved by today's model | nothing; if that model is not on the phone yet, say so |
| fewer than ~10 new reports on the model that is in the app now | usually nothing: say that more reports are needed |

"Nothing this time" is a good answer. Something that `LESSONS.md` calls NO needs a new reason, written into the round.
Tell the user in a few lines: what was found, the one change, what it should move, the price. Free or already agreed: go on. Otherwise ask for the sum.

## 4. Train and judge (no tokens)
Write `ml/improve/specs/NAME.json` (see the top of `ml/improve/train.py`; read `ml/CLAUDE.md` first when new data comes in). New pictures: child gate, `ml/leak_sigs.py`, a line in `ml/CLAUDE.md`.
`$P ml/improve/train.py check SPEC` (free), then in the background `$P ml/improve/train.py go SPEC [--ok-dollars N]`.
- Rented machines cost the user money: `--ok-dollars` only with the sum the user agreed to for THIS run. One machine at a time. When the job ends badly, first make sure that the machine is gone (`train.py destroy`).
- The user may close this PC at any moment. Once `go` says "this PC may be closed", the machine works alone, a free Kaggle job (`modesty-improve-keeper`) copies weights and logs to Kaggle every 5 minutes, and the machine ends itself when all is copied, at the time cap in any case, or after an hour if nothing was started (`guard.sh`; tried on a real machine 28 Dec 2026). Back again: `$P ml/improve/train.py resume SPEC` in the background, never a second `go`: it goes back to the machine, or takes the weights from Kaggle, then judges. A judging that was cut off: `judge SPEC` again.
- The run stops by itself when it does not learn. One new try after a bug that you understood, and only inside the agreed sum.
- Kaggle and the phone belong to one session at a time: ask when another one may be using them.

## 5. Decide (you, once)
Read `ml/out/improve/verdict_NAME.md` and the lines the job printed; the five-fold table is in `ml/out/improve/NAME/judge_NAME.txt`. Reports count only as a side note: they are the old model's errors.
- Better beyond the noise and nothing found less: propose it. Building and installing (`ml/export_tflite.py`, both asset files together) only when the user says yes; add the version to `THEN` and `WEIGHTS` in `ml/improve/round.py`.
- A draw or worse: say so plainly. It may still be the start of the next training.

## 6. Close
`$P ml/improve/round.py close "one line: what was found, what was changed, the result"`. One line in `LESSONS.md` (change an old one rather than add), one row in `ml/RUNS.md`, the numbers in `ml/RESULTS.md`, open tasks in `docs/TODO.md`.
Commit only your own files. Stop here: the next round needs new reports on the new model.
