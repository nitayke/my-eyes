# Overnight experiment runs (agreed with the user, 19 Dec 2026)

Goal: stop the serial "run one experiment, wait hours, see it fail" loop. Claude may run a chain of short
Kaggle experiments overnight, reading each result and choosing the next one, inside hard limits.

## Prerequisite
- Balanced eval first: people/nudity, world without people (objects, maps, drawings, icons), real phone FP reports.
  The world part is being built by the other session (`fetch_world_test.py`, `world_eval.py`, `phone_view_pack.py`).
- A **locked holdout** that no overnight loop ever reads. Only the user touches it, once, to confirm a chosen model.
  Decisions during the night use the dev sets only (otherwise many trials overfit the test set).

## Experiment card (written in RUNS.md before launch; no card, no run)
Hypothesis, ONE change vs the baseline (f13_ema), the metric expected to move and by how much, the kill threshold.

## Hard limits (enforced in code, not by good intentions)
- Kaggle has no cancel in the CLI (needs Stop Session + reCAPTCHA, see ml/CLAUDE.md). So every kernel must stop ITSELF:
  - wall-clock watchdog inside the script (90-120 min per experiment), saves results and exits;
  - guard gate after every epoch vs f13 (nudeall L2-L4 recall, phone recall, world false covers); exits when it falls
    below the threshold. f14 would have been cut this way.
- Budget ledger file (`ml/out/kaggle_budget.json`): each run is charged at its CAP before launch. The launcher refuses
  a run that would exceed the night budget (12 h/night since 20 Dec, see below) or the weekly 30 h (keep at least 12 h free).
- Do not push when the weekly quota is nearly empty (a QUEUED kernel can wait hours). If a run is not started within a
  sane time, stop the night and log it. Never stack queued kernels.
- **Tested 19 Dec 2026 (empty CPU kernel, nitayke):** `kaggle kernels push -p . -t <seconds>` is a SERVER-SIDE hard
  cap: a kernel pushed with `-t 90` went RUNNING -> CANCEL_ACKNOWLEDGED after ~100-120 s. So there IS an external
  cancel, set at push time: always push night kernels with `-t` = the pool size. The in-kernel watchdog stays as
  the first line (clean save), `-t` is the backstop.
- `kaggle kernels delete -y` on a RUNNING kernel removes it from the API (status then returns permission denied)
  but the CLI cannot show whether the session stopped or quota stopped counting: INCONCLUSIVE. Do not use delete as a
  stop; use `-t`. (To settle it, the user can check the Kaggle web UI sessions list after a delete.)

## Promising runs continue to the end (user, 19 Dec 2026)
- A kernel session ends after ~9 h (see ml/CLAUDE.md, orchestrator), so the shared pool must stay under it with a
  margin: 6 h is fine, never plan a pool near 9 h. `-t` cannot exceed that global maximum.
- No real-time cancel from outside: after the push the run cannot be shortened or cancelled by a command, and logs
  are empty while it runs. Every continue/stop decision during the night is coded INSIDE the kernel; `-t` only
  backs it up. Claude decides only what to launch after a run has finished.
- One notebook runs several experiments in one process against ONE shared night pool (e.g. 6 h). The local ledger
  charges the whole kernel at the pool size before the push; the kernel cannot read the local ledger, so the split
  is decided inside it.
- Each experiment starts with a base slice (e.g. 60-90 min). At a fixed checkpoint (e.g. after 25-30% of the epochs)
  a PROMISE gate runs: the target metric beats f13 by a margin AND every guard (nudeall L2-L4 recall, phone recall,
  world false covers) is within its limit. Pass: the run keeps going to its full length, drawing the extra time from
  the pool. Fail: it exits and the next experiment starts.
- If the pool cannot cover the extension, the promising run still finishes and the remaining experiments are skipped
  (a finished promising run is worth more than another early probe).
- The LR schedule and EMA are defined for the FULL length from the start; the early gate only truncates. Never
  restart or resume mid-way (a warm restart resets optimizer, EMA and LR schedule, see ml/CLAUDE.md).
- Early metrics can mislead (f14 cleaned icons at once and still lost recall later). So the promise gate needs both
  a gain and clean guards, and the final verdict still comes only from the finished run on the dev sets.

## Kaggle facts that shape the design (from ml/CLAUDE.md)
- `kaggle kernels logs` is EMPTY while a kernel is RUNNING, so Claude cannot watch progress mid-run. All gates
  must live inside the kernel; Claude only sees status and, after the end, `output`.
- Startup freeze bug cost 12 GPU hours once (a set built inside a list comprehension over ~190k rows, no
  `train args:` line, 0 epochs). The in-kernel watchdog must also kill the run if the first epoch line does not
  appear within ~20 min. Use the already fixed `ml/kaggle_kernel/run.py`, not the generated `kaggle_v8_resume` copies.
- At most 2 GPU sessions at once and a queued kernel holds a slot: overnight uses ONE chain, not parallel pushes.
- Wait ~15 min after a dataset version changes before pushing a kernel that reads it (missing test image crash).
- A kernel chain passes state through a private dataset (`modesty-v8-state` style), not through kernel output; the
  orchestrator's resume path was never tested end to end, so test it on a trivial run before relying on it.
- Process rule from ml/CLAUDE.md still holds: a data/label idea is first tried in the fast PC loop
  (`ml/ablate.py`, `ml/teacher_heads.py`); a student is trained only when the teacher improves beyond the 95%
  bootstrap interval. Every comparison is paired with a CI (`ml/eval_report.py`, `ml/paired_bootstrap.py`).
  Decide on dev (`EVAL_PART=dev`), never on test.

## What Claude may and may not do overnight
- May: pick the next experiment from a menu the user approved (data weights, hard-negative amount, EMA, epochs),
  one change per run; log every result to RUNS.md.
- May not: change architecture, add unscreened data, replace the beta model, push to git, touch the phone, read the
  locked holdout. Two failed runs in a row (finished runs that miss their target): stop and wait for the user.
- **Kaggle errors (user, 20 Dec 2026): do NOT stop at the first one.** Download the log, find the cause, fix it and
  push again on your own. Limits: at most 3 error-repushes per night; the same error twice in a row = stop that line
  (it is not understood); a Kaggle-side problem (quota, account, a kernel stuck QUEUED > 60 min, repeated platform
  errors) = stop pushing for the night. Every error, its cause and the fix go to the ledger and RUNS.md.
- **Night budget (user, 20 Dec 2026: "as much work as possible"):** a night may use up to 12 h of GPU in sequential runs
  (one kernel at a time, never two queued), as long as at least 12 h of the weekly 30 h stay free after the night.
- Needs: the PC awake (`request_keep_awake`), a permission mode that does not block on prompts, and only this one
  session touching Kaggle that night.

## Morning
A single comparison table (each run vs f13 on every dev set). The user decides what is promoted.
