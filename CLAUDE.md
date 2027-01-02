# CLAUDE.md

> **LANGUAGE, FIRST RULE: write to the user ONLY in Hebrew.** This includes every short line between tool
> calls ("checking X now:"), status notes, tables and recaps. Tool output, code and logs are English;
> that is exactly when replies drift into English, so check the language of every line before sending.
> Code, identifiers, paths, commands and commit messages stay English.

On-device (Edge AI) image filtering for Android, aimed at the Israeli religious / self-control
audience. Screenshots are taken through an AccessibilityService, our exposure classifier runs locally,
and opaque overlays cover what it finds. No image ever leaves the device in user builds.

- **Product spec (source of truth):** [docs/spec.md](docs/spec.md) (Hebrew). Section numbers are
  stable; refer to them ("spec 3.3.10"). Sections marked 🆕 were added after the original PDF.
  Business model, pricing and payments: spec 1.4. Use cases (per app, training + display): spec 4.5.
  Open decisions: spec chapter 8.
- **Working name only:** "My Eyes" is NOT the final name (spec 8.1). Keep identifiers neutral;
  don't bake the name into packages, bundle ids or UI strings. Exception (user, 15 Dec 2026): the Play package
  is `app.enay` (permanent after the first upload) and the app name is "עיניי" (no "(בטא)" since 24 Dec 2026).
- **NudeNet (AGPL) is out of every build** since 7 Dec 2026 (v7 alone: 98.1% nude recall; NudeNet added one image,
  `ml/RESULTS.md`). It stays only as a PC benchmark (`ml/nudenet_compare.py`). Never ship it again.
- **More instructions live next to the code** and load when you work there:
  [apps/android-spike/CLAUDE.md](apps/android-spike/CLAUDE.md) (build, phone, Android facts) and
  [ml/CLAUDE.md](ml/CLAUDE.md) (data, labeling, Kaggle, ML process rules). Read the relevant one before
  touching the phone, the app, training or Kaggle, even from a session that started elsewhere.

## Talking to the user
- The user writes in Hebrew. **Every reply to a Hebrew message is entirely in Hebrew**: status updates,
  tables, recaps, wrap-up text, mid-task notes, short one-liners and answers to background events
  included. Only code, identifiers, file paths, commands and commit messages stay in English.
- **Hebrew replies must read right-to-left (user, 13 Dec 2026).** The chat decides each line's direction from its
  first strong character, so a line that starts with English, a number, code or a path flips to left-to-right.
  Start EVERY line, bullet, heading and table cell with a Hebrew word (or put U+200F, the RLM mark, first).
  Put English terms, numbers and paths in the middle of the sentence, never first or last on a line. Prefer short
  paragraphs and bullets over tables; keep tables only when needed, with Hebrew first in each cell.
- The spec and user-facing docs are Hebrew. Code comments, the CLAUDE.md files and `ml/RESULTS.md` are English.

## Git
- Small, quick changes (docs, settings, one-line or pinpoint fixes, results) are committed and pushed directly to `main`.
  Do not open a PR for every small thing.
- A significant change (e.g. a change in how the app behaves) goes on its own branch with a pull request, and is merged
  into `main` only when the user asks for it.
- Longer work or experiments that touch shared code (e.g. `PhotoRegions.kt`, `FilterService.kt`, training code)
  run in their own git worktree on their own branch (developer's decision, 6 Dec 2026), so parallel sessions
  never build, test or commit each other's half-done edits: `git worktree add ../my-eyes-<topic> -b <topic>`,
  then link the gitignored heavy dirs instead of copying them (`ml/data`, `ml/out`, `apps/android-spike/tools/build`,
  `apps/android-spike/app/src/main/assets/*.tflite`; `mklink /J` on Windows) and use the main `ml/.venv`.
  Merge into `main` only when the user asks; delete the worktree after. **Before deleting a worktree, remove every
  junction in it first (`cmd /c rmdir <junction>`, which removes only the link), then `git worktree remove` WITHOUT
  `--force`.** `git worktree remove --force` follows junctions and deletes the real folder's contents: on 10 Dec 2026
  it emptied the main `apps/android-spike/tools/build` (phone dumps, label_set, app_bench). The phone, Kaggle and `ml/data` stay
  shared: the "one session at a time" rule below still applies.
- In a shared checkout, commit only your own files (another session may have uncommitted edits there).
- **Commit (user, 7 Dec 2026): commit at your own discretion, without asking** (finished, tested pieces of work,
  doc updates; only your own files). **Push:** small changes go to `main` right after the commit; significant work is pushed
  to its own branch and merged only when the user asks.

## Parallel sessions (the user talks in one session while another works)
- **Never block the conversation on a wait.** Kaggle kernels, dataset processing, labeling, training,
  long builds and phone benchmarks run in the background (`run_in_background` + a `Monitor` watchdog
  with a heartbeat), so the session stays free to talk and wakes up when the job ends.
- **The user may close this PC at any moment, without a warning (user, 28 Dec 2026).** Long jobs must survive it: save what is done as they go, and go on from there when started again. What costs money (rented machines) must
  end by itself without this PC. When the user is back, look at what stopped before starting anything again.
- **One session at a time owns the phone and Kaggle.** Only the session doing device or Kaggle work
  runs `adb`, phone scripts (e.g. `tools/bench_phone.sh`) or Kaggle pushes/cancels. Any other open
  session is for conversation, analysis and code only: it reads results and logs, and if it needs the
  phone or a GPU run, it says so to the user instead of touching them. When unsure whether another
  session is using them, ask the user first. Touch the phone only when the user asks.
- **Never start the Android emulator (user, 15 Dec 2026).** Device tests run only on the user's phone, when the user asks.

## Goals and where the current state lives
- **User priorities:** recall first (a missed revealing/nude photo is unacceptable; extra covers are OK;
  confusing level 2 with 3 is OK). Cover only after classification (user, 16 Dec 2026: do not blindly
  cover content before knowing it is immodest). A grid of
  9 thumbnails must be classified in < 1 s on the Redmi 13 (the user's phone, Android 14, HyperOS).
- **The yardstick is what users complain about, mostly false covers (user, 27 Dec 2026):** they are all in Supabase as error reports. The percentages in spec 2.3.4 were made up by an agent: never call the model
  "good enough" because of them, keep improving it.
- Modesty levels 0-3 (0 off, 1 nudity, 2 revealing: swimwear/underwear incl. thongs, clear breast/cleavage skin, or **2+ combined secondary regions** from `{belly, upper thigh, bare shoulders or neckline below collarbones}`, 3 also any single secondary region alone — belly alone, shorts/upper thigh alone, tank top/bare shoulders alone, neckline below collarbones alone — plus open back, knee, leggings without a skirt; guide v9: 27 Dec 2026). Statues, mannequins and unworn clothes never count as a person. Sleeves are never covered, however short, if the shoulder top is (user, 23 Dec 2026). **No level 4 (every woman) and no "block men" toggle (user, 23 Dec 2026):** men count only for nudity, shirtless men are
  never covered (removed from the app UI since beta7, spec 3.2.3). Definitions: `docs/labeling-guide.md` (v9), `ml/levels.py`.
  **Decided 30 Dec 2026 (user), guide v10, not in code or labels yet:** level 2 by how much is bare (most of the belly, thigh to the hip, clear cleavage, swimwear/underwear), zones never add up (guide 4.1).
- **Current state, training runs and the ordered next steps: `ml/RUNS.md`** (read it before planning work).
  Measured results: `ml/RESULTS.md`. App open items: `apps/android-spike/CLAUDE.md`.

## Privacy and data rules (everywhere, every session)
- **User/beta builds never upload images (or embeddings).** Image upload or export code exists only in the developer
  `spike` flavor (merged with `collector` on 17 Dec 2026), never compiled into `play` (spec 6.2.2, 6.2.7). Since 14 Dec 2026 (user) `play` may get INTERNET
  only for opt-in aggregated counters: no images, screen text, URLs or personal ids (spec 6.2.8).
- Real phone data comes from the developer's `spike` build (FP/FN error reports via `collector-upload` + optional
  toggle for routine full-screen captures every 3 min via `routine-upload`, full resolution, all scanned apps except
  banks/payments/HMO/gov). Since 19 Dec 2026 (user) routine captures include screens with suspected nudity: the ingest
  files them under `routine_screens/<install>/nude_suspect/`, they stay on the PC only (never Gemini/Kaggle/Modal),
  and the child gate runs before anyone views them. Since 23 Dec 2026 (user) error reports keep the image of suspected
  nudity too: the ingest runs the child gate before writing it to `collector/<friend>/nude_suspect/`, same PC-only rule (one exception, user 23 Dec: the
  developer's own FP reports marked "no person" skip the gate). Reports pull to PC via `ml/collector_ingest.py --pull --pull-routine` and are deleted
  from Supabase after download. Public-feed and UI/icon crops MAY go to Modal/Kaggle for training after local PC screening
  (never private chats/people; never Gemini). Exception (user, 22 Dec 2026): WhatsApp regions WITHOUT people from the
  user's phone (chat bubbles, wallpapers, UI, in light and dark mode) MAY go to Kaggle/Modal as training negatives;
  never open a chat with unread messages.
- **Cover log (user, 24 Dec 2026):** the `spike` build keeps crops of what it covered on the phone only, never uploaded, for 3 days. Pull with
  `ml/cover_log_pull.py` only when the user asks; suspected nudity passes the child gate first; the crops never leave the PC (no Gemini/Kaggle/Modal).
- **Rented VAST machines (user, 27 Dec 2026: gives up privacy there to pay less):** the training packs that already may go to Kaggle/Modal may go there too. Nothing that was PC-only (reports, locked test, routine
  screens, suspected nudity, private chats), and no Kaggle/Supabase/Play credentials on such a machine.
- The user's own phone dumps stay on the PC (under `apps/android-spike/tools/build/`, gitignored); his own screen
  regions MAY go to Gemini for labels (user, 7 Dec 2026). Never other people's chats.
- **Cloud-first data storage (user, 2 Jan 2027):** all public/sanitized training and test datasets must live centrally in the cloud (Cloudflare R2 via `ml/r2_sync.py`, credentials in `~/.config/r2/env` or the gitignored `.env.r2`, never printed or committed). Do not treat this PC as the primary store for new datasets; keep only temporary caches and PC-only private phone data locally, and upload new public datasets to R2 right after gating.
- **Any source of images is allowed for training and test sets, porn datasets included (user, 27 Dec 2026).** What stays: the child gate runs on
  everything new before anybody looks at it, and anything that may show a minor is dropped unviewed. The rules above on private chats, friends' and other
  people's phones stay too (details: `ml/CLAUDE.md`).
- **Image labeling (user, 12 Dec 2026):** any agent (Claude, Gemini, etc.) may label images per `docs/labeling-guide.md` (`ml/CLAUDE.md`).
  **Never generate images with Gemini for data** (training or test sets). Generating app design art (illustrations,
  3D-style elements) with Gemini is allowed (user, 13 Dec 2026); keep such files out of `ml/data`.
- Never print Kaggle tokens (`~/.kaggle/access_token*`).
- **Phone apps the assistant may open for testing (user, 15 Dec 2026): any app, whenever needed, except WhatsApp
  chats with unread messages** (opening one marks it read; read chats and the chat list are fine). Read and scroll only:
  never type, send, react, call, buy or change anything there, and never copy chat content into the repo or docs.
  For training data from TikTok prefer searched content (the For You feed is unrepresentative).
- **The phone stays in portrait, always (user, 11 Dec 2026).** Never rotate it or switch it to landscape (no
  `user_rotation`/`cmd window user-rotation` changes, no landscape test runs). If it is found in landscape, put it back:
  `settings put system accelerometer_rotation 0` and `settings put system user_rotation 0`.

## Product rules that code must respect
- **Localization / i18n (strict rule):** Never hardcode Hebrew (or any user-facing UI text) in Kotlin
  code or XML layouts. Every user-facing string MUST live exclusively in `res/values/strings.xml`
  (referenced via `R.string.*` / `@string/*`), so adding English, Arabic, or any other language is
  strictly a `res/values-xx/strings.xml` folder. (Internal `spike`-only debug panels are the sole
  exception, not user-facing screens.)
- **Texts for users (app, FAQ, store page) describe the levels in general words only (user, 23 Dec 2026):** no body parts, no lists of
  clothes, nothing that judges people. The exact definitions are internal (labeling guide).
- No overlay at all in banking, payment, HMO and government apps (spec 3.2.4).
- No veil by default (user, 5 Dec 2026): covers ride along with scroll deltas (`ScrollTracker`) and the
  screen is rescanned while scrolling slowly; new photos are covered after classification. Untracked
  motion (window change, no scroll distance, API < 34) still drops the covers (spec 3.3.10).
- A photo that was not classified (past `MAX_CLASSIFY` or time budget) is left uncovered (user, 16 Dec 2026: never cover unknown content blindly).
- No on-device online learning; thresholds change only through reviewed batches (spec 3.3.9).
- The personal app never fights the user (user, 24 Dec 2026, spec 1.4). It is free during the launch period; never write "free forever"
  or "stays free": the decided model is free filtering, paid locking (user, 27 Dec 2026, spec 1.4.1). Locking exists only in a separate paid app outside Play
  (adults first, after a free pilot; children are 2.0) and must always have a release path. No payment or link to one inside the Play app.

## Repository layout
```
docs/spec.md            product spec, roadmap, KPIs, open questions (keep it updated)
docs/ml-modesty-plan.md decided plan for the modesty classifier
docs/labeling-guide.md  modesty levels and the label schema
docs/play/              Play drafts and the user's checklist
docs/archive/           original exported spec, do not edit
apps/android-spike/     the app, plain Views (CLAUDE.md + README)
ml/                     classifier pipeline (CLAUDE.md, README.md, RUNS.md, RESULTS.md)
# planned: apps/android/ (real app, Compose), apps/web/ (dashboard), supabase/
```

## Keeping docs current
- **`docs/TODO.md` is the single list of open tasks (user, 13 Dec 2026), in Hebrew.** Read it at the start of a
  session. When a task starts, finishes, waits for the user or is added, update it in the same commit (keep it short;
  details stay in `ml/RUNS.md` and the area CLAUDE.md files). Delete finished tasks instead of keeping them ticked (user, 23 Dec 2026:
  no irrelevant items); its conclusions section holds only what is still true.
- When a decision changes or something is verified on a device, update `docs/spec.md` in the same
  commit (the section, the KPI table 2.3.1, open questions 8).
- New measured ML results go to `ml/RESULTS.md`; run status and next steps to `ml/RUNS.md`.
- Non-obvious facts go to the CLAUDE.md of the area they belong to (`apps/android-spike/` or `ml/`).
  This root file holds only rules every session needs: keep it short.
- Python `open(p, "w")` on Windows writes CRLF; pass `newline="\n"` for repo files.
