# What was tried already (read by /improve in every round; at most 60 lines)

One line per thing: what, result, where the numbers are (search `ml/RESULTS.md` for the words in brackets, never read that file whole). A new round adds or changes ONE line and joins older ones when the list grows.
"No" means: do not try it again without a new reason, and write the reason into the round.

## Data
- NO: more phone regions of the same kind, or the same ones more often. The model learns them by heart (f20, f21, f34a at 20% of the views is no better than f34b at 7%) ["fit vs generalization", "f34"].
- NO: a pack of hard negatives for one kind of error (icons f14, phone views f16) or `/mistakes/` at 9-12% share (6.6k rows, f39p/f39a/f39c): overfits mid-run (`misheld` KL rises after step 7-8k), hurts L1 nudity and FN recall (`f39c_m` 1/5 FN). Keep mistake packs <= 1.5-2% or broaden them. Broad packs of a new kind are different: drawings (f34), social (f32), things (f38a) gain on their own kind without hurting others ["Modal runs f38 and f39"].
- YES: different pictures that the model never saw, answered by the teachers, no labels needed. Every training since f31 gained only there ["learning_curve", "f32", "f34"].
- NO: pictures that the teachers call exposed and the phone model does not, from web sets: three of four are the teachers' mistakes ["f32"].
- NO: attributes of a public data set as labels: a quarter of Fashionpedia's "level 2" was wrong. `ml/audit_old.py doubt` first.
- Every new source: child gate, `ml/leak_sigs.py` against the locked test, a line in `ml/CLAUDE.md`. Take sets that hold the pictures themselves, never links to thousands of sites (Kaggle cancels the job).

## Teachers
- YES: the mean of several teachers; each new one that differs helps a little (f24, f29, lp1 and lp2 that were never fine-tuned) ["ft15", "lp2"].
- NO: a teacher trained in full from the public weights again (ft14, ft16). Going on from merged weights, or larger pictures (ft15), is better ["ft14-ft18"].
- NO: a few hundred labels of close calls for a linear teacher (705 rows beside 66,000: 15.6 -> 15.4%, noise) ["Labels of 800 close calls"].
- The teachers of guide v9 (ft19, ft20) know the definition but are no better as judges than the old ones ["f34"].
- What the teachers get wrong the phone model cannot learn: a cause "teachers or definition" needs labels or a decision of the user, not a training of the phone model.

## The training of the phone model
- NO: a bigger net (mv4m: no closer, too slow), a Teacher Assistant (f16), keeping ImageNet's knowledge (f22s), blending two pictures (f26, f33), small tricks: loss centred on the thresholds, views with a large loss more often, less colour change.
- NO: a short training from a finished model to test an idea: it ends worse than its start and measures the restart (f33).
- YES: long (30,000 steps), start = the last best weights, each view used at most 3 times: on a T4 the teachers are too slow for that (9 times), on an RTX 4090 it works. `phone_share` .07. At the end of f34 the distance still fell: longer may help.
- YES: the mean of the weights of two trainings from the same start: f34m beats f34b alone, needless 2.8 against 3.3% at level 1 balanced, 6.4 against 7.5% strict, both beyond the noise. So plan two runs, one alone will hardly beat f34m. NO for trainings with different starts (f19 + f21 + f22s).
- Before calling a run good: `skipped` 0, `gap` falls against the first lines, `fresh` / `views` as planned. A finite loss is not learning (f31 lost 6 hours of GPU).

## Without a training
- The last layer has nothing more to give (30 Dec: not before new kinds of labels) ["The last layer has nothing more"]. `ml/judge_student.sh` fits it anyway for every new model.
- The second view for close decisions is in the app and joined in the best way; a third adds nothing.
- NO: batch-norm statistics from phone regions; colour rules for finding photos; a teacher on the device.
- Thresholds: only with a new model, by `ml/calibrate_app.py`, never moved by hand to make reports disappear.

## Measuring
- Reports are test data. They were chosen because an older model failed on them, so every new model looks better on them than it is. Only reports made on the model that is in the app now are fair.
- "Solved by today's model" is judged on the saved picture. The phone covered ten of ten reports of 27 Dec, the same model on the saved pictures only four: the reason, seen in the cover log for three of them: the report kept a half-size 512 px file, and on the picture that was really judged the PC says what the phone said. So the cause "app" is not to be trusted for reports before the full-size ones (app builds after 28 Dec): look in the cover log first.
- With ~2,300 needless regions a difference under ~0.4 points at level 2 and ~1 at level 3 is noise. The same thresholds for both models or the same share found, never something else.
- A little less found with fewer needless covers is mostly a moved threshold, not a better model (f34m at level 3).
- At level 3 f34m covers twice as many modest women as its teachers at the same share found (23 against 12% at 88%). Not the short sleeve, not small or cut women, not the phone look: close calls of clothing everywhere ["Where f34m still covers"].
- The teachers' 12% there is about half wrong labels of the test: 25 of the 63 level-3 pictures they "miss" show none. Really 5-8%; f34m about 14-16% ["The teachers' 12%"].
- One Haiku vote "nothing bare" is wrong in a third of the close calls; its "bare" is right.
- `ts.load_teacher` answers in logits: sigmoid before any threshold (28 Dec: a first count was wrong because of it).
- Level 3 is where most is left: modestly dressed women, short sleeves taken for bare shoulders.
- f36: 126,824 more pictures with the same teachers changed nothing. Before a training ask whether the teachers themselves are right on the cases to be fixed: at level 2 they were not (`strong` >= .5 on 96 of the 131 level-3 pictures f34m covers) ["Why level-3 clothing is covered"].
- Level 2 as a user sees it counts level-3 clothing too: `ml/l2_compare.py`.

## Machines
- f36: two runs of 30,000 steps on one RTX 4090 = 6.3 h, $2.91.
- VAST: North America only, 2.8 h for 30,000 steps on one RTX 4090, everything goes through `ml/improve/train.py` (time cap, destroys the machine). f34 cost $7.8 with all mistakes.
- A looking command's error text is not an answer: on 28 Dec ssh's "Connection ..." was read as the job's end and a healthy machine was destroyed after 18,750 steps ($1.4). `soft()` returns only what the machine itself said; two empty lists before "the machine is gone".
- Kaggle: 30 GPU hours a week, new ones Saturday 08:00. A source whose job failed is left out silently: push with `ml/kaggle_push.py`.
