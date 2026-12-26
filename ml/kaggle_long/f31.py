"""The jobs of f31, all from one set of options: python ml/kaggle_long/f31.py check|test|a|b|c|full|end [TEACHERS]   -> ml/kaggle_long/long-f31check, long-f31a, ...
check = a few steps on a free CPU (every pack, the real teachers); test = ml/kaggle_long/probe.py and then 240 steps on two T4s with one pack and one teacher (half precision exists only there); a = the first 25 minutes on two T4s, to see that it runs well; b = goes on from a's state.pt with the same teachers; c = goes on from b's with TEACHERS; full = everything in one session (8.5 hours) with TEACHERS (a and b taught nothing: RUNS.md, 26 Dec).
Push: cd ml/kaggle_long/long-f31a && kaggle kernels push -p . -t SECONDS   (check 9000, a 6000, b and c 32400)"""
import json
import subprocess
import sys

TODAY = "ft8+ft10+ft12+lp1_raw=35:35,ft11*3+ft13*3+lp2_raw*2=35:35,lp2=30:30"  # RESULTS.md, 25 Dec evening
part, teachers = sys.argv[1], (sys.argv[2:] + [TODAY])[0]
run = dict(name="f31", gpu=1, kernels=["long-pack-oi7", "long-pack-oi8", "oi-fetch8-p0", "oi-fetch8-p1", *(f"app-screens-p{k}" for k in range(4))], packs="base,oi6,oi7,oi8,oi9p0,oi9p1,app0,app1,app2,app3",
           teachers=teachers, patch_from="0", init="f30b.pt", drop="drop.json,minors.json", more="more.json", nude_mix=.15, steps=45000, pause=25, bs=512, fresh_bs=256, buffer=16000, warm=300, saves=9, log_every=50,
           compile=2, resume=1, two=1, trust=0, same_view=1, same_jitter=1, dropout=0.0, phone_share=.2, app_share=.1, phone_min=150, strata="0.25,0.2", out_weight="1,0.7,1,0.3,1.5,2", soft_pos="1,1,1,1,2,2",
           zone_weight=.3, patch=5.0, feat_end=.3, held_public=6000, held_from="oi_fetch3,oi_fetch4,oi_fetch5")
if part == "check":
    run.update(gpu=0, two=2, steps=16, pause=0, bs=32, fresh_bs=16, buffer=128, warm=4, saves=1, log_every=2, exam_cut=200, held_public=600, settle=2)
if part == "test":
    run.update(packs="base", kernels=[], teachers="lp2=30:30", steps=240, pause=0, bs=512, buffer=4000, warm=60, saves=1, log_every=20, exam_cut=200, held_public=600, settle=2, name="t", probe=1)
if part == "b":
    run.update(state="state.pt", pause=290, log_every=500, kernels=run["kernels"] + ["long-f31a"])
if part == "c":  # the new teachers' weights come from the teachers' own job
    run.update(state="state.pt", pause=505, log_every=500, kernels=run["kernels"] + ["long-f31b", "teacher-ft14"])
if part == "full":
    run.update(name="f31", pause=500, log_every=250, kernels=run["kernels"] + ["teacher-ft14"])
if part == "end":  # full ended at step 38,000 of 45,000 with an error of the trainer: goes on from its state.pt of step 35,000, which is in a dataset of its own, because a job that ended with an error cannot be a source
    run.update(name="f31", state="state.pt", pause=500, log_every=250, kernels=run["kernels"] + ["teacher-ft14"], datasets=["f31-state"])
subprocess.run([sys.executable, "ml/kaggle_long/make.py", json.dumps(run), f"long-f31{part}"], check=True)
