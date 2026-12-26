"""The jobs of f32: f31's final weights go on with pictures of social networks (ml/kaggle_social) and emojis: python ml/kaggle_long/f32.py check|full [STEPS]   -> ml/kaggle_long/long-f32check, long-f32full
check = a few steps on a free CPU with every pack and the real teachers. The recipe is f31's (ml/kaggle_long/f31.py) but for one thing: level 3 counts more, because there the phone model is two to three times worse than its teachers
(RESULTS.md, 27 Dec 2026, locked test v11): casual weighs 1.2 instead of .7 and reveal 1.2 instead of 1, and women about whom level 3 has something to say get 15% of every batch (third number of strata).
Push: ml/.venv/Scripts/python ml/kaggle_push.py SECONDS ml/kaggle_long/long-f32check   (check 9000, full 32400)"""
import json
import subprocess
import sys

part, steps = sys.argv[1], int((sys.argv[2:] + ["30000"])[0])
run = dict(name="f32", gpu=1, kernels=["long-pack-oi7", "long-pack-oi8", "oi-fetch8-p0", "oi-fetch8-p1", *(f"app-screens-p{k}" for k in range(4)), "teacher-ft14", "long-f31end", "social"], datasets=["f32-inputs"],
           packs="base,oi6,oi7,oi8,oi9p0,oi9p1,app0,app1,app2,app3,soc0,emoji", exam_rows="socheld", shares="/social/=0.3,/phone_synth_emoji/=0.01",
           teachers="ft8+ft10+ft12+ft17*3+lp1_raw=40:40,ft15=30:30,lp2=30:30", patch_from="0", init="f31/last_ema.pt", drop="drop.json,minors.json,drop32.json", more="more32.json", nude_mix=.15, steps=steps, pause=500, bs=512, fresh_bs=256,
           buffer=16000, warm=300, saves=6, log_every=250, compile=2, resume=1, two=1, trust=0, same_view=1, same_jitter=1, dropout=0.0, phone_share=.2, app_share=.08, phone_min=150, strata="0.25,0.2,0.15", out_weight="1,1.2,1.2,0.3,1.5,2",
           soft_pos="1,1,1,1,2,2", zone_weight=.3, patch=5.0, feat_end=.3, held_public=6000, held_from="oi_fetch3,oi_fetch4,oi_fetch5")
if part == "check":
    run.update(gpu=0, two=2, steps=16, pause=0, bs=32, fresh_bs=16, buffer=128, warm=4, saves=1, log_every=2, exam_cut=200, held_public=600, settle=2)
subprocess.run([sys.executable, "ml/kaggle_long/make.py", json.dumps(run), f"long-f32{part}"], check=True)
