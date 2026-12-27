"""Does blending two pictures (train_long.py --mix) help on phone pictures that the model never saw? python ml/kaggle_long/f33.py mix0|mix5 [STEPS]   -> ml/kaggle_long/long-f33mix0, long-f33mix5
f31 copies its teachers on the phone regions of its training and fails on unseen ones (RESULTS.md, 27 Dec 2026): each region was shown ~240 times. A blend of two pictures hardly ever comes twice, and the teachers answer the blend
itself, so its answer is right. Two short runs from f32's final weights with f32's recipe, half its learning rate (they start from a good place), and one difference: mix 0 or .5 (half of the views, until the last 12% of the steps).
Judge: `held` of the last step, first the phone regions. Push: ml/.venv/Scripts/python ml/kaggle_push.py 7200 ml/kaggle_long/long-f33mix0 ml/kaggle_long/long-f33mix5"""
import json
import subprocess
import sys

part, steps = sys.argv[1], int((sys.argv[2:] + ["6500"])[0])
run = dict(name=f"f33{part}", gpu=1, kernels=["long-pack-oi7", "long-pack-oi8", "oi-fetch8-p0", "oi-fetch8-p1", *(f"app-screens-p{k}" for k in range(4)), "teacher-ft14", "long-f32full", "social"], datasets=["f32-inputs"],
           packs="base,oi6,oi7,oi8,oi9p0,oi9p1,app0,app1,app2,app3,soc0,emoji", exam_rows="socheld", shares="/social/=0.3,/phone_synth_emoji/=0.01",
           teachers="ft8+ft10+ft12+ft17*3+lp1_raw=40:40,ft15=30:30,lp2=30:30", patch_from="0", init="f32/last_ema.pt", drop="drop.json,minors.json,drop32.json", more="more32.json", nude_mix=.15, steps=steps, pause=500, bs=512, fresh_bs=256,
           buffer=16000, warm=300, saves=2, log_every=250, compile=2, resume=1, two=1, trust=0, same_view=1, same_jitter=1, dropout=0.0, phone_share=.2, app_share=.08, phone_min=150, strata="0.25,0.2,0.15", out_weight="1,1.2,1.2,0.3,1.5,2",
           soft_pos="1,1,1,1,2,2", zone_weight=.3, patch=5.0, feat_end=.3, held_public=6000, held_from="oi_fetch3,oi_fetch4,oi_fetch5", lr=1e-3, mix=dict(mix0=0.0, mix5=0.5)[part])
subprocess.run([sys.executable, "ml/kaggle_long/make.py", json.dumps(run), f"long-f33{part}"], check=True)
