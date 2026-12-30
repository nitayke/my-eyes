"""The jobs of f36 (ml/improve/specs/f36.json) on free Kaggle T4s: python ml/kaggle_long/f36.py check|try|a|b [STEPS]   -> ml/kaggle_long/long-f36check, long-f36try, long-f36a, long-f36b
f34b's recipe goes on from f34m, with new pictures of borderline clothing (ml/kaggle_women) and the drawings built again (ml/kaggle_draw). a and b differ in the seed only; the mean of their last weights is judged.
check = a few steps on a free CPU with every pack and the real teachers; try = 600 steps on the T4s, to see the speed and that it learns. The full runs start only with the user's yes.
Sources: the clean copies of the packs (ml/kaggle_clean: no picture that may show a minor). `f31-inputs` is NOT among them: its probe_heads.pt is the old one and its minors.json lacks the newest names; all lists come from the job `modesty-f36-lists` (ml/kaggle_f36_lists).
"""
import json
import subprocess
import sys

part, steps = sys.argv[1], int((sys.argv[2:] + ["30000"])[0])
spec = json.load(open("ml/improve/specs/f36.json", encoding="utf-8"))["run"]
kernels = ["clean-base", "clean-oi", "long-pack-oi7", "social", *(f"women-p{k}" for k in range(5)), *(f"draw-p{k}" for k in range(4)), "f36-lists"]
datasets = ["f27-inputs", "f32-inputs", "f34-state", "teachers-v9"]
run = dict(name=f"f36{part}", gpu=1, seed=dict(b=1).get(part, 0), teachers="teacher_ft19x6_lp1v9_raw.pt=40:40,teacher_ft20.pt=30:30,teacher_lp2v9.pt=30:30", patch_from="0", init="f34m_raw.pt", nude_mix=.15, bs=512, fresh_bs=256, buffer=16000, warm=300, saves=6,
           log_every=250, compile=2, resume=1, two=1, trust=0, same_view=1, same_jitter=1, dropout=0.0, phone_share=.07, app_share=.08, phone_min=150, strata="0.25,0.2,0.15", out_weight="1,1.2,1.2,0.3,1.5,2", soft_pos="1,1,1,1,2,2", zone_weight=.3, patch=5.0,
           feat_end=.3, held_public=6000, held_from="oi_fetch3,oi_fetch4,oi_fetch5")
run.update(spec, steps=steps, pause=500)
if part == "check":
    run.update(gpu=0, two=2, steps=16, pause=0, bs=32, fresh_bs=16, buffer=128, warm=4, saves=1, log_every=2, exam_cut=16, held_public=60, settle=2)  # with exam_cut=200 (~2,800 pictures through three teachers on a CPU) it was not over after 45 minutes
if part == "try":
    run.update(steps=600, saves=1, log_every=50, exam_cut=300, held_public=600)
d = f"long-f36{part}"
subprocess.run([sys.executable, "ml/kaggle_long/make.py", json.dumps(run), d], check=True)
f = f"ml/kaggle_long/{d}/kernel-metadata.json"
m = json.load(open(f))
m.update(kernel_sources=[f"nitayke/modesty-{k}" for k in kernels], dataset_sources=[f"nitayke/modesty-{k}" for k in datasets])
json.dump(m, open(f, "w", newline="\n"), indent=2)
