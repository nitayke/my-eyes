"""Writes the jobs of a rented machine (ml/vast) into ml/out/vast, from the same templates as the Kaggle jobs.

    python ml/vast/make_jobs.py draw [check]              -> draw.py: a pack of drawings (four of the seven false covers reported on 27 Dec 2026 were drawings). Nobody labels them: the teachers answer in the training
    python ml/vast/make_jobs.py f34 TEACHERS [STEPS]      -> f34a.py, f34b.py: two full trainings of the phone model with teachers of guide v9, one on each GPU, the only difference between them how often a real phone region comes back
On the machine: CUDA_VISIBLE_DEVICES=0 python f34a.py
"""
import base64
import io
import os
import sys
import zipfile

OUT, SOC = "ml/out/vast", "ml/kaggle_social/template.py"


def code(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f"ml/{f}", os.path.basename(f))
    return repr(base64.b85encode(b.getvalue()).decode())


def sub(s, a, b, n=1):
    if s.count(a) != n:
        raise SystemExit(f"{s.count(a)} x {a[:80]}")
    return s.replace(a, b)


def write(name, s):
    compile(s, name, "exec")
    open(f"{OUT}/{name}", "w", encoding="utf-8", newline="\n").write(s)
    print("written", f"{OUT}/{name}", len(s) // 1000, "KB")


def draw(check):
    """DomainNet: clipart, infographics, paintings, sketches of 345 everyday things. MMSVG-Illustration: flat drawings as in apps. The two small sets: people as cartoons."""
    some = lambda part: ("domain", [0, 1, 2, 5], part)  # noqa: E731  (not photos, not the scribbles of quickdraw)
    plan = [("domain", "wltjr1007/DomainNet", 0, some(.5)), ("flat", "OmniSVG/MMSVG-Illustration", 3), ("toon", "Norod78/cartoon-blip-captions", 0), ("face", "Norod78/caricature-portraits-blip-captions-512", 0)]
    s = open(SOC, encoding="utf-8").read()
    s = sub(s, "__CODE__", code(("merge_teachers.py", "train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py")))
    s = sub(s, "__PLAN__", repr((plan[1:] if check else plan, 400 if check else 0, 40)))
    s = sub(s, "        for _ in range(4):\n            if subprocess", "        ready = f\"/root/hf/{os.path.basename(self.files[k][1])}\"  # already on this machine\n        if os.path.exists(ready):\n            os.link(ready, f)\n            return f\n        for _ in range(4):\n            if subprocess")
    s = sub(s, 'one("f31/last_ema.pt")', 'one("new/f31v9h.pt")')  # the model that is in the app
    s = sub(s, "h=K[\"h\"], ", "")  # its hidden layer is large and nobody needs it here
    for a, b in (("socheld", "drawheld"), ("soc0", "draw0"), ("soc_sigs", "draw_sigs"), ("soc_scores", "draw_scores"), ("/tmp/social/", "/tmp/draw/"), ('f"social_{g}"', 'f"draw_{g}"')):
        assert a in s, a
        s = s.replace(a, b)
    write("draw.py", s)


def f34(teachers, steps):
    base = dict(packs="base,oi6,oi7,oi8,oi9p0,oi9p1,app0,app1,app2,app3,soc0,emoji,draw0", exam_rows="socheld,drawheld", shares="/social/=0.27,/draw/=0.06,/phone_synth_emoji/=0.01", teachers=teachers, patch_from="0", init="f32/last_ema.pt",
                drop="drop.json,minors.json,drop32.json,drop34.json", more="more34.json", nude_mix=.15, steps=steps, bs=512, fresh_bs=256, buffer=16000, warm=300, saves=10, log_every=250, compile=2, resume=1, two=0, trust=0, same_view=1,
                same_jitter=1, dropout=0.0, app_share=.08, phone_min=150, strata="0.25,0.2,0.15", out_weight="1,1.2,1.2,0.3,1.5,2", soft_pos="1,1,1,1,2,2", zone_weight=.3, patch=5.0, feat_end=.3, held_public=6000,
                held_from="oi_fetch3,oi_fetch4,oi_fetch5", workers=int(os.environ.get("WORKERS", "13")))  # f32's recipe
    for part, more in (("a", dict(phone_share=.2)), ("b", dict(phone_share=.07))):
        s = open("ml/kaggle_long/template.py", encoding="utf-8").read()
        s = sub(s, "__RUN__", repr(dict(base, name=f"f34{part}", **more)))
        s = sub(s, "__CODE__", code(("kaggle_long/probe.py", "merge_teachers.py", "train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py")))
        s = sub(s, "if room > size + 8e9:", "if False:")  # the packs are on this disk already
        s = s.replace('"/tmp', f'"/tmp/f34{part}').replace('"/kaggle/working', '"/root/out').replace("df -h /tmp/", "df -h /tmp/")
        write(f"f34{part}.py", s)


os.makedirs(OUT, exist_ok=True)
if sys.argv[1] == "draw":
    draw("check" in sys.argv)
else:
    f34(sys.argv[2], int((sys.argv[3:] + ["30000"])[0]))
