"""What is under a nudity cover above each t_nude gate? Picks the "sure nudity" gate for the no-tap-reveal tier
(spec 2.3.4, 14 Dec 2026). Dev parts only (a decision). Default ckpt = the app model (v7).

    ml/.venv/Scripts/python ml/nude_gate.py [ckpt] [arch]
"""
import json, os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, "ml")
from dataset import feed_test, nude_test, TARGETS  # noqa
from train_student import evaluate, load_net  # noqa
from levels import targets  # noqa

net = load_net(sys.argv[1] if len(sys.argv) > 1 else "ml/out/student_v7/out/best.pt",
               sys.argv[2] if len(sys.argv) > 2 else "large")
J = TARGETS.index("t_nude")
GATES = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)

def cls(r):
    if r.get("t_nude") == 1: return "nude"
    if r.get("t_strong") == 1 or r.get("t_reveal") == 1: return "revealing"
    if r.get("group"): return r["group"]
    if r.get("t_woman") == 1: return "modest_woman"
    if r.get("t_manpart") == 1: return "man_partial"
    return "other"

def report(name, rows):
    _, p = evaluate(net, rows)
    s = p[:, J]; c = np.array([cls(r) for r in rows])
    npos = (c == "nude").sum()
    print(f"\n== {name}: {len(rows)} rows, {npos} nude")
    for g in GATES:
        m = s >= g
        kinds = {k: int((c[m] == k).sum()) for k in sorted(set(c[m]))}
        fp = int(m.sum() - (c[m] == "nude").sum())
        print(f"gate {g:.2f}: covered {int(m.sum()):4d} | nude caught {int((m & (c=='nude')).sum())}/{npos} "
              f"| not nude {fp} ({fp/max(m.sum(),1):.0%} of covers) | {kinds}")
    return s, c

report("feed_test dev", [r for r in feed_test(part="dev") if r.get("t_nude") is not None])
report("nude_test dev", nude_test(part="dev"))

D = "apps/android-spike/tools/build/label_set"
H = {}
for l in open(f"{D}/labels_v4.jsonl", encoding="utf-8"):
    if l.strip():
        a = json.loads(l); H[a["id"]] = a
rows = []
for i, a in H.items():
    t = targets(a)
    if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
        t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
    p = f"{D}/img/{i}.jpg"
    if t is not None and os.path.exists(p):
        rows.append(dict(path=p, **t))
report("phone label_set", rows)
