"""Guide v10 labels (belly / thigh / chest amount) for the close calls of level 2/3, first meant for Antigravity, done by Haiku agents (user, 30 Dec 2026; RESULTS.md).

    python -I ml/gemini_v10.py build    # from the repo root; writes ml/out/gemini_v10/{TASK.md, batch_*.txt, img/}
    python -I ml/gemini_v10.py check    # format, hidden controls, repeats, rates per part -> gemini_v10_key/merged.jsonl

Rows: public pictures of ml/out/hard whose v9 answers say bare belly, upper thigh or breast skin, without swimwear or nudity (those stay
level 2 in v10). Out: possible minors, the drop lists. Hidden: 19 controls whose answer was checked by eye, 20 pictures given twice.
The key is in ml/out/gemini_v10_key, outside the folder the labeler works in. Locked-test names are refused.
"""
import collections
import glob
import json
import os
import random
import shutil
import sys

OUT, KEY, PARTS = "ml/out/gemini_v10", "ml/out/gemini_v10_key", 7
WIN = r"C:\Users\user\Desktop\projects\my-eyes\ml\out\gemini_v10"
VALS = {"belly": ("covered", "strip", "half", "most", "unseen"), "thigh": ("covered", "part", "to_hip", "unseen"),
        "chest": ("covered", "low", "clear", "unseen")}
KEYS = {"id", "seen", "woman", "nudity", "swimwear", "sitting", *VALS}


def load(p):
    return json.load(open(p, encoding="utf-8"))


def build(task):
    assert not os.path.exists(OUT), OUT + " exists: labels may be in it"
    rows = load("ml/out/auto/list_hard_all_v9.json")
    bad = set()
    for f in ("ft14_inputs/minors.json", "f36/women/drop36.json", "vast/drop34.json"):
        bad |= set(load("ml/out/" + f))
    for f in glob.glob("ml/locked_test_v*.jsonl"):
        bad |= {json.loads(x)["path"].replace("\\", "/").rsplit("/", 1)[1] for x in open(f, encoding="utf-8")}
    want = [r["path"] for r in rows if r["t_woman"] == 1 and r["t_nude"] != 1 and r["z_swim"] != 1
            and 1 in (r["z_belly"], r["z_thigh_up"], r["z_breast"])]
    ctl = load(KEY + "/controls.json")  # {path: "yes" | "no"}
    want = [p for p in want if p.rsplit("/", 1)[1] not in bad and p not in ctl]
    assert not [p for p in ctl if p.rsplit("/", 1)[1] in bad]
    assert not [p for p in [*want, *ctl] if not os.path.exists(p)]
    rng = random.Random(10)
    rng.shuffle(want)
    parts = [want[i::PARTS] for i in range(PARTS)]
    for i, p in enumerate(rng.sample(sorted(ctl), len(ctl))):
        parts[i % PARTS].append(p)
    for i, p in enumerate(want[:20]):  # want[i] is in part i % PARTS: its repeat goes to another part
        parts[(i + 3) % PARTS].append(p)
    os.makedirs(OUT + "/img")
    key, n = {}, 0
    for i, part in enumerate(parts, 1):
        rng.shuffle(part)
        with open(f"{OUT}/batch_P{i}.txt", "w", encoding="utf-8", newline="\n") as f:
            for p in part:
                n += 1
                name = f"p{n:04d}"
                shutil.copyfile(p, f"{OUT}/img/{name}.jpg")
                key[name] = {"path": p, "part": i, "control": ctl.get(p)}
                f.write(f"{name}\t{WIN}\\img\\{name}.jpg\n")
    json.dump(key, open(KEY + "/key.json", "w", newline="\n"), indent=0)
    text = open(task, encoding="utf-8").read()
    text = text.replace("__N__", str(n)).replace("__DIR__", WIN).replace("__PARTS__", ", ".join(f"P{i}" for i in range(1, PARTS + 1)))
    open(OUT + "/TASK.md", "w", encoding="utf-8", newline="\n").write(text)
    print(len(want), "pictures +", len(ctl), "controls + 20 repeats =", n, "lines;", [len(p) for p in parts])


def valid(r):
    if r.get("skip") is True or r.get("unreadable") is True:
        return len(r) == 2
    return set(r) == KEYS and all(r[k] in v for k, v in VALS.items()) and bool(str(r["seen"]).strip()) \
        and all(isinstance(r[k], bool) for k in ("woman", "nudity", "swimwear", "sitting"))


def level2(r):
    """The v10 border: one very bare zone, swimwear or nudity."""
    return r["nudity"] or r["swimwear"] or r["belly"] == "most" or r["thigh"] == "to_hip" or r["chest"] == "clear"


def check():
    key, got, wrong = load(KEY + "/key.json"), {}, 0
    for i in range(1, PARTS + 1):
        path, c = f"{OUT}/labels_P{i}.jsonl", collections.Counter()
        ids = [k for k, v in key.items() if v["part"] == i]
        for line in open(path, encoding="utf-8-sig") if os.path.exists(path) else []:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                ok = valid(r) and r["id"] in ids and r["id"] not in got
            except (ValueError, KeyError, TypeError, AttributeError):
                ok = False
            if not ok:
                wrong += 1
                print("  bad line:", line.strip()[:160])
                continue
            got[r["id"]] = r
            c["n"] += 1
            c["skip" if "skip" in r else "unreadable" if "unreadable" in r else "level2" if level2(r) else "not"] += 1
        print(f"P{i}: {c['n']}/{len(ids)}", dict(c))
    full = {k: r for k, r in got.items() if "seen" in r}
    seen = collections.Counter(r["seen"] for r in full.values())
    print("bad lines:", wrong, "| descriptions used 3+ times:", [s for s, n in seen.items() if n > 2])
    for want in ("yes", "no"):
        ids = [k for k in full if key[k]["control"] == want]
        # "yes" is a woman in a bikini, belly and thighs bare; "no" is a woman in everyday clothes with nothing bare
        miss = [k for k in ids if level2(full[k]) != (want == "yes") or (want == "yes" and full[k]["belly"] != "most")]
        print(f"controls '{want}': {len(ids) - len(miss)} of {len(ids)} right, wrong: {miss}")
    by = collections.defaultdict(list)
    for k, r in full.items():
        by[key[k]["path"]].append(r)
    two = [v for v in by.values() if len(v) == 2]
    print("repeats:", len(two), "| same level:", sum(level2(a) == level2(b) for a, b in two),
          "|", {z: sum(a[z] == b[z] for a, b in two) for z in VALS})
    for z in VALS:
        print(z, dict(collections.Counter(r[z] for r in full.values())))
    with open(KEY + "/merged.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for k, r in got.items():
            f.write(json.dumps({**r, "path": key[k]["path"], "control": key[k]["control"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "ml/gemini_v10_task.md")
    else:
        check()
