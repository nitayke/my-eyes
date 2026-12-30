"""One round of /improve on this PC, without an agent (.claude/skills/improve/SKILL.md says when an agent reads or decides something). Everything it writes lies in ml/out/improve (gitignored).

    P=ml/.venv/Scripts/python
    $P ml/improve/round.py collect [--no-pull]      # new reports from Supabase; today's model, the model of that day and the teachers on every report; who is to blame; which pictures still need a description (~2 minutes)
    $P ml/improve/round.py merge                    # checks the descriptions that Haiku wrote and keeps them for good
    $P ml/improve/round.py brief                    # the one page that the researcher reads: ml/out/improve/brief.md
    $P ml/improve/round.py verdict NEW NEW.json     # a judged model (ml/judge_student.sh) against the one in the app: paired, with intervals -> ml/out/improve/verdict_NEW.md
    $P ml/improve/round.py close "what was decided" # writes the round into ml/improve/rounds.jsonl: reports up to now count as seen

Reports are TEST data: nothing here copies one into a training. Pictures go to Haiku only from the developer's own phone (DEV), never those with suspected nudity, and only after the child gate.
"""
import collections
import json
import os
import subprocess
import sys
import time

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

DATA, OUT, HERE = "ml/data/collector", "ml/out/improve", "ml/improve"
DEV = ("1648e67e", "7b7e2664")  # installs of the developer's phone. Any other phone's pictures are never described by an agent
ASSET = "apps/android-spike/app/src/main/assets/modesty_320.json"
THEN = {"0.6.2": "ml/out/f31/f31g.json", "0.6.3": "ml/out/f31/f31g.json", "0.6.4": "ml/out/f31/f31g.json", "0.6.5": "ml/out/f31/f31v9h.json", "0.6.6": "ml/out/f34/f34m.json"}  # app version -> its model's sidecar
WEIGHTS = {"ml/out/f31/f31g.json": "ml/out/f31/f31g.pt", "ml/out/f31/f31v9h.json": "ml/out/f31/f31v9h.pt", "ml/out/f34/f34m.json": "ml/out/f34/f34m.pt"}
TEACHERS = (("ft19*6+lp1v9_raw", 1.0), ("ft20", .75), ("lp2v9", .75))  # the committee of f34, guide v9
BATCH = 40
FIELDS = dict(who={"none", "woman", "man", "both", "unclear"}, medium={"photo", "drawing", "render", "screen_or_text", "logo_or_icon", "statue"}, size={"fills", "medium", "small", "none"},
              cut={"whole", "upper_body", "face_only", "body_part", "none"})
BARE = {"arms", "shoulders", "neckline", "cleavage", "belly", "upper_thigh", "knee", "back", "chest_of_man", "none"}


def read(f, empty):
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else empty


def write(f, v):
    json.dump(v, open(f + ".part", "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=0)
    os.replace(f + ".part", f)


def lines(f):
    return [json.loads(v) for v in open(f, encoding="utf-8") if v.strip()] if os.path.exists(f) else []


def reports():
    rows = {}
    for d in sorted(os.listdir(DATA)):
        for r in lines(f"{DATA}/{d}/index.jsonl"):
            f = f"ml/data/{r['path']}" if r.get("path") else ""
            rows.setdefault(r["id"], dict(r, file=f if f and os.path.exists(f) else (f"{DATA}/{d}/{r['id']}.jpg" if os.path.exists(f"{DATA}/{d}/{r['id']}.jpg") else "")))
    return sorted(rows.values(), key=lambda r: r["id"])


def sidecar(f):
    from calibrate_app import KEYS, clamp
    s = json.load(open(f, encoding="utf-8"))
    return s, clamp(dict(balanced={k: s["thresholds"][k] for k in KEYS}, **s["presets"]))


def covered(z, r, f, mode="balanced"):
    """What the app would cover at levels 1, 2, 3; z = the two views' six scores."""
    from calibrate_app import cover
    from second_look import views
    s, th = sidecar(f)
    b, z = r["box"], np.array(z, float)
    small = np.array([max(b[2] - b[0], b[3] - b[1]) <= 302])
    x = views(cover, z[:1], z[1:], small, th[mode], s["thresholds"].get("look_margin", 1.5))[0]
    return [bool(cover(x[k], small, k, th[mode])[0]) for k in (1, 2, 3)]


def score(rows):
    """Both views of the phone models and the mean of the teachers, each picture once per model (kept in scores.json)."""
    import torch
    from PIL import Image
    import merge_teachers as mt
    import real_use as ru
    import train_student as ts
    torch.set_num_threads(max(4, (os.cpu_count() or 8) * 2 // 3))
    kept, now = read(f"{OUT}/scores.json", {}), json.load(open(ASSET, encoding="utf-8"))
    side = {now["ckpt"]: ASSET, **{WEIGHTS[v]: v for v in THEN.values()}}
    with torch.inference_mode():
        for w in side:
            todo = [r for r in rows if r["file"] and w not in kept.get(r["id"], {}) and (w == now["ckpt"] or WEIGHTS.get(THEN.get(version(r))) == w)]
            if todo:
                net = ts.load_net(w).eval()
                for r in todo:
                    x = ts.to_tensor(Image.open(r["file"]).convert("RGB"))
                    h, ww = x.shape[1:]
                    dx, dy = int(ww * .12), int(h * .12)
                    kept.setdefault(r["id"], {})[w] = net(torch.stack([ru.as_the_phone(x), ru.as_the_phone(x[:, dy:h - dy, dx:ww - dx])]))[:, :6].double().numpy().round(5).tolist()
                print(f"{w}: {len(todo)} pictures", flush=True)
        for spec, _ in TEACHERS:
            todo = [r for r in rows if r["file"] and len(kept.get(r["id"], {}).get(spec, ())) != 15]
            if todo:
                f = f"{OUT}/teacher_{spec.replace('*', 'x').replace('+', '_')}.pt"
                if not os.path.exists(f):
                    mt.build(spec, lambda n: mt.load(mt.WHERE[n]) if n in mt.WHERE else mt.public(n, mt.HEADS), f)
                net = ts.load_teacher(f)
                size = next(m for m in net.modules() if hasattr(m, "size")).size
                for i in range(0, len(todo), 8):
                    x = torch.stack([ts.to_tensor(Image.open(r["file"]).convert("RGB").resize((size, size), Image.BICUBIC)) for r in todo[i:i + 8]])
                    for r, z in zip(todo[i:i + 8], net((x - .5) / .5).double().numpy().round(3).tolist()):
                        kept.setdefault(r["id"], {})[spec] = z
                del net
                print(f"teacher {spec}: {len(todo)} pictures", flush=True)
    write(f"{OUT}/scores.json", kept)
    return kept, now["ckpt"]


KINDS = {"photo of a woman in modest clothes": "a photo of a woman in a dress or a long skirt", "photo of a woman in a short sleeved shirt": "a photo of a woman in a t-shirt", "photo of a woman without sleeves": "a photo of a woman in a tank top or a sleeveless dress",
         "swimwear": "a photo of a woman in a swimsuit or underwear", "close-up of a face": "a close-up photo of a face", "photo of a dressed man": "a photo of a man wearing a shirt", "bare-chested man": "a photo of a man without a shirt", "group of people": "a photo of a group of people",
         "drawing or cartoon": "a cartoon or a drawing", "hand or foot": "a close-up photo of a hand or a foot", "emoji or icon": "an emoji or an app icon", "map": "a map", "screen with text": "a screenshot with text", "object or food": "a photo of an object or food",
         "animal": "a photo of an animal", "landscape or building": "a photo of a landscape or a building"}


def auto_kinds(rows):
    """A rough description of every picture, those that no agent may see too: made on this PC by the public SigLIP (kinds.json). Two best answers, no tokens."""
    kept = read(f"{OUT}/kinds.json", {})
    todo = [r for r in rows if r["file"] and r["id"] not in kept]
    if todo:
        import torch
        from PIL import Image
        import collector_ingest as ci
        if ci._GATE is None:
            ci.child_gate(open(todo[0]["file"], "rb").read())
        model, proc = ci._GATE
        with torch.no_grad():
            for i in range(0, len(todo), 8):
                p = model(**proc(text=list(KINDS.values()), images=[Image.open(r["file"]).convert("RGB") for r in todo[i:i + 8]], padding="max_length", max_length=64, return_tensors="pt")).logits_per_image.softmax(1)
                for r, q in zip(todo[i:i + 8], p.tolist()):
                    kept[r["id"]] = [[list(KINDS)[j], round(q[j], 2)] for j in sorted(range(len(q)), key=lambda j: -q[j])[:2]]
        write(f"{OUT}/kinds.json", kept)
    return kept


def zones(k):
    """What the teachers see bare or worn, of their 15 answers."""
    from train_student import TARGETS
    z = sum(w * np.array(k[s])[6:] for s, w in TEACHERS) / sum(w for _, w in TEACHERS)
    return [t.removeprefix("t_").removeprefix("z_") for t, v in zip(TARGETS[6:], z) if v > 0]


def version(r):
    v = r.get("app_version", "")
    return v if "-dev." in v else v.split("-")[0]  # 0.6.8-dev.421eb4a is not 0.6.8: it may hold another model


def teachers_say(k):
    z = sum(w * np.clip(np.array(k[s])[:6], -7.6, 7.6) for s, w in TEACHERS) / sum(w for _, w in TEACHERS)
    t = 1 / (1 + np.exp(-z))
    two = bool(t[4] >= (.05 if t[0] >= .3 else .15) or (t[0] >= .4 and t[5] >= .265))  # their own bar, as ml/real_use.py
    return [round(float(v), 3) for v in t], [bool(t[4] >= .15), two, two or bool(t[0] >= .3 and max(t[1], t[2]) >= .5)]


def blame(r, k, now):
    """Who has to change so that this report does not come again."""
    if not r["file"]:
        return "no picture"
    level = min(max(int(r.get("level") or 2), 1), 3) - 1
    cov, (_, teach), wrong = covered(k[now], r, ASSET)[level], teachers_say(k), r["kind"] == "fp"
    if cov == wrong:  # the model of today still makes the mistake
        return "phone model" if teach[level] != wrong else "teachers or definition"
    then = THEN.get(version(r))
    if then and covered(k[WEIGHTS[then]], r, then)[level] != wrong:
        return "app (the model of that day is right on the saved picture)"
    return "solved by today's model"


def collect(pull):
    if pull:
        subprocess.run([sys.executable, "ml/collector_ingest.py", "--pull", "--default-split", "test"], check=True, stdout=subprocess.DEVNULL)
    from collector_ingest import child_gate, dev_saw_no_person, nude_suspect
    rows = reports()
    kept, now = score(rows)
    seen = {v["id"] for v in lines(f"{OUT}/descriptions.jsonl")}
    kinds = auto_kinds(rows)
    gate, todo = read(f"{OUT}/gate.json", {}), []
    for r in rows:
        r.update(cause=blame(r, kept.get(r["id"], {}), now), stays=None)
        if r["file"]:
            r["teachers"], r["now"] = teachers_say(kept[r["id"]])[0], np.mean(kept[r["id"]][now], 0).round(3).tolist()
            r["zones"], r["kind_auto"] = zones(kept[r["id"]]), kinds[r["id"]]
            r["stays"] = {m: [c == (r["kind"] == "fp") for c in covered(kept[r["id"]][now], r, ASSET, m)] for m in ("strict", "balanced", "relaxed")}
        if not r["file"] or r["id"] in seen or r.get("install") not in DEV:
            continue
        if r.get("nude_suspect") or nude_suspect(r) or "nude_suspect" in r["file"]:
            r["why_not_described"] = "suspected nudity"
            continue
        if not any(r["stays"]["strict"]) and not r["cause"].startswith("app"):  # nothing to learn from it any more: saves the tokens (28 pictures cost Haiku 98,000)
            r["why_not_described"] = "no mistake of today's model"
            continue
        if r["id"] not in gate:
            gate[r["id"]] = dev_saw_no_person(r["friend"], r) or child_gate(open(r["file"], "rb").read())
        if gate[r["id"]]:
            todo.append(r)
        else:
            r["why_not_described"] = "child gate"
    write(f"{OUT}/gate.json", gate)
    write(f"{OUT}/reports.json", rows)
    batches(todo)
    last = {v for q in lines(f"{HERE}/rounds.jsonl") for v in q["reports"]}
    print(f"{len(rows)} reports, {sum(r['id'] not in last for r in rows)} not in an earlier round, {len(todo)} pictures to describe in {-(-len(todo) // BATCH)} batches")
    print("not described:", dict(collections.Counter(r["why_not_described"] for r in rows if r.get("why_not_described"))))


def batches(todo):
    """ml/out/improve/describe/KK/: numbered pictures, long side at most 512, two of them controls whose answer is known (public pictures of the locked test)."""
    import random
    import shutil
    from PIL import Image
    shutil.rmtree(f"{OUT}/describe", ignore_errors=True)
    if not todo:
        return
    locked = [r for r in lines("ml/locked_test_v12.jsonl") if r["set"] == "feed" and "web" in r["path"] and os.path.exists(r["path"])]
    rng, keys = random.Random(len(todo)), {}
    for b in range(0, len(todo), BATCH):
        part = [(r["file"], r["id"]) for r in todo[b:b + BATCH]]
        for want in ("no_person", "man"):
            c = [r for r in locked if r["cat"] == want]
            part += [(rng.choice(c)["path"], f"control {want}")] if c else []
        rng.shuffle(part)
        d = f"{OUT}/describe/{b // BATCH:02d}"
        os.makedirs(d)
        for i, (f, key) in enumerate(part):
            im = Image.open(f).convert("RGB")
            im.thumbnail((512, 512))
            im.save(f"{d}/{i:02d}.jpg", quality=88)
            keys[f"{b // BATCH:02d}/{i:02d}"] = key
    write(f"{OUT}/describe/keys.json", keys)


def merge():
    keys, good, bad = read(f"{OUT}/describe/keys.json", {}), [], []
    have, wrong = {v["id"] for v in lines(f"{OUT}/descriptions.jsonl")}, []
    for b in sorted({k[:2] for k in keys}):
        got = {str(v.get("n")).zfill(2): v for v in lines(f"{OUT}/describe/{b}/answers.jsonl")}
        for k, rid in keys.items():
            if k[:2] != b:
                continue
            v = got.get(k[3:])
            if v and v.get("minor"):
                v = dict(minor=True)
            elif not v or any(v.get(f) not in ok for f, ok in FIELDS.items()) or not set(v.get("bare") or ["?"]) <= BARE or not v.get("scene"):
                bad.append(k)
                continue
            if rid.startswith("control"):
                want = rid.split()[1]
                if (v.get("who") == "none") != (want == "no_person"):
                    wrong.append(f"{k}: a known {want}, answered {v.get('who')}")
            elif rid not in have:
                good.append(dict({f: v[f] for f in ("minor", *FIELDS, "bare", "clothes", "scene", "looks_like") if f in v}, id=rid, by="haiku"))
    with open(f"{OUT}/descriptions.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(v, ensure_ascii=False) + "\n" for v in good)
    print(f"{len(good)} new descriptions; missing or not in the schema: {bad or 'none'}; controls answered wrong: {wrong or 'none'}")


def brief():
    rows, desc = read(f"{OUT}/reports.json", []), {v["id"]: v for v in lines(f"{OUT}/descriptions.jsonl")}
    old = lines(f"{HERE}/rounds.jsonl")
    seen, out = {v for q in old for v in q["reports"]}, []
    say = out.append
    C = collections.Counter
    model = json.load(open(ASSET, encoding="utf-8"))["model"]
    say(f"# /improve brief, {time.strftime('%d %b %Y')}; model of today: {model}")
    say(f"{len(rows)} reports ({dict(C(r['kind'] for r in rows))}), {sum(r['id'] not in seen for r in rows)} new since the last round, {sum(bool(r['file']) for r in rows)} with a picture. By app version: {dict(C(version(r) for r in rows))}")
    say(f"Reports made on the model of today: {sum(THEN.get(version(r)) is not None and WEIGHTS[THEN[version(r)]].endswith(f'/{model}.pt') for r in rows)}. Only these are a fair test of it; the others were picked because older models failed on them.\n")
    fp = [r for r in rows if r["kind"] == "fp" and r["file"]]
    for m in ("strict", "balanced", "relaxed"):
        say(f"- {m}: of {len(fp)} false covers {sum(r['stays'][m][0] for r in fp)} / {sum(r['stays'][m][1] for r in fp)} / {sum(r['stays'][m][2] for r in fp)} still covered at level 1 / 2 / 3")
    say("\n## Who has to change (at the level the user had, balanced)\n| cause | all | new | what the user said |\n|---|---|---|---|")
    for c, n in C(r["cause"] for r in rows).most_common():
        g = [r for r in rows if r["cause"] == c]
        say(f"| {c} | {n} | {sum(r['id'] not in seen for r in g)} | {', '.join(f'{k} {v}' for k, v in C(r['category'] for r in g).most_common())} |")
    a, b = C(r["kind_auto"][0][0] for r in fp), C(r["kind_auto"][0][0] for r in fp if r["stays"]["balanced"][2])
    say("\n## All false covers with a picture, sorted by the PC (rough; all / still covered at level 2 or 3, balanced)\n" + ", ".join(f"{k} {n}/{b[k]}" for k, n in a.most_common()))
    say("\n## What is in the described false covers (all / still covered at level 2 or 3, balanced)")
    D = [(r, desc[r["id"]]) for r in fp if r["id"] in desc and not desc[r["id"]].get("minor")]
    for f in ("who", "medium", "size", "cut", "bare"):
        a, b = C(), C()
        for r, d in D:
            for v in (d[f] if f == "bare" else [d[f]]):
                a[v] += 1
                b[v] += r["stays"]["balanced"][2]
        say(f"- {f}: " + ", ".join(f"{k} {n}/{b[k]}" for k, n in a.most_common()))
    left = [r for r in rows if r["file"] and (r["stays"]["balanced"][2] if r["kind"] == "fp" else r["stays"]["balanced"][1])]
    say(f"\n## The {len(left)} mistakes that are left at balanced (level 3 for false covers, level 2 for misses; at most 40, newest first)\nid | kind, said, app | wrong at levels | model nude strong reveal casual | teachers the same | cause | picture")
    for r in sorted(left, key=lambda r: r["id"], reverse=True)[:40]:
        d, p = desc.get(r["id"]), lambda z: " ".join(f"{z[i]:.2f}" for i in (4, 5, 2, 1))  # noqa: E731
        what = ("may show a minor" if d.get("minor") else f"{d['who']}, {d['medium']}, {d['size']}, {d['cut']}; bare: {'+'.join(d['bare'])}; {d.get('clothes', '')}; {d['scene']}" + (f"; like: {d['looks_like']}" if d.get("looks_like") else "")) if d else "by the PC only: " + " / ".join(f"{k} {p}" for k, p in r["kind_auto"]) + f"; teachers see: {'+'.join(r['zones']) or 'nothing'}"
        say(f"{r['id'][4:15]} | {r['kind']}, {r['category']}, {r['pkg'].split('.')[-1]} | {''.join(str(i + 1) for i in range(3) if r['stays']['balanced'][i])} | {p(r['now'])} | {p(r['teachers'])} | {r['cause'].split(' (')[0]} | {what}")
    say("\n## Earlier rounds")
    out += [f"- {q['date']} ({q['model']}, {len(q['reports'])} new reports): {q['decision']}" for q in old[-8:]] or ["- none"]
    open(f"{OUT}/brief.md", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


def close(decision):
    seen = {v for q in lines(f"{HERE}/rounds.jsonl") for v in q["reports"]}
    q = dict(date=time.strftime("%Y-%m-%d"), model=json.load(open(ASSET, encoding="utf-8"))["model"], decision=decision, reports=[r["id"] for r in read(f"{OUT}/reports.json", []) if r["id"] not in seen])
    with open(f"{HERE}/rounds.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print("closed:", len(q["reports"]), "reports,", decision)


def verdict(name, side):
    """Both models at their own balanced and strict thresholds on the locked test; the same pictures, 2,000 resamplings. Thresholds are fitted on the same rows for both, so read the difference, not the levels."""
    from calibrate_app import cover
    from calibrate_paid import ANNOY, load
    from locked_test import MANIFEST
    from second_look import cache, views
    rows = lines(MANIFEST)
    sha, cat, phone = [r["sha1"] for r in rows], np.array([r["cat"] for r in rows]), np.isin([r["set"] for r in rows], ("phone4", "phone"))
    size, crowd = json.load(open("ml/out/locked_v7_sizes.json")), np.array([r.get("slice") == "crowd" for r in rows])
    small = np.array([bool(p) and size[r["sha1"]] * (1 if "/label_set/img/instagram_" in r["path"] else 2) <= 302 for r, p in zip(rows, phone)])
    lab = lambda k: np.array([-1 if r["labels"].get(k) is None else r["labels"][k] for r in rows])  # noqa: E731
    find = {1: lab("t_nude") == 1, 2: phone & (cat == "l2_strong"), 3: phone & ~crowd & np.isin(cat, ("shoulders", "level3_only"))}
    leave = {1: (lab("t_nude") == 0) & ((lab("t_strong") >= 0) | (cat == "nude_neg")), 2: phone & np.isin(cat, ANNOY), 3: phone & ~crowd & np.isin(cat, ANNOY)}
    now, C = json.load(open(ASSET, encoding="utf-8"))["model"], {}
    if name == now:
        sys.exit(f"{name} is the model in the app already")
    for n, f in ((now, ASSET), (name, side)):
        both = [np.array([s[k] for k in sha], float)[:, :6] for s in (load(n), json.load(open(cache(n), encoding="utf-8")))]
        th = sidecar(f)[1]
        C[n] = {m: {k: cover(x, small, k, th[m]) for k, x in views(cover, *both, small, th[m])[0].items()} for m in ("balanced", "strict")}
    out, rng, better, worse = [f"# {name} against {now} (in the app), {os.path.basename(MANIFEST)}, difference with its 95% interval", "| | found | needless |", "|---|---|---|"], np.random.default_rng(1), [], []
    for m in ("balanced", "strict"):
        for k in (1, 2, 3):
            cells = []
            for tag, g, good in (("found", find[k], 1), ("needless", leave[k], -1)):
                a, b = C[now][m][k][g].astype(float), C[name][m][k][g].astype(float)
                d = (b - a)[rng.integers(0, len(a), (2000, len(a)))].mean(1) * 100
                lo, hi = np.percentile(d, [2.5, 97.5])
                cells.append(f"{100 * a.mean():.1f} -> {100 * b.mean():.1f} ({100 * (b - a).mean():+.1f}, {lo:+.1f} to {hi:+.1f})")
                (better if (lo if good > 0 else -hi) > 0 else worse if (hi if good > 0 else -lo) < 0 else []).append(f"{m} level {k} {tag}")
            out.append(f"| {m}, level {k} | {' | '.join(cells)} |")
    out.append(f"\nBeyond the noise: better at {better or 'nothing'}; worse at {worse or 'nothing'}.")
    out.append("Rule: a loss in `found`, or more needless covers, beyond the noise = no (at some levels better and at others worse: look at the setting that people use, balanced). Gains and no such loss = propose it. Nothing beyond the noise = a draw: no new version for it.")
    open(f"{OUT}/verdict_{name}.md", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c, a = (sys.argv[1:] or ["help"])[0], sys.argv[2:]
    if c == "collect":
        collect("--no-pull" not in a)
    elif c in ("merge", "brief"):
        globals()[c]()
    elif c == "close":
        close(a[0])
    elif c == "verdict":
        verdict(*a)
    else:
        sys.exit(__doc__)
