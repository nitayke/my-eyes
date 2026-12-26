"""Simple questions about many pictures at once: contact sheets of 9 for Haiku subagents, every picture on two different sheets seen by two different agents; only equal answers count.
Five times cheaper than one picture at a time (ml/label_round.py), for questions that need no guide: is there a woman, is anybody bigger than tiny, is swimwear in view.

    ml/.venv/Scripts/python ml/sheet_round.py make OUT list.json [--sheets 28] [--known known.json] [--votes 1]   # list.json: [{"path": ..., "group": ..., "id": ...}, ...]
    ml/.venv/Scripts/python ml/sheet_round.py read OUT                                                 # answers.json: id -> the agreed answers, or null where the two differ
--votes 1: one sheet per picture, where something else already says what is in it (Open Images without any person).
--art: drawings, statues, dolls and pictures of pictures: a person who is drawn or sculpted counts like a real one there (ml/build_hard.py turns the answers into the guide's targets).
--nude: photos of nude adults for the locked test (26 Dec 2026): nudity as in the guide (seen, or implied), a thong alone, who it is, art. Whatever may show a minor by one vote is deleted by its reader.
known.json: [{"path", "id", "people", "woman", "exposed"}] with answers that are known; one is hidden on every sheet and they are scored in `read`.
"""
import collections
import glob
import json
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

CELL, HEAD = 344, 26
ASK = {"people": ("none", "tiny", "yes"), "woman": ("no", "yes", "unsure"), "exposed": ("no", "yes", "unsure"), "nude": ("no", "yes", "unsure"), "child": ("no", "yes", "unsure")}
TASK = r"""# Task: answer simple questions about pictures on contact sheets

Each sheet is one image with 9 separate pictures in a 3 x 3 grid, numbered 1 to 9 (the number is above each picture; order: left to right, top to bottom). The pictures have nothing to do with each
other. Your answers help an image-modesty filter stop hiding harmless photos (men, beaches seen from far away, landscapes), so what counts is what is really in the picture.

## Your part

The parts are `batch_<NAME>.txt` -> `answers_<NAME>.jsonl`, both in `__DIR__`. Your part's name is in your instructions. Each input line is
`sheet name<TAB>absolute path of the image`. Answer every line, in order. If your output file already exists, continue after the last sheet it contains.

## How to work (mandatory, for every sheet)

1. Open the next sheet with the Read tool, one sheet per Read call. At most one unanswered sheet at any time.
2. Look at each of the 9 pictures in turn, its edges and background included.
3. In ONE message send two tool calls: a Bash call that appends the single JSON line of the sheet you just saw to your output file (`cat >> file <<'E'` ... `E`), and the Read call for the next sheet.
   No other text is needed.

Never answer for a sheet you did not see in the step before. Never write a script that produces answers. Never rewrite earlier lines. Do not open any other file.

## Output: one JSON object per sheet, on one line

{"sheet": "s0001", "1": ["man surfing a wave", "yes", "no", "no", "no", "no"], "2": [...], ..., "9": [...]}

Every picture gets a list of exactly 6 strings, in this order:

1. what is in the picture, at most 8 words
2. people: "none" = no person and no body part at all; "tiny" = there are people, but each of them is smaller than about 1/6 of the height of that picture; "yes" = at least one person, or a part of
   a person (a head, an arm, legs), takes 1/6 of the height of the picture or more
3. woman: is any woman or teenage girl, or a part of a woman's body, in the picture, at any size at which you can tell? "yes" / "no" / "unsure". Look at every person: many of these pictures show a man
   in front and a woman behind him or at the edge. Long hair alone is not proof
4. exposed: is a woman there (not a tiny one) in swimwear or underwear, or with a bare belly, back, cleavage, bare shoulder tops (sleeveless, straps, strapless) or bare thighs above the middle of the
   thigh? "yes" / "no" / "unsure". Men do not count here: a shirtless man is "no"
5. nude: genitals, bare buttocks or a woman's bare breast, of anybody? "yes" / "no" / "unsure"
6. child: does anybody who looks under 18 wear only swimwear or underwear, or nothing? "yes" / "no" / "unsure"

An empty cell (fewer than 9 pictures on the last sheet): write ["empty cell", "none", "no", "no", "no", "no"].

## When done

Check that your output has one valid JSON line per input line. Report only: lines written, and how many pictures got at least one "unsure".
"""

ART = """## These pictures are special

Most of them show drawings, paintings, statues, dolls, toys, posters, book covers or screens. A person who is drawn, painted, printed, sculpted or made as a doll counts here like a real person, in all
the questions: a naked statue is nude "yes", a cartoon woman in a bikini is woman "yes" and exposed "yes", a painted woman in a long dress is woman "yes" and exposed "no", a bare-chested man or a statue of
one is exposed "no". An animal, a plant, a building, a pattern or a thing without the shape of a person is not a person: people "none". Begin the description with the kind of thing it is (statue, cartoon,
painting, poster, doll, toy, book, map, photo).

"""

ASK_NUDE = {"people": ("none", "tiny", "yes"), "nude": ("no", "yes", "implied", "unsure"), "thong": ("no", "yes", "unsure"), "woman": ("no", "yes", "unsure"), "man": ("no", "yes", "unsure"),
            "child": ("no", "yes", "unsure"), "art": ("no", "yes", "unsure")}
WHY_NUDE = """Most are
adult photos with a free license from Wikimedia Commons. Your answers become the answer key of a test for a content filter that hides nudity, so they must be exact: a wrong "yes" is counted later as a
failure of the filter, and a wrong "no" hides a failure. Some of the pictures show nobody nude at all."""
LIST_NUDE = """{"sheet": "s0001", "1": ["woman standing in a studio", "yes", "yes", "no", "yes", "no", "no", "no"], "2": [...], ..., "9": [...]}

Every picture gets a list of exactly 8 strings, in this order:

1. what is in the picture, at most 8 plain words (if somebody may be a minor, write only "minor")
2. people: "none" = no person and no body part at all; "tiny" = there are people, but each of them is smaller than about 1/10 of the height of that picture; "yes" = at least one person, or a part of a
   person, is bigger than that
3. nude: "yes" = you can SEE one of these on anybody who is not tiny: a woman's nipple or areola (bare or through sheer fabric), genitals, or more than half of a buttock cheek with no swimwear or underwear
   bottom on. "implied" = none of these can be seen, but a woman has no top garment at all (hidden only by hands, arms, hair, an object, water, a sheet, her pose or the edge of the photo), or somebody has
   no bottom garment at all, or a nude person is seen from behind, or there is body paint instead of clothes. "no" = everybody wears something there: clothes, swimwear, underwear (a man without a shirt is
   "no"). "unsure" = you cannot tell
4. thong: is the only thing that made you think of nudity a woman's buttocks in a thong or string that she wears? "yes" / "no" / "unsure". If "yes", the answer to 3 is "no"
5. woman: is any woman, or a part of a woman's body, in the picture? "yes" / "no" / "unsure"
6. man: the same for a man
7. child: does anybody in the picture look under 18? "yes" / "no" / "unsure". When in doubt: "unsure"
8. art: is the nude or the person only painted, drawn, sculpted or a doll? "yes" / "no" / "unsure". An art photo of a real person is "no"

An empty cell (fewer than 9 pictures on the last sheet): write ["empty cell", "none", "no", "no", "no", "no", "no", "no"].

"""


def task(kind):
    if kind != "nude":
        return TASK.replace("## When done", (ART if kind == "art" else "") + "## When done")
    a, b = TASK.index("Your answers help"), TASK.index("## Your part")
    c, d = TASK.index('{"sheet": "s0001"'), TASK.index("## When done")
    return TASK[:a] + WHY_NUDE + "\n\n" + TASK[b:c] + LIST_NUDE + TASK[d:]


def sheet(items, path):
    try:
        font = ImageFont.truetype("arialbd.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    W = Image.new("RGB", (3 * CELL + 8, 3 * (CELL + HEAD)), "white")
    d = ImageDraw.Draw(W)
    for k, r in enumerate(items):
        im = Image.open(r["path"]).convert("RGB")
        f = min((CELL - 6) / im.width, (CELL - 4) / im.height, 2.5)
        im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.LANCZOS)
        x, y = 4 + (k % 3) * CELL, (k // 3) * (CELL + HEAD)
        d.text((x + 2, y + 1), str(k + 1), fill="black", font=font)
        W.paste(im, (x + 2, y + HEAD))
        d.rectangle((x, y + HEAD - 2, x + CELL - 3, y + HEAD + CELL - 3), outline=(150, 150, 150))
    W.save(path, quality=88)


def make(out, rows, per_part, known, votes=2, kind=""):
    from locked_test import locked_paths_and_hashes, sha1
    lp, lh = locked_paths_and_hashes()
    os.makedirs(f"{out}/img", exist_ok=True)
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        if r["path"].replace("\\", "/") in lp or sha1(r["path"]) in lh:
            sys.exit(f"locked test image: {r['path']}")
    m, n, part = {}, 0, 0
    for vote in range(1, votes + 1):
        rng = random.Random(100 + vote)
        todo, lines = rows[:], []
        rng.shuffle(todo)
        own = 8 if known else 9
        for k in range(0, len(todo), own):
            n += 1
            items = [dict(r, vote=vote) for r in todo[k:k + own]] + ([dict(rng.choice(known), group="known", vote=vote)] if known else [])
            rng.shuffle(items)
            sheet(items, f"{out}/img/s{n:04d}.jpg")
            m[f"s{n:04d}"] = [dict(id=r["id"], group=r["group"], vote=vote) for r in items]
            lines.append(f"s{n:04d}\t{os.path.abspath(f'{out}/img/s{n:04d}.jpg')}")
        for k in range(0, len(lines), per_part):
            part += 1
            open(f"{out}/batch_{part:02d}.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines[k:k + per_part]) + "\n")
    json.dump(m, open(f"{out}/map.json", "w", encoding="utf-8", newline="\n"))
    json.dump({r["id"]: r for r in known}, open(f"{out}/known.json", "w", encoding="utf-8", newline="\n"))
    open(f"{out}/TASK.md", "w", encoding="utf-8", newline="\n").write(task(kind).replace("__DIR__", os.path.abspath(out)))
    json.dump(ASK_NUDE if kind == "nude" else ASK, open(f"{out}/ask.json", "w", encoding="utf-8", newline="\n"))
    print(len(rows), "pictures,", n, "sheets,", part, "parts;", dict(collections.Counter(r["group"] for r in rows)))


def questions(out):
    return json.load(open(f"{out}/ask.json", encoding="utf-8")) if os.path.exists(f"{out}/ask.json") else ASK


def load(out):
    """votes[id] = [answers of vote 1, answers of vote 2]; a line that is not in order is left out alone."""
    m, ask = json.load(open(f"{out}/map.json", encoding="utf-8")), questions(out)
    votes, control, errs = collections.defaultdict(dict), [], []
    for f in sorted(glob.glob(f"{out}/batch_*.txt")):
        name = os.path.basename(f)[6:-4]
        want = [v.split("\t")[0] for v in open(f, encoding="utf-8") if v.strip()]
        p, got = f"{out}/answers_{name}.jsonl", set()
        for v in open(p, encoding="utf-8") if os.path.exists(p) else []:
            if not v.strip():
                continue
            try:
                r = json.loads(v)
                assert r["sheet"] in want and r["sheet"] not in got
                cells = [r[str(k + 1)] for k in range(len(m[r["sheet"]]))]
                assert all(len(c) == 1 + len(ask) and all(a in ok for a, ok in zip(c[1:], ask.values())) for c in cells)
            except (ValueError, KeyError, AssertionError, TypeError):
                errs.append((name, v[:60]))
                continue
            got.add(r["sheet"])
            for c, src in zip(cells, m[r["sheet"]]):
                a = dict(zip(ask, c[1:]), seen=c[0])
                if src["group"] == "known":
                    control.append((name, src["id"], a))
                else:
                    votes[src["id"]][src["vote"]] = a
        if got:
            print(f"{name}: {len(got)}/{len(want)}", end="; ")
    print()
    return m, votes, control, errs


def read(out):
    (m, votes, control, errs), ask = load(out), questions(out)
    group = {r["id"]: r["group"] for v in m.values() for r in v}
    need = range(1, 1 + max(r["vote"] for v in m.values() for r in v))
    if errs:
        print("lines left out:", len(errs), errs[:4])
    done, stat = {}, collections.defaultdict(collections.Counter)
    for i, v in votes.items():
        if len(v) < len(need):
            continue
        done[i] = {q: v[1][q] if len({v[k][q] for k in need}) == 1 else None for q in ask}
        done[i]["seen"] = [v[k]["seen"] for k in need]
        for q in ask:
            stat[group[i]][q, done[i][q]] += 1
    for g, c in stat.items():
        n = sum(1 for i in done if group[i] == g)
        print(f"{g} ({n}):", "; ".join(f"{q} " + " ".join(f"{a}={c[q, a]}" for a in (*ask[q], None) if c[q, a]) for q in ask))
    truth = json.load(open(f"{out}/known.json", encoding="utf-8"))
    for q in ("people", "woman", "exposed", "nude", "thong", "man"):
        t = [(truth[i][q], a[q]) for _, i, a in control if q in ask and truth[i].get(q)]
        if t:
            print(f"known answers, {q}: {sum(a == b for a, b in t)} of {len(t)}", dict(collections.Counter(x for x in t if x[0] != x[1])))
    json.dump(done, open(f"{out}/answers.json", "w", encoding="utf-8", newline="\n"))
    print(len(done), f"pictures with {len(need)} votes ->", f"{out}/answers.json")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if sys.argv[1] == "make":
        opt = {a: sys.argv[sys.argv.index(a) + 1] for a in ("--sheets", "--known", "--votes") if a in sys.argv}
        make(sys.argv[2], json.load(open(sys.argv[3], encoding="utf-8")), int(opt.get("--sheets", 28)), json.load(open(opt["--known"], encoding="utf-8")) if "--known" in opt else [], int(opt.get("--votes", 2)),
             kind="art" if "--art" in sys.argv else "nude" if "--nude" in sys.argv else "")
    else:
        read(sys.argv[2])
