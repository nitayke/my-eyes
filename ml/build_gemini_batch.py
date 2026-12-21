"""Build the independent-labeling batch for ml/data/domain_gap (21 Dec 2026, labeling plan of the parent session).

Only two groups of `needs_label` rows (from `fetch_domain_gap.py screen`) get an independent label (one vote, never the
teacher, ml/CLAUDE.md): (1) every TEST row, (2) a random AGREEMENT sample of ~200 TRAIN rows with people, used only to
measure how often the teacher ft8 agrees (ml/domain_gap_agreement.py). The rest of train gets teacher soft labels
(ml/teacher_label_domain_gap.py), no agent labels. Pure Commons images are labeled once; their rendered copies
(`render_domain_gap.py`) inherit the label via `src_id`. Rows without people are trusted negatives (all answers
false, woman_visible none) and go to ml/data/domain_gap/negatives.jsonl.

    ml/.venv/Scripts/python -I ml/build_gemini_batch.py [--part-size 150]
Writes ml/out/gemini_domain_gap/{img/,batch_partN.txt,TASK.md}, ml/data/domain_gap/negatives.jsonl and
ml/data/domain_gap/split.json (id -> train/test, source) for later merging.
"""
import argparse
import json
import os
import shutil

ROOT = "ml/data/domain_gap"
OUT = "ml/out/gemini_domain_gap"
NEG_KEYS = dict(woman_visible="none", nudity=False, implied_nudity=False, swimwear_or_underwear=False, breast_skin=False,
                belly_skin=False, back_skin=False, shoulder_skin=False, upper_thigh_skin=False, chest_below_collarbone=False,
                upper_arm_skin=False, knee_or_thigh=False, man_visible=False, man_partial=False, man_nude=False,
                minor="no", drawn=False, skip=False, unreadable=False, cut_off=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-size", type=int, default=150)
    ap.add_argument("--agree-n", type=int, default=200)
    a = ap.parse_args()
    meta = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/meta.jsonl", encoding="utf-8"))}
    scr = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/screen.jsonl", encoding="utf-8"))}
    rows = [dict(meta[i], **s) for i, s in scr.items() if i in meta and os.path.exists(meta[i]["path"])]
    import random
    need = [r for r in rows if r["needs_label"]]
    test = sorted([r for r in need if r["split"] == "test"], key=lambda r: (r["type"], r["id"]))
    tr = sorted([r for r in need if r["split"] == "train"], key=lambda r: r["id"])
    random.Random(0).shuffle(tr)
    agree = [dict(r, split="agree") for r in tr[:a.agree_n]]
    lab = test + agree
    neg = [r for r in rows if not r["needs_label"]]
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/img")
    absout = os.path.abspath(OUT)
    lines = []
    for r in lab:
        dst = f"{absout}\\img\\{r['id']}.jpg"
        shutil.copyfile(r["path"], dst)
        lines.append(f"{r['id']}\t{dst}\t{r['split']}")
    parts = [lines[i:i + a.part_size] for i in range(0, len(lines), a.part_size)]
    for k, p in enumerate(parts, 1):
        open(f"{OUT}/batch_part{k}.txt", "w", encoding="utf-8", newline="\n").write("\n".join(p) + "\n")
    with open(f"{ROOT}/negatives.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in neg:
            f.write(json.dumps(dict(id=r["id"], path=r["path"], split=r["split"], src="trusted_neg_no_people",
                                    p_people=r["p_people"], **NEG_KEYS), ensure_ascii=False) + "\n")
    json.dump([r["id"] for r in agree], open(f"{ROOT}/agree_ids.json", "w"))
    json.dump({r["id"]: dict(split=r["split"], source=r["source"], type=r["type"]) for r in rows},
              open(f"{ROOT}/split.json", "w", encoding="utf-8"), ensure_ascii=False)
    n_test = len(test)
    tmpl = open("ml/gemini_domain_gap_task.tmpl.md", encoding="utf-8").read()
    open(f"{OUT}/TASK.md", "w", encoding="utf-8", newline="\n").write(
        tmpl.replace("{{N}}", str(len(lines))).replace("{{NPARTS}}", str(len(parts)))
            .replace("{{PART_SIZE}}", str(a.part_size)).replace("{{NTEST}}", str(n_test)).replace("{{DIR}}", absout))
    print(f"batch: {len(lines)} rows ({n_test} test + {len(agree)} train agreement sample) in {len(parts)} parts; trusted negatives: {len(neg)}")


if __name__ == "__main__":
    main()
