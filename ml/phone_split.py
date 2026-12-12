"""Freeze the dev / locked-test split of the phone label sets (12 Dec 2026).

The phone set is the closest test to real use, and until 12 Dec it had no split: thresholds, ft7-vs-v7 and the
ft8 decision were all read off the same regions. This script assigns every region to "dev" (decisions:
thresholds, checkpoints, error analysis) or "test" (final report before a big decision only) and writes the
assignment to ml/phone_split.json (ids only, no images; committed, because tools/build was wiped once).

Grouping: consecutive screens of one dump session can show the same photo (the feed was scrolled between
dumps), so regions are grouped by session + a block of BLOCK consecutive screen numbers, and a whole block goes
to one side. Blocks that hold any region labeled before 12 Dec (labels_v4_recovered.jsonl: those were already
looked at and used in decisions) are forced to dev. The other blocks are split by a stable hash.

    ml/.venv/Scripts/python ml/phone_split.py            # write ml/phone_split.json (refuses to overwrite)
    ml/.venv/Scripts/python ml/phone_split.py --force    # rebuild (only before anyone has looked at test)

Regions added later are NOT in the file; phone_part() raises for them, so a new dump must be split on purpose
(new sessions: their own blocks, hash rule) instead of falling silently into one side.
"""
import glob
import json
import os
import re
import sys
import zlib

BUILD = "apps/android-spike/tools/build"
SETS = ("label_set", "label_set_r3")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phone_split.json")
BLOCK = 4  # consecutive screens per group
_ID = re.compile(r"^(?P<sess>.+)_s(?P<screen>\d+)_(?P<n>\d+)$")
# early TikTok dumps in label_set are named <app>_v<video>_<n> (one video frame per number): the video is the screen
_ID_VIDEO = re.compile(r"^(?P<sess>.+_v)(?P<screen>\d+)_(?P<n>\d+)$")


def block_of(rid):
    m = _ID.match(rid) or _ID_VIDEO.match(rid)
    if not m:
        raise ValueError(f"unexpected phone region id: {rid}")
    return f"{m['sess']}#b{(int(m['screen']) - 1) // BLOCK}"


def build():
    ids, seen = [], set()
    for s in SETS:
        ids += [os.path.basename(p)[:-4] for p in glob.glob(f"{BUILD}/{s}/img/*.jpg")]
        rec = f"{BUILD}/{s}/labels_v4_recovered.jsonl"
        if os.path.exists(rec):
            seen |= {json.loads(l)["id"] for l in open(rec, encoding="utf-8") if l.strip()}
    forced = {block_of(i) for i in ids if i in seen}
    part = {}
    for i in sorted(ids):
        b = block_of(i)
        part[i] = "dev" if b in forced else ("dev" if zlib.crc32(b.encode()) % 2 == 0 else "test")
    return part, forced


def main():
    if os.path.exists(OUT) and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists; the split is frozen (use --force only if nobody has looked at test yet)")
    part, forced = build()
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(block=BLOCK, note="phone label sets dev/test, ml/phone_split.py", part=part), fh, indent=0,
                  sort_keys=True)
        fh.write("\n")
    n = {p: sum(v == p for v in part.values()) for p in ("dev", "test")}
    print(f"{len(part)} regions: dev {n['dev']} | test {n['test']} | blocks forced to dev (seen before 12 Dec): {len(forced)}")


_SPLIT = None


def phone_part(rid):
    global _SPLIT
    if _SPLIT is None:
        _SPLIT = json.load(open(OUT, encoding="utf-8"))["part"]
    if rid not in _SPLIT:
        raise KeyError(f"{rid} is not in ml/phone_split.json: split new dumps on purpose (see ml/phone_split.py)")
    return _SPLIT[rid]


if __name__ == "__main__":
    main()
