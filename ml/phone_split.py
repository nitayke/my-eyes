"""Freeze the dev / locked-test split of the phone label sets (12-13 Dec 2026).

The phone set is the closest test to real use, and until 12 Dec it had no split: thresholds, ft7-vs-v7 and the
ft8 decision were all read off the same regions. This script records which side every region is on, "dev"
(decisions: thresholds, checkpoints, error analysis) or "test" (final report before a big decision only), in
ml/phone_split.json (ids only, no images; committed, because tools/build was wiped once).

**All regions of label_set and label_set_r3 are dev (user, 13 Dec 2026).** The first plan (blocks of BLOCK
consecutive screens, blocks with any region labeled before 12 Dec forced to dev, the rest split by hash) left
only 8 labeled regions in test (2 women): too small to decide anything. The locked phone test comes from NEW
dumps nobody has looked at. When one is added, split it on purpose (its own sessions; whole blocks of
block_of() to one side, e.g. by the crc32 hash) and append it here; never move a region that is already in the
file.

    ml/.venv/Scripts/python ml/phone_split.py            # write ml/phone_split.json (refuses to overwrite)

Regions added later are NOT in the file; phone_part() raises for them, so a new dump cannot fall silently into
one side.
"""
import glob
import json
import os
import re
import sys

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
    ids = []
    for st in SETS:
        ids += [os.path.basename(p)[:-4] for p in glob.glob(f"{BUILD}/{st}/img/*.jpg")]
    for i in ids:
        block_of(i)  # every id must parse, so a future dump can be grouped the same way
    return {i: "dev" for i in sorted(ids)}


def main():
    if os.path.exists(OUT) and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists; the split is frozen")
    part = build()
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(block=BLOCK, note="phone label sets dev/test, ml/phone_split.py", part=part), fh, indent=0,
                  sort_keys=True)
        fh.write("\n")
    n = {p: sum(v == p for v in part.values()) for p in ("dev", "test")}
    print(f"{len(part)} regions: dev {n['dev']} | test {n['test']}")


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
