"""Ingest error-report ZIPs from the collector flavor (spec 6.2.7) into ml/data/collector/.

Each friend's phone shares a ZIP (`reports-<install>-<stamp>.zip`) of `<id>.json` (+ `<id>.jpg` when the crop
was allowed). This script unpacks it into ml/data/collector/<friend>/, skips reports it already has (by id),
and keeps one index per friend (index.jsonl) plus a split per friend in ml/data/collector/splits.json:
a friend's reports go to train OR test, never both (spec 6.2.5).

    python ml/collector_ingest.py path/to/reports-ab12cd34-20261210-1830.zip --friend dani --split test
    python ml/collector_ingest.py --summary

Rules (CLAUDE.md, spec 6.2.7): friends' crops never go to Gemini or any other outside service, and never to
Kaggle without that friend's extra consent. ml/data is gitignored; nothing here enters git.
"""
import argparse
import collections
import json
import os
import pathlib
import sys
import zipfile

# COLLECTOR_ROOT overrides the folder (tests).
ROOT = pathlib.Path(os.environ.get("COLLECTOR_ROOT") or pathlib.Path(__file__).resolve().parent / "data" / "collector")
SPLITS = ROOT / "splits.json"


def load_splits() -> dict:
    return json.loads(SPLITS.read_text(encoding="utf-8")) if SPLITS.exists() else {}


def ingest(zip_path: pathlib.Path, friend: str, split: str | None) -> None:
    splits = load_splits()
    if friend not in splits:
        if split is None:
            sys.exit(f"new friend '{friend}': pass --split train or --split test (a friend's reports stay in one split)")
        splits[friend] = split
    elif split is not None and split != splits[friend]:
        sys.exit(f"'{friend}' is already in '{splits[friend]}'; a friend never moves between splits")
    out = ROOT / friend
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.jsonl"
    have = set()
    if index.exists():
        have = {json.loads(l)["id"] for l in index.read_text(encoding="utf-8").splitlines() if l.strip()}
    added = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for name in sorted(names):
            if not name.endswith(".json") or "/" in name or "\\" in name:
                continue
            rec = json.loads(z.read(name))
            rid = rec.get("id", "")
            if not rid or rid in have or rid != name[:-5]:
                continue
            jpg = rid + ".jpg"
            if rec.get("image") and jpg in names:
                (out / jpg).write_bytes(z.read(jpg))
                rec["path"] = f"collector/{friend}/{jpg}"
            else:
                rec["path"] = None
            rec["friend"] = friend
            added.append(rec)
            have.add(rid)
    with index.open("a", encoding="utf-8", newline="\n") as f:
        for rec in added:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    ROOT.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(json.dumps(splits, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{friend} ({splits[friend]}): {len(added)} new reports from {zip_path.name}")
    summary()


def summary() -> None:
    splits = load_splits()
    for friend_dir in sorted(p for p in ROOT.glob("*") if p.is_dir()):
        rows = [json.loads(l) for l in (friend_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] \
            if (friend_dir / "index.jsonl").exists() else []
        by = collections.Counter((r["kind"], r["category"]) for r in rows)
        imgs = sum(1 for r in rows if r.get("path"))
        apps = collections.Counter(r["pkg"] for r in rows).most_common(5)
        print(f"\n{friend_dir.name} [{splits.get(friend_dir.name, '?')}]: {len(rows)} reports, {imgs} with image")
        for (kind, cat), n in sorted(by.items()):
            print(f"  {kind:2} {cat:12} {n}")
        if apps:
            print("  apps: " + ", ".join(f"{p} {n}" for p, n in apps))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", nargs="?", type=pathlib.Path)
    ap.add_argument("--friend", help="short ascii name for this friend's folder")
    ap.add_argument("--split", choices=["train", "test"], help="required the first time a friend is ingested")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary or a.zip is None:
        return summary()
    if not a.friend or not a.friend.isascii() or not a.friend.replace("_", "").replace("-", "").isalnum():
        sys.exit("--friend: a short ascii name (letters, digits, - or _)")
    ingest(a.zip, a.friend, a.split)


if __name__ == "__main__":
    main()
