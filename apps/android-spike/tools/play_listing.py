"""Put the store listing of docs/play/play-console.md (section 2) and docs/play/screenshots/*.png on Google Play.

Same service account and "edit" mechanism as play_upload.py: nothing changes until it is committed.
  python tools/play_listing.py              # dry run: shows the texts that differ, validates, discards
  python tools/play_listing.py --commit     # changes the public listing (ask the user first)
"""
import argparse
import re
import sys
from pathlib import Path

from play_upload import API, UPLOAD, ok, session

DOCS = Path(__file__).resolve().parents[3] / "docs/play"
LANG = "iw-IL"


def unquote(block: str) -> str:
    """A "> " block as listing text: wrapped lines are joined, empty lines and the lines that start with a check mark stay."""
    out = ""
    for line in (x[1:].strip() for x in block.strip().splitlines()):
        out += "\n\n" if not line else ("\n" if line.startswith("✓") and not out.endswith("\n") else " " if out and not out.endswith("\n") else "") + line
    return out.replace("**", "")


def texts() -> dict:
    s = (DOCS / "play-console.md").read_text(encoding="utf-8")
    t = {
        "title": re.search(r"\*\*שם \(עד 30 תווים\):\*\* (.+)", s)[1].strip(),
        "shortDescription": unquote(re.search(r"\*\*תיאור קצר[^\n]*\n((?:>.*\n)+)", s)[1]),
        "fullDescription": unquote(re.search(r"\*\*תיאור מלא:\*\*\n((?:>.*\n)+)", s)[1]),
    }
    for k, limit in ("title", 30), ("shortDescription", 80), ("fullDescription", 4000):
        assert 0 < len(t[k]) <= limit, (k, len(t[k]))
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true", help="really change the public listing")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    new, s = texts(), session()
    edit, committed = ok(s.post(f"{API}/edits"))["id"], False
    try:
        base = f"{API}/edits/{edit}/listings/{LANG}"
        old = ok(s.get(base))
        for k, v in new.items():
            print(f"--- {k}: " + ("same" if old.get(k) == v else f"{len(v)} characters, new:\n{v}"))
        ok(s.put(base, json={**{k: v for k, v in old.items() if k == "video"}, "language": LANG, **new}))
        shots = sorted((DOCS / "screenshots").glob("*.png"))
        assert 2 <= len(shots) <= 8, shots
        ok(s.delete(f"{base}/phoneScreenshots"))
        for p in shots:
            ok(s.post(f"{UPLOAD}/edits/{edit}/listings/{LANG}/phoneScreenshots", params={"uploadType": "media"},
                      data=p.read_bytes(), headers={"Content-Type": "image/png"}, timeout=90))
            print("screenshot", p.name)
        ok(s.post(f"{API}/edits/{edit}:validate"))
        print("valid")
        if a.commit:
            ok(s.post(f"{API}/edits/{edit}:commit", params={"changesInReviewBehavior": "ERROR_IF_IN_REVIEW"}))   # never cancel a running review
            committed = True
            print("COMMITTED")
        else:
            print("dry run: nothing published")
    finally:
        if not committed:
            s.delete(f"{API}/edits/{edit}")


if __name__ == "__main__":
    main()
