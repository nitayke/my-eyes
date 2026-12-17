"""Submit the Data safety declaration of app.enay through the Google Play Developer API.

The API (applications.dataSafety) has no read call and replaces the WHOLE declaration with the CSV it gets,
so the source of truth is docs/play/data_safety.csv: exported from Play Console (App content > Data safety >
Export to CSV) on 17 Dec 2026, then edited in the repo. Keep it in step with docs/play/play-console.md section 3.6.

  python tools/play_data_safety.py            # dry run: show the answered rows that would be sent
  python tools/play_data_safety.py --commit   # submit (changes the live declaration; Google reviews it)

Service account and key: see tools/play_upload.py. It needs the app permission "Manage policy declarations"
(granted 17 Dec 2026). Needs google-auth + requests (ml/.venv).
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_upload import API, ok, session  # noqa: E402

CSV = Path(__file__).resolve().parents[3] / "docs/play/data_safety.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true", help="submit to Play (otherwise dry run)")
    ap.add_argument("--csv", type=Path, default=CSV)
    a = ap.parse_args()
    text = a.csv.read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    answered = [r for r in rows[1:] if len(r) > 2 and r[2].strip()]
    for r in answered:
        print(f"{r[0]} | {r[1]} | {r[2]}")
    print(f"{len(answered)} answered rows of {len(rows) - 1}")
    if not a.commit:
        print("dry run: nothing sent (add --commit to submit)")
        return
    ok(session().post(f"{API}/dataSafety", json={"safetyLabels": text}))
    print("submitted")


if __name__ == "__main__":
    main()
