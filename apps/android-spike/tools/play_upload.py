"""Upload the Play bundle to a testing track through the Google Play Developer API.

Service account: play-upload@enay-play.iam.gserviceaccount.com (Cloud project enay-play, 17 Dec 2026).
Play Console gives it only "View app information" + "Release apps to testing tracks" on app.enay.
Its key lives OUTSIDE the repo at ~/.play/enay-play-upload.json; never print or commit it.

Every run works inside a Play "edit", which changes nothing until it is committed:
  python tools/play_upload.py --check             # read-only: list tracks and their releases
  python tools/play_upload.py                     # dry run: upload the AAB, validate, discard
  python tools/play_upload.py --commit            # upload and roll out to the track (publishes!)
Options: --track internal (default; "beta" is the open test, several with commas: beta,internal), --aab PATH, --notes "Hebrew release notes",
--hold (with --commit: the changes wait in Publishing overview until someone sends them for review there; needed after a rejection).
Needs google-auth + requests (installed in ml/.venv).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import requests
from google.auth.transport.requests import Request
from google.oauth2 import service_account

PACKAGE = "app.enay"
KEY = Path(os.environ.get("PLAY_KEY", Path.home() / ".play" / "enay-play-upload.json"))
AAB = Path(__file__).resolve().parents[1] / "app/build/outputs/bundle/playRelease/app-play-release.aab"
API = f"https://androidpublisher.googleapis.com/androidpublisher/v3/applications/{PACKAGE}"
UPLOAD = f"https://androidpublisher.googleapis.com/upload/androidpublisher/v3/applications/{PACKAGE}"
CHUNK = 256 << 10   # the smallest part of a resumable upload that Google accepts


def session() -> requests.Session:
    creds = service_account.Credentials.from_service_account_file(
        str(KEY), scopes=["https://www.googleapis.com/auth/androidpublisher"])
    creds.refresh(Request())
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {creds.token}"
    return s


def ok(r: requests.Response) -> dict:
    if r.status_code >= 300:
        sys.exit(f"HTTP {r.status_code}: {r.text[:800]}")
    return r.json() if r.content else {}


def upload(s: requests.Session, edit: str, path: Path) -> dict:
    """Resumable upload in parts: a weak Wi-Fi stalled the single 25 MB request for good (24 Dec 2026). The parts grow while they go up quickly."""
    data, at, fails, size, t0 = path.read_bytes(), 0, 0, CHUNK, time.time()
    start = s.post(f"{UPLOAD}/edits/{edit}/bundles", params={"uploadType": "resumable"}, timeout=60, headers={
        "X-Upload-Content-Type": "application/octet-stream", "X-Upload-Content-Length": str(len(data))})
    if start.status_code >= 300:
        sys.exit(f"HTTP {start.status_code}: {start.text[:800]}")
    url = start.headers["Location"]
    while fails < 200:
        part, r, t = data[at:at + size], None, time.time()
        try:
            r = s.put(url, data=part, headers={"Content-Range": f"bytes {at}-{at + len(part) - 1}/{len(data)}"}, timeout=45)
            size = min(16 * CHUNK, 2 * size) if time.time() - t < 5 else CHUNK if time.time() - t > 20 else size
        except requests.RequestException:
            fails, size = fails + 1, CHUNK
            time.sleep(3)
            try:   # ask how much arrived
                r = s.put(url, headers={"Content-Range": f"bytes */{len(data)}"}, timeout=30)
            except requests.RequestException:
                continue
        if r.status_code in (200, 201):
            return r.json()
        if r.status_code == 308:
            at = int(r.headers["Range"].split("-")[1]) + 1 if "Range" in r.headers else 0
            print(f"  {at / 1e6:.2f} MB there, {time.time() - t0:.0f} s, {fails} failures", flush=True)
        elif r.status_code >= 500 or r.status_code == 429:
            fails += 1
            time.sleep(10)
        else:
            sys.exit(f"HTTP {r.status_code}: {r.text[:800]}")
    sys.exit("the upload kept failing")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="read-only: list tracks")
    ap.add_argument("--commit", action="store_true", help="really publish to the track")
    ap.add_argument("--track", default="internal")
    ap.add_argument("--aab", type=Path, default=AAB)
    ap.add_argument("--notes", default="", help="release notes (he-IL)")
    ap.add_argument("--hold", action="store_true", help="with --commit: do not send for review, leave it in Publishing overview")
    ap.add_argument("--promote", type=int, metavar="CODE", help="no upload: put this versionCode, already on internal, on --track with its notes")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")   # release names are Hebrew; the Windows console is not UTF-8

    s = session()
    edit = ok(s.post(f"{API}/edits"))["id"]
    committed = False
    try:
        if a.check:
            for t in ok(s.get(f"{API}/edits/{edit}/tracks")).get("tracks", []):
                rel = [(r.get("name"), r.get("versionCodes"), r.get("status")) for r in t.get("releases", [])]
                print(f"{t['track']}: {rel}")
            return

        release = {"status": "completed"}
        if a.promote:
            code = a.promote
            live = [r for r in ok(s.get(f"{API}/edits/{edit}/tracks/internal")).get("releases", [])
                    if str(code) in r.get("versionCodes", []) and r.get("status") == "completed"]
            if not live:
                sys.exit(f"versionCode {code} is not released on internal")
            release.update({k: live[0][k] for k in ("name", "releaseNotes") if k in live[0]})
        else:
            size = a.aab.stat().st_size
            print(f"uploading {a.aab.name} ({size / 1e6:.1f} MB) ...")
            code = upload(s, edit, a.aab)["versionCode"]
            print(f"uploaded versionCode {code}")
        release["versionCodes"] = [str(code)]
        if a.notes:
            release["releaseNotes"] = [{"language": "he-IL", "text": a.notes}]
        for track in a.track.split(","):
            ok(s.put(f"{API}/edits/{edit}/tracks/{track}", json={"track": track, "releases": [release]}))
        if not a.hold:   # after a rejection validate always answers 400, and it takes no changesNotSentForReview
            ok(s.post(f"{API}/edits/{edit}:validate"))
            print(f"valid: versionCode {code} -> track '{a.track}'")
        if a.commit:
            # Google's default cancels a review that is running (the open test) and sends everything again, at the back of the queue. An error instead: nothing is published.
            ok(s.post(f"{API}/edits/{edit}:commit", params={
                "changesInReviewBehavior": "ERROR_IF_IN_REVIEW", **({"changesNotSentForReview": "true"} if a.hold else {})}))
            committed = True
            print("COMMITTED: " + ("saved, waiting in Publishing overview" if a.hold else "the release is rolling out to testers"))
        else:
            print("dry run: nothing published (add --commit to publish)")
    finally:
        if not committed:
            s.delete(f"{API}/edits/{edit}")


if __name__ == "__main__":
    main()
