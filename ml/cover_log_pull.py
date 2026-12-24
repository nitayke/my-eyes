"""Pull the developer build's cover log (CoverLog.kt) from the phone and show it: what was covered, why, for how long.

    ml/.venv/Scripts/python ml/cover_log_pull.py [--serial 192.168.68.138:5555]     # touches the phone: only when the user asks
    ml/.venv/Scripts/python ml/cover_log_pull.py --tar saved.tar                     # a tar of the phone's coverlog folder instead

Reads `files/coverlog` with adb run-as (the spike build is debuggable); nothing is changed or deleted on the phone, which drops records
after 3 days by itself. Writes apps/android-spike/tools/build/cover_log/ (gitignored): index.jsonl, the crops and report.html, flashes first.
The images stay on this PC (they are the user's own screen and may show other people): never to Gemini, Kaggle or Modal.
A record with suspected nudity passes the child gate BEFORE its crops touch the disk (dropped = no image is kept) and goes to
nude_suspect/; the report names those files and does not show them.
"""
import argparse
import html
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ADB = "C:/Users/user/AppData/Local/Android/Sdk/platform-tools/adb.exe"
PKG = "app.filterspike"
OUT = pathlib.Path(__file__).resolve().parent.parent / "apps/android-spike/tools/build/cover_log"
FLASH_ORDER = {"yes": 0, "maybe": 1, "no": 2}


def from_phone(serial: str) -> bytes:
    cmd = [ADB] + (["-s", serial] if serial else []) + ["exec-out", "run-as", PKG, "tar", "-cf", "-", "-C", "files/coverlog", "."]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode or not r.stdout:
        sys.exit("no cover log from the phone: " + (r.stderr or r.stdout).decode(errors="replace")[:300])
    return r.stdout


def read_tar(data: bytes) -> tuple[dict, dict]:
    """Records by id and crops by name. Only plain files with the names the app writes."""
    recs, crops = {}, {}
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t:
            name = m.name.removeprefix("./")
            if not m.isfile() or "/" in name or "\\" in name:
                continue
            body = t.extractfile(m).read()
            if name.endswith(".json"):
                try:
                    rec = json.loads(body)
                except ValueError:      # caught while the app was writing it: the next pull has it whole
                    continue
                if rec.get("id") == name[:-5]:
                    recs[rec["id"]] = rec
            elif name.endswith((".jpg")):
                crops[name] = body
    return recs, crops


def nude_suspect(rec: dict) -> bool:
    return any((rec.get(k, {}).get("scores") or {}).get("nude", 0.0) >= rec.get("nude_gate", 0.05) for k in ("first", "last"))


def store(recs: dict, crops: dict, out: pathlib.Path, gate) -> list[dict]:
    """Adds new or changed records to [out]; returns all of them. [gate]: bytes -> may be kept."""
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.jsonl"
    have = {r["id"]: r for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())} if index.exists() else {}
    for rid, rec in recs.items():
        old = have.get(rid)
        if old and old.get("state") == "closed":
            continue
        imgs = {s: crops[f"{rid}_{s}.jpg"] for s in "ab" if f"{rid}_{s}.jpg" in crops}
        sub = ""
        if nude_suspect(rec):
            sub = "nude_suspect/"
            rec["nude_suspect"] = True
            rec["child_gate"] = "passed" if all(gate(b) for b in imgs.values()) else "dropped"
            if rec["child_gate"] == "dropped":
                imgs = {}
        # A record pulled while its cover was still up may change folder, or be dropped, once its second crop is here.
        for s in "ab":
            for d in ("", "nude_suspect/"):
                (out / f"{d}{rid}_{s}.jpg").unlink(missing_ok=True)
        rec["paths"] = {}
        for s, b in imgs.items():
            (out / sub).mkdir(exist_ok=True)
            (out / f"{sub}{rid}_{s}.jpg").write_bytes(b)
            rec["paths"][s] = f"{sub}{rid}_{s}.jpg"
        have[rid] = rec
    rows = [have[k] for k in sorted(have)]
    index.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return rows


def scores(rec: dict, k: str) -> str:
    look = rec.get(k) or {}
    s = look.get("scores")
    return f"{look.get('reason', '')}: " + (" ".join(f"{n} {v:.3f}" for n, v in s.items()) if s else "no region there")


def report(rows: list[dict], out: pathlib.Path) -> None:
    e = lambda v: html.escape(str(v))  # noqa: E731
    parts = ["<!DOCTYPE html><meta charset=utf-8><title>Cover log</title><style>body{font:14px sans-serif;background:#111;color:#ddd;margin:20px}"
             "div.r{display:flex;gap:16px;border-top:1px solid #444;padding:12px 0}img{max-height:260px;max-width:260px}pre{margin:0;white-space:pre-wrap}"
             ".yes{color:#f66}.maybe{color:#fc6}</style><h1>Cover log</h1><p>Left: what raised the cover. Right: the same place when it was dropped.</p>"]
    for r in sorted(rows, key=lambda r: (FLASH_ORDER.get(r.get("flash"), 3), [-ord(c) for c in r["id"]])):
        imgs = "".join(f"<img src='{e(p)}'>" for p in r.get("paths", {}).values() if not p.startswith("nude_suspect/"))
        if r.get("nude_suspect"):
            imgs = f"<span>suspected nudity, child gate {e(r.get('child_gate'))}: {e(', '.join(r['paths'].values()) or 'no image kept')}</span>"
        parts.append(f"<div class=r>{imgs}<pre><b class={e(r.get('flash'))}>flash: {e(r.get('flash'))}</b>  end: {e(r.get('end', 'open'))}  shown {e(r.get('shown_ms'))} ms"
                     f"  waited: {e(r.get('waited'))}  blinks: {e(r.get('blinks'))}\n{e(r['id'])}  {e(r['pkg'])}  {e(r.get('window', ''))}\n"
                     f"level {e(r.get('level'))} {e(r.get('sensitivity'))}\nfirst  {e(scores(r, 'first'))}\nlast   {e(scores(r, 'last'))}\n"
                     f"thresholds  {e(' '.join(f'{k} {v:.3f}' for k, v in r.get('thresholds', {}).items()))}</pre></div>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="")
    ap.add_argument("--tar", default="")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    data = pathlib.Path(a.tar).read_bytes() if a.tar else from_phone(a.serial)
    recs, crops = read_tar(data)
    from collector_ingest import child_gate
    out = pathlib.Path(a.out)
    rows = store(recs, crops, out, child_gate)
    report(rows, out)
    count = lambda k, v: sum(r.get(k) == v for r in rows)  # noqa: E731
    print(f"{len(recs)} records on the phone, {len(rows)} here ({time.strftime('%H:%M')}); flashes: {count('flash', 'yes')} sure, {count('flash', 'maybe')} maybe; "
          f"second look denied {count('end', 'denied')}; blinked {sum(r.get('blinks', 0) > 0 for r in rows)}\n{out / 'report.html'}")


if __name__ == "__main__":
    main()
