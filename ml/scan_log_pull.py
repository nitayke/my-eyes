"""Pull the developer build's scan log (ScanLog.kt) from the phone and answer "why was this covered / not covered".

    ml/.venv/Scripts/python ml/scan_log_pull.py [--serial 192.168.68.138:5555]     # touches the phone: only when the user asks
    ml/.venv/Scripts/python ml/scan_log_pull.py --tar saved.tar                     # a tar of the phone's scanlog folder instead
    ... --level 2 --min-reveal .5 --rows 40                                         # only level-2 scans, regions that look revealing

Numbers and decisions only, no pictures. Reads `files/scanlog` with adb run-as; nothing is changed or deleted on the phone, which drops
files after 3 days by itself. Writes apps/android-spike/tools/build/scan_log/scans.jsonl (gitignored) and prints a summary.
"""
import argparse
import collections
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import time

ADB = "C:/Users/user/AppData/Local/Android/Sdk/platform-tools/adb.exe"
PKG = "app.filterspike"
OUT = pathlib.Path(__file__).resolve().parent.parent / "apps/android-spike/tools/build/scan_log"


def from_phone(serial: str) -> bytes:
    cmd = [ADB] + (["-s", serial] if serial else []) + ["exec-out", "run-as", PKG, "tar", "-cf", "-", "-C", "files/scanlog", "."]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode or not r.stdout:
        sys.exit("no scan log from the phone: " + (r.stderr or r.stdout).decode(errors="replace")[:300])
    return r.stdout


def read_tar(data: bytes) -> list[dict]:
    """All lines, oldest first, each scan with the setup line that holds for it. A half-written last line is skipped."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t:
            name = m.name.removeprefix("./")
            if m.isfile() and "/" not in name and name.endswith(".jsonl"):
                files[name] = t.extractfile(m).read().decode("utf-8", errors="replace")
    out = []
    for name in sorted(files):
        setup = {}
        for line in files[name].splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("t") == "setup":
                setup = j
            else:
                j["setup"] = setup
            out.append(j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="")
    ap.add_argument("--tar")
    ap.add_argument("--level", type=int)
    ap.add_argument("--min-reveal", type=float, default=0.0)
    ap.add_argument("--rows", type=int, default=20)
    a = ap.parse_args()
    lines = read_tar(pathlib.Path(a.tar).read_bytes() if a.tar else from_phone(a.serial))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scans.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(j) + "\n" for j in lines)
    for j in lines:
        if j.get("t") == "setup":
            m = j.get("model", {})
            print(f"{time.strftime('%d %b %H:%M', time.localtime(j['at'] / 1000))}  app {j['app_version']}  model {m.get('name')} {m.get('sha256', '')[:12]}  "
                  f"level {j['level']} {j['sensitivity']}  strong >= {j['thresholds']['strong']:.3f}")
    scans = [j for j in lines if j.get("t") == "scan" and (a.level is None or j["setup"].get("level") == a.level)]
    seen = [(j, r) for j in scans for r in j["regions"] if r["scores"]["reveal"] >= a.min_reveal]
    print(f"\n{len(scans)} scans ({sum(bool(j.get('discarded')) for j in scans)} discarded), {len(seen)} regions, "
          f"{sum(len(j.get('unclassified', [])) for j in scans)} without a score, {sum(j.get('lines_dropped_before', 0) for j in scans)} lines dropped")
    for (why, fate), n in collections.Counter((r["why"], r.get("fate", "")) for _, r in seen).most_common():
        print(f"{n:6}  {why:16} {fate}")
    print("\nHighest reveal among the regions that were not on screen as covers (one photo may appear in several scans):")
    for j, r in sorted((x for x in seen if x[1].get("fate") != "shown"), key=lambda x: -x[1]["scores"]["reveal"])[:a.rows]:
        s = r["scores"]
        print(f"{time.strftime('%H:%M:%S', time.localtime(j['at'] / 1000))} L{j['setup'].get('level', '?')} reveal {s['reveal']:.3f} strong {s['strong']:.3f} "
              f"woman {s['woman']:.2f} nude {s['nude']:.3f} casual {s['casual']:.2f}  {r['why']} {r.get('fate', '')} ({r['source']})")


if __name__ == "__main__":
    main()
