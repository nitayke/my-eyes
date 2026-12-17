"""Summarize an overnight battery A/B run pulled by tools/battery_ab.sh.

usage: python tools/battery_report.py tools/build/battery_<date>/

Per phase (first 60 s dropped as warm-up): mean battery current, charge used per hour (from the charge counter, finer
than the % level), max temperature, janky frames of the feed apps. Then service on minus off, as mA and as % of the
battery per hour of scrolling, and the overnight idle drain with the service on and the screen off.
"""
import re
import sys
from pathlib import Path
from statistics import mean

WARMUP_S = 60


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def to_ma(x):
    """current_now / charge_counter come in uA on most phones, mA on some: normalize to mA / mAh."""
    if x is None:
        return None
    return x / 1000.0 if abs(x) > 20000 else x


def main(d: Path):
    rows = []
    for line in (d / "samples.csv").read_text().splitlines()[1:]:
        p = line.split(",")
        if len(p) < 7:
            continue
        rows.append(dict(ts=int(p[0]), phase=p[1], level=num(p[2]), cur=to_ma(num(p[3])),
                         cc=to_ma(num(p[4])), temp=num(p[5])))
    cap_txt = (d / "capacity.txt").read_text() if (d / "capacity.txt").exists() else ""
    m = re.search(r"(\d{3,5})", cap_txt)
    capacity = float(m.group(1)) if m else 5000.0
    print(f"battery capacity: {capacity:.0f} mAh{'' if m else ' (assumed)'}")

    # The charge counter's unit differs by vendor (HyperOS: ~30 units per % on a 5030 mAh battery), so calibrate
    # counter units per battery % from the whole active run, and report rates as % per hour.
    act = [r for r in rows if "-" in r["phase"] and r["cc"] is not None]
    upp = None
    if len(act) >= 2 and act[0]["level"] - act[-1]["level"] >= 3:
        upp = (act[0]["cc"] - act[-1]["cc"]) / (act[0]["level"] - act[-1]["level"])
        print(f"charge counter: {upp:.1f} units per battery %")

    phases = [p for p in dict.fromkeys(r["phase"] for r in rows) if "-" in p]
    res = {}
    print(f"\n{'phase':8} {'min':>5} {'mean mA':>8} {'cc mAh/h':>9} {'level':>9} {'max C':>6}")
    for ph in phases:
        rs = [r for r in rows if r["phase"] == ph]
        t0 = rs[0]["ts"]
        rs = [r for r in rs if r["ts"] - t0 >= WARMUP_S]
        if len(rs) < 3:
            continue
        hours = (rs[-1]["ts"] - rs[0]["ts"]) / 3600
        curs = [abs(r["cur"]) for r in rs if r["cur"] is not None]
        cc_rate = None
        if rs[0]["cc"] is not None and rs[-1]["cc"] is not None and hours > 0:
            cc_rate = (rs[0]["cc"] - rs[-1]["cc"]) / hours
        temps = [r["temp"] / 10 for r in rs if r["temp"] is not None]
        res[ph] = dict(cur=mean(curs) if curs else None, cc=cc_rate)
        print(f"{ph:8} {hours * 60:5.1f} {res[ph]['cur'] or 0:8.0f} {cc_rate or 0:9.0f} "
              f"{rs[0]['level']:.0f}->{rs[-1]['level']:.0f}%{'':2} {max(temps) if temps else 0:6.1f}")

    for key, name in (("cur", "mean current"), ("cc", "charge counter")):
        on = [v[key] for p, v in res.items() if p.endswith("-on") and v[key] is not None]
        off = [v[key] for p, v in res.items() if p.endswith("-off") and v[key] is not None]
        if on and off:
            extra = mean(on) - mean(off)
            if key == "cc" and upp:
                print(f"\nservice cost by {name}: on {mean(on) / upp:.1f} %/h, off {mean(off) / upp:.1f} %/h,"
                      f" extra {extra / upp:+.1f}% battery per hour of scrolling ({extra / mean(off) * 100:+.0f}% vs off)")
            else:
                print(f"\nservice cost by {name}: on {mean(on):.0f}, off {mean(off):.0f}, extra {extra:+.0f} (mA if"
                      f" mean current) = {extra / capacity * 100:+.1f}% battery per hour ({extra / mean(off) * 100:+.0f}% vs off)")

    idle = [r for r in rows if r["phase"] == "idle"]
    if len(idle) >= 2:
        h = (idle[-1]["ts"] - idle[0]["ts"]) / 3600
        lv = idle[0]["level"] - idle[-1]["level"]
        cc = (idle[0]["cc"] - idle[-1]["cc"]) if idle[0]["cc"] is not None and idle[-1]["cc"] is not None else None
        print(f"\nidle, screen off, service on: {h:.1f} h, level {idle[0]['level']:.0f}->{idle[-1]['level']:.0f}%"
              f" ({lv / h:.2f}%/h)" + (f", by counter {cc / h / upp:.2f}%/h" if cc is not None and upp else ""))

    print("\njanky frames (feed apps, gfxinfo):")
    for f in sorted(d.glob("gfx_*.txt")):
        m = re.search(r"Janky frames: (\d+) \(([\d.]+)%\)", f.read_text(errors="ignore"))
        t = re.search(r"Total frames rendered: (\d+)", f.read_text(errors="ignore"))
        if m and t:
            print(f"  {f.stem[4:]:45} {m.group(2):>6}% of {t.group(1)} frames")

    for f in sorted(d.glob("mem_*.txt")):
        m = re.search(r"TOTAL PSS:\s+(\d+)", f.read_text(errors="ignore")) or \
            re.search(r"TOTAL\s+(\d+)", f.read_text(errors="ignore"))
        if m:
            print(f"memory ({f.stem}): {int(m.group(1)) / 1024:.0f} MB PSS")

    print("\nrun log:")
    print((d / "run.log").read_text() if (d / "run.log").exists() else "(none)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
