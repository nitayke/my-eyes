"""Summary line of one tools/scroll_ab.sh run: scans, per-region model ms, inferMs, latency, covers, jank."""
import re, statistics as st, sys
label, exp, log, jank = sys.argv[1:5]
t = open(log, encoding="utf-8", errors="ignore").read()
inv = run = 0
for m in re.finditer(r"classify: (\d+) invoked.*?run ([\d.]+) ms", t):
    inv += int(m[1]); run += float(m[2])
infer = [int(x) for x in re.findall(r"inferMs=(\d+)", t)]
lat = [int(x) for x in re.findall(r"latencyMs=(\d+)", t)]
new = [int(x) for x in re.findall(r"newRegions=(\d+)", t)]
backend = re.findall(r"modesty model loaded \(([^)]*)\)", t)
j = re.search(r"Janky frames: (\d+) \(([\d.]+)%\)", open(jank).read())
print("\t".join([label, exp or "-", (backend or ["?"])[-1], f"scans={len(infer)}", f"invoked={inv}",
                 f"run_ms_per_region={run / inv:.0f}" if inv else "run_ms_per_region=NA",
                 f"inferMs_mean={st.mean(infer):.0f}" if infer else "inferMs_mean=NA",
                 f"latency_mean={st.mean(lat):.0f}" if lat else "latency_mean=NA",
                 f"new_mean={st.mean(new):.1f}" if new else "new_mean=NA",
                 f"jank={j[2]}%" if j else "jank=NA"]))
