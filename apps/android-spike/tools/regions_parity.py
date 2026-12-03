"""Checks that PhotoRegions.kt and photo_regions.py return identical regions (CLAUDE.md: keep them identical).

Compiles PhotoRegions.kt for the JVM with stand-ins for android.graphics (tools/regions_jvm/), using the
Kotlin compiler Gradle already downloaded, runs it on the benchmark screenshots and diffs the rects.

    python tools/regions_parity.py [ml/data/region_bench]

Needs the local Temurin JDK 17 (CLAUDE.md) and one Gradle build of the app (for the compiler jars).
"""
from __future__ import annotations

import glob
import os
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import photo_regions as pr  # noqa: E402

JAVA = os.path.expanduser("~/.jdks/jdk-17.0.21.1+2/bin/java")
CACHE = os.path.expanduser("~/.gradle/caches/modules-2/files-2.1")
KOTLIN = "2.0.21"   # = the Kotlin Gradle plugin version in build.gradle.kts


def jar(pattern: str) -> str:
    hits = [p for p in glob.glob(os.path.join(CACHE, pattern), recursive=True) if "sources" not in p]
    if not hits:
        sys.exit(f"missing {pattern}: build the app once with Gradle")
    return sorted(hits)[-1]


def main(root: str) -> None:
    build = os.path.join(HERE, "build", "regions_jvm")
    os.makedirs(build, exist_ok=True)
    std = jar(f"org.jetbrains.kotlin/kotlin-stdlib/{KOTLIN}/*/kotlin-stdlib-{KOTLIN}.jar")
    cp = os.pathsep.join([
        jar(f"org.jetbrains.kotlin/kotlin-compiler-embeddable/{KOTLIN}/*/*.jar"), std,
        jar(f"org.jetbrains.kotlin/kotlin-script-runtime/{KOTLIN}/*/*.jar"),
        jar("org.jetbrains.kotlin/kotlin-reflect/*/*/*.jar"),
        jar(f"org.jetbrains.kotlin/kotlin-daemon-embeddable/{KOTLIN}/*/*.jar"),
        jar("org.jetbrains.intellij.deps/trove4j/*/*/*.jar"),
        jar("org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm/*/*/*.jar"),
        jar("org.jetbrains/annotations/13.0/*/*.jar"),
    ])
    src = [os.path.join(HERE, "regions_jvm", "Shims.kt"), os.path.join(HERE, "regions_jvm", "Main.kt"),
           os.path.join(HERE, "..", "app", "src", "main", "java", "app", "filterspike", "PhotoRegions.kt")]
    out = subprocess.run([JAVA, "-cp", cp, "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", "-no-stdlib",
                          "-classpath", std, "-d", os.path.join(build, "classes")] + src,
                         capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr[-3000:])

    rgb = os.path.join(build, "rgb")
    os.makedirs(rgb, exist_ok=True)
    py = {}
    for f in sorted(os.listdir(root)):
        if not f.endswith((".webp", ".png", ".jpg")):
            continue
        img = np.asarray(Image.open(os.path.join(root, f)).convert("RGB"))
        h, w = img.shape[:2]
        name = os.path.splitext(f)[0]
        p = os.path.join(rgb, name + ".rgb")
        if not os.path.exists(p):
            open(p, "wb").write(struct.pack(">HH", w, h) + img.tobytes())
        py[name] = [tuple(int(v) for v in r) for r in pr.find_regions(img, (0, 0, w, h))]
    run = subprocess.run([JAVA, "-cp", std + os.pathsep + os.path.join(build, "classes"), "app.filterspike.MainKt",
                          rgb], capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stderr[-3000:])
    bad, ms = 0, []
    for line in run.stdout.splitlines():
        name, regs, t = line.split("|")
        if name not in py:
            continue
        kt = [tuple(int(v) for v in r.split()) for r in regs.split(";")] if regs else []
        ms.append(float(t))
        if kt != py[name]:
            bad += 1
            print("DIFF", name, "kotlin", kt, "python", py[name])
    print(f"{len(ms)} screens, {bad} differ; JVM find(): mean {np.mean(ms):.2f} ms, p95 {np.percentile(ms, 95):.2f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", "ml", "data", "region_bench"))
