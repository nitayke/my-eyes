"""Photo regions for PC scripts, computed by the app's own PhotoRegions.kt on the JVM.

There is no Python copy of the algorithm any more (6 Dec 2026): PhotoRegions.kt is the single source of truth.
This module compiles it once for the PC JVM (android.graphics stand-ins in tools/regions_jvm/), keeps one
JVM process running, and asks it for regions. The interface is unchanged:

    import photo_regions as pr
    pr.find_regions(img_rgb_uint8_hxwx3, (left, top, right, bottom))   # -> [(l, t, r, b), ...]

CLI (draws the regions into <name>_regions.png):
    python tools/photo_regions.py <screenshot.png> [...]

Needs the local Temurin JDK 17 (CLAUDE.md) and one Gradle build of the app (the Kotlin compiler jars come from the
Gradle cache). The compiled classes are cached under tools/build/regions_jvm/<hash of the sources>/.
Tests: tools/test_photo_regions.py. Benchmark: ml/region_bench.py.
"""
from __future__ import annotations

import atexit
import glob
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = [HERE / "regions_jvm" / "Shims.kt", HERE / "regions_jvm" / "Main.kt",
       HERE.parent / "app" / "src" / "main" / "java" / "app" / "filterspike" / "PhotoRegions.kt"]
JAVA = os.path.expanduser("~/.jdks/jdk-17.0.21.1+2/bin/java")
CACHE = os.path.expanduser("~/.gradle/caches/modules-2/files-2.1")
KOTLIN = "2.0.21"   # = the Kotlin Gradle plugin version in build.gradle.kts

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_tmp = tempfile.mkdtemp(prefix="regions_")


def _jar(pattern: str) -> str:
    hits = [p for p in glob.glob(os.path.join(CACHE, pattern), recursive=True) if "sources" not in p]
    if not hits:
        sys.exit(f"missing {pattern}: build the app once with Gradle")
    return sorted(hits)[-1]


def _classes() -> tuple[str, str]:
    """Compiles the Kotlin sources if they changed; returns (classes dir, kotlin-stdlib jar)."""
    h = hashlib.sha1(b"".join(p.read_bytes() for p in SRC)).hexdigest()[:12]
    out = HERE / "build" / "regions_jvm" / h
    std = _jar(f"org.jetbrains.kotlin/kotlin-stdlib/{KOTLIN}/*/kotlin-stdlib-{KOTLIN}.jar")
    if not (out / "ok").exists():
        cp = os.pathsep.join([
            _jar(f"org.jetbrains.kotlin/kotlin-compiler-embeddable/{KOTLIN}/*/*.jar"), std,
            _jar(f"org.jetbrains.kotlin/kotlin-script-runtime/{KOTLIN}/*/*.jar"),
            _jar("org.jetbrains.kotlin/kotlin-reflect/*/*/*.jar"),
            _jar(f"org.jetbrains.kotlin/kotlin-daemon-embeddable/{KOTLIN}/*/*.jar"),
            _jar("org.jetbrains.intellij.deps/trove4j/*/*/*.jar"),
            _jar("org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm/*/*/*.jar"),
            _jar("org.jetbrains/annotations/13.0/*/*.jar"),
        ])
        r = subprocess.run([JAVA, "-cp", cp, "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", "-no-stdlib",
                            "-classpath", std, "-d", str(out / "classes")] + [str(p) for p in SRC],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("compiling PhotoRegions.kt for the JVM failed:\n" + r.stderr[-3000:])
        (out / "ok").write_text("")
    return str(out / "classes"), std


def _server() -> subprocess.Popen:
    global _proc
    if _proc is None or _proc.poll() is not None:
        classes, std = _classes()
        _proc = subprocess.Popen([JAVA, "-cp", std + os.pathsep + classes, "app.filterspike.MainKt", "--serve"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    return _proc


@atexit.register
def _close() -> None:
    if _proc is not None and _proc.poll() is None:
        _proc.stdin.close()
        _proc.wait(timeout=10)
    for f in glob.glob(os.path.join(_tmp, "*")):
        os.remove(f)
    os.rmdir(_tmp)


def find_regions(img: np.ndarray, content: tuple[int, int, int, int],
                 cell_mask: np.ndarray | None = None, union: bool = False) -> list[tuple[int, int, int, int]]:
    """Photo regions of an RGB uint8 screen (H x W x 3) inside `content`, exactly as the app computes them.
    cell_mask: optional bool array (gh x gw) on the content's 32 px cell grid (gw = (width // 8) // 4) that
    replaces the colour rules (photo-cell map model, ml/cellmap.py)."""
    img = np.ascontiguousarray(img[..., :3], dtype=np.uint8)
    h, w = img.shape[:2]
    with _lock:
        p = os.path.join(_tmp, f"{threading.get_ident()}.rgb")
        with open(p, "wb") as f:
            f.write(struct.pack(">HH", w, h))
            f.write(img.tobytes())
        prefix = ""
        if cell_mask is not None:
            mp = p[:-4] + ".mask"
            with open(mp, "wb") as f:
                f.write(np.ascontiguousarray(cell_mask, dtype=np.uint8).tobytes())
            prefix = f"{'MASKU' if union else 'MASK'} {mp} "
        s = _server()
        s.stdin.write(f"{prefix}{p} {' '.join(str(int(v)) for v in content)}\n")
        s.stdin.flush()
        reply = s.stdout.readline().rstrip("\n")
    if reply.startswith("ERR "):
        raise RuntimeError("PhotoRegions.find: " + reply[4:])
    return [tuple(int(v) for v in r.split()) for r in reply.split(";")] if reply else []


def main() -> None:
    from PIL import Image, ImageDraw
    for path in sys.argv[1:]:
        im = Image.open(path).convert("RGB")
        content = (0, 104, im.width, im.height - 68)       # Redmi 13 status/nav bars
        regions = find_regions(np.asarray(im), content)
        draw = ImageDraw.Draw(im)
        for r in regions:
            draw.rectangle(r, outline=(0, 200, 0), width=6)
        print(f"{Path(path).name}: {len(regions)} regions")
        for r in regions:
            print(f"    region {r} {r[2] - r[0]}x{r[3] - r[1]}")
        im.save(Path(path).with_name(Path(path).stem + "_regions.png"))


if __name__ == "__main__":
    main()
