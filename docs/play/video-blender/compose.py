"""Join the rendered pieces, add bloom, captions, music, effects (and the narration when out/voice/*.wav exists).

  ml/.venv/Scripts/python docs/play/video-blender/compose.py NAME OUT.mp4 [--no-voice]     # NAME = the --name of render_modal.py
Then master with ../video-remotion/scripts/master.py.
"""
import json
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
OUT, TEX, SFX = H / "out", H / "tex", H.parent / "video-remotion/public/sfx"
CUE = json.loads((H / "cues.json").read_text(encoding="utf-8"))
B = 60 / CUE["bpm"]
DUR = CUE["total"] * B
name, dst = sys.argv[1], sys.argv[2]
voice = "--no-voice" not in sys.argv

# caption, start, end (s), y of its top edge on the 1920 canvas
CAPS = [("c1", .25, 2.95, 190), ("c2", 3.25, 6.0, 170), ("c3", 6.75, 8.85, 170), ("c3b", 9.0, 10.45, 210), ("c3c", 10.7, 12.0, 170), ("c4", 12.15, 14.95, 190),
        ("c5", 15.2, 16.85, 170), ("c5b", 16.95, 18.6, 170), ("c7", 23.1, DUR + 1, 170), ("c7b", 24.2, DUR + 1, 1600)]
L = CUE["lock"] * B
# file, moment (s), volume, seconds from the file's start to its hit
FX = [("air-woosh-quick", .2, .35), ("pop-electric", .4, .12), ("pop-electric", .8, .12), ("pop-electric", 1.3, .12), ("swoosh-slow", 3.05, .4), ("light-sweep-magic", L - 1.25, .28), ("lock-quick", L, .8), ("bass-hit-short", L, .6),
      ("whoosh-fast", 15 * B - .75, .45), ("lock-quick", 15 * B, .7), ("whoosh-fast", 18 * B - .65, .45), ("lock-quick", 18 * B, .7), ("impact-transition", 20 * B - .1, .2)]
FX += [("switch-tap", b * B - .1, .35) for b in (21, 22.5, 24)] + [("lock-quick", b * B, .22) for b in (21, 22.5, 24)]
FX += [("air-woosh-deep", 25 * B - .05, .5), ("light-sweep-magic", 25 * B + .85, .2), ("shimmer-sparkle-sweep", 25 * B + 1.7, .35), ("ui-popup-dry", 31 * B, .6), ("swoosh-quick", 31 * B + .35, .5), ("ui-popup-dry", 31 * B + .95, .6),
       ("swoosh-quick", 31 * B + 1.5, .5), ("stardust-swish", CUE["end"] * B, .3), ("chime-crystal", CUE["end"] * B + 1.6, .35)]
VO = [("v1", .4), ("v2", 3.3), ("v3", 6.85), ("v3b", 9.3), ("v4", 12.75), ("v5", 15.25), ("v5b", 17.0), ("v7", 22.25)]
VO = [(OUT / f"voice/{n}.wav", t) for n, t in VO if voice and (OUT / f"voice/{n}.wav").exists()]

cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(OUT / f"{name}.txt")]
for n, a, b, _ in CAPS:
    cmd += ["-loop", "1", "-framerate", "24", "-t", f"{min(b, DUR) + .1:.2f}", "-i", str(TEX / f"{n}.png")]
# bloom: only the brightest parts, blurred and screened back
f = ["[0:v]fps=24,scale=1080:1920:flags=lanczos,format=gbrp,split[base][hi]",
     "[hi]curves=all='0/0 0.8/0 1/0.38',scale=270:480,gblur=sigma=9,scale=1080:1920:flags=bicubic[glow]", "[base][glow]blend=all_mode=screen,format=yuv420p[v0]"]
for i, (n, a, b, y) in enumerate(CAPS, 1):
    fade_out = f",fade=out:st={b - .22:.2f}:d=0.22:alpha=1" if b < DUR else ""
    f.append(f"[{i}:v]format=rgba,fade=in:st={a:.2f}:d=0.28:alpha=1{fade_out}[c{i}]")
    f.append(f"[v{i - 1}][c{i}]overlay=x=(W-w)/2:y='{y}+46*pow(1-min(1,max(0,(t-{a})/.45)),3)':enable='between(t,{a},{b})':eval=frame:eof_action=pass[v{i}]")
k = len(CAPS) + 1
cmd += ["-i", str(OUT / "music.wav")]
snd, mixn = [], ["[mus]"]
for j, (n, t, vol) in enumerate(FX):
    cmd += ["-i", str(SFX / f"{n}.mp3")]
    snd.append(f"[{k + 1 + j}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={vol},adelay={int(max(0, t) * 1000)}:all=1[f{j}]")
    mixn.append(f"[f{j}]")
k2 = k + 1 + len(FX)
duck = ""
for j, (p, t) in enumerate(VO):
    cmd += ["-i", str(p)]
    snd.append(f"[{k2 + j}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=1.9,adelay={int(t * 1000)}:all=1[o{j}]")
if VO:
    snd.append("".join(f"[o{j}]" for j in range(len(VO))) + f"amix=inputs={len(VO)}:normalize=0,apad=whole_dur={DUR},asplit[vox][key]")
    snd.append(f"[{k}:a]volume=.6[m0];[m0][key]sidechaincompress=threshold=.03:ratio=5:attack=40:release=350[mus]")
    mixn.append("[vox]")
else:
    snd.append(f"[{k}:a]anull[mus]")
snd.append("".join(mixn) + f"amix=inputs={len(mixn)}:normalize=0:duration=first[a]")
cmd += ["-filter_complex", ";".join(f + snd), "-map", f"[v{len(CAPS)}]", "-map", "[a]", "-t", f"{DUR:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", dst]
if subprocess.run(cmd).returncode:
    raise SystemExit("ffmpeg failed")
print("wrote", dst)
