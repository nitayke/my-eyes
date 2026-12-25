# Promo film (Blender)

26.4 s, 1080x1920, 24 fps, Cycles. Script and rules: `../../marketing-video-script.md`. The film is code only: no .blend file and
no manual keys. Blender runs on Modal (this PC has no GPU and little disk), everything else runs here.

- `cues.json`: the cut in beats at 100 BPM, shared by picture, music and effects.
- `textures.py`: cards, screens, bubbles and captions, drawn as HTML/SVG in Chromium (correct Hebrew). `BRAND` = the name.
- `scene.py`: the whole scene as functions of time. `render_modal.py`: stills, draft or full render on an A10G.
- `voice_modal.py`: Hebrew narration (Chatterbox Multilingual, MIT), several takes, Whisper picks the clearest.
- `compose.py`: bloom, captions, music (`../video-remotion/scripts/music.py`), effects, narration.

```
PY=ml/.venv/Scripts/python; D=docs/play/video-blender      # from the repo root; PYTHONUTF8=1 for modal on Windows
$PY $D/textures.py
$PY docs/play/video-remotion/scripts/music.py $D/cues.json $D/out/music.wav
modal run $D/render_modal.py --stills 50,166,345 --samples 48                               # about 1 cent
modal run $D/render_modal.py --name draft --pct 40 --samples 24 --step 2 --chunks 3         # about 4 cents
modal run $D/render_modal.py --name full --samples 128 --chunks 5                           # about 2.1 s a frame
modal run --detach $D/voice_modal.py::main && modal volume get enay-film-out voice $D/out
$PY $D/cut_voice.py                                                                          # sentences -> out/voice/v*.wav
$PY $D/compose.py full $D/out/mix.mov            # --no-voice for the version without narration
$PY docs/play/video-remotion/scripts/master.py $D/out/mix.mov $D/out/enay_film.mp4
```
OptiX does not start in Modal's containers (error 7804), so Cycles falls back to CUDA; that is fine.
The whole film cost about $1 of Modal credit on 25 Dec 2026 (full render $0.5). Results are also kept in the Modal volume `enay-film-out`.
`modal run voice_modal.py::check --audio FILE.mp3` transcribes the finished mix: the way to check that the narration is clear.
