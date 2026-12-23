# Promo video (Remotion)

30 s vertical promo (1080x1920, 30 fps) for beta testers. Story: feed -> an immodest ad pops up -> the camera swings to the
side of a 3D phone (we see pink light, hearts and only a blurred flat silhouette) -> the cover locks on -> scrolling goes on ->
3 feature cards -> end card. Script and rules: `../../marketing-video-script.md`.

- `src/cues.json`: the cut, in beats at 100 BPM (1 beat = 18 frames). Read by both `src/timeline.ts` and `scripts/music.py`,
  so picture and music cannot drift apart. Re-run `music.py` after changing it.
- `src/Phone3D.tsx`: three.js phone, thumb, light and hearts. The screen is live HTML placed on the 3D glass with the same matrix.
- `src/Promo.tsx`: camera, the flying cover, captions, features, end card, SFX table. `src/Feed.tsx`: the fake feed.
  **The only figure allowed in the ads is the blurred, single-colour head-and-shoulders shape: no skin, clothes, face or body.** `src/theme.ts`: colours, font, `BRAND` (the name is not final).
- Sound: music is synthesized (no samples, no vocals). SFX in `public/sfx/` are Mixkit SFX Free License files
  from the video-shotcraft kit. Font: IBM Plex Sans Hebrew (OFL), local in `public/fonts/`.

```
npm i
../../../ml/.venv/Scripts/python scripts/music.py      # writes public/music.wav (gitignored)
npx remotion studio                                    # preview
node scripts/stills.mjs out 30 200 288 400             # quick look: out/sheet.png
# picture and sound are rendered apart: together, reading music.wav can time out under load
npx remotion render src/index.ts Promo out/silent.mp4 --muted --crf=17 --concurrency=6
npx remotion render src/index.ts Promo out/audio.wav --codec=wav --scale=0.1
ffmpeg -y -i out/silent.mp4 -i out/audio.wav -map 0:v -map 1:a -c:v copy -c:a pcm_s16le out/mix.mov
../../../ml/.venv/Scripts/python scripts/master.py out/mix.mov out/promo_v3.mp4     # -14 LUFS
```
