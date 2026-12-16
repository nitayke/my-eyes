# Promo video (Remotion)

28 s vertical promo (1080x1920, 30 fps) for friends / beta testers. Successor of the HTML-animation promo in
`../video/` (same story and copy): feed → a sexualized ad pops up unasked → rewind → same feed with the app
(cover first, scan, icon, "התמונה הוסתרה") → 3 feature cards → end card with CTA.

- `src/timeline.ts`: every cue in frames. `scripts/music.py` uses the same cue times in seconds.
- `src/Promo.tsx`: camera, captions, rewind, features, end card, SFX list. `src/Feed.tsx`: the fake feed,
  stylized illustrations (never real photos, never nudity) and the app's cover. `src/Phone.tsx`: phone mockup.
- Font: IBM Plex Sans Hebrew (same as the app) via `@remotion/google-fonts`. SFX in `public/sfx/` come from the video-shotcraft kit
  (Mixkit SFX Free License, each with a known source URL). Music is synthesized by `scripts/music.py`
  (no samples).

```
npm i
../../../ml/.venv/Scripts/python scripts/music.py      # writes public/music.wav (gitignored)
npx remotion studio                                    # preview
npx remotion render src/index.ts Promo out/raw.mp4 --crf=18
../../../ml/.venv/Scripts/python scripts/master.py     # even loudness, writes out/promo.mp4
```
