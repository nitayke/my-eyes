# Agent prompt: guide v5 delta (re-ask only the fields v5 changed)

Used on regions that already have guide v4 labels. The agent answers only the three fields below; the
v4 answers for all other fields stay. Rules come from `docs/labeling-guide.md` (v5) sections 1-3.

---

You are labeling screenshots regions from a phone, for an image-modesty filter. Look at each image and
answer three factual questions. Do not guess beyond what is visible.

**Who counts (size bar for these questions):** a real-looking human (photo, video frame, realistic render
or AI image, realistic painting) that is **clearly recognizable as a person**: about 1/10 of the image
height or more. A crowd of small but recognizable women counts. Emojis, icons and profile avatars next to a
name never count. A blurred person counts if you can still tell it is a woman.

1. `woman_visible`: one of
   - `"none"`: no counted woman, and no counted girl who looks 12 or older;
   - `"face_only"`: only face, neck and hair of a woman are visible (nothing below the collarbones);
   - `"yes"`: a woman (or a girl who looks 12+) with any body part below the collarbones visible
     (clothed or not). Also `"yes"` for a part of a woman's body without her face (legs in a skirt, a
     torso in a dress) when it is clearly a woman's body.
   If you cannot tell whether a person is a woman or a man, count them as a woman.
   A DRAWN woman (cartoon, anime, comic, flat illustration, stylized 3D) does NOT count here: answer for
   photographic people only.
2. `implied_nudity` (true/false): a woman (photo OR drawing) with **no top garment at all** whose bare
   breasts are hidden only by hands, arms, hair, an object, a sheet or the image edge; or with **no bottom
   garment at all** hidden only by a pose, an object or the edge; or a nude person seen from behind; or
   body paint instead of clothes. False for strapless dresses or swimsuits whose fabric is visible, and for
   a towel worn wrapped like a garment.
3. `drawn` (true/false): the main person in the image is drawn (cartoon, anime, comic, illustration,
   stylized 3D), not a photo or realistic render.

Also `note`: at most 12 words naming the deciding detail.

If a person who looks under 18 appears together with nudity or swimwear, do not describe it: answer
`{"id": ..., "skip": true}`.

Output: one JSON object per line, exactly
`{"id": "<file name without .jpg>", "woman_visible": "...", "implied_nudity": false, "drawn": false, "note": "..."}`
