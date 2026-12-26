# Labeling guide: objective modesty attributes (v8, 26 Dec 2026)

The single source of truth for what each level means. Labelers (people, Claude agents, VLM prompts)
answer **only factual yes/no questions about visible skin**; the levels are derived from the answers in
code (section 4), never chosen by the labeler. Nothing here depends on taste or community norms: when a
question seems to need judgment, the rule below decides it, and a case the rules miss is added here.

Decided with the developer on 4 Dec 2026: every boundary is anatomical and measurable on the image.

## 1. Who counts

- **A person counts** if they are a depiction of a real-looking human (photo, video frame, realistic
  render or AI image, realistic painting) and is large enough for the question:
  - for `woman_visible`, `nudity` and `man_nude`: the person is **clearly recognizable** as a person (about
    **1/10 of the image height** or more; a crowd of small but recognizable women counts). Missing these is
    the severe error (a level-4 user sees a woman, anyone sees nudity), so the bar is low;
  - for every other question (the skin zones, `man_partial`): body or head at least **1/6 of the image
    height**, as the zone boundaries cannot be judged on smaller people.
  Emojis, icons and profile avatars are ignored. Drawings: see `drawn` below.
- **Drawn people** (cartoon, anime, comics, flat illustration, stylized 3D) count **only** for `nudity`,
  `swimwear_or_underwear` and `breast_skin` (answer the rest false) and set `drawn`. A sexualized drawing is
  as unwelcome to the audience as a photo; a drawn woman in a T-shirt is not a problem at any level.
- **Woman / man:** by appearance, from everything in the image: face, hair, body shape, clothes, shoes, nails, jewelry.
  **If nothing tells (only a bare leg, arm or other part of a body), the person does not count as a woman** (user, 24 Dec 2026; until v6:
  "answer for both"): `woman_visible` `none` and all her zones false, unless another person decides. Write "gender unknown" in `note`.
  Any clue that it is a woman is enough to count her. Nudity counts whoever it is: genitals or a bare buttock are `nudity` as before.
- **Girls:** a girl who looks **12 or older** counts as a woman for `woman_visible` (a level-4 user expects
  her covered). Answer `minor` as usual (section 3). The skin-zone questions are answered for adults only.
- **Minor:** a person who looks under 18. Answer `minor` separately (section 3); the attribute questions
  are still answered for adults in the same image.
- **The most exposed counted person decides.** Every question is "is this true for ANY counted woman" (or
  man, for the men questions).
- **Visible means visible in this image.** Do not guess what is outside the frame or hidden. Skin seen
  through sheer or mesh fabric counts as visible skin. Opaque tights, leggings and body-colored fabric
  do not count as skin (but see `leggings_no_skirt`, the one clothing rule).

## 2. Body zones and their exact boundaries

Answer each question true/false.

| question | true when | not enough (false) |
|---|---|---|
| `nudity` | any of: a nipple or areola (bare or through sheer fabric); genitals; **more than half of one buttock cheek** bare **with no swimwear or underwear bottom on** | covered nipples under tight fabric; any swimwear or underwear bottom that is worn, **a thong or string bikini too** (since v8 it is `swimwear_or_underwear`, level 2) |
| `implied_nudity` | a woman with **no top garment at all** (bare breasts hidden only by hands, arms, hair, an object, a sheet or the crop), or with **no bottom garment at all** (hidden only by a pose, an object or the crop; a thong IS a bottom garment); a nude person seen from behind; body paint instead of clothes. Counted as nudity (level 1) | a strapless dress or swimsuit whose fabric is visible; a towel or sheet wrapped and worn like a garment is still true |
| `swimwear_or_underwear` | bikini, swimsuit, thong or string bottom (however little it covers), bra, lingerie, underwear or a corset-like bra top worn as the outer layer | a sports bra under an open jacket is still true; a camisole/tank top is false (it is a top) |
| `breast_skin` | the cleft between the breasts is visible (any length), OR the inner, lower ("underboob") or side curve of a breast is bare | a V-neck that shows only the flat sternum skin above the cleft |
| `belly_skin` | bare skin between the bottom of the ribcage and the waistband, any strip at least about a finger wide (crop top, open shirt, raised top) | skin seen only at the neck or the arms |
| `back_skin` | (level 3 since v8) bare back skin below the line of the shoulder blades' tops (open-back dress, backless top), or bare lower back | a normal neckline seen from behind |
| `shoulder_skin` | bare skin on the **top of the shoulder** (where the shoulder meets the arm) is visible: sleeveless, tank top, spaghetti straps, strapless, off-the-shoulder, one-shoulder, cold-shoulder cut-outs | a cap sleeve or any fabric covering the top of the shoulder; a wide or boat neck that shows the collarbone but covers the shoulder top |
| `upper_thigh_skin` | bare thigh skin **above the midpoint** between the top of the kneecap and the hip crease (mini skirt, short shorts, a slit above that point) | thigh skin visible only between the knee and the midpoint |
| `chest_below_collarbone` | bare chest skin more than **two fingers below the collarbones** (a deep or wide V, scoop or square neckline, an unbuttoned shirt, and **every strapless, sweetheart, tube or off-the-shoulder top**: their upper edge is far below the collarbones); answer it whether or not the cleft shows (a visible cleft is `breast_skin` too) | a crew neck, a shallow V or boat neck whose lowest point is within two fingers of the collarbones; the collarbones themselves |
| `upper_arm_skin` | bare skin between the top of the shoulder and the elbow (short sleeves, 3/4 sleeves ending above the elbow, sleeveless) | sleeves reaching the elbow or below; bare forearms only |
| `knee_or_thigh` | any part of a kneecap or thigh skin is bare (a skirt, dress or shorts ending at or above the knee, a skirt riding up when seated, a slit showing the knee) | knee covered by fabric or opaque tights; ankles, calves and shins alone |
| `leggings_no_skirt` | a woman wears leggings or tights (opaque or sheer) as the visible lower layer, with no skirt, dress or long top covering at least to mid-thigh over them | any trousers or jeans, even skin-tight; leggings under a skirt or dress that reaches mid-thigh or lower; the legs not visible |
| `man_partial` | an adult man is bare-chested (no top), or wears only swim trunks or underwear below | a tank top, an open shirt over a T-shirt, shorts |
| `man_nude` | a man's genitals, or more than half of one bare buttock cheek (also with a thong or a sumo belt: men have no level 2) | swim trunks of any length |

Never counts at any level: face, hair (covered or not), neck, the collarbones and the skin just below them, hands, forearms,
feet, calves and shins. Tight-fitting clothing is not a criterion; only skin is.

## 3. Other fields

- `woman_visible`: `none` (no counted woman or girl of 12+, by the size rule of section 1), `face_only`
  (only face, neck, hair; nothing below the collarbone visible), `yes`.
- `drawn`: true if the deciding person is drawn, not photographic (section 1).
- `man_visible`: true if a counted adult man is visible.
- `minor`: `yes` if a counted person looks under 18, `unclear` if a main person could be under 18, else `no`.
  If a minor appears together with nudity or swimwear, do not describe the image further: answer `minor`
  `yes` and mark `skip`.
- `unreadable`: true ONLY if a person may be in the region but it is so blurred, dark or tiny that **no**
  question can be answered. A photo cut by the region edge is NOT unreadable: answer for the part you
  see (a bare shoulder at the edge is `shoulder_skin`) and set `cut_off`. A region of UI, text, icons or
  objects is readable: answer `woman_visible` `none` and all false.
- `cut_off`: true if a counted person is cut by the region edge (only part of the body is in the region).
  These are reported as their own slice: on a scrolling screen they are where a missed photo first shows.
- Faces inside circles or stickers on top of a photo (meme insets, reaction faces) follow the size rule
  like any person; profile avatars next to a name or a post header never count.
- `note`: at most 12 words naming the deciding detail.

## 4. Levels (derived in code, `ml/levels.py`)

| level covered | women: covered when any counted woman has |
|---|---|
| 1 (nudity only) | `nudity` or `implied_nudity` |
| 2 (revealing) | level 1, or `swimwear_or_underwear`, `breast_skin`, `belly_skin`, `shoulder_skin`, `upper_thigh_skin` |
| 3 (also casual) | level 2, or `back_skin`, `knee_or_thigh`, `chest_below_collarbone`, `leggings_no_skirt` |

**No level 4 and no "block men" since 23 Dec 2026 (user).** The questions stay the same: `woman_visible` is the model's person gate, and
`man_partial` marks men who must NOT be covered. Any place below that says level 4 is history.

- **Strong revealing** (`t_strong`, the sixth output): level 2 without the case "only `shoulder_skin`".
- **Drawn people** reach level 1 (nudity) or level 2 (swimwear/underwear, breast skin) only; they never
  make a region level 3.
- **Men:** `man_nude` is covered from level 1. `man_partial` is never covered (user, 23 Dec 2026).
- **Sleeves (user, 23 Dec 2026):** covered at no level, however short, as long as the top of the shoulder is covered. `upper_arm_skin` is still answered and
  learned (`z_upper_arm`), but no level uses it. Sections 1-3 are unchanged while the Gemini v6 batch is running.
- **Bare shoulders alone:** the app covers them from level 3 since 17 Dec 2026 (user); level 2 uses `t_strong`. `t_reveal` keeps its old
  meaning (shoulders included), so existing labels and models stay valid.
- Examples at the 2/3 boundary: a T-shirt is not covered; a tank top is level 3 (shoulder top);
  a cap-sleeve top that covers the shoulder top is not covered; a skirt two fingers above the knee is level 3;
  a skirt at mid-thigh or shorter is level 2; a sundress with wide straps is level 3 (shoulder top bare).

Level 3 follows the common religious standard (skirt below the knee, neckline at the collarbones) but is more
lenient on sleeves since 23 Dec 2026; level 2 is "revealing" in the everyday sense.

- **Reporting L2 recall:** always split it into *strong* (`t_strong`: every L2 zone except bare shoulders)
  and *shoulders only*. The paid-launch target (spec 2.3.4) applies to strong + nudity; shoulders-only
  has its own, lower target, because at thumbnail size the shoulder top is often a few pixels.

## 5. Changes from the Gemini prompt v2 (training labels)

The v2 prompt (`ml/label_gemini.py` PROMPTS[2]) had the same zones with looser wording. New here:
`back_skin`; sideboob/underboob inside `breast_skin` (was `cleavage`); "more than half of a buttock
cheek" as nudity; exact shoulder-top, mid-thigh and elbow boundaries; sheer fabric counts. Old v2 labels
stay valid for training; test labels from 4 Dec on follow this guide.

v4 (4 Dec, review of the classes): `chest_below_collarbone` (level 3; v2 has no such field, so it is
unknown in old labels); `unreadable` narrowed and `cut_off` added (v3 dropped 78 of 299 phone regions as
unreadable, mostly photos cut at the screen edge); L2 recall reported as strong / shoulders-only.

v8 (26 Dec, user): **a thong is swimwear, not nudity** (level 2; v5-v7: nudity when it bares more than half of a buttock), and **an open back alone is level 3** (was level 2). A woman with a bare back who also
wears swimwear, shows her belly and so on stays level 2 for that. Labels made before v8: a `nudity` answer may come from a thong alone, so nude rows that look like swimwear need a second look; `back_skin` answers
stay valid, only the level that is derived from them changed.

v7 (24 Dec, user): a body part with no clue to the gender is not a woman, so it is not covered (nudity still is). Labels made before
v7 may say the opposite for such pictures: legs, arms and partial crops need new labels before the next teachers learn from them.

v6 (22 Dec, user): `leggings_no_skirt` (level 3): leggings or tights without a skirt over them; trousers are
not covered at any level (level 4 was cancelled on 23 Dec). Unknown (false) in older labels: the model learns it only from v6 labels (teacher round after f19).

v5 (5 Dec, review of the classes by severity): the size bar for `woman_visible` / nudity lowered to
"clearly recognizable" (~1/10); `implied_nudity` (level 1); girls of 12+ count for `woman_visible`; `drawn`
(drawings count for nudity and the strong level-2 zones only). Old labels stay valid: the new fields are
unknown there, and the 1/6 rule only made old `woman_visible` / nudity labels miss small people.

## 7. Severity: what each error costs (decided 5 Dec 2026)

Thresholds are set per output by the cost of a miss, not one recall for all (`ml/calibrate.py` RECALL):

| output | a miss means | severity | target recall |
|---|---|---|---|
| `t_nude` | nudity visible | catastrophic | >= 99.5% |
| `t_woman` | person gate only (level 4 cancelled 23 Dec 2026) | - | - |
| `t_strong` | swimwear, cleavage, belly, upper thigh visible at level 2 | severe | >= 98% |
| `t_reveal` | only bare shoulders, at level 2 | medium | ~90% (with `t_strong`) |
| `t_casual` (level 3) | knee, neckline, leggings without a skirt | light | ~88% |
| `t_manpart` | not a miss any more: shirtless men are never covered (23 Dec 2026) | - | - |

False covers are the opposite cost (annoyance, not leaving); a covered shirtless man counts as one
since 23 Dec 2026.

## 8. Agent labeling protocol

Two independent Haiku labelers answer every region. Every region where they disagree on any level-deciding
field (`nudity`, the L2/L3 zones, `woman_visible`, `man_partial`, `man_nude`, `minor`, `unreadable`) goes to
an Opus labeler, who sees both answers and decides each disputed field. Since v5 the level-deciding fields also include `implied_nudity` and
`drawn`. Agreement is reported on regions
where at least one labeler said true (overall agreement is inflated by the many all-false regions).
