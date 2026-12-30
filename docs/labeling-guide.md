# Labeling guide: objective modesty attributes (v9, 27 Dec 2026; v10 decided, section 4.1)

> **v10 (user, 30 Dec 2026) changes the level 2/3 border: how much is bare, not how many zones.** The rule is in section 4.1. Until it is switched on, everything else here, `ml/levels.py`,
> the labels, the locked test and the models are still v9: do not mix the two.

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
    the severe error (anyone sees nudity, and `woman_visible` gates levels 2-3), so the bar is low;
  - for every other question (the skin zones, `man_partial`): body or head at least **1/6 of the image
    height**, as the zone boundaries cannot be judged on smaller people.
  Emojis, icons and profile avatars are ignored. **Statues, sculptures, store mannequins / dressmaker dummies,
  and clothes, swimwear or lingerie displayed without a person wearing them (flat-lay, hanger, invisible-body
  product shots) never count as a person** (`woman_visible` `none`, `man_visible` false, all zones false).
  Drawings: see `drawn` below.
- **Drawn people** (cartoon, anime, comics, flat illustration, stylized 3D) count **only** for `nudity`,
  `swimwear_or_underwear` and `breast_skin` (answer the rest false) and set `drawn`. A sexualized drawing is
  as unwelcome to the audience as a photo; a drawn woman in a T-shirt is not a problem at any level.
- **Woman / man:** by appearance, from everything in the image: face, hair, body shape, clothes, shoes, nails, jewelry.
  **If nothing tells (only a bare leg, arm or other part of a body), the person does not count as a woman** (user, 24 Dec 2026; until v6:
  "answer for both"): `woman_visible` `none` and all her zones false, unless another person decides. Write "gender unknown" in `note`.
  Any clue that it is a woman is enough to count her. Nudity counts whoever it is: genitals or a bare buttock are `nudity` as before.
- **Girls:** a girl who looks **12 or older** counts as a woman for `woman_visible` (historic level-4 rule; kept so `woman_visible` stays consistent across labels). Answer `minor` as usual (section 3). The skin-zone questions are answered for adults only.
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
| `breast_skin` | a **clear cleft** between the breasts is visible (not a tiny shadow at the bottom of an ordinary V-neck), OR the inner, lower ("underboob") or side curve of a breast is bare | a V-neck that shows only flat sternum skin above the cleft or a tiny shadow at its tip (`chest_below_collarbone`) |
| `belly_skin` | (level 3 when alone since v9; level 2 in combination) bare skin between the bottom of the ribcage and the waistband, any strip at least about a finger wide (crop top, open shirt, raised top) | skin seen only at the neck or the arms |
| `back_skin` | (level 3 since v8) bare back skin below the line of the shoulder blades' tops (open-back dress, backless top), or bare lower back | a normal neckline seen from behind |
| `shoulder_skin` | bare skin on the **top of the shoulder** (where the shoulder meets the arm) is visible: sleeveless, tank top, spaghetti straps, strapless, off-the-shoulder, one-shoulder, cold-shoulder cut-outs | a cap sleeve or any fabric covering the top of the shoulder; a wide or boat neck that shows the collarbone but covers the shoulder top |
| `upper_thigh_skin` | (level 3 when alone since v9; level 2 in combination) bare thigh skin **above the midpoint** between the top of the kneecap and the hip crease (mini skirt, short shorts, a slit above that point) | thigh skin visible only between the knee and the midpoint |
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
| 2 (revealing) | level 1, or `swimwear_or_underwear`, `breast_skin`, or **at least two of the three secondary regions**: (1) `belly_skin`, (2) `upper_thigh_skin`, (3) bare upper top (`shoulder_skin` or `chest_below_collarbone`, counted together as one region) |
| 3 (extended) | level 2, or any **single** secondary region alone (`belly_skin`, `upper_thigh_skin`, `shoulder_skin`, `chest_below_collarbone`), or `back_skin`, `knee_or_thigh`, `leggings_no_skirt` |

**No level 4 and no "block men" since 23 Dec 2026 (user).** The questions stay the same: `woman_visible` is the model's person gate, and
`man_partial` marks men who must NOT be covered. Any place below that says level 4 is history.

- **Strong revealing** (`t_strong`, the sixth output, which decides level 2 in the app): level 1, `swimwear_or_underwear`, `breast_skin`, or at least two of `{belly_skin, upper_thigh_skin, (shoulder_skin | chest_below_collarbone)}`. `t_reveal` keeps its historical union (`swimwear_or_underwear`, `breast_skin`, `belly_skin`, `shoulder_skin`, `upper_thigh_skin`) and is checked only from level 3 alongside `t_casual`.
- **Drawn people** reach level 1 (nudity) or level 2 (`swimwear_or_underwear`, `breast_skin`) only; they never
  make a region level 3.
- **Men:** `man_nude` is covered from level 1. `man_partial` is never covered (user, 23 Dec 2026).
- **Sleeves (user, 23 Dec 2026):** covered at no level, however short, as long as the top of the shoulder is covered. `upper_arm_skin` is still answered and
  learned (`z_upper_arm`), but no level uses it.
- **Single-zone exposure (v9, 27 Dec 2026):** bare shoulders alone (since 17 Dec), an open back alone (since 26 Dec), a strip of belly alone with covered top and trousers/long skirt (since 27 Dec), and shorts/mini skirt alone with a regular T-shirt (since 27 Dec) are all level 3, not level 2. When two secondary regions combine (such as shorts + tank/crop top, or a sleeveless/open-neck crop top), the outfit is covered at level 2.
- Examples at the 2/3 boundary: a T-shirt with jeans is not covered; a T-shirt with jeans showing a strip of belly is level 3; shorts with a regular crew-neck T-shirt are level 3; a tank top (even with a low scoop neck, `shoulder_skin + chest_below_collarbone`) with long trousers or a knee-length skirt is level 3; shorts/mini skirt (`upper_thigh_skin`) with a tank top, open neckline or crop top are level 2; a sleeveless or low-cut crop top (`belly_skin` + `shoulder_skin`/`chest_below_collarbone`) is level 2; swimwear, underwear, a sports bra/bra-top or clear cleavage (`breast_skin`) is always level 2.

Level 3 covers everyday casual/immodest summer clothing (tank tops, shorts, above-knee skirts, low necklines, bare midriff, open back, leggings without a skirt) while remaining lenient on short sleeves since 23 Dec 2026; level 2 covers clearly revealing outfits (swimwear/underwear, cleavage, or combined multi-zone exposure such as shorts and a revealing top).

- **Reporting L2 recall:** the paid-launch target (spec 2.3.4, >= 97% recall with <= 20% annoying covers) applies directly to `t_strong` (which includes nudity). Single-zone exposures (`shoulder_skin` alone, `belly_skin` alone, `upper_thigh_skin` alone) belong to level 3 and are measured under level 3 (~88% target).

### 4.1 Guide v10: the new level 2/3 border (decided 30 Dec 2026, not in the code or the labels yet)

Level 2 covers a woman when **one** zone is very bare. Zones never add up any more ("2 of 3" is gone). Everyday clothes stay at level 3 even when they show a little of several zones.

| zone | level 2 | level 3 only | when in doubt |
|---|---|---|---|
| belly | most of it is bare between the ribs and the waistband | a strip, with a tank top too; about half | level 3 |
| thigh | bare almost up to the hip crease because the garment is that short | ordinary shorts, mini skirts and dresses, running and sports shorts, also when they ride up while sitting or lying | level 3 |
| chest | a clear cleft or breast curve (`breast_skin`), a deep opening far below the neckline | a low neckline, a faint line at its tip | level 2 |
| shoulders | never by themselves, and they do not count | tank top, sleeveless, strapless | |
| swimwear, underwear | always | | |

**Every picture gets a decision (user, 30 Dec 2026): there is no "unclear because it is borderline".** The last column decides. "Unknown" is only for what cannot be seen (cut off, blurred, too small).

Nudity, drawings, men, statues, an open back, knees, leggings and sleeves stay as in v9. New questions that the labels need: `belly_mostly` and `thigh_to_hip`, each yes / no (unknown only when it cannot be seen); `belly_skin` and `upper_thigh_skin` stay for level 3.

Where it comes from: the user marked 40 public border pictures (14 cover, 18 not, 8 unsure). The rule was written after seeing the answers and fits 27 of the 32 clear ones (v9: 21), so this is no proof.
**Check on 23 new pictures, the rule's answers fixed in advance (30 Dec 2026):** 5 cover, 11 not, 7 unsure. Of the 16 clear ones the rule agrees on 15 (v9: 11) and names all 5 covers; the miss is a woman sitting in shorts, "not covered". He is of two minds about sitting (round 1: twice "cover"); decided as level 3, everyday clothes.
A small set, picked by the one who wrote the rule. Pictures, answers and keys: `level-border/` in the project files.
The four that it contradicts (a strip with a sleeveless top, running shorts, a white mini, shorts with a strip) go to level 3 by the user's decision, and so does the choice to keep a clear cleft at level 2, where he was mostly unsure.

## 5. Changes from the Gemini prompt v2 (training labels)

The v2 prompt (`ml/label_gemini.py` PROMPTS[2]) had the same zones with looser wording. New here:
`back_skin`; sideboob/underboob inside `breast_skin` (was `cleavage`); "more than half of a buttock
cheek" as nudity; exact shoulder-top, mid-thigh and elbow boundaries; sheer fabric counts. Old v2 labels
stay valid for training; test labels from 4 Dec on follow this guide.

v4 (4 Dec, review of the classes): `chest_below_collarbone` (level 3; v2 has no such field, so it is
unknown in old labels); `unreadable` narrowed and `cut_off` added (v3 dropped 78 of 299 phone regions as
unreadable, mostly photos cut at the screen edge); L2 recall reported as strong / shoulders-only.

v9 (27 Dec, user): **single-zone belly and single-zone shorts/upper thigh move to level 3; combined exposure stays level 2.** Specifically, `t_strong` (level 2) fires on `swimwear_or_underwear`, `breast_skin` (clarified as a clear cleft or breast curve, not a tiny shadow in a V-neck), or **at least two** of `{belly_skin, upper_thigh_skin, (shoulder_skin | chest_below_collarbone)}`. Out-of-fold on 8,527 labeled phone regions (`f31g` features), this cuts balanced-mode annoying covers by a third (1.93% -> 1.31%) and modest-woman false covers nearly in half (1.29% -> 0.70%). Also explicitly stated in section 1: statues, store mannequins and clothes without a human wearing them never count as a person. All existing boolean zone answers stay valid with zero relabeling (`levels.to_v9`).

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
| `t_strong` | swimwear/underwear, cleavage, or 2+ combined zones (belly, upper thigh, bare upper top) visible at level 2 | severe | >= 97% (spec 2.3.4) |
| `t_reveal` | union of skin zones, checked only at level 3 alongside `t_casual` | light | ~88% (level 3) |
| `t_casual` (level 3) | single-zone belly/upper thigh/shoulders/neckline, knee, open back, leggings without a skirt | light | ~88% |
| `t_manpart` | not a miss any more: shirtless men are never covered (23 Dec 2026) | - | - |

False covers are the opposite cost (annoyance, not leaving); a covered shirtless man counts as one
since 23 Dec 2026.

## 8. Agent labeling protocol

Two independent Haiku labelers answer every region. Every region where they disagree on any level-deciding
field (`nudity`, the L2/L3 zones, `woman_visible`, `man_partial`, `man_nude`, `minor`, `unreadable`) goes to
an Opus labeler, who sees both answers and decides each disputed field. Since v5 the level-deciding fields also include `implied_nudity` and
`drawn`. Agreement is reported on regions
where at least one labeler said true (overall agreement is inflated by the many all-false regions).
