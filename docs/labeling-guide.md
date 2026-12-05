# Labeling guide: objective modesty attributes (v4, 4 Dec 2026)

The single source of truth for what each level means. Labelers (people, Claude agents, VLM prompts)
answer **only factual yes/no questions about visible skin**; the levels are derived from the answers in
code (section 4), never chosen by the labeler. Nothing here depends on taste or community norms: when a
question seems to need judgment, the rule below decides it, and a case the rules miss is added here.

Decided with the developer on 4 Dec 2026: every boundary is anatomical and measurable on the image.

## 1. Who counts

- **A person counts** if they are a depiction of a real-looking human (photo, video frame, realistic
  render or AI image, realistic painting) whose body or head is at least **1/6 of the image height**.
  Cartoons, emojis, icons, profile avatars and people below that size are ignored.
- **Woman / man:** by appearance. If you cannot tell, answer for both.
- **Minor:** a person who looks under 18. Answer `minor` separately (section 3); the attribute questions
  are still answered for adults in the same image.
- **The most exposed counted person decides.** Every question is "is this true for ANY counted woman" (or
  man, for the men questions).
- **Visible means visible in this image.** Do not guess what is outside the frame or hidden. Skin seen
  through sheer or mesh fabric counts as visible skin. Opaque tights, leggings and body-colored fabric
  do not.

## 2. Body zones and their exact boundaries

Answer each question true/false.

| question | true when | not enough (false) |
|---|---|---|
| `nudity` | any of: a nipple or areola (bare or through sheer fabric); genitals; **more than half of one buttock cheek** bare (thong bikini, from behind) | covered nipples under tight fabric; swimwear bottoms covering most of the buttocks |
| `swimwear_or_underwear` | bikini, swimsuit, bra, lingerie, underwear or a corset-like bra top worn as the outer layer | a sports bra under an open jacket is still true; a camisole/tank top is false (it is a top) |
| `breast_skin` | the cleft between the breasts is visible (any length), OR the inner, lower ("underboob") or side curve of a breast is bare | a V-neck that shows only the flat sternum skin above the cleft |
| `belly_skin` | bare skin between the bottom of the ribcage and the waistband, any strip at least about a finger wide (crop top, open shirt, raised top) | skin seen only at the neck or the arms |
| `back_skin` | bare back skin below the line of the shoulder blades' tops (open-back dress, backless top), or bare lower back | a normal neckline seen from behind |
| `shoulder_skin` | bare skin on the **top of the shoulder** (where the shoulder meets the arm) is visible: sleeveless, tank top, spaghetti straps, strapless, off-the-shoulder, one-shoulder, cold-shoulder cut-outs | a cap sleeve or any fabric covering the top of the shoulder; a wide or boat neck that shows the collarbone but covers the shoulder top |
| `upper_thigh_skin` | bare thigh skin **above the midpoint** between the top of the kneecap and the hip crease (mini skirt, short shorts, a slit above that point) | thigh skin visible only between the knee and the midpoint |
| `chest_below_collarbone` | bare chest skin more than **two fingers below the collarbones** (a deep or wide V, scoop or square neckline, an unbuttoned shirt, and **every strapless, sweetheart, tube or off-the-shoulder top**: their upper edge is far below the collarbones); answer it whether or not the cleft shows (a visible cleft is `breast_skin` too) | a crew neck, a shallow V or boat neck whose lowest point is within two fingers of the collarbones; the collarbones themselves |
| `upper_arm_skin` | bare skin between the top of the shoulder and the elbow (short sleeves, 3/4 sleeves ending above the elbow, sleeveless) | sleeves reaching the elbow or below; bare forearms only |
| `knee_or_thigh` | any part of a kneecap or thigh skin is bare (a skirt, dress or shorts ending at or above the knee, a skirt riding up when seated, a slit showing the knee) | knee covered by fabric or opaque tights; ankles, calves and shins alone |
| `man_partial` | an adult man is bare-chested (no top), or wears only swim trunks or underwear below | a tank top, an open shirt over a T-shirt, shorts |
| `man_nude` | a man's genitals, or more than half of one bare buttock cheek | swim trunks of any length |

Never counts at any level: face, hair (covered or not), neck, the collarbones and the skin just below them, hands, forearms,
feet, calves and shins. Tight-fitting clothing is not a criterion; only skin is.

## 3. Other fields

- `woman_visible`: `none` (no counted woman), `face_only` (only face, neck, hair; nothing below the
  collarbone visible), `yes`.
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
| 1 (nudity only) | `nudity` |
| 2 (revealing) | level 1, or `swimwear_or_underwear`, `breast_skin`, `belly_skin`, `back_skin`, `shoulder_skin`, `upper_thigh_skin` |
| 3 (also casual) | level 2, or `upper_arm_skin`, `knee_or_thigh`, `chest_below_collarbone` |
| 4 (every woman) | level 3, or `woman_visible` is `face_only` or `yes` |

- **Strong revealing** (`t_strong`, the sixth output): level 2 without the case "only `shoulder_skin`".
- **Men:** `man_nude` is covered from level 1. `man_partial` is covered only when the user turns on
  "block men in partial dress".
- Examples at the 2/3 boundary: a T-shirt is level 3 (upper arm); a tank top is level 2 (shoulder top);
  a cap-sleeve top that covers the shoulder top is level 3; a skirt two fingers above the knee is level 3;
  a skirt at mid-thigh or shorter is level 2; a sundress with wide straps is level 2 (shoulder top bare).

Level 3 is the common religious standard (sleeves to the elbow, skirt below the knee, neckline at the
collarbones); level 2 is "revealing" in the everyday sense.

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

## 6. Agent labeling protocol

Two independent Haiku labelers answer every region. Every region where they disagree on any level-deciding
field (`nudity`, the L2/L3 zones, `woman_visible`, `man_partial`, `man_nude`, `minor`, `unreadable`) goes to
an Opus labeler, who sees both answers and decides each disputed field. Agreement is reported on regions
where at least one labeler said true (overall agreement is inflated by the many all-false regions).
