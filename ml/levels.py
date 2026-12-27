"""Levels from objective visible-skin answers (docs/labeling-guide.md section 4). The labeler never
picks a level; this does. Used for the human/agent test labels from 4 Dec 2026 on."""

L2_ZONES = ("swimwear_or_underwear", "breast_skin", "belly_skin", "shoulder_skin", "upper_thigh_skin")  # historical t_reveal union (checked at level 3 in the app; without back_skin since guide v8)
STRONG_ZONES = ("swimwear_or_underwear", "breast_skin")  # guide v9 (27 Dec 2026): zones that trigger level 2 (`t_strong`) on their own
L3_ZONES = ("back_skin", "knee_or_thigh", "chest_below_collarbone", "leggings_no_skirt")  # leggings: guide v6; an open back alone: guide v8
NO_LEVEL_ZONES = ("upper_arm_skin",)  # sleeves: still asked and learned (z_upper_arm), covered at no level since 23 Dec 2026 (user)
DRAWN_ZONES = ("swimwear_or_underwear", "breast_skin")  # guide v5: the only zones a drawing can trigger


def is_strong_combo(a):
    """Guide v9 (27 Dec 2026): at least two of the three distinct secondary regions (belly, upper thigh, bare upper top = shoulder or low neckline)."""
    if a.get("drawn"):
        return False
    upper_top = bool(a.get("shoulder_skin")) or bool(a.get("chest_below_collarbone"))
    return int(bool(a.get("belly_skin"))) + int(bool(a.get("upper_thigh_skin"))) + int(upper_top) >= 2


def is_strong_l2(a):
    """Non-nude level-2 exposure for women (guide v9): swimwear/underwear, breast skin, or 2+ secondary regions."""
    if a.get("drawn"):
        return any(a.get(z) for z in DRAWN_ZONES)
    return any(a.get(z) for z in STRONG_ZONES) or is_strong_combo(a)


def strong_from_agreed(agreed):
    """Guide v9 `t_strong` (non-nude part) from a dict of agreed booleans (missing key = disagreed/unknown -> None)."""
    sw, br = agreed.get("swimwear_or_underwear"), agreed.get("breast_skin")
    if sw is True or br is True:
        return 1
    be, th = agreed.get("belly_skin"), agreed.get("upper_thigh_skin")
    sh, ch = agreed.get("shoulder_skin"), agreed.get("chest_below_collarbone")
    up = True if (sh is True or ch is True) else (False if (sh is False and ch is False) else None)
    if sum(v is True for v in (be, th, up)) >= 2:
        return 1
    if sw is False and br is False and sum(v is not False for v in (be, th, up)) < 2:
        return 0
    return None


def is_nude(a):
    """Level-1 nudity of any gender (guide v5: implied nudity counts)."""
    return bool(a.get("nudity")) or bool(a.get("implied_nudity")) or bool(a.get("man_nude"))

# Per-zone model outputs (from v6 teachers/students): one sigmoid per body zone, levels computed from them.
# name -> answer keys (guide v3/v4 name first, then the Gemini prompt v2 name). Order is fixed: models
# trained with these outputs depend on it; append only.
ZONES = {
    "z_swim": ("swimwear_or_underwear",),
    "z_breast": ("breast_skin", "cleavage"),
    "z_belly": ("belly_skin",),
    "z_back": ("back_skin",),
    "z_shoulder": ("shoulder_skin",),
    "z_thigh_up": ("upper_thigh_skin",),
    "z_chest": ("chest_below_collarbone",),
    "z_upper_arm": ("upper_arm_skin",),
    "z_knee": ("knee_or_thigh", "above_knee"),
}
ZONE_IMPLIES = {"z_thigh_up": "z_knee"}  # bare upper thigh means the knee line is passed too


def zone_targets(a, positives_only=False):
    """Visible-skin answers -> {z_*: 1/0/None}. A key missing from `a` (or None) is unknown; with
    positives_only (Fashionpedia / Open Images attributes) a False is unknown too."""
    out = {}
    for z, keys in ZONES.items():
        v = next((a[k] for k in keys if a.get(k) is not None), None)
        if v is not None and (v or not positives_only):
            out[z] = int(bool(v))
        else:
            out[z] = None
    for z, w in ZONE_IMPLIES.items():
        if out[z] == 1:
            out[w] = 1
    return out


def l2_kind(a):
    """'strong' (covered at level 2: nudity, swimwear/underwear, breast skin, or 2+ secondary regions per guide v9),
    'shoulders' (bare shoulders without level-2 exposure), 'single' (single-zone belly or upper thigh), or None."""
    if is_nude(a) or is_strong_l2(a):
        return "strong"
    if a.get("drawn"):
        return None
    if a.get("shoulder_skin"):
        return "shoulders"
    return "single" if (a.get("belly_skin") or a.get("upper_thigh_skin")) else None


def targets(a):
    """Answers (dict) -> the model targets. None when the region is unusable (minor+skip, unreadable)."""
    if a.get("skip") or a.get("unreadable"):
        return None
    drawn = bool(a.get("drawn"))
    if drawn:  # a drawing counts only for nudity and the strong zones (guide v5, section 1)
        a = {k: v for k, v in a.items() if k not in L2_ZONES + L3_ZONES or k in DRAWN_ZONES}
        a["woman_visible"] = "none"
    woman = a.get("woman_visible", "none") != "none"
    nude = is_nude(a)
    women_nude = bool(a.get("nudity")) or bool(a.get("implied_nudity"))
    strong = women_nude or (any(a.get(z) for z in DRAWN_ZONES) if drawn else is_strong_l2(a))
    l2 = women_nude or any(a.get(z) for z in L2_ZONES)
    l3 = l2 or any(a.get(z) for z in L3_ZONES)
    return dict(
        t_woman=int(woman or l3),
        t_casual=int(l3),
        t_reveal=int(l2),
        t_manpart=int(bool(a.get("man_partial")) or bool(a.get("man_nude"))),
        t_nude=int(nude),
        t_strong=int(strong),
    )


def level(a):
    """Lowest user level (1-3) at which this region is covered for women (4 = modest woman only, 0 = no woman)."""
    t = targets(a)
    if t is None:
        return None
    if is_nude(a):
        return 1
    if t["t_strong"]:
        return 2
    if t["t_casual"]:
        return 3
    return 4 if t["t_woman"] else 0


def to_v8(r):
    """A training row that was labeled before guide v8 (26 Dec 2026), with what v8 makes of it: an open back alone is level 3 (not `strong`; `reveal` only with a bare shoulder), and a woman in a thong is
    level 2, not nudity. A man's bare buttocks stay nudity. Rows whose zones are not known stay as they are. The files of labels are not rewritten: whoever reads them for training calls this."""
    others = [r.get(z) for z in ("z_swim", "z_breast", "z_belly", "z_thigh_up")]
    if r.get("t_nude") == 1 and others[:2] == [1, 0] and r.get("t_woman") == 1 and not r.get("t_manpart"):
        return dict(r, t_nude=0, t_strong=1, t_reveal=1, t_casual=1)  # all 10 such rows of 26 Dec 2026 were looked at: thongs and swimsuits from behind
    if r.get("t_nude") == 0 and r.get("t_strong") == 1 and r.get("z_back") == 1 and others == [0, 0, 0, 0]:
        return dict(r, t_strong=0, t_reveal=r.get("z_shoulder"), t_casual=1)
    return r


def strong_v9(sw, br, be, th, sh, ch, old):
    """Level 2 under guide v9 from zone answers (1, 0 or None = nobody answered). `old` = the label of an earlier guide.

    What is recorded decides when the open zones cannot change it. Otherwise an old "yes" becomes unknown: it may have been one bare zone alone, which is
    level 3 now (3,445 of the teachers' 5,696 older level-2 rows have an open zone, 2,984 of them no swimwear or breast; 27 Dec 2026). An old "no" stays: it already said that no belly and no thigh is bare."""
    def level(blank):
        a, b, c, d, e, f = (int(bool(blank if v is None else v)) for v in (sw, br, be, th, sh, ch))
        return int(bool(a or b or c + d + int(bool(e or f)) >= 2))
    low, high = level(0), level(1)
    if None not in (sw, br, be, th, sh) and (sh or ch is not None or low == high):
        return low
    if old is None or old == 0:
        return old
    return 1 if low else None


def to_v9(r):
    """A training row labeled under an earlier guide, converted to guide v9 (27 Dec 2026): single-zone belly or upper thigh moves from level 2 (`t_strong`) to level 3, while 2+ of `{z_belly, z_thigh_up, z_shoulder | z_chest}` is `t_strong=1`. Rows with missing zone labels keep their v8 targets. An unknown level 3 stays unknown."""
    r = to_v8(r)
    if r.get("t_nude") == 1 or r.get("t_woman") == 0:
        return r
    sw, br, be, sh, th, ch = (r.get(z) for z in ("z_swim", "z_breast", "z_belly", "z_shoulder", "z_thigh_up", "z_chest"))
    strong = strong_v9(sw, br, be, th, sh, ch, r.get("t_strong"))
    return dict(r, t_strong=strong, t_casual=1 if (be or th or sh or ch) else r.get("t_casual"))
