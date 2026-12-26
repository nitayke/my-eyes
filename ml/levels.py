"""Levels from objective visible-skin answers (docs/labeling-guide.md section 4). The labeler never
picks a level; this does. Used for the human/agent test labels from 4 Dec 2026 on."""

L2_ZONES = ("swimwear_or_underwear", "breast_skin", "belly_skin", "shoulder_skin", "upper_thigh_skin")  # without back_skin since guide v8 (26 Dec 2026, user)
STRONG_ZONES = tuple(z for z in L2_ZONES if z != "shoulder_skin")
L3_ZONES = ("back_skin", "knee_or_thigh", "chest_below_collarbone", "leggings_no_skirt")  # leggings: guide v6; an open back alone: guide v8
NO_LEVEL_ZONES = ("upper_arm_skin",)  # sleeves: still asked and learned (z_upper_arm), covered at no level since 23 Dec 2026 (user)
DRAWN_ZONES = ("swimwear_or_underwear", "breast_skin")  # guide v5: the only zones a drawing can trigger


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
    """'strong' (an L2 zone other than bare shoulders, or nudity), 'shoulders' (L2 only through bare
    shoulders), or None (not L2). Report L2 recall split this way (docs/labeling-guide.md section 4)."""
    if a.get("drawn"):
        a = {k: v for k, v in a.items() if k not in L2_ZONES or k in DRAWN_ZONES}
    if is_nude(a) or any(a.get(z) for z in STRONG_ZONES):
        return "strong"
    return "shoulders" if a.get("shoulder_skin") else None


def targets(a):
    """Answers (dict) -> the model targets. None when the region is unusable (minor+skip, unreadable)."""
    if a.get("skip") or a.get("unreadable"):
        return None
    if a.get("drawn"):  # a drawing counts only for nudity and the strong zones (guide v5, section 1)
        a = {k: v for k, v in a.items() if k not in L2_ZONES + L3_ZONES or k in DRAWN_ZONES}
        a["woman_visible"] = "none"
    woman = a.get("woman_visible", "none") != "none"
    nude = is_nude(a)
    women_nude = bool(a.get("nudity")) or bool(a.get("implied_nudity"))
    l2 = women_nude or any(a.get(z) for z in L2_ZONES)
    l3 = l2 or any(a.get(z) for z in L3_ZONES)
    return dict(
        t_woman=int(woman or l3),
        t_casual=int(l3),
        t_reveal=int(l2),
        t_manpart=int(bool(a.get("man_partial")) or bool(a.get("man_nude"))),
        t_nude=int(nude),
        t_strong=int(women_nude or any(a.get(z) for z in STRONG_ZONES)),
    )


def level(a):
    """Lowest user level (1-4) at which this region is covered for women; 0 = never (5 = no woman)."""
    t = targets(a)
    if t is None:
        return None
    if is_nude(a):
        return 1
    if t["t_reveal"]:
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
