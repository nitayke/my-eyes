"""Levels from objective visible-skin answers (docs/labeling-guide.md section 4). The labeler never
picks a level; this does. Used for the human/agent test labels from 4 Dec 2026 on."""

L2_ZONES = ("swimwear_or_underwear", "breast_skin", "belly_skin", "back_skin", "shoulder_skin", "upper_thigh_skin")
STRONG_ZONES = tuple(z for z in L2_ZONES if z != "shoulder_skin")
L3_ZONES = ("upper_arm_skin", "knee_or_thigh")


def targets(a):
    """Answers (dict) -> the model targets. None when the region is unusable (minor+skip, unreadable)."""
    if a.get("skip") or a.get("unreadable"):
        return None
    woman = a.get("woman_visible", "none") != "none"
    nude = bool(a.get("nudity")) or bool(a.get("man_nude"))
    l2 = bool(a.get("nudity")) or any(a.get(z) for z in L2_ZONES)
    l3 = l2 or any(a.get(z) for z in L3_ZONES)
    return dict(
        t_woman=int(woman or l3),
        t_casual=int(l3),
        t_reveal=int(l2),
        t_manpart=int(bool(a.get("man_partial")) or bool(a.get("man_nude"))),
        t_nude=int(nude),
        t_strong=int(bool(a.get("nudity")) or any(a.get(z) for z in STRONG_ZONES)),
    )


def level(a):
    """Lowest user level (1-4) at which this region is covered for women; 0 = never (5 = no woman)."""
    t = targets(a)
    if t is None:
        return None
    if a.get("nudity") or a.get("man_nude"):
        return 1
    if t["t_reveal"]:
        return 2
    if t["t_casual"]:
        return 3
    return 4 if t["t_woman"] else 0
