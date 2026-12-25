"""The whole 26.4 s film as one Blender scene, animated by plain functions of time (no .blend file, no manual keys).

Runs inside the Modal container (render_modal.py). x = right, z = up, the camera looks along +y.
Stations along x: A hero phone (0), B chat (14), C short video (24), D level dial (44), E inside the phone (64), F questions (84).
"""
import json
import math
import random

import bpy
from mathutils import Matrix, Vector

CUE = json.load(open("/film/cues.json"))
FPS, BEAT = CUE["fps"], 60 / CUE["bpm"]
FRAMES = round(CUE["total"] * BEAT * FPS)
B = lambda n: n * BEAT  # noqa: E731
T_AD, T_LOCK, T_END = B(CUE["ad"]), B(CUE["lock"]), B(CUE["end"])
T_CHAT, T_REEL, T_DIAL, T_IN, T_QA = B(15), B(18), B(20), B(25), B(31)
LV = [B(21), B(22.5), B(24)]
CUTS = [T_DIAL, T_IN, T_QA, T_END]
XA, XB, XC, XD, XE, XF = 0, 14, 24, 44, 64, 84
NEAR = .72  # the camera stands at this share of the 50 mm distance, with a lens as much wider: stronger perspective
ANIM, VALS = [], []  # (object, t -> (loc, rot, scale)), t -> None


# ---------- easing ----------
def cl(x):
    return max(0.0, min(1.0, x))


def sm(t, a, b):
    x = cl((t - a) / (b - a))
    return x * x * x * (x * (6 * x - 15) + 10)


def back(t, a, b, k=1.4):
    x = cl((t - a) / (b - a)) - 1
    return 1 + (k + 1) * x ** 3 + k * x * x


def kickback(t, t0, amp=1.0, w=17, d=6):
    return 0 if t < t0 else amp * math.exp(-(t - t0) * d) * math.sin((t - t0) * w)


def mix(a, b, k):
    return tuple(x + (y - x) * k for x, y in zip(a, b))


# ---------- materials ----------
def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1,)


def mat(name, col="#ffffff", rough=.4, metal=0., coat=0., emit=None, es=0., tex=None, tex_emit=0., tex2=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = srgb(col)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = .06
    if emit:
        p.inputs["Emission Color"].default_value = srgb(emit)
    p.inputs["Emission Strength"].default_value = es or tex_emit
    if tex:
        def img(n):
            i = nt.nodes.new("ShaderNodeTexImage")
            i.image = bpy.data.images.load(f"/film/tex/{n}.png", check_existing=True)
            i.extension = "EXTEND"
            return i
        out = img(tex).outputs["Color"]
        if tex2:
            mx = nt.nodes.new("ShaderNodeMixRGB")
            mx.name = "xf"
            mx.inputs["Fac"].default_value = 0
            nt.links.new(out, mx.inputs[1])
            nt.links.new(img(tex2).outputs["Color"], mx.inputs[2])
            out = mx.outputs[0]
        nt.links.new(out, p.inputs["Emission Color"])
        if tex_emit < .9:
            nt.links.new(out, p.inputs["Base Color"])
        else:
            p.inputs["Base Color"].default_value = (0, 0, 0, 1)
    m["p"] = p.name
    return m


def sock(m, name):
    return m.node_tree.nodes[m["p"]].inputs[name]


# ---------- meshes ----------
def rrect(w, h, r, n=10):
    r = max(1e-4, r)
    pts = []
    for cx, cz, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        pts += [(cx + r * math.cos(math.radians(a0 + 90 * k / n)), cz + r * math.sin(math.radians(a0 + 90 * k / n))) for k in range(n + 1)]
    return pts


def solid(name, outline, t, bev, mats, uvbox, uv=(0, 0, 1, 1)):
    """Extrude outline(inset) by t along y, with a round bevel. Material slots: 0 side, 1 front, 2 back."""
    rings = []
    for k in range(5):
        a = math.pi / 2 * k / 4
        rings.append((bev * (1 - math.sin(a)), -t / 2 + bev * (1 - math.cos(a))))
    rings += [(i, -y) for i, y in reversed(rings)]
    vs, n = [], len(outline(0))
    for inset, y in rings:
        vs += [(x, y, z) for x, z in outline(inset)]
    fs = [tuple(range(n)), tuple(reversed(range(n * (len(rings) - 1), n * len(rings))))]
    for r in range(len(rings) - 1):
        for k in range(n):
            q = (k + 1) % n
            fs.append((r * n + k, (r + 1) * n + k, (r + 1) * n + q, r * n + q))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    for m in mats:
        me.materials.append(m)
    w, h = uvbox
    uvl = me.uv_layers.new()
    for f in me.polygons:
        f.use_smooth = f.index > 1
        f.material_index = 0 if f.index > 1 else (1 if f.index == 0 else 2) if len(mats) > 2 else min(1 - f.index, len(mats) - 1) if f.index < 2 else 0
        for li in f.loop_indices:
            x, _, z = me.vertices[me.loops[li].vertex_index].co
            u, v = x / w + .5, z / h + .5
            if f.index == 1:
                u = 1 - u
            uvl.data[li].uv = (uv[0] + u * uv[2], uv[1] + v * uv[3])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def slab(name, w, h, t, r, mats, bev=None, uv=(0, 0, 1, 1)):
    bev = min(t * .45, .03) if bev is None else bev
    return solid(name, lambda i: rrect(w - 2 * i, h - 2 * i, r - i), t, bev, mats, (w, h), uv)


def ring(name, w, h, r, b, t, m):
    a, c = rrect(w, h, r), rrect(w - 2 * b, h - 2 * b, r - b)
    n = len(a)
    vs = [(x, y, z) for pts, y in ((a, -t / 2), (c, -t / 2), (c, t / 2), (a, t / 2)) for x, z in pts]
    fs = [(r_ * n + k, r_ * n + (k + 1) % n, ((r_ + 1) % 4) * n + (k + 1) % n, ((r_ + 1) % 4) * n + k) for r_ in range(4) for k in range(n)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new("b", "BEVEL")
    md.width, md.segments, md.limit_method = .012, 3, "ANGLE"
    return ob


def ball(name, r, m, seg=16):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=seg, ring_count=seg // 2)
    ob = bpy.context.object
    ob.name = name
    ob.data.materials.append(m)
    for f in ob.data.polygons:
        f.use_smooth = True
    return ob


def still(ob, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    ob.location, ob.rotation_euler = loc, rot
    if parent:
        ob.parent = parent
    return ob


def empty(name):
    ob = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------- props ----------
def phone(name, tex, tex2=None):
    root = empty(name)
    metal = mat(name + "_metal", "#27406e", .22, 1., .3)
    still(slab(name + "_body", 1.5, 3.06, .17, .23, [metal], .05), parent=root)
    still(slab(name + "_bezel", 1.455, 3.012, .02, .205, [mat(name + "_bz", "#020306", .1, 0, 1)], .006), (0, -.083, 0), parent=root)
    scr = mat(name + "_scr", rough=.12, coat=.6, tex=tex, tex_emit=1.05, tex2=tex2)
    still(slab(name + "_screen", 1.4, 2.956, .012, .175, [scr, scr], .003), (0, -.093, 0), parent=root)
    for z, h in ((.55, .42), (.02, .22)):
        still(slab(name + "_btn", .03, h, .05, .012, [metal], .01), (.757, 0, z), parent=root)
    return root, scr


def card(name, tex, w=.8, h=1.0, glow=.30):
    m = mat(name + "_f", rough=.35, coat=.5, tex=tex, tex_emit=glow)
    ob = slab(name, w, h, .07, .085, [mat(name + "_s", "#f4f7ff", .3, coat=.6), m], .024)
    if "fog" in tex:  # a pane of glass in front of the blur
        g = mat(name + "_glass", "#ffffff", .16)
        sock(g, "Transmission Weight").default_value = 1
        sock(g, "IOR").default_value = 1.3
        still(slab(name + "_pane", w * 1.09, h * 1.075, .06, .11, [g], .026), (0, -.075, 0), parent=ob)
    return ob, m


def cover(name, tex, w, h, t0, rest, parent, spin=.35, far=2.3):
    """The matte slab that drops on a picture at t0 and stays."""
    f = mat(name + "_f", rough=.62, tex=tex, tex_emit=.28)
    ob = slab(name, w, h, .07, .085, [mat(name + "_s", "#2f6fd0", .4, emit="#2f7bff", es=.25), f], .022)
    ob.parent = parent

    def fn(t):
        if t < t0 - .34:
            return (rest[0], rest[1] - 3, rest[2]), (0, 0, 0), (0, 0, 0)
        k = cl((t - t0 + .34) / .34) ** 2.4
        s = 1 + .22 * (1 - k) + kickback(t, t0, -.035, 26, 9)
        return (rest[0], rest[1] - far * (1 - k), rest[2] + (.5 if far > 2 else 1.9) * (1 - k)), (.5 * (1 - k), spin * (1 - k), 0), (s, 1, s)
    ANIM.append((ob, fn))
    rm = mat(name + "_ring", "#000000", emit="#6fb6ff", es=0)
    rg = ring(name + "_ringo", w, h, .1, .007, .007, rm)
    rg.parent = parent
    ANIM.append((rg, lambda t: ((rest[0], rest[1] + .02, rest[2]), (0, 0, 0), (0,) * 3 if not t0 <= t < t0 + .6 else (1 + .55 * (1 - (1 - (t - t0) / .6) ** 3),) * 3)))
    VALS.append(lambda t: setattr(sock(rm, "Emission Strength"), "default_value", 9 * (1 - cl((t - t0) / .6)) ** 2))
    return ob


def scanner(name, w, h, t0, t1, rest, parent):
    """A bright line that sweeps down a picture: the AI is checking it."""
    ob = slab(name, w * 1.16, .012, .012, .005, [mat(name + "_m", "#000000", emit="#7cd0ff", es=22)], .003)
    ob.parent = parent
    ANIM.append((ob, lambda t: ((rest[0], rest[1] - .05, rest[2] + h * (.55 - 1.1 * sm(t, t0, t1))), (0, 0, 0), (1, 1, 1) if t0 < t < t1 else (0, 0, 0))))


# ---------- stations ----------
def station_a():
    root, scr = phone("hero", "scr_feed", "scr_logo")
    sway = lambda t: (0.05 * math.sin(t * .9), 0, -.42 + .30 * sm(t, 0, 3.4) + .06 * math.sin(t * .7) if t < T_END else .42 - .62 * sm(t, T_END, T_END + 4.6))  # noqa: E731
    ANIM.append((root, lambda t: ((0, .25 * sm(t, T_AD, T_AD + 1) * (t < T_END), .05 * math.sin(t * 1.3)), sway(t), (1, 1, 1))))
    VALS.append(lambda t: setattr(scr.node_tree.nodes["xf"].inputs[0], "default_value", sm(t, T_END + 1.1, T_END + 1.7)))

    def screen_level(t):
        if t >= T_END:
            return 1.05 + .55 * sm(t, T_END + 1.2, T_END + 1.8) + .9 * math.exp(-((t - T_END - 1.75) / .28) ** 2)
        return 1.05 - .7 * (sm(t, T_AD, T_AD + .8) - sm(t, T_LOCK, T_LOCK + .5))
    VALS.append(lambda t: setattr(sock(scr, "Emission Strength"), "default_value", screen_level(t)))

    spots = [("land", (-1.18, -.7, 1.42), .95, .15), ("family", (1.17, -.9, 1.25), 1.0, .4), ("news", (-1.32, -1.1, .05), .86, .7),
             ("cake", (1.33, -.6, -.12), .88, .95), ("flowers", (-1.1, -1.3, -1.32), .92, 1.2), ("coffee", (1.12, -1.2, -1.45), .9, 1.45)]
    for i, (n, p, s, t0) in enumerate(spots):
        ob, m = card("c_" + n, "card_" + n)

        def fn(t, i=i, p=p, s=s, t0=t0):
            if t < T_END:
                k = back(t, t0, t0 + .95, 1.1)
                away = sm(t, T_AD, T_AD + 1.1) - sm(t, T_LOCK + .1, T_LOCK + .9)
                q = (p[0] * (1 + .16 * away), p[1] + 1.5 * away, p[2] * (1 + .1 * away))
            else:
                k = 1 - sm(t, T_END + .15 + i * .11, T_END + .95 + i * .11)
                q = p
            bob = .05 * math.sin(t * 1.5 + i * 1.9)
            arc = math.sin(math.pi * cl(k)) * .55
            loc = (q[0] * k, -.12 + (q[1] * .62 + .12) * k - arc, q[2] * k + bob * k)
            return loc, (.10 * math.sin(t * 1.1 + i), 0, -.38 * (1 if p[0] < 0 else -1) + (1 - k) * 2.2 * (1 if i % 2 else -1) + .08 * math.sin(t + i * 2)), (max(0, s * min(1, k * 1.15)),) * 3
        ANIM.append((ob, fn))
        VALS.append(lambda t, m=m: setattr(sock(m, "Emission Strength"), "default_value", .30 - .22 * (sm(t, T_AD, T_AD + .8) - sm(t, T_LOCK, T_LOCK + .5)) * (t < T_END)))

    fog, fm = card("fog", "fog_rose", .8, 1.0, .5)

    def ffn(t):
        k = sm(t, T_AD + .1, T_AD + 1.5) if t < T_END else 0
        s = .3 + 1.45 * k
        return (0, -.15 - 2.0 * k - kickback(t, T_LOCK, -.35, 15, 6), .30 * k + .03 * math.sin(t * 2)), (0, 0, .5 * (1 - k) + .10 * math.sin(t * 1.1)), (s,) * 3 if T_AD + .1 < t < T_END else (0,) * 3
    ANIM.append((fog, ffn))
    VALS.append(lambda t: setattr(sock(fm, "Emission Strength"), "default_value", .5 + .18 * math.sin(t * 7) * (t < T_LOCK)))
    scanner("scanA", .8, 1.0, T_LOCK - 1.25, T_LOCK - .25, (0, -.09, 0), fog)
    cover("covA", "cover_card", .90, 1.10, T_LOCK, (0, -.15, 0), fog, far=.75)  # the card is already close: come from above, not through the camera


def station_app(x, name, tex, cov, w, h, rest, t0, yaw):
    root, scr = phone(name, tex)
    ANIM.append((root, lambda t: ((x, -kickback(t, t0, -.22, 15, 6), .04 * math.sin(t * 1.4)), (.03 * math.sin(t), 0, yaw * (1 - .55 * sm(t, t0 - .7, t0 + 1.4))), (1, 1, 1))))
    scanner("scan" + name, w, h, t0 - .62, t0 - .12, (rest[0], rest[1], rest[2]), root)
    cover("cov" + name, cov, w, h, t0, rest, root, .2)


def station_d():
    knob = mat("knob", "#5d86d6", .3, .45, .4)
    top = mat("knobtop", "#2c4f94", .35, .1, .6)

    def gear(i):
        return [((.86 - i + .022 * math.cos(44 * a)) * math.cos(a), (.86 - i + .022 * math.cos(44 * a)) * math.sin(a)) for a in (2 * math.pi * k / 440 for k in range(440))]
    root = empty("dial")
    z0 = -1.32
    ang = lambda t: math.radians(-100 + 50 * back(t, LV[0] - .3, LV[0], 2) + 50 * back(t, LV[1] - .3, LV[1], 2) + 50 * back(t, LV[2] - .3, LV[2], 2))  # noqa: E731
    ANIM.append((root, lambda t: ((XD, 0, z0), (.12, ang(t), 0), (1, 1, 1))))
    still(solid("knob", gear, .42, .05, [knob, knob], (2, 2)), parent=root)
    still(solid("knobtop", lambda i: [((.66 - i) * math.cos(2 * math.pi * k / 96), (.66 - i) * math.sin(2 * math.pi * k / 96)) for k in range(96)], .06, .02, [top, top], (2, 2)), (0, -.22, 0), parent=root)
    still(slab("needle", .075, .36, .04, .035, [mat("needle", "#000000", emit="#8fd0ff", es=7)], .012), (0, -.26, .42), parent=root)
    for i, a in enumerate((-50, 0, 50)):
        r = math.radians(a)
        m = mat(f"lv{i}", rough=.4, coat=.4, tex=f"lv{i + 1}", tex_emit=.3)
        lab = slab(f"label{i}", .66, .26, .05, .12, [mat(f"lvs{i}", "#2f6fd0", .4, emit="#3d8bff", es=.4), m], .018)
        on = lambda t, i=i: sm(t, LV[i] - .08, LV[i] + .08) - (sm(t, LV[i + 1] - .1, LV[i + 1]) if i < 2 else 0)  # noqa: E731
        ANIM.append((lab, lambda t, r=r, on=on: ((XD + 1.22 * math.sin(r), -.05 - .12 * on(t), z0 + 1.12 * math.cos(r) + (.02 if r == 0 else -.02)), (0, 0, 0), (1 + .16 * on(t),) * 3)))
        VALS.append(lambda t, m=m, on=on: setattr(sock(m, "Emission Strength"), "default_value", .28 + 1.2 * on(t)))
    grid = [("card_land", -1.04, 1.86), ("fog_rose", 0, 1.86), ("card_family", 1.04, 1.86), ("fog_plum", -1.04, .7), ("card_coffee", 0, .7), ("fog_amber", 1.04, .7)]
    lvl = {"fog_rose": 0, "fog_amber": 1, "fog_plum": 2}
    for i, (n, x, z) in enumerate(grid):
        ob, _ = card("d_" + n, n, .84, 1.0, .34)
        t0 = LV[lvl[n]] if n in lvl else 99
        ANIM.append((ob, lambda t, i=i, x=x, z=z, t0=t0: ((XD + x, .15 - kickback(t, t0, -.2, 15, 7), z + .03 * math.sin(t * 1.7 + i * 1.3)), (0, 0, -x * .16 + .05 * math.sin(t * 1.2 + i)), (back(t, T_DIAL - .1 + i * .04, T_DIAL + .4 + i * .04),) * 3)))
        if n in lvl:
            cover("covD" + n, "cover_card", .94, 1.10, t0, (0, -.15, 0), ob, .3)


def station_e():
    rnd = random.Random(4)
    root = empty("inside")
    ANIM.append((root, lambda t: ((XE, 0, 0), (.0, 0, .30 - .42 * sm(t, T_IN, T_QA)), (1, 1, 1))))
    metal = mat("e_metal", "#4a72b8", .25, .6, .4)
    still(slab("e_back", 1.5, 3.06, .06, .23, [metal], .02), (0, .10, 0), parent=root)
    still(ring("e_rim", 1.52, 3.08, .24, .05, .30, metal), (0, -.03, 0), parent=root)
    still(slab("e_pcb", 1.41, 2.97, .03, .18, [mat("pcb", "#0a2a4a", .38, .2, .5)], .008), (0, .05, 0), parent=root)
    cz = .12
    still(slab("e_bat", 1.12, .86, .12, .08, [mat("bat", "#10192c", .5, .3)], .03), (0, -.02, -.98), parent=root)
    cm = mat("chip", rough=.25, coat=.8, tex="chip", tex_emit=.5)
    still(slab("e_chipbase", .74, .74, .05, .05, [mat("chipb", "#c79a4a", .25, 1.)], .012), (0, .02, cz), parent=root)
    chip = slab("e_chip", .64, .64, .10, .045, [mat("chips", "#0d1d3c", .3, .5), cm], .018)
    still(chip, (0, -.04, cz), parent=root)
    pulse = lambda t: sum(math.exp(-((t - B(b)) / .16) ** 2) for b in (28, 28.75, 29.5, 30.25))  # noqa: E731
    VALS.append(lambda t: setattr(sock(cm, "Emission Strength"), "default_value", .7 + 1.5 * min(1, pulse(t))))
    pm = mat("plane", rough=.3, coat=.6, tex="plane", tex_emit=.8)
    pl = slab("e_plane", .36, .36, .06, .09, [mat("planes", "#2f6fd0", .4, emit="#3d8bff", es=.5), pm], .018)
    pl.parent = root
    ANIM.append((pl, lambda t: ((-.42, -.13, 1.17), (0, 0, 0), (back(t, T_IN + .3, T_IN + .75, 2),) * 3)))
    line, pm2 = mat("trace", "#0a3a6a", .3, .5, emit="#2f9bff", es=1.6), mat("pulse", "#000000", emit="#bfe6ff", es=16)
    paths = []
    for k in range(22):
        side = k % 4
        o = -.27 + .54 * ((k // 4) / 5)
        e = rnd.uniform(-.62, .62)
        if side < 2:
            s = 1 if side else -1
            pts = [(s * .37, cz + o), (s * (.42 + .035 * (k // 4)), cz + o), (s * (.42 + .035 * (k // 4)), cz + o * 2.7), (s * .69, cz + o * 2.7)]
        else:
            s = 1 if side == 3 else -1
            e = o * 2.2
            z1 = cz + s * (.45 + .03 * (k // 4))
            pts = [(o, cz + s * .37), (o, z1), (e, z1 + s * abs(e - o)), (e, cz + s * (1.25 if s > 0 else .62))]
        paths.append(pts)
        cu = bpy.data.curves.new(f"tr{k}", "CURVE")
        cu.dimensions, cu.bevel_depth = "3D", .0055
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for q, (x, z) in zip(sp.points, pts):
            q.co = (x, .031, z, 1)
        cu.materials.append(line)
        ob = bpy.data.objects.new(f"tr{k}", cu)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = root
        b = ball(f"pu{k}", .013, pm2, 10)
        b.parent = root
        L = [math.dist(a, c) for a, c in zip(pts, pts[1:])]

        def run(t, pts=pts, L=L, k=k):
            d = (1 - ((t * .85 + k * .37) % 1)) * sum(L)
            for (a, c), l_ in zip(zip(pts, pts[1:]), L):
                if d <= l_:
                    x, z = mix(a, c, d / l_ if l_ else 0)
                    return (x, .02, z), (0, 0, 0), (1, 1, 1)
                d -= l_
            return (pts[-1][0], .02, pts[-1][1]), (0, 0, 0), (1, 1, 1)
        ANIM.append((b, run))
    parts = [mat("p1", "#1a2233", .4, .2), mat("p2", "#c9a25c", .3, 1), mat("p3", "#8fa3c4", .3, 1)]
    for k in range(46):
        x, z = rnd.uniform(-.6, .6), rnd.choice([rnd.uniform(.72, 1.35), rnd.uniform(-.45, .65)])
        if abs(x) < .46 and abs(z - cz) < .46 or (x < -.15 and z > .9):
            continue
        still(slab(f"part{k}", rnd.uniform(.03, .13), rnd.uniform(.03, .11), rnd.uniform(.03, .08), .008, [rnd.choice(parts)], .006), (x, .02, z), parent=root)
    # the picture is checked above the chip, then breaks into tiles that vanish into it
    nx, nz, w, h = 8, 10, .80, 1.0
    face, edge = mat("tile", rough=.35, tex="card_land", tex_emit=.4), mat("tileS", "#e8f0ff", .4)
    holder = empty("tiles")
    holder.parent = root
    ANIM.append((holder, lambda t: ((0, -.95 - .9 * (1 - sm(t, T_IN + .1, T_IN + 1.0)), .20 + .9 * (1 - sm(t, T_IN + .1, T_IN + 1.0))), (-.10, .12 * math.sin(t * 1.6), 0), (sm(t, T_IN, T_IN + .5) * 1.05,) * 3)))
    scanner("scanE", w, h, T_IN + .85, T_IN + 1.6, (0, -.02, 0), holder)
    whole, _ = card("e_whole", "card_land", w, h, .4)
    whole.parent = holder
    ANIM.append((whole, lambda t: ((0, 0, 0), (0, 0, 0), (1, 1, 1) if t < T_IN + 1.62 else (0, 0, 0))))
    for i in range(nx):
        for j in range(nz):
            ob = slab(f"t{i}_{j}", w / nx, h / nz, .035, .002, [edge, face], .002, (i / nx, j / nz, 1 / nx, 1 / nz))
            ob.parent = holder
            x, z = (i + .5) * w / nx - w / 2, (j + .5) * h / nz - h / 2
            d = T_IN + 1.65 + (1 - j / nz) * .75 + rnd.random() * .25
            sx, sz, sp_ = rnd.uniform(-.25, .25), rnd.uniform(-.1, .3), rnd.uniform(-5, 5)

            def fn(t, x=x, z=z, d=d, sx=sx, sz=sz, sp_=sp_):
                k = sm(t, d, d + .62)
                a = math.sin(math.pi * k)
                return (x * (1 - k) + sx * a, .86 * k - .28 * a, z * (1 - k) - .08 * k + sz * a), (sp_ * k, sp_ * .7 * k, 0), (max(0, 1 - k ** 3) * (t >= T_IN + 1.62),) * 3
            ANIM.append((ob, fn))


def station_f():
    for i, (z, t0, tf) in enumerate(((.98, T_QA, T_QA + .62), (-.62, T_QA + .95, T_QA + 1.78))):
        q, a = mat(f"q{i}", rough=.35, coat=.5, tex=f"q{i + 1}", tex_emit=.42), mat(f"a{i}", rough=.35, coat=.5, tex=f"a{i + 1}", tex_emit=.55)
        ob = slab(f"bubble{i}", 2.9, 1.28, .16, .34, [mat(f"bs{i}", "#5aa2ff", .3, coat=.5, emit="#3d8bff", es=.35), q, a], .06)
        ANIM.append((ob, lambda t, i=i, z=z, t0=t0, tf=tf: ((XF, -.5 * math.sin(math.pi * sm(t, tf - .34, tf + .34)), z + .035 * math.sin(t * 1.8 + i * 2)),
                                                           (0, .02 * math.sin(t * 1.3 + i), math.pi * (sm(t, tf - .34, tf + .34)) + kickback(t, tf + .3, .14, 12, 5) + (.22 if i else -.22) * (1 - sm(t, t0, t0 + .5))), (max(0, back(t, t0 - .06, t0 + .34, 1.9)),) * 3)))


# ---------- camera, light, air ----------
def cam_state(t):
    e, g, r = _cam(t)
    return (g[0] + (e[0] - g[0]) * NEAR, e[1] * NEAR, g[2] + (e[2] - g[2]) * NEAR), g, r


def _cam(t):
    """(eye, target, roll) for a 50 mm lens."""
    if t < T_DIAL:
        k0, k1 = sm(t, T_CHAT - .85, T_CHAT - .28), sm(t, T_REEL - .72, T_REEL - .22)
        x = XB * k0 + (XC - XB) * k1
        d = 8.2 + 1.7 * sm(t, 0, 2.2) - 1.0 * sm(t, T_AD + .2, T_LOCK) + .5 * sm(t, T_LOCK, T_LOCK + 1) - 1.9 * k0 - .25 * sm(t, T_CHAT, T_DIAL)
        swing = -1.5 * (1 - sm(t, 0, 3)) + .5 * math.sin(t * .5) * (1 - k0) + .7 * k0 - 1.3 * k1
        shake = sum(kickback(t, s, .035, 40, 8) for s in (T_LOCK, T_CHAT, T_REEL))
        return (x + swing, -d, 1.0 + shake + .5 * (1 - sm(t, 0, 3))), (x, 0, .52 + shake), 0
    if t < T_IN:
        u = (t - T_DIAL) / (T_IN - T_DIAL)
        return (XD + .9 - 1.5 * u, -9.9 + .7 * u, 1.5), (XD, 0, .62 + sum(kickback(t, s, .02, 40, 8) for s in LV)), 0
    if t < T_QA:
        u = sm(t, T_IN - .5, T_IN + 2.6)
        return (XE + .8 - 1.3 * u, -9.6 + 3.7 * u, .9 + .1 * u), (XE, 0, .55 - .08 * u), 0
    if t < T_END:
        u = (t - T_QA) / (T_END - T_QA)
        return (XF - .7 + 1.2 * u, -9.7 + .5 * u, .35), (XF, 0, .18), 0
    u = sm(t, T_END - .3, T_END + 3.2)
    return (1.6 * (1 - u), -8.6 + .9 * u - .16 * (t - T_END), .9 - .25 * u), (0, 0, .22 + .05 * u), 0


def station_x(t):
    if t < T_DIAL:
        return _cam(t)[1][0]
    return XD if t < T_IN else XE if t < T_QA else XF if t < T_END else XA


def build(samples=64, pct=100):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    station_a()
    station_app(XB, "chat", "scr_chat", "cover_chat", 1.045, 1.17, (.124, -.135, .031), T_CHAT, .5)
    station_app(XC, "reel", "scr_reel", "cover_reel", 1.41, 2.24, (0, -.135, .19), T_REEL, -.5)
    station_d()
    station_e()
    station_f()

    rig = empty("rig")
    ANIM.append((rig, lambda t: ((station_x(t), 0, 0), (0, 0, 0), (1, 1, 1))))
    gloom = lambda t: (sm(t, T_AD, T_AD + .9) - sm(t, T_LOCK - .02, T_LOCK + .25))  # noqa: E731
    lights = []
    for n, loc, size, e, col in (("key", (-3.4, -6, 4.6), (3, 3), 520, (1, .93, .85)), ("fill", (4.2, -5, .5), (1.6, 5), 190, (.55, .75, 1)), ("rim", (2.6, 3.2, 3.6), (4, 1.2), 620, (.45, .7, 1)),
                                 ("rim2", (-3.6, 2.6, 1.2), (1, 4), 420, (.35, .55, 1)), ("front", (0, -9, 6.5), (6, 1.4), 200, (1, 1, 1))):
        ld = bpy.data.lights.new(n, "AREA")
        ld.shape, ld.size, ld.size_y, ld.energy, ld.color = "RECTANGLE", *size, e, col
        ob = bpy.data.objects.new(n, ld)
        sc.collection.objects.link(ob)
        ob.location = loc
        ob.rotation_euler = (Vector((0, 0, .2)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        ob.parent = rig
        ob.visible_camera = False
        ob.visible_glossy = n not in ("rim", "rim2")
        lights.append((ld, e, n))

    def light(t):
        g = gloom(t)
        flash = sum(math.exp(-max(0, t - s) * 7) * (t >= s) for s in (T_LOCK, T_CHAT, T_REEL))
        for ld, e, n in lights:
            ld.energy = e * (1 - .78 * g + .25 * flash)
            if n == "key":
                ld.color = mix((1, .93, .85), (.5, .66, 1), g)
    VALS.append(light)

    bg = bpy.data.materials.new("bg")
    bg.use_nodes = True
    nt = bg.node_tree
    nt.nodes.clear()
    co, mp, gr, rp, em, ou = (nt.nodes.new(x) for x in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexGradient", "ShaderNodeValToRGB", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
    gr.gradient_type = "SPHERICAL"
    mp.inputs["Scale"].default_value = (.115, .09, 1)
    nt.links.new(co.outputs["Object"], mp.inputs[0])
    nt.links.new(mp.outputs[0], gr.inputs[0])
    nt.links.new(gr.outputs[0], rp.inputs[0])
    nt.links.new(rp.outputs[0], em.inputs[0])
    nt.links.new(em.outputs[0], ou.inputs[0])
    el = rp.color_ramp.elements
    el[0].color, el[1].color = srgb("#02050c"), srgb("#2c62c4")
    el.new(.62).color = srgb("#0a1f45")
    bpy.ops.mesh.primitive_plane_add(size=60)
    wall = bpy.context.object
    wall.data.materials.append(bg)
    still(wall, (0, 9, .4), (math.pi / 2, 0, 0), rig)
    VALS.append(lambda t: setattr(em.inputs[1], "default_value", 1.25 - .8 * gloom(t) + .5 * sm(t, T_END + 1, T_END + 2)))

    fl = mat("floor", "#050d1f", .13, 0, 0)
    sock(fl, "Specular IOR Level").default_value = 1.0
    bpy.ops.mesh.primitive_plane_add(size=1)
    floor = bpy.context.object
    floor.data.materials.append(fl)
    still(floor, (0, -.5, -1.98), (0, 0, 0), rig)
    VALS.append(lambda t: setattr(floor, "location", (0, -.5, -2.32 if T_DIAL <= t < T_IN else -1.98)))
    floor.scale = (60, 19, 1)

    rnd = random.Random(11)
    dots = [mat("dot1", "#000000", emit="#5aa8ff", es=2.2), mat("dot2", "#000000", emit="#ffd9a8", es=1.6)]
    for k in range(120):
        x = rnd.uniform(-5, 29) if k < 72 else rnd.choice((XD, XE, XF)) + rnd.uniform(-4, 4)
        y, z, r = rnd.uniform(3, 8), rnd.uniform(-2, 5.5), rnd.uniform(.012, .045)
        b = ball(f"dot{k}", r if y > 0 else r * .5, dots[k % 4 == 0], 8)
        ANIM.append((b, lambda t, x=x, y=y, z=z, k=k: ((x + .15 * math.sin(t * .5 + k), y, z + .12 * t % 1.0 * .5 + .1 * math.sin(t * .7 + k * 2)), (0, 0, 0), (1, 1, 1))))

    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    b = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    b.inputs[0].default_value, b.inputs[1].default_value = srgb("#1b3563"), .35

    cd = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cd.lens, cd.sensor_width, cd.sensor_fit = 50 * NEAR, 36, "AUTO"
    cd.dof.use_dof, cd.dof.aperture_fstop = True, .45
    cam.rotation_mode = "QUATERNION"

    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.use_denoising = samples, True, .03, True
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 5, 2, 3, 2
    c.sample_clamp_indirect, c.caustics_reflective, c.caustics_refractive = 4, False, False
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = 1080, 1920, pct, FPS
    r.use_persistent_data, r.use_motion_blur, r.motion_blur_shutter = True, True, .45
    try:
        c.motion_blur_position = "START"
    except (AttributeError, TypeError):
        r.motion_blur_position = "START"
    for v in ("Khronos PBR Neutral", "Standard"):
        try:
            sc.view_settings.view_transform = v
            break
        except TypeError:
            continue
    return sc, cam


def channelbags(ob):
    act = ob.animation_data.action
    if hasattr(act, "fcurves"):
        return list(act.fcurves)
    return [fc for la in act.layers for st in la.strips for cb in st.channelbags for fc in cb.fcurves]


def key(cam, frames):
    """Bake transforms for the wanted frames (and their neighbours), so Cycles sees real motion for the blur."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    want = sorted({g for f in frames for g in (f - 1, f, f + 1)})
    cuts = {math.ceil(c * FPS - 1e-6) for c in CUTS}
    for f in want:
        t = f / FPS
        for ob, fn in ANIM:
            ob.location, ob.rotation_euler, ob.scale = fn(t)
            for ch in ("location", "rotation_euler", "scale"):
                ob.keyframe_insert(ch, frame=f)
        eye, tgt, _ = cam_state(t)
        q = (Vector(tgt) - Vector(eye)).to_track_quat("-Z", "Y")
        cam.location, cam.rotation_quaternion = eye, q
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
    for ob in (cam, bpy.data.objects["rig"]):
        for fc in channelbags(ob):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT" if round(kp.co[0]) + 1 in cuts else "LINEAR"


def focus(cam, t):
    eye, tgt, _ = cam_state(t)
    d = (Vector(tgt) - Vector(eye)).length
    near = 0
    if T_AD < t < T_CHAT - .6:
        near = 2.0 * sm(t, T_AD + .3, T_AD + 1.5) * (1 - .0 * t)
    elif T_IN < t < T_QA:
        near = .8 * (1 - sm(t, T_IN + 2, T_IN + 2.8))
    cam.data.dof.focus_distance = max(1, d - near - .1)
