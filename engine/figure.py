"""Jointed figure with inverse kinematics, planted feet, recoil and follow-through.

Lengths are fractions of the figure height. x points forward, y points up from the
ground. Feet are keyed in ground coordinates, so a foot that keeps its value stays
exactly where it is while the body moves above it.
"""

import math
import numpy as np
from .motion import spring, value
from .rig import feel

THIGH, SHIN, TRUNK, UPPER, FORE = 0.245, 0.245, 0.29, 0.165, 0.16
CHANNELS = dict(
    x=0.0,  # body travel along the ground
    hip=[0.0, 0.455],
    lean=-4.0,  # trunk angle, negative leans forward
    twist=0.0,  # -1..1 shoulder rotation against the hips
    head=0.0,
    hand_l=[0.17, -0.02],  # relative to the shoulder
    hand_r=[0.12, -0.06],
    foot_l=[0.10, 0.0],  # relative to the keyed ground origin
    foot_r=[-0.10, 0.0],
    toe_l=0.0,
    toe_r=0.0,
)
POSES = dict(
    stand=dict(hand_l=[0.03, -0.30], hand_r=[-0.02, -0.30], foot_l=[0.05, 0], foot_r=[-0.05, 0], hip=[0, 0.475], lean=0),
    guard=dict(hip=[0, 0.43], lean=-8, twist=0.25, hand_l=[0.19, 0.0], hand_r=[0.10, -0.03], foot_l=[0.15, 0], foot_r=[-0.15, 0]),
    load=dict(hip=[-0.05, 0.39], lean=-2, twist=-0.7, hand_l=[0.20, 0.0], hand_r=[-0.03, -0.09], foot_l=[0.15, 0], foot_r=[-0.15, 0]),
    punch=dict(hip=[0.06, 0.41], lean=-15, twist=0.95, hand_l=[0.06, -0.05], hand_r=[0.32, 0.02], foot_l=[0.17, 0], foot_r=[-0.17, 0], toe_r=28),
    crouch=dict(hip=[0, 0.28], lean=-24, hand_l=[0.17, -0.14], hand_r=[0.08, -0.17], foot_l=[0.13, 0], foot_r=[-0.13, 0]),
    kick=dict(hip=[0.02, 0.46], lean=16, twist=-0.5, hand_l=[0.02, -0.1], hand_r=[0.15, -0.05], foot_l=[0.0, 0], foot_r=[0.44, 0.50], toe_r=60),
    hurt=dict(hip=[-0.07, 0.40], lean=20, head=16, twist=-0.3, hand_l=[0.08, -0.17], hand_r=[-0.05, -0.18], foot_l=[0.12, 0], foot_r=[-0.17, 0]),
    reach=dict(hip=[0, 0.475], lean=2, hand_l=[0.08, 0.29], hand_r=[0.01, 0.30], foot_l=[0.06, 0], foot_r=[-0.06, 0], toe_l=12, toe_r=12),
)  # fmt: skip


def limb(a, target, l1, l2, bend):
    """Two-bone solution. Reach is limited just short of straight."""
    dx, dy = target[0] - a[0], target[1] - a[1]
    d = math.hypot(dx, dy)
    reach = (l1 + l2) * 0.998
    far = min(max(d, abs(l1 - l2) + 1e-4), reach)
    if d < 1e-6:
        dx, dy, d = 0.0, -1.0, 1.0
    ux, uy = dx / d, dy / d
    along = (l1 * l1 - l2 * l2 + far * far) / (2 * far)
    up = math.sqrt(max(0.0, l1 * l1 - along * along)) * bend
    joint = (a[0] + ux * along - uy * up, a[1] + uy * along + ux * up)
    return joint, (a[0] + ux * far, a[1] + uy * far)


def keyframes(layer):
    """Expand poses and gait into rows of complete channel values."""
    library = {**POSES, **layer.get("poses", {})}
    rows = []
    for t, pose, *rest in layer.get("motion", [[0, "stand"]]):
        spec = dict(library[pose]) if isinstance(pose, str) else dict(pose)
        if "pose" in spec:
            spec = {**library[spec.pop("pose")], **spec}
        extra = rest[0] if rest and isinstance(rest[0], dict) else {}
        full = {**CHANNELS, **spec, **extra}
        # Authored feet move with x so a pose can be placed anywhere.
        for foot in ("foot_l", "foot_r"):
            full[foot] = [full[foot][0] + full["x"], full[foot][1]]
        rows.append((float(t), full))
    walk = layer.get("gait")
    if walk:
        rows += gait(walk, library)
    rows.sort(key=lambda r: r[0])
    return [r for i, r in enumerate(rows) if not i or r[0] > rows[i - 1][0] + 1e-6]


def gait(g, library):
    """Alternating planted steps between two positions."""
    a, b, s, e = g["from"], g["to"], g["start"], g["end"]
    stride = max(0.05, g.get("stride", 0.36))
    n = max(2, round(abs(b - a) / stride))
    way = 1 if b >= a else -1
    base = {**CHANNELS, **library.get(g.get("pose", "stand"), {})}
    left, right, rows = a + 0.03 * way, a - 0.03 * way, []
    for i in range(n + 1):
        t, x = s + (e - s) * i / n, a + (b - a) * i / n
        lead = x + 0.5 * stride * way if i < n else b + 0.03 * way
        if i and i % 2:
            left = lead
        elif i:
            right = lead if i < n else b - 0.03 * way
        swing = 0.10 if i % 2 else -0.10
        rows.append((t, {**base, "x": x, "hip": [0, 0.455], "lean": -3.5 * way,
            "foot_l": [left, 0], "foot_r": [right, 0], "twist": swing * 2,
            "hand_l": [0.02 - swing * way, -0.29], "hand_r": [0.02 + swing * way, -0.29]}))  # fmt: skip
    return rows


def at_time(rows, name, t, firm=False):
    """A channel at a time. A pose with a feel is reached in that way, others glide.

    firm keeps the value between the two poses. A foot must not wind up or go too far."""
    for (s, a), (e, b) in zip(rows, rows[1:]):
        if s < t <= e and b.get("feel") not in (None, "glide"):
            u = feel((t - s) / max(1e-6, e - s), b["feel"])
            u = min(1.0, max(0.0, u)) if firm else u
            if isinstance(a[name], list):
                return [p + (q - p) * u for p, q in zip(a[name], b[name])]
            return a[name] + (b[name] - a[name]) * u
    return value(dict(keys=[[k, r[name]] for k, r in rows], interp="glide"), t, {})


def feet(rows, name, t, lift):
    """Foot path with an automatic swing arc. Equal neighbouring keys stay planted."""
    x = at_time(rows, name, t, True)
    air = 0.0
    for (s, a), (e, b) in zip(rows, rows[1:]):
        if s <= t <= e:
            move = abs(b[name][0] - a[name][0])
            if move > 0.02 and a[name][1] < 0.02 and b[name][1] < 0.02:
                air = (
                    min(lift, move * 0.35) * math.sin(math.pi * (t - s) / (e - s)) ** 2
                )
    return [x[0], max(0.0, x[1]) + air]


def solve(layer, t, rows=None):
    """Joint positions in body units for time t."""
    rows = rows or keyframes(layer)
    lag = layer.get("follow", 0.05)

    def at(name, when=t):
        return at_time(rows, name, when)

    x, hip, lean = at("x"), list(at("hip")), at("lean")
    push = 0.0
    for hit in layer.get("impacts", []):
        q = t - hit["t"]
        if q >= 0:
            kick = spring(
                {
                    "from": 0,
                    "to": 0,
                    "velocity": hit.get("power", 1) * 1.6,
                    "stiffness": 170,
                    "damping": 15,
                },
                q,
            )
            push += kick * hit.get("dir", -1)
    lean += push * -90
    hip = [x + hip[0] + push * 0.6, hip[1] - abs(push) * 0.35]
    fl, fr = (feet(rows, k, t, layer.get("lift", 0.07)) for k in ("foot_l", "foot_r"))
    # Shift weight over whatever carries it. Load fades as a foot leaves the ground.
    load = [min(1.0, max(0.0, 1 - f[1] / 0.05)) for f in (fl, fr)]
    if sum(load):
        support = (load[0] * fl[0] + load[1] * fr[0]) / sum(load)
        hip[0] += (support - hip[0]) * layer.get("balance", 0.18) * min(1, sum(load))
    # The pelvis cannot be further from a planted foot than the leg is long.
    for f, w in zip((fl, fr), load):
        across = min(abs(f[0] - hip[0]) + 0.012, (THIGH + SHIN) * 0.97)
        top = f[1] + 0.035 + math.sqrt(((THIGH + SHIN) * 0.985) ** 2 - across**2)
        hip[1] += (min(hip[1], top) - hip[1]) * w
    a = math.radians(lean)
    up = (-math.sin(a), math.cos(a))
    neck = (hip[0] + up[0] * TRUNK, hip[1] + up[1] * TRUNK)
    twist = at("twist", t - lag * 0.5)
    half = 0.052
    sl = (neck[0] + half * twist, neck[1] - 0.012)
    sr = (neck[0] - half * twist, neck[1] - 0.012)
    hl, hr = at("hand_l", t - lag * 0.4), at("hand_r", t - lag * 0.4)
    head_angle = a + math.radians(at("head", t - lag)) * 0.6 + push * 0.8
    head = (
        neck[0] - math.sin(head_angle) * 0.095 + 0.008,
        neck[1] + math.cos(head_angle) * 0.095,
    )
    # A raised heel lifts the ankle so the toe stays on the ground.
    toe_l, toe_r = (math.radians(at(k)) for k in ("toe_l", "toe_r"))
    ankle = 0.035
    up_l, up_r = (ankle + 0.062 * max(0.0, math.sin(v)) for v in (toe_l, toe_r))
    pl, pr = (hip[0] + 0.012, hip[1]), (hip[0] - 0.012, hip[1])
    knee_l, foot_l = limb(pl, (fl[0], fl[1] + up_l), THIGH, SHIN, 1)
    knee_r, foot_r = limb(pr, (fr[0], fr[1] + up_r), THIGH, SHIN, 1)
    elbow_l, hand_l = limb(sl, (sl[0] + hl[0], sl[1] + hl[1]), UPPER, FORE, -1)
    elbow_r, hand_r = limb(sr, (sr[0] + hr[0], sr[1] + hr[1]), UPPER, FORE, -1)
    return dict(
        hip=tuple(hip), neck=neck, head=head,
        shoulder_l=sl, shoulder_r=sr, elbow_l=elbow_l, elbow_r=elbow_r,
        hand_l=hand_l, hand_r=hand_r, pelvis_l=pl, pelvis_r=pr,
        knee_l=knee_l, knee_r=knee_r, foot_l=foot_l, foot_r=foot_r,
        toe_l=toe_l, toe_r=toe_r,
    )  # fmt: skip


def capsule(a, b, ra, rb, n=9):
    """Tapered limb outline."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    base = math.atan2(d[1], d[0])
    p = [
        a + ra * np.array([math.cos(base + v), math.sin(base + v)])
        for v in np.linspace(math.pi / 2, 3 * math.pi / 2, n)
    ]
    q = [
        b + rb * np.array([math.cos(base + v), math.sin(base + v)])
        for v in np.linspace(-math.pi / 2, math.pi / 2, n)
    ]
    return np.array(p + q)


def outlines(j, colors):
    """Polygons from back to front as (points, colour)."""
    body, shade, accent, skin = colors

    def leg(k, c):
        toe, f = j["toe_" + k], j["foot_" + k]
        tip = (f[0] + 0.062 * math.cos(toe), f[1] - 0.02 - 0.062 * math.sin(toe))
        return [
            (capsule(j["pelvis_" + k], j["knee_" + k], 0.044, 0.031), c),
            (capsule(j["knee_" + k], f, 0.031, 0.02), c),
            (capsule((f[0] - 0.012, f[1] - 0.016), tip, 0.02, 0.012), accent),
        ]

    def arm(k, c):
        return [
            (capsule(j["shoulder_" + k], j["elbow_" + k], 0.028, 0.021), c),
            (capsule(j["elbow_" + k], j["hand_" + k], 0.021, 0.015), c),
            (capsule(j["hand_" + k], j["hand_" + k], 0.022, 0.022), skin),
        ]

    hip, neck = np.array(j["hip"]), np.array(j["neck"])
    along = (neck - hip) / max(1e-6, np.linalg.norm(neck - hip))
    across = np.array([-along[1], along[0]])
    belt = [
        hip + along * a + across * b
        for a, b in ((0.018, -0.052), (0.046, -0.048), (0.046, 0.048), (0.018, 0.052))
    ]
    waist = hip + (neck - hip) * 0.42
    return [
        *arm("r", shade),
        *leg("r", shade),
        *leg("l", body),
        (capsule(hip, waist, 0.052, 0.043), body),
        (capsule(waist, neck - (neck - hip) * 0.14, 0.043, 0.062), body),
        (np.array(belt), accent),
        (capsule(neck, neck + (np.array(j["head"]) - neck) * 0.6, 0.02, 0.02), skin),
        (capsule(j["head"], np.array(j["head"]) + [0.006, 0.012], 0.047, 0.045), skin),
        *arm("l", body),
    ]


def report(layer, end, fps=60):
    """Measured foot slip and joint limits for automatic review."""
    rows = keyframes(layer)
    prev, slip, bent = None, 0.0, 180.0
    for i in range(int(end * fps + 1e-6) + 1):
        j = solve(layer, i / fps, rows)
        for k in "lr":
            a, b, c = (np.array(j[n + k]) for n in ("pelvis_", "knee_", "foot_"))
            u, v = a - b, c - b
            cos = u @ v / max(1e-9, np.linalg.norm(u) * np.linalg.norm(v))
            bent = min(bent, math.degrees(math.acos(max(-1, min(1, cos)))))
            planted = any(
                s <= i / fps <= e
                and p["foot_" + k] == q["foot_" + k]
                and p["foot_" + k][1] == 0
                for (s, p), (e, q) in zip(rows, rows[1:])
            )
            if prev and k in prev and planted and prev[k][1]:
                slip = max(slip, abs(float(c[0] - prev[k][0][0])))  # A heel may rise
            prev = {**(prev or {}), k: (c, planted)}
    return dict(max_planted_slip=round(slip, 6), tightest_knee_degrees=round(bent, 1))
