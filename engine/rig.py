"""Skeletons of any shape: bones, poses, inverse kinematics, joint limits and follow-through.

Angles are degrees, counterclockwise, relative to the parent bone. A bone without a parent
counts from the right. Every pose is computed for its own time without earlier frames, so
seeking, previews and parallel export agree at any frame rate.
"""

import math
from .model import CURVES, ease
from .motion import value

MOST = 120  # Bones in one skeleton
# How a movement arrives at its pose. Each starts and ends at rest, so moves can be chained.
FEELS = dict(
    strike="A short wind-up, a burst, a little too far, and back",
    snap="Starts at once, very fast, and settles",
    heavy="Takes time to get going, arrives hard and gives a little",
    float="Even and soft",
    cut="Holds, then changes at once",
)


def feel(u, name):
    """Progress 0..1 of a move. Below 0 is a wind-up, above 1 goes past the target."""
    u = min(1.0, max(0.0, u))
    if name in (None, "glide"):
        return u * u * (3 - 2 * u)
    if name == "strike":
        if u < 0.34:
            return -0.14 * math.sin(math.pi * u / 0.68) ** 2
        if u < 0.66:
            v = (u - 0.34) / 0.32
            return -0.14 + 1.24 * v * v * (3 - 2 * v)
        v = (u - 0.66) / 0.34
        return 1 + 0.10 * (1 - v) ** 2 * math.cos(2.2 * v)
    if name == "snap":
        if u < 0.45:
            v = u / 0.45
            return 1.07 * (1 - (1 - v) ** 3)
        v = (u - 0.45) / 0.55
        return 1 + 0.07 * (1 - v) ** 2 * (1 + 2 * v) * math.cos(3 * v)
    if name == "heavy":
        if u < 0.7:
            v = u / 0.7
            return 1.05 * v**3
        v = (u - 0.7) / 0.3
        return 1 + 0.05 * math.cos(math.pi * 1.5 * v) * (1 - v)
    if name == "float":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    if name == "cut":
        return 1.0 if u >= 1 else 0.0
    return ease(u, name)


def known(name):
    if name not in (None, "glide", *FEELS):
        try:
            ease(0.5, name)
        except ValueError:
            raise ValueError(f"Unknown feel '{name}'. Use {', '.join(FEELS)}, {', '.join(CURVES)} or any easing") from None


def keyframes(row):
    """[(time, {bone: angle, 'x', 'y'}, feel)] from the poses of a skeleton."""
    library, rest = row.get("poses", {}), {b["id"]: float(b.get("angle", 0)) for b in row["bones"]}
    out = []
    for t, pose, *more in row.get("motion", [[0, {}]]):
        spec = dict(library[pose]) if isinstance(pose, str) else dict(pose)
        if "pose" in spec:
            spec = {**library[spec.pop("pose")], **spec}
        how = more[0].get("feel") if more and isinstance(more[0], dict) else None
        if out:  # What a pose does not name stays as it was
            spec = {**out[-1][1], **spec}
        out.append((float(t), {**rest, "x": 0.0, "y": 0.0, **spec}, how))
    out.sort(key=lambda r: r[0])
    return out


def channel(rows, name, t):
    """One angle or offset at a time, with the feel of the pose that is being reached."""
    if t <= rows[0][0]:
        return rows[0][1][name]
    for (s, a, _), (e, b, how) in zip(rows, rows[1:]):
        if t <= e:
            return a[name] + (b[name] - a[name]) * feel((t - s) / max(1e-6, e - s), how)
    return rows[-1][1][name]


def depth(row):
    """Parents before children, and how far each bone is from the root."""
    bones, order, level = {b["id"]: b for b in row["bones"]}, [], {}

    def visit(k, seen=()):
        if k in level:
            return level[k]
        if k in seen:
            raise ValueError(f"The bones around '{k}' are each other's parents")
        parent = bones[k].get("parent")
        if parent is not None and parent not in bones:
            raise ValueError(f"Bone '{k}' hangs on an unknown bone '{parent}'")
        n = 0 if parent is None else visit(parent, (*seen, k)) + 1
        level[k] = n
        order.append(k)
        return n

    for k in bones:
        visit(k)
    return bones, order, level


def clamp(b, angle):
    lo, hi = b.get("limits", (-math.inf, math.inf))
    return min(hi, max(lo, angle))


def forward(bones, order, angles, origin):
    """{bone: (start, end, world angle)}. y points down, as on the canvas."""
    out = {}
    for k in order:
        b = bones[k]
        if b.get("parent") is None:
            start = (origin[0] + b.get("x", 0), origin[1] + b.get("y", 0))
            base = 0.0
        else:
            s, e, base = out[b["parent"]]
            part = b.get("along", 1.0)  # Where on the parent it sits
            start = (s[0] + (e[0] - s[0]) * part, s[1] + (e[1] - s[1]) * part)
        turn = base + angles[k]
        r = math.radians(turn)
        n = b.get("length", 0)
        out[k] = (start, (start[0] + n * math.cos(r), start[1] - n * math.sin(r)), turn)
    return out


def reach(bones, order, angles, origin, chain, target, weight=1.0, bend=0):
    """Turn a chain of bones so that its end meets the target, within the joint limits."""
    if weight <= 0:
        return angles

    def miss(found):
        tip = forward(bones, order, found, origin)[chain[-1]][1]
        return math.hypot(tip[0] - target[0], tip[1] - target[1])

    if len(chain) == 2:
        solved = two(bones, order, angles, origin, chain, target, bend, miss)
    else:
        # Searching from two sides avoids getting stuck where a joint is at its limit.
        starts = [dict(angles), {k: clamp(bones[k], -v) if k in chain[1:] else v for k, v in angles.items()}]
        tries = [search(bones, order, s, origin, chain, target, miss) for s in starts]
        solved = tries[0] if miss(tries[0]) <= miss(tries[1]) + 0.5 else tries[1]
    return {k: angles[k] + (solved[k] - angles[k]) * weight if k in chain else a for k, a in angles.items()}


def two(bones, order, angles, origin, chain, target, bend, miss):
    """Two bones have an exact answer on each side of the line to the target."""
    a, b = chain
    made = forward(bones, order, angles, origin)
    start, base = made[a][0], made[a][2] - angles[a]
    l1, l2 = max(1e-6, bones[a].get("length", 0) * bones[b].get("along", 1.0)), max(1e-6, bones[b].get("length", 0))
    dx, dy = target[0] - start[0], start[1] - target[1]
    far = min(max(math.hypot(dx, dy), abs(l1 - l2) + 1e-6), l1 + l2 - 1e-6)
    inner = math.degrees(math.acos(max(-1.0, min(1.0, (l1 * l1 + far * far - l2 * l2) / (2 * l1 * far)))))
    elbow = 180 - math.degrees(math.acos(max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - far * far) / (2 * l1 * l2)))))
    aim = math.degrees(math.atan2(dy, dx))
    first = 1 if (bend or angles[b]) >= 0 else -1
    out = []
    for side in (first, -first):
        turn = aim - side * inner - base
        turn = angles[a] + (turn - angles[a] + 180) % 360 - 180  # The short way round
        if clamp(bones[a], turn) != turn:  # The same direction, counted the other way
            other = turn - math.copysign(360, turn)
            turn = other if clamp(bones[a], other) == other else turn
        out.append({**angles, a: clamp(bones[a], turn), b: clamp(bones[b], side * elbow)})
    if miss(out[0]) <= miss(out[1]) + 0.5:
        return out[0]
    return out[1]


def search(bones, order, angles, origin, chain, target, miss):
    solved = dict(angles)
    for _ in range(24):
        for k in reversed(chain):
            made = forward(bones, order, solved, origin)
            start, tip = made[k][0], made[chain[-1]][1]
            u = (tip[0] - start[0], start[1] - tip[1])
            v = (target[0] - start[0], start[1] - target[1])
            if math.hypot(*u) < 1e-6 or math.hypot(*v) < 1e-6:
                continue
            turn = math.degrees(math.atan2(v[1], v[0]) - math.atan2(u[1], u[0]))
            turn = (turn + 180) % 360 - 180
            solved[k] = clamp(bones[k], solved[k] + turn)
        if miss(solved) < 0.05:
            break
    return solved


def solve(row, t, names=None, goal=None):
    """{bone: (start, end, world angle)} in the skeleton's own coordinates.

    goal(name, t) gives the place of another layer in these coordinates, for targets."""
    rows = row.get("_rows") or keyframes(row)
    bones, order, level = row.get("_bones") or depth(row)
    lag, names = row.get("lag", 0.0), names or {}
    angles = {}
    for k in order:
        now = t - lag * level[k] * bones[k].get("loose", 1.0)  # Ends of a chain arrive later
        a = channel(rows, k, now)
        if "add" in bones[k]:  # Sway, noise or an expression on top of the poses
            a += value(bones[k]["add"], t, names)
        angles[k] = clamp(bones[k], a)
    origin = (channel(rows, "x", t), channel(rows, "y", t))
    for spec in row.get("ik", []):
        target = spec["target"]
        if "layer" in target:
            if goal is None:
                continue
            target = goal(target["layer"], t)
        else:
            target = [value(target.get(a, 0), t, names) for a in "xy"]
        weight = value(spec.get("weight", 1.0), t, names)
        angles = reach(bones, order, angles, origin, spec["bones"], target, weight, spec.get("bend", 0))
    return forward(bones, order, angles, origin)


def outlines(row, made):
    """Polygons from back to front as (points, colour)."""
    from .figure import capsule

    bones = {b["id"]: b for b in row["bones"]}
    out = []
    for k in sorted(bones, key=lambda k: bones[k].get("order", 0)):
        b = bones[k]
        width = b.get("width", row.get("width", 16))
        a, z = width if isinstance(width, list) else (width, width)
        if max(a, z) <= 0 or b.get("length", 0) <= 0:
            continue
        s, e, _ = made[k]
        out.append((capsule(s, e, a / 2, z / 2), b.get("fill", row.get("fill", "#e8edf5"))))
    return out


def check(row):
    """Refuse a skeleton that cannot move. Names the bone."""
    rows = row.get("bones")
    if not isinstance(rows, list) or not rows or len(rows) > MOST:
        raise ValueError(f"A rig needs 1..{MOST} bones")
    seen = set()
    for b in rows:
        if not isinstance(b, dict) or not isinstance(b.get("id"), str) or b["id"] in ("x", "y", "pose"):
            raise ValueError("Each bone needs an id, and not x, y or pose")
        extra = set(b) - set("id parent length angle limits width fill along x y order loose add".split())
        if extra:
            raise ValueError(f"Bone '{b['id']}' has unknown fields {sorted(extra)}")
        if b["id"] in seen:
            raise ValueError(f"Two bones are called '{b['id']}'")
        seen.add(b["id"])
        if "limits" in b and not (len(b["limits"]) == 2 and b["limits"][0] <= b["limits"][1]):
            raise ValueError(f"limits of '{b['id']}' are [lowest, highest]")
    bones, _, _ = depth(row)
    for t, spec, how in keyframes(row):
        odd = set(spec) - set(bones) - {"x", "y"}
        if odd:
            raise ValueError(f"A pose at {t:g} s moves unknown bones {sorted(odd)}")
        known(how)
    for spec in row.get("ik", []):
        chain = spec.get("bones", [])
        if not chain or set(chain) - set(bones) or any(bones[b].get("parent") != a for a, b in zip(chain, chain[1:])):
            raise ValueError("ik.bones is a chain, each bone the parent of the next")
        if not isinstance(spec.get("target"), dict) or not ({"layer"} == set(spec["target"]) or set(spec["target"]) <= {"x", "y"}):
            raise ValueError("ik.target has x and y, or layer")
        if set(spec) - {"bones", "target", "weight", "bend"}:
            raise ValueError("ik has bones, target, weight and bend")
