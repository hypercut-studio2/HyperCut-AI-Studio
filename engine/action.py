"""Facts about movement inside a scene: speeds, contacts, foot slip and joint limits.

Movement is judged badly by eye from stills. These numbers let a person or an AI see that a
punch is too slow, that a hit lands two frames after its sparks, or that a foot slides.
"""

import math
import numpy as np
from . import figure, rig
from .scene import Scene, skeleton

STRIKERS = ("hand_l", "hand_r", "foot_l", "foot_r")
BODY = dict(head=0.052, chest=0.075, hip=0.06)  # Radius as a share of the height
# Peak speed in body heights a second. Rough values for adults, for comparison only.
QUICK = dict(hand=(3.0, 5.5), foot=(5.0, 9.0))
WALKING = 0.8


def performers(scene):
    return [k for k in scene.order if scene.layers[k]["type"] in ("figure", "rig")]


def points(scene, name, t):
    """{joint: (x, y)} of a performer in scene coordinates."""
    row = scene.layers[name]
    m = scene.world(name, t, scene.names(t))[0]
    if row["type"] == "rig":
        made = {k: v[1] for k, v in skeleton(scene, row, t).items()}
    else:
        made = {k: np.array(v) * scale(row) for k, v in figure.solve(row, t, motion(scene, row)).items() if isinstance(v, tuple)}
        made["chest"] = 0.35 * np.array(made["hip"]) + 0.65 * np.array(made["neck"])
    return {k: m[:2, :2] @ np.array(v[:2], float) + m[:2, 2] for k, v in made.items()}


def scale(row):
    h = row.get("height", 400)
    return np.array([h * row.get("facing", 1), -h])


def motion(scene, row):
    from .scene import rows_for

    return rows_for(scene, row)


def size(scene, name):
    """The length that speeds of a performer are compared with, in scene pixels."""
    row = scene.layers[name]
    m = scene.world(name, 0, scene.names(0))[0]
    k = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    if row["type"] == "figure":
        return row.get("height", 400) * k
    return max(1.0, sum(b.get("length", 0) for b in row["bones"])) * k


def paths(scene, end, rate):
    times = np.arange(0, end + 0.5 / rate, 1 / rate)
    out = {}
    for name in performers(scene):
        rows = [points(scene, name, float(t)) for t in times]
        out[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return times, out


def contacts(scene, end, rate=120):
    """Moments at which a hand or foot of one performer reaches the body of another."""
    times, where = paths(scene, end, rate)
    out = []
    for a in where:
        for b in where:
            if a == b:
                continue
            tall = size(scene, b)
            if scene.layers[b]["type"] == "figure":
                goals = {k: (where[b][k], r * tall) for k, r in BODY.items()}
            else:
                widths = {x["id"]: x.get("width", scene.layers[b].get("width", 16)) for x in scene.layers[b]["bones"]}
                goals = {k: (v, (max(widths[k]) if isinstance(widths[k], list) else widths[k]) / 2) for k, v in where[b].items()}
            tips = STRIKERS if scene.layers[a]["type"] == "figure" else [bones_end(scene.layers[a])]
            for tip in tips:
                path = where[a][tip]
                reach = 0.022 * size(scene, a) if scene.layers[a]["type"] == "figure" else 0
                gap = np.min([np.hypot(*(path - c).T) - r - reach for c, r in goals.values()], axis=0)
                near = [list(goals)[i] for i in np.argmin([np.hypot(*(path - c).T) - r - reach for c, r in goals.values()], axis=0)]
                speed = np.hypot(*np.gradient(path, 1 / rate, axis=0).T) / size(scene, a)
                touching = False
                for i in range(1, len(times)):
                    if not touching and gap[i] <= 0 < gap[i - 1]:
                        touching = True
                        part = gap[i - 1] / max(1e-9, gap[i - 1] - gap[i])
                        fast = float(speed[max(0, i - 6) : i + 1].max())
                        if fast > 0.9:  # A slow touch is not a hit
                            out.append(dict(t=round(float(times[i - 1] + part / rate), 4), by=f"{a}.{tip}", on=f"{b}.{near[i]}", speed=round(fast, 2)))
                    elif touching and gap[i] > 0.04 * tall:
                        touching = False
    return sorted(out, key=lambda r: r["t"])


def bones_end(row):
    """The last bone of the longest chain."""
    _, order, level = rig.depth(row)
    return max(order, key=lambda k: level[k])


def cues(doc):
    """(where, index, time) of everything that should coincide with a hit."""
    for i, h in enumerate(doc.get("hits", [])):
        yield "hits", doc["hits"], i, h["t"]
    for i, h in enumerate((doc.get("camera") or {}).get("impacts", [])):
        yield "camera.impacts", doc["camera"]["impacts"], i, h["t"]
    for i, h in enumerate(doc.get("events", [])):
        yield "events", doc["events"], i, h["t"]

    def walk(rows):
        for row in rows:
            for f in ("impacts", "burst"):
                for i, h in enumerate(row.get(f, [])):
                    yield f"{row.get('id', row.get('type'))}.{f}", row[f], i, h["t"]
            yield from walk(row.get("children", []))

    yield from walk(doc.get("layers", []))


def length(doc):
    """The scene's own duration, or the last thing that is timed in it."""
    last = [0.0]

    def walk(v, key=None):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, k)
        elif isinstance(v, list):
            if key in ("motion", "keys") and v and isinstance(v[-1], list) and isinstance(v[-1][0], (int, float)):
                last.append(float(v[-1][0]))
            for x in v:
                walk(x)

    walk(doc)
    return float(doc.get("duration") or max(*last, 1.0) + 0.5)


def report(doc, fps=30, within=0.2):
    """INSPECT scene: measured facts and remarks."""
    scene, notes = Scene(doc), []
    end = min(60.0, length(doc))
    rate = 120 if end <= 12 else 60
    kinds = {}
    for k in scene.order:
        kinds[scene.layers[k]["type"]] = kinds.get(scene.layers[k]["type"], 0) + 1
    times, where = paths(scene, end, rate)
    people = {}
    for name, tracks in where.items():
        row, tall = scene.layers[name], size(scene, name)
        joints = STRIKERS if row["type"] == "figure" else list(tracks)
        fastest = {}
        for k in joints:
            v = np.hypot(*np.gradient(tracks[k], 1 / rate, axis=0).T) / tall
            i = int(v.argmax())
            fastest[k] = dict(speed=round(float(v[i]), 2), t=round(float(times[i]), 3))
        out = dict(type=row["type"], fastest=fastest)
        if row["type"] == "figure":
            out.update(figure.report(row, end))
            if out["max_planted_slip"] > 0.004:
                notes.append(f"A planted foot of '{name}' slides by {out['max_planted_slip']:.1%} of the height in one frame")
            notes += slow_strikes(name, row, tracks, times, rate, tall)
        else:
            out["at_limit"] = limits(scene, row, times[:: max(1, rate // 30)])
            for k, share in out["at_limit"].items():
                if share > 0.25:
                    notes.append(f"Bone '{k}' of '{name}' is at its joint limit for {share:.0%} of the time")
        people[name] = out
    hits = contacts(scene, end, rate)
    marks = []
    for place, _, i, t in cues(doc):
        near = min(hits, key=lambda h: abs(h["t"] - t), default=None)
        row = dict(cue=f"{place}.{i}", t=t)
        if near and abs(near["t"] - t) <= within:
            late = t - near["t"]
            row.update(contact=near["t"], offset_ms=round(late * 1000), frames=round(late * fps, 1))
            if abs(late) > 0.75 / fps:
                notes.append(f"{place}.{i} at {t:g} s comes {abs(late) * 1000:.0f} ms {'after' if late > 0 else 'before'} the contact at {near['t']:.3f} s. SCENE align NAME moves it")
        marks.append(row)
    for name in scene.order:
        row = scene.layers[name]
        if row["type"] in ("group", "particles", "trail", "figure", "rig"):
            continue
        step = 1 / fps
        way = [scene.world(name, t, scene.names(t))[0][:2, 2] for t in np.arange(0, end, step)]
        jump = float(np.hypot(*np.diff(way, axis=0).T).max()) if len(way) > 1 else 0
        if jump > 0.09 * scene.size[0] and doc.get("samples", 1) == 1:
            notes.append(f"'{name}' moves {jump:.0f} pixels in one frame, which looks like jumps. Add samples 6 for motion blur")
    return dict(
        duration=round(end, 3),
        layers=kinds,
        performers=people,
        contacts=hits,
        cues=marks,
        notes=notes,
        units="Speeds are body heights a second for figures, and total bone lengths a second for rigs",
        method=f"measured {rate} times a second",
        limits="Typical speeds are rough values for adults. A slow or impossible movement can be intended",
    )


def slow_strikes(name, row, tracks, times, rate, tall):
    """Punches and kicks that are slower than people make them."""
    out = []
    library = {**figure.POSES, **row.get("poses", {})}
    rows = row.get("motion", [])
    for (s, *_), (e, pose, *_) in zip(rows, rows[1:]):
        title = pose if isinstance(pose, str) else pose.get("pose", "")
        if title not in ("punch", "kick") or title not in library:
            continue
        tips = ("hand_l", "hand_r") if title == "punch" else ("foot_l", "foot_r")
        part = (times >= s) & (times <= e + 0.05)
        if part.sum() < 3:
            continue
        # Against the body, so that running towards somebody does not count as a quick hand
        best = max(float(np.hypot(*np.gradient(tracks[k] - tracks["hip"], 1 / rate, axis=0)[part].T).max()) / tall for k in tips)
        lo, hi = QUICK["hand" if title == "punch" else "foot"]
        if best < 0.75 * lo:
            better = (e - s) * best / lo
            out.append(f"The {title} of '{name}' that ends at {e:g} s peaks at {best:.1f} body heights a second. A quick one reaches {lo:g} to {hi:g}. Start it about {better:.2f} s before it lands, or give the pose the feel strike")
        elif best > 2.2 * hi:
            out.append(f"The {title} of '{name}' that ends at {e:g} s peaks at {best:.1f} body heights a second, faster than people can move. Add samples 6 for motion blur, or give it more time")
    return out


def limits(scene, row, times):
    """Share of the time in which each limited bone cannot turn further."""
    bones = {b["id"]: b for b in row["bones"] if "limits" in b}
    count = dict.fromkeys(bones, 0)
    parents = {b["id"]: b.get("parent") for b in row["bones"]}
    for t in times:
        made = skeleton(scene, row, float(t))
        for k, b in bones.items():
            turn = made[k][2] - (made[parents[k]][2] if parents[k] else 0)
            lo, hi = b["limits"]
            count[k] += turn <= lo + 0.05 or turn >= hi - 0.05
    return {k: round(v / max(1, len(times)), 3) for k, v in count.items()}


def align(doc, within=0.2):
    """Move hits, shakes, sparks and events to the exact contact. Returns what was moved."""
    first, done = {f"{place}.{i}": t for place, _, i, t in cues(doc)}, {}
    for _ in range(5):  # A recoil that begins earlier can change the contact a little
        hits = contacts(Scene(doc), min(60.0, length(doc)), 240)
        still = True
        for place, rows, i, t in cues(doc):
            name = f"{place}.{i}"
            near = min(hits, key=lambda h: abs(h["t"] - t), default=None)
            if near and 1e-3 < abs(near["t"] - t) and abs(near["t"] - first[name]) <= within:
                rows[i]["t"], still = near["t"], False
                done[name] = dict(cue=name, old=first[name], new=near["t"], contact=f"{near['by']} on {near['on']}")
        if still:
            break
    return list(done.values())
