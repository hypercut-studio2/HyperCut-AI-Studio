"""Room on the timeline: ripple, insert, and transitions between neighbouring shots.

Every operation says how far each moment of the old timeline moves. Whatever lies over
footage goes along when its beginning and its end moved by the same amount. So a title stays
with its shot, and music under the whole film stays where it is."""

from engine.model import attach, seconds
from .effects import WHOLE
from .parser import options
from .schema import EditError, closest

# What a viewer sees. The names are the entrances of engine/render.py plus dissolve.
TRANSITIONS = {
    "dissolve": "The next shot appears through the last one",
    "fade": "Appears out of what lies behind it",
    "black": "Goes to black and comes back",
    "white": "Goes to white and comes back",
    "flash": "Another name for white. Keep it short for a hit or a camera click",
    "burn": "Burns orange like the end of a film roll",
    "leak": "Warm light washes over the cut",
    "push": "The next shot pushes the last one out",
    "slide": "The next shot slides over the last one",
    "whip": "A fast sideways swing with blur",
    "wipe": "A straight edge reveals the next shot",
    "luma": "Bright parts appear first",
    "zoom": "The next shot grows out of the middle",
    "zoom-out": "The next shot settles back from close up",
    "pop": "Springs up to its size",
    "bounce": "Lands and bounces",
    "spin": "Turns once around itself",
    "flip": "Turns over like a card",
    "swing": "Another name for pendulum",
    "pendulum": "Swings back and forth until it rests",
    "shake": "Arrives with a jolt",
    "glitch": "Digital errors tear the picture",
    "distort": "Lines and colours come apart",
    "zoom-blur": "Smooth: rushes into the middle with zoom blur and lands on the next shot",
    "whip-left": "Smooth: both shots fly to the left with motion blur",
    "whip-right": "Smooth: both shots fly to the right with motion blur",
    "whip-up": "Smooth: both shots fly up with motion blur",
    "whip-down": "Smooth: both shots fly down with motion blur",
    "spin-blur": "Smooth: a quick turn with blur that lands straight",
    "blur": "Smooth: blurs out and the next shot blurs in",
    "flash-zoom": "Smooth: pushes in to a white glow and opens on the next shot",
    "impact": "Smooth: punches in with zoom blur and a little white, the next shot lands with a shake",
    "rgb-split": "Smooth: the colours pull apart and join on the next shot",
    "stretch": "Smooth: stretches sideways with blur and snaps back on the next shot",
    "dive": "Smooth: rushes into the eyes of the last shot, burns out to white and opens on the next one",
}
SAME = {"flash": "white", "swing": "pendulum"}
DIPS = {"black", "white", "flash", "burn", "leak"}  # Each shot gets one half, so they never overlap
BOTH = {"push", "whip", "zoom-blur", "whip-left", "whip-right", "whip-up", "whip-down", "spin-blur", "blur", "flash-zoom", "impact", "rgb-split", "stretch", "dive"}  # The outgoing shot moves as well

from engine import transitions_new  # noqa: E402
TRANSITIONS.update(transitions_new.ABOUT)
BOTH |= transitions_new.BOTH


def near(p):
    return 0.5 / p["fps"]


def shifted(moves, t):
    """How far a moment moved. None when it was cut out, 0 when nothing happened there."""
    return next((d for a, b, d in moves if a <= t < b), 0.0)


def family(p, k):
    """A clip and everything linked to it."""
    link = p["clips"][k].get("link")
    return [k] + [j for j, v in p["clips"].items() if link and j != k and v.get("link") == link]


def carry(p, moves, tracks, everything, still, notes):
    """Move the rest of the timeline. still names clips that are placed already."""
    e, done, out = near(p), set(still), []

    def go(k, d):
        c = p["clips"][k]
        if p["tracks"][c["track"]].get("lock"):
            raise EditError(f"Track {c['track']} is locked, and '{k}' has to move", "invalid", "Unlock it first")
        c["at"] = max(0.0, c["at"] + d)
        out.append(k)

    def fixed(k, c):
        return k in done or (k == WHOLE and c.get("follow"))

    for k, c in list(p["clips"].items()):
        if c["track"] not in tracks or fixed(k, c):
            continue
        d = shifted(moves, c["at"] + e)
        for j in family(p, k) if d else [k]:
            if j not in done:
                done.add(j)
                if d:
                    go(j, d)
    if not everything:
        return out
    for k, c in p["clips"].items():
        if fixed(k, c) or p["tracks"][c["track"]].get("lock"):
            continue
        a, b = shifted(moves, c["at"] + e), shifted(moves, c["at"] + c["dur"] - e)
        if a is None:
            notes.append(dict(code="left_behind", clip=k, message=f"The footage under the beginning of '{k}' was removed. It stayed at {c['at']:.2f} s"))
        elif a and a == b:
            go(k, a)
    for name, t in p["markers"].items():
        d = shifted(moves, t)
        if d is None:  # Its moment is gone, so it goes to the new cut
            t = max(a for a, b, x in moves if x is None and a <= t < b)
            d = shifted(moves, t - 1e-6) or 0.0
        p["markers"][name] = t + d
    return out


def cut_near(p, k, track, t):
    """The cut on a track that is closest to t. Between shots that do not touch, t itself."""
    rows = sorted((c["at"], c["at"] + c["dur"]) for j, c in p["clips"].items() if c["track"] == track and j != k)
    for a, b in rows:
        if a < t < b:
            return a if t - a < b - t else b
    return min(t, max((b for _, b in rows), default=0.0))


def mode(value, allowed=("on", "all")):
    value = value.lower()
    if value not in allowed:
        raise EditError(f"Use {' or '.join(allowed)}, not '{value}'", "syntax", "on moves this track. all also moves titles, sounds and markers")
    return value == "all"


def arrange(p, sub, k, a, edit, notes):
    """The forms of CLIP that move other clips as well. None means that it is another form."""
    c, words = p["clips"][k], [str(x).lower() for x in a]
    start, end = c["at"], c["at"] + c["dur"]
    group = family(p, k)
    tracks = {p["clips"][j]["track"] for j in group}
    inf = float("inf")

    if sub == "trim" and len(a) == 4 and words[2] == "ripple":
        everything = mode(a[3])
        u, v = seconds(a[0], p), seconds(a[1], p)
        edit(["clip", "trim", k, str(u), str(v)])
        for j in group:  # The clip keeps its place. What follows closes up or makes room
            p["clips"][j]["at"] += start - u
        moves = [(start, u, None), (max(start, u), min(end, v), start - u), (v, end, None), (end, inf, (v - u) - (end - start))]
        return group + carry(p, moves, tracks, everything, group, notes)
    if sub == "ripple" and words == ["all"]:
        edit(["clip", "delete", k])
        return group + carry(p, [(start, end, None), (end, inf, start - end)], tracks, True, (), notes)
    if "insert" not in words or sub not in ("move", "duplicate", "loop", "boomerang"):
        return None
    d = options(list(a))
    everything = mode(d.pop("insert"))
    track = d.get("on", c["track"])
    if track not in p["tracks"]:
        raise KeyError(track)
    if sub != "move":
        t = cut_near(p, None, track, seconds(d.pop("at"), p) if "at" in d else end)
        rest = [x for pair in d.items() for x in pair]
        new = edit(["clip", sub, k, "at", str(t), *rest])[-1]
        return [k, new, *carry(p, [(t, inf, c["dur"])], {track}, everything, [new], notes)]
    if set(d) - {"at", "on"}:
        raise EditError("INSERT goes with AT and ON only", "syntax")
    t, size = seconds(d["at"], p), end - start
    if track != c["track"]:
        t = cut_near(p, k, track, t)
        edit(["clip", "move", k, "at", str(t), "on", track])
        return group + carry(p, [(t, inf, size)], {track}, everything, group, notes)
    t = start if start < t < end else cut_near(p, k, track, t)
    if t >= end:  # Later: the shots in between move up
        moves, d = [(end, t, -size)], t - size - start
    else:
        moves, d = [(t, start, size)], t - start
    edit(["clip", "move", k, "at", str(start + d)])
    moves.append((start, end, d))
    return group + carry(p, moves, tracks, everything, group, notes)


def retimed(p, k, a, edit, notes):
    """SPEED set ID RATE ... RIPPLE on|all: what follows closes up or makes room."""
    i = [str(x).lower() for x in a].index("ripple")
    everything, c = mode(a[i + 1] if len(a) > i + 1 else ""), p["clips"][k]
    end, size = c["at"] + c["dur"], c["dur"]
    edit(["speed", "set", k, *a[:i], *a[i + 2 :]])
    return [k, *carry(p, [(end, float("inf"), c["dur"] - size)], {c["track"]}, everything, [k], notes)]


def make_room(p, k, everything, notes):
    """A clip that was just added goes to the nearest cut and pushes the rest along."""
    c = p["clips"][k]
    c["at"] = t = cut_near(p, k, c["track"], c["at"])
    return carry(p, [(t, float("inf"), c["dur"])], {c["track"]}, everything, [k], notes)


def spare(p, c):
    """Seconds that a clip could begin earlier and end later."""
    head, tail = c["offset"], c["span"] - c["offset"] - c["dur"]
    if any(x in c for x in ("remap", "freeze", "sequence", "reverse")):
        return head, tail
    if c["kind"] != "clip" or p["assets"][c["asset"]]["still"]:
        return c["at"], 1e9
    rate = c["length"] / c["span"]
    return head + c["in"] / rate, tail + max(0.0, p["assets"][c["asset"]]["duration"] - c["in"] - c["length"]) / rate


def between(p, a, editable, notes):
    """TRANSITION between LEFT RIGHT NAME T [EASE], or TRANSITION between LEFT RIGHT off"""
    from engine.model import ease
    from .edit import extend, trim

    off = len(a) == 3 and a[2].lower() == "off"
    if not off and len(a) not in (4, 5):
        raise EditError("Use TRANSITION between LEFT RIGHT NAME T [EASE], or off", "syntax")
    left, right, name, d = a[0], a[1], a[2].lower(), 0.0 if off else seconds(a[3], p)
    curve = a[4] if len(a) == 5 else "ease-in-out"
    ease(0.3, curve)
    if not off and name not in TRANSITIONS:
        raise EditError(f"No transition is called '{name}'", "not_found", "TRANSITION list shows them", closest(name, TRANSITIONS))
    l, r = editable(p, left), editable(p, right)
    if l["at"] > r["at"]:
        left, right, l, r = right, left, r, l
    fps, cut = p["fps"], l["at"] + l["dur"]
    if l["track"] != r["track"]:
        raise EditError(f"'{left}' and '{right}' are on different tracks", "invalid", "Use TRANSITION ID in on the upper one")
    if r["at"] - cut > near(p):
        raise EditError(f"There is a gap of {r['at'] - cut:.2f} s between '{left}' and '{right}'", "invalid", f"Close it first: CLIP move {right} AT {cut:g}")
    if not off and not 0 < d <= min(l["dur"], r["dur"]):
        raise EditError("The transition is longer than one of the shots", "out_of_range")
    attach(l)
    attach(r)
    show, meet = "fade" if name == "dissolve" else name, 0.0 if off or name in DIPS else d
    have = max(0.0, cut - r["at"])
    want = round((meet - have) * fps)  # Whole frames, one half on each side of the cut
    if want < 0:  # They overlap more than they should
        give_l = -(-want // 2)
        give_r, total = want - give_l, meet
    else:
        most_l, most_r = int(spare(p, l)[1] * fps + 1e-6), int(min(r["at"], spare(p, r)[0]) * fps + 1e-6)
        give_l = min(want // 2, most_l)
        give_r = min(want - give_l, most_r)
        give_l = min(want - give_r, most_l)
        total = have + (give_l + give_r) / fps
        if meet and total * fps < 1.999:
            raise EditError(
                f"Neither '{left}' nor '{right}' has spare footage for a {name}", "invalid",
                f"Shorten one first, for example CLIP trim {left} {l['at']:g} {cut - min(d, l['dur'] / 2):g} RIPPLE all, or use black, which needs none",
            )  # fmt: skip
        if total < d - near(p):
            notes.append(dict(code="short_transition", clip=right, message=f"There is spare footage for {total:.2f} s only, so the {name} is that long"))
    for c, u, v in ((l, l["at"], cut + give_l / fps), (r, r["at"] - give_r / fps, r["at"] + r["dur"])):
        extend(p, c, u, v)
        trim(c, u, v)
    for c, fields in ((l, ("outro", "fadeout")), (r, ("intro", "fadein"))):
        for field in fields:
            c.pop(field, None)
    if off:
        return [left, right]
    long = total or d / 2
    r["intro"] = [show, long, curve]
    if name in BOTH or name in DIPS:
        l["outro"] = [show, long, curve]
    for c, field in ((l, "fadeout"), (r, "fadein")):
        if "asset" in c and p["assets"][c["asset"]].get("audio"):
            c[field] = long
    # The later clip of a track lies on top, and the incoming shot has to
    clips = p["clips"]
    order = [k for k in clips if k != right]
    if list(clips).index(right) < list(clips).index(left):
        order.insert(order.index(left) + 1, right)
        rows = {k: clips[k] for k in order}
        clips.clear()
        clips.update(rows)
    return [left, right]


def listing(p, root, words):
    """TRANSITION list [CLIP] [--thumbs]. Pictures show the middle on the real shots."""
    out = [dict(name=k, about=v, **({"same_as": SAME[k]} if k in SAME else {})) for k, v in TRANSITIONS.items()]
    if "--thumbs" not in words:
        return dict(transitions=out)
    import base64
    import cv2 as cv
    from engine.draft import possible, shrink
    from engine.render import Renderer

    names = [w for w in words if not w.startswith("--")]
    seen = sorted((k for k, c in p["clips"].items() if p["tracks"][c["track"]]["type"] != "audio" and k != WHOLE), key=lambda k: p["clips"][k]["at"])
    if not seen:
        raise EditError("Add a clip first", "empty_timeline")
    right = names[0] if names else seen[-1]
    r = p["clips"][right]
    before = [k for k in seen if k != right and p["clips"][k]["track"] == r["track"] and p["clips"][k]["at"] < r["at"] + near(p)]
    size = 200 / max(p["width"], p["height"])
    q = shrink(p, size) if size < 1 and possible(p) else p

    def held(k, place):
        """One second of a clip around a moment that shows it well."""
        c = dict(q["clips"][k])
        long = c["dur"]
        c.update(at=0, dur=min(1.0, long), offset=c["offset"] + (long - min(1.0, long)) * place, ends="visible", track=c["track"])
        for field in ("intro", "outro", "fx"):
            c.pop(field, None)
        return c

    clips = {k: held(k, place) for k, place in [*((k, 1.0) for k in before[-1:]), (right, 0.3)]}
    long, readers = min(c["dur"] for c in clips.values()), {}
    rows = {**q, "tracks": {t: {**v, "hide": False} for t, v in q["tracks"].items()}, "fps": p["fps"]}
    try:
        for row in out:
            show = "fade" if row["name"] == "dissolve" else row["name"]
            now = {k: dict(c) for k, c in clips.items()}
            now[right]["intro"] = [show, long, "linear"]
            if show in BOTH and before:
                now[before[-1]]["outro"] = [show, long, "linear"]
            view = Renderer({**rows, "clips": now}, root)
            view.readers = readers
            a = view.frame(long * (0.62 if row["name"] in ("luma", "pop", "bounce") else 0.45))
            if max(a.shape[:2]) > 202:
                a = cv.resize(a, None, fx=size, fy=size, interpolation=cv.INTER_AREA)
            _, data = cv.imencode(".jpg", cv.cvtColor(a[:, :, :3], cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 80])
            row["picture"] = "data:image/jpeg;base64," + base64.b64encode(data).decode()
    finally:
        for x in readers.values():
            x.file.close()
    return dict(clip=right, after=before[-1] if before else None, transitions=out)
