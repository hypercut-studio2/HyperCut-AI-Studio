"""SYNC and CLIP nudge: cuts, titles and effects exactly on the beat, measured to a thousandth of a second.

A picture can only change with a frame. So everything here goes to the frame closest to the beat, and
the distance that is reported is the one a viewer gets: from the beat to the first new picture. When
a cut moves, one shot grows by a few pictures that nobody has seen before. They are looked at first,
so that no picture of another shot slips in."""

import bisect

from engine.model import attach, frames_in, seconds
from .parser import options
from .schema import EditError, closest

GRIDS = dict(beat="beats", half="half beats", bar="bars", hit="strong hits")
WITHIN = 0.12  # Nothing moves further than this, unless somebody asks for it
LOUD = 0.45  # Hits of at least this strength count as strong
SHORT = 0.2  # Seconds that a shot keeps at least
RETIMED = ("remap", "reverse", "freeze", "steps")
FORMS = "Use SYNC beats [CLIP], SYNC show [T T] [TO beat|half|bar|hit] [FROM CLIP], or SYNC fix [CLIP...] [WITHIN T] [TO beat|half|bar|hit] [FROM CLIP]"


# ---------------------------------------------------------------- the music


def usable(p, k):
    """Whether the hits of a clip can be heard where they are expected."""
    from engine.audio import audible

    c = p["clips"][k]
    return c["kind"] == "clip" and p["assets"][c["asset"]].get("audio") and audible(p, c) and (c.get("volume", 1) > 0.001 or "volume" in c["keys"]) and not any(c.get(x) for x in RETIMED)


def music(p, name=None):
    """The clip whose beat counts: the one that is named, or the longest sound on a sound row."""
    if name is not None:
        if name not in p["clips"]:
            raise KeyError(name)
        if not usable(p, name):
            raise EditError(f"'{name}' has no sound that plays at an even speed", "invalid", "Name a clip with music. Reversed clips and clips with a time curve have no steady beat")
        return name
    rows = [k for k in p["clips"] if usable(p, k)]
    if not rows:
        raise EditError("There is no sound to follow", "empty_timeline", "Put music on a sound row first, for example CLIP add song ON A1 AT 0 AS music")
    return max(rows, key=lambda k: (p["tracks"][p["clips"][k]["track"]]["type"] == "audio", p["clips"][k]["dur"]))


def mapped(c, rows):
    """Moments of a file as moments of the film, for the part of the clip that is seen."""
    rate = c["span"] / c["length"]
    return [c["at"] + (t - c["in"]) * rate - c["offset"] for t in rows]


def heard(p, root, name=None):
    """The beat of the film as it sounds: {clip, bpm, beat, steady, exact_ms, beats, bars, hits}.

    Music that was laid in several pieces on one row counts as one."""
    from perception import ear

    k = music(p, name)
    row = p["clips"][k]["track"]
    pieces = [k]
    if name is None and p["tracks"][row]["type"] == "audio":
        pieces = sorted((j for j, c in p["clips"].items() if c["track"] == row and usable(p, j)), key=lambda j: p["clips"][j]["at"])
    out, main = dict(clip=k, beats=[], bars=[], hits=[]), None
    for i, j in enumerate(pieces):
        c = p["clips"][j]
        stop = min([c["at"] + c["dur"], *(p["clips"][x]["at"] for x in pieces[i + 1 : i + 2])])
        data = ear.listen(root, p["assets"][c["asset"]])
        inside = lambda t, c=c, stop=stop: c["at"] - 1e-6 <= t < stop - 1e-6  # noqa: E731
        out["hits"] += [[round(t, 5), h[1], h[2]] for t, h in zip(mapped(c, [h[0] for h in data["hits"]]), data["hits"]) if inside(t)]
        pulse = data["pulse"]
        if pulse:
            out["beats"] += [round(t, 5) for t in mapped(c, pulse["beats"]) if inside(t)]
            out["bars"] += [round(t, 5) for t in mapped(c, pulse["bars"]) if inside(t)]
            if j == k or main is None:
                rate = c["span"] / c["length"]
                main = dict(bpm=round(pulse["bpm"] / rate, 3), beat=round(pulse["beat"] * rate, 6), steady=pulse["steady"], exact_ms=pulse["exact_ms"])
    return {**out, **(main or dict(bpm=None, beat=None, steady=None, exact_ms=None))}


def grid(sound, to):
    """The moments that something may be put on."""
    if to == "hit":
        rows = [h[0] for h in sound["hits"] if h[1] >= LOUD]
        if not rows:
            raise EditError(f"'{sound['clip']}' has no strong hits here", "not_found", "Choose another sound with FROM")
        return rows
    if len(sound["beats"]) < 2:
        raise EditError(f"'{sound['clip']}' has no clear beat", "not_found", "Use TO hit to follow single hits, or choose another sound with FROM")
    if to == "half":
        beats = sound["beats"]
        return sorted([*beats, *((a + b) / 2 for a, b in zip(beats, beats[1:]) if b - a < 1.5 * sound["beat"])])
    return sound["bars"] if to == "bar" else sound["beats"]


def nearest(rows, t):
    i = bisect.bisect_left(rows, t)
    return min(rows[max(0, i - 1) : i + 1], key=lambda x: abs(x - t))


def beats(p, root, name=None):
    """SYNC beats: write the exact beat into the project, so that beat:N means the right moment of the film."""
    sound = heard(p, root, name)
    rows = grid(sound, "beat")
    p["beats"] = rows
    p["pulse"] = dict(clip=sound["clip"], bpm=sound["bpm"], beat=sound["beat"], steady=sound["steady"], bars=sound["bars"], placed=placed(p, sound["clip"]))
    if name is not None:
        p["pulse"]["named"] = True
    return dict(clip=sound["clip"], bpm=sound["bpm"], beat_seconds=sound["beat"], steady=sound["steady"], exact_ms=sound["exact_ms"], beats=len(rows), first=rows[0], bars=sound["bars"][:4], hits=len(sound["hits"]))


def placed(p, k):
    row = p["clips"][k]["track"]
    return [[j, *(round(c[f], 6) for f in ("at", "in", "dur", "length", "span", "offset"))] for j, c in p["clips"].items() if c["track"] == row and c["kind"] == "clip"]


def moments(p, root, to):
    """The moments of the film that something can follow. The beat is found when nobody has asked for it yet."""
    if not p.get("pulse"):
        beats(p, root)
    if to == "beat":
        return p["beats"]
    if to == "bar":
        return p["pulse"]["bars"]
    return grid(heard(p, root, p["pulse"]["clip"] if p["pulse"].get("named") else None), to)


def aligned(rows, c):
    """Moments of the film inside a clip, in seconds after its visible beginning."""
    return [round(t - c["at"], 6) for t in rows if -1e-6 <= t - c["at"] < c["dur"] - 1e-6]


def follow(p, root):
    """The beat goes along when the music is moved or cut, and what is on the beat goes along with it.

    Called after every edit, so it is quick when nothing happened."""
    note = p.get("pulse")
    if not note:
        return
    k = note["clip"]
    if k not in p["clips"] or placed(p, k) != note.get("placed"):
        try:
            beats(p, root, k if note.get("named") else None)
        except (EditError, KeyError, OSError, ValueError):  # The music is gone, and its beat with it
            p.pop("pulse", None)
            p["beats"] = []
            return
    known = {}

    def hits(to, c, shift=0.0):
        if to not in known:
            known[to] = moments(p, root, to)
        return [round(t + shift, 6) for t in aligned(known[to], c)]

    from engine import timeplay

    for c in p["clips"].values():
        for i, r in enumerate(c.get("fx", ())):
            if "on" in r:
                new = hits(r["on"], c)
                if new and new != r.get("hits"):
                    c["fx"] = [*c["fx"][:i], {**r, "hits": new}, *c["fx"][i + 1 :]]
        for i, r in enumerate(c.get("plays", ())):
            if "on" in r:
                new = hits(r["on"], c, c["offset"])
                if new and new != r.get("hits"):
                    c["plays"] = [*c["plays"][:i], {**r, "hits": new}, *c["plays"][i + 1 :]]
                    timeplay.settle(c)


# ---------------------------------------------------------------- what a viewer sees change


def shown(p, t):
    """When a viewer sees something that begins at t: with the first picture that is not earlier."""
    return max(0, frames_in(t, p["fps"])) / p["fps"]


def picture(p, c):
    """Whether a clip fills the picture like a shot."""
    return c["kind"] in ("clip", "compound", "scene", "duel", "gauge", "lesson", "figure", "waveform", "lottie") and p["tracks"][c["track"]]["type"] not in ("audio", "text", "adjustment")


def edges(p, only=None):
    """[{clip, what, at, left}] of every moment at which an edit changes the picture, in order.

    Captions follow the voice and layers over everything follow the film, so they are left out."""
    eps, out = 0.5 / p["fps"], []
    for k, c in p["clips"].items():
        row = p["tracks"][c["track"]]
        if row["type"] == "audio" or row.get("hide") or (only is not None and k not in only):
            continue
        if c["kind"] != "adjust" and "words" not in c and c["track"] != "Captions" and c["at"] > eps:
            before = [(j, v) for j, v in p["clips"].items() if j != k and v["track"] == c["track"] and v["at"] < c["at"] - eps and v["at"] + v["dur"] > c["at"] - eps]
            left = max(before, key=lambda r: r[1]["at"], default=(None, None))
            over = left[1]["at"] + left[1]["dur"] - c["at"] if left[0] else 0
            what = "cut" if picture(p, c) else "title" if c["kind"] in ("text", "neon") else "layer"
            out.append(dict(clip=k, what="soft cut" if over > eps else what, at=c["at"] + (over / 2 if over > eps else 0), left=left[0] if left[0] and over <= eps else None))
        for i, r in enumerate(c.get("fx", [])):
            for j, t in enumerate([] if "on" in r else r.get("hits", [])):  # What follows the beat needs no check
                if -eps < t < c["dur"]:
                    out.append(dict(clip=k, what=f"effect {r['name']}", at=c["at"] + t, left=None, fx=(i, "hits", j)))
            if "from" in r and 0 < r["from"] < c["dur"]:
                out.append(dict(clip=k, what=f"effect {r['name']}", at=c["at"] + r["from"], left=None, fx=(i, "from", None)))
        for i, r in enumerate(c.get("plays", [])):
            t = r.get("at", 0) - c["offset"]
            if eps < t < c["dur"]:
                out.append(dict(clip=k, what=f"time {r['name']}", at=c["at"] + t, left=None, play=i))
    return sorted(out, key=lambda e: e["at"])


def exact(e):
    """Effects are calculated for every picture from their exact time, so they need no whole frame."""
    return "fx" in e or "play" in e


def table(p, sound, to="beat", a=0.0, b=1e9, only=None):
    """Every edge with its distance to the beat in milliseconds. Minus means before the beat."""
    rows, out = grid(sound, to), []
    for e in edges(p, only):
        if not a - 1e-6 <= e["at"] <= b + 1e-6:
            continue
        seen = e["at"] if exact(e) else shown(p, e["at"])
        near = nearest(rows, seen)
        out.append(dict(e, shown=seen, beat=near, off_ms=round(1000 * (seen - near), 1)))
    return out


def summary(p, rows):
    half = 500 / p["fps"]
    off = sorted(abs(r["off_ms"]) for r in rows)
    out = dict(edges=len(rows), on_the_beat=sum(x <= half + 0.6 for x in off), frame_ms=round(2 * half, 1), best_possible_ms=round(half, 1))
    if off:
        worst = max(rows, key=lambda r: abs(r["off_ms"]))
        out.update(median_ms=off[len(off) // 2], largest_ms=off[-1], largest_at=worst["clip"])
    return out


def public(r):
    return {**{f: r[f] for f in ("clip", "what")}, **{f: round(r[f], 4) for f in ("at", "shown", "beat")}, "off_ms": r["off_ms"], **({"reason": r["reason"]} if r.get("reason") else {})}


# ---------------------------------------------------------------- moving one edge


def clean(p, root, c, u, v):
    """Whether the pictures of a file between two moments belong to one shot. True when nobody can tell."""
    from perception.index import closer

    info = p["assets"].get(c.get("asset"), {})
    if c["kind"] != "clip" or info.get("still") or not info.get("width"):
        return True
    f = 1 / (info.get("fps") or 30)
    try:
        seen = closer(root / info["path"], max(0.0, u - 1.5 * f), min(info["duration"], v + 1.5 * f))
    except Exception:  # A file that cannot be read shows its fault somewhere else
        return True
    return not seen["cuts"] and not seen["odd"]


def grow(p, root, k, side, d, sure=False):
    """Give a clip d seconds more at its beginning (side 0) or end (side 1). Returns whether it worked.

    The footage beside the used part is taken first. Without clean footage there, the shot starts a
    little earlier or later in its file instead, as long as no separate sound is linked to it."""
    from .arrange import spare
    from .edit import extend, trim

    c = p["clips"][k]
    if c.get("plays"):
        return stretched(p, root, k, side, d, sure)
    head, tail = spare(p, c)
    a, b = c["at"], c["at"] + c["dur"]
    rate = c["length"] / c["span"]
    first, last = c["in"] + c["offset"] * rate, c["in"] + (c["offset"] + c["dur"]) * rate  # The used part of the file
    footage = c["kind"] == "clip" and not p["assets"][c["asset"]]["still"] and not any(x in c for x in RETIMED)
    room = (head, tail)[side]
    piece = (first - d * rate, first) if side == 0 else (last, last + d * rate)
    if room >= d - 1e-6 and (sure or not footage or clean(p, root, c, *piece)):
        u, v = (a - d, b) if side == 0 else (a, b + d)
        extend(p, c, u, v)
        trim(c, u, v)
        return True
    other = (tail, head)[side]
    piece = (last, last + d * rate) if side == 0 else (first - d * rate, first)
    if footage and not c.get("link") and other >= d - 1e-6 and (sure or clean(p, root, c, *piece)):
        u, v = (a, b + d) if side == 0 else (a - d, b)
        extend(p, c, u, v)
        trim(c, u, v)
        c["at"] = a - d if side == 0 else a  # Longer at the other end, and moved back into its place
        return True
    return False


def stretched(p, root, k, side, d, sure):
    """grow() for a shot that runs back and forward or goes with the beat. What it does with time stays at
    the same moments of the film."""
    from engine import timeplay

    c = p["clips"][k]
    old, rows = dict(c), c["plays"]
    begin_, long = c["offset"], c["dur"]
    del c["plays"], c["remap"]
    if not grow(p, root, k, side, d, sure):
        c.clear()
        c.update(old)
        return False
    shift, out = old["at"] - begin_ - c["at"] + c["offset"], []
    for r in rows:
        whole = abs(r["at"] - begin_) < 1e-4 and abs(r["long"] - long) < 1e-3  # Over the whole shot, and so it stays
        r = {**r, "at": round(r["at"] + shift, 6), **({"hits": [round(t + shift, 6) for t in r["hits"]]} if "hits" in r else {}), **({"beat": round(r["beat"] + shift, 6)} if "beat" in r else {})}
        out.append({**r, "at": round(c["offset"], 6), "long": round(c["dur"], 6)} if whole else r)
    c["plays"] = out
    try:
        timeplay.settle(c)
    except ValueError:
        c.clear()
        c.update(old)
        return False
    return True


def shorten(p, k, side, d):
    from .edit import trim

    c = p["clips"][k]
    trim(c, c["at"] + (d if side == 0 else 0), c["at"] + c["dur"] - (d if side else 0))


def begin(p, k, t):
    """A title or a drawing begins at another time and ends when it did. Its entrance goes along."""
    from .edit import trim

    c = p["clips"][k]
    d, whole = t - c["at"], c["offset"] < 1e-6 and abs(c["span"] - c["dur"]) < 1e-6
    if whole and c["kind"] not in ("clip", "compound") and not any(x in c for x in RETIMED):
        c.update(at=t, dur=c["dur"] - d, span=c["span"] - d, length=c["length"] - d)
    elif d > 0:
        trim(c, t, c["at"] + c["dur"])
    else:
        return False
    return True


def later(p, k, t):
    """A title that comes a moment later also stays a moment longer, so that it can be read. Not when it
    ends together with a shot, or when something follows. Then it only begins later."""
    c = p["clips"][k]
    d, end, near = t - c["at"], c["at"] + c["dur"], 3.5 / p["fps"]
    if d <= 0 or c["kind"] not in ("text", "neon", "shape"):
        return False
    for j, v in p["clips"].items():
        if j != k and v["track"] == c["track"] and end - 1e-6 <= v["at"] < end + d - 1e-6:
            return False
        if picture(p, v) and min(abs(v["at"] - end), abs(v["at"] + v["dur"] - end)) < near:
            return False
    if end + d > max((v["at"] + v["dur"] for v in p["clips"].values() if picture(p, v)), default=0) + 1e-6:
        return False
    c["at"] = t
    return True


def roll(p, root, left, right, t, sure=False):
    """Move the cut between two shots. One gets longer, the other shorter, and nothing else moves."""
    d = t - p["clips"][right]["at"]
    if abs(d) < 1e-9:
        return True
    gives, side = (right, 0) if d > 0 else (left, 1)
    takes, other = (left, 1) if d > 0 else (right, 0)
    for k in (left, right):
        if p["tracks"][p["clips"][k]["track"]].get("lock"):
            raise EditError(f"Track {p['clips'][k]['track']} is locked", "invalid", "Unlock it first")
    if p["clips"][gives]["dur"] - abs(d) < min(SHORT, 3 / p["fps"]):
        return False
    if picture(p, p["clips"][takes]) or takes == left:
        if not grow(p, root, takes, other, abs(d), sure):
            return False
    elif not begin(p, takes, t):
        return False
    shorten(p, gives, side, abs(d))
    return True


# ---------------------------------------------------------------- SYNC fix


def fix(p, root, sound, to="beat", within=None, only=None, sure=None):
    """Put edges on the frame closest to the beat. Returns (moved rows, rows that stay with a reason).

    sure(clip) tells that the pictures beside the used part are known already."""
    rows = grid(sound, to)
    step = sound["beat"] or 0.5
    reach = within if within is not None else min(WITHIN, 0.24 * step * dict(half=0.5).get(to, 1))
    fps, moved, stay, taken, cuts = p["fps"], [], [], {}, []
    found = [dict(e, shown=e["at"] if exact(e) else shown(p, e["at"])) for e in edges(p, only)]
    for e in sorted(found, key=lambda e: abs(nearest(rows, e["shown"]) - e["shown"])):  # Who is closest gets the beat
        goal = nearest(rows, e["shown"])
        e["beat"] = goal
        place = goal if exact(e) else round(goal * fps) / fps
        e["goal"], e["was_ms"] = place, round(1000 * (e["shown"] - goal), 1)
        row = p["tracks"][p["clips"][e["clip"]]["track"]]
        lane = p["clips"][e["clip"]]["track"]
        if abs(place - goal) >= abs(e["shown"] - goal) - 1e-4 and abs(e["at"] - place) < 0.5 / fps:
            e["reason"] = None  # It cannot be closer
        elif abs(e["shown"] - goal) > reach + 1e-6:
            e["reason"] = f"{abs(e['was_ms']):.0f} ms away from the next {to}, further than allowed"
        elif row.get("lock"):
            e["reason"] = f"Row {lane} is locked"
        elif e["what"] == "soft cut":
            e["reason"] = "Two shots run into each other here"
        elif not exact(e) and taken.get((lane, place), e["clip"]) != e["clip"]:
            e["reason"] = "Another cut has this beat already"
        else:
            e["reason"] = ""
        if not exact(e) and e["reason"] in (None, ""):
            taken[lane, place] = e["clip"]
    for e in sorted(found, key=lambda e: (e["what"] != "cut", e["at"])):
        if e["reason"] is None:
            continue
        if e["reason"]:
            stay.append(e)
            continue
        k, c, old = e["clip"], p["clips"][e["clip"]], e["at"]
        attach_ends(c)
        if "fx" in e:
            i, field, j = e["fx"]
            r = c["fx"][i] = dict(c["fx"][i])
            new = round(e["goal"] - c["at"], 6)
            if field == "hits":
                r["hits"] = [new if n == j else t for n, t in enumerate(r["hits"])]
            else:
                if "to" in r:
                    r["to"] = round(r["to"] + new - r["from"], 6)
                r["from"] = new
            done = True
        elif "play" in e:
            from engine import timeplay

            r = c["plays"][e["play"]] = dict(c["plays"][e["play"]])
            r["at"] = round(r["at"] + e["goal"] - old, 6)
            timeplay.settle(c)
            done = True
        elif e["left"]:
            done = roll(p, root, e["left"], k, e["goal"], bool(sure and sure(k)))
        elif c["at"] + c["dur"] - e["goal"] < SHORT:
            done = False
        elif c["kind"] in ("clip", "compound"):
            d = e["goal"] - c["at"]
            done = shorten(p, k, 0, d) is None if d > 0 else grow(p, root, k, 0, -d)
        else:
            done = later(p, k, e["goal"]) or begin(p, k, e["goal"])
        if not done:
            stay.append(dict(e, reason="There is no footage left beside this shot"))
            continue
        if e["what"] == "cut":
            cuts.append((old, e["goal"], e["left"]))
        moved.append(dict(e, at=e["goal"], shown=e["goal"], off_ms=round(1000 * (e["goal"] - e["beat"]), 1)))
    changed = {x for e in moved for x in (e["clip"], e["left"]) if x}
    changed |= along(p, root, cuts, only)
    return moved, stay, sorted(changed)


def attach_ends(c):
    if any(k in c for k in ("intro", "outro", "fadein", "fadeout")):
        attach(c)


def along(p, root, cuts, only=None):
    """What ended with a shot still ends with it: titles, and the cut-out that belongs to a photo."""
    out, reach = set(), 3.5 / p["fps"]
    for k, c in p["clips"].items():
        mine = [left for _, _, left in cuts if left and c.get("link") and p["clips"][left].get("link") == c["link"] and left != k]
        words = c["kind"] in ("text", "neon", "shape") and "words" not in c and (only is None or k in only)
        if p["tracks"][c["track"]].get("lock") or p["tracks"][c["track"]]["type"] == "audio" or not (words or mine):
            continue
        end = c["at"] + c["dur"]
        for old, new, left in cuts:
            if not (words or left in mine) or abs(end - old) >= reach or abs(new - end) < 1e-6 or new - c["at"] < SHORT:
                continue
            others = [v["at"] for j, v in p["clips"].items() if j != k and v["track"] == c["track"] and v["at"] >= end - 1e-6]
            if new > min(others, default=1e9) + 1e-6:
                continue
            d = new - end
            if not words:
                done = shorten(p, k, 1, -d) is None if d < 0 else grow(p, root, k, 1, d, True)
            elif c["offset"] < 1e-6 and abs(c["span"] - c["dur"]) < 1e-6:
                c.update(dur=c["dur"] + d, span=c["span"] + d, length=c["length"] + d)
                done = True
            else:
                done = d < 0
                c["dur"] += min(0.0, d)
            out |= {k} if done else set()
            break
    return out


# ---------------------------------------------------------------- the commands


def words_of(p, a):
    """(clips, times, settings) of SYNC show and SYNC fix."""
    names, rest = [], [str(x) for x in a]
    while rest and rest[0].lower() not in ("within", "to", "from"):
        names.append(rest.pop(0))
    d = options(rest)
    odd = set(d) - {"within", "to", "from"}
    if odd:
        raise EditError(f"SYNC has no setting '{odd.pop()}'", "syntax", FORMS)
    to = d.get("to", "beat").lower().rstrip("s")
    if to not in GRIDS:
        raise EditError(f"'{to}' is nothing to go to", "syntax", "TO is " + ", ".join(GRIDS), closest(to, GRIDS))
    clips = [x for x in names if x in p["clips"]]
    times = [seconds(x, p) for x in names if x not in clips]
    if len(times) not in (0, 2):
        raise EditError("Name clips, or two times", "syntax", FORMS)
    within = seconds(d["within"], p) if "within" in d else None
    if within is not None and not 0 < within <= 2:
        raise EditError("WITHIN is more than 0 and up to 2 seconds", "out_of_range")
    return clips, times, to, within, d.get("from")


def command(p, a, root):
    """(answer, IDs of what was changed)"""
    sub, rest = (str(a[0]).lower() if a else "show"), list(a[1:])
    if sub == "beats" and len(rest) < 2:
        old = p.get("beats"), p.get("pulse")
        answer = beats(p, root, *rest)
        return answer, ["beats"] if (p["beats"], p["pulse"]) != old else []
    if sub not in ("show", "fix"):
        raise EditError(f"SYNC has no form '{sub}'", "syntax", FORMS, closest(sub, ("beats", "show", "fix")))
    clips, times, to, within, source = words_of(p, rest)
    sound = heard(p, root, source)
    span = times or [0.0, 1e9]
    about = dict(music=sound["clip"], bpm=sound["bpm"], steady=sound["steady"], exact_ms=sound["exact_ms"], to=GRIDS[to], fps=p["fps"])
    before = table(p, sound, to, *span, clips or None)
    if sub == "show":
        return dict(about, **summary(p, before), rows=[public(r) for r in before[:400]], hint=hint(p)), []
    only = {r["clip"] for r in before} if times else set(clips) if clips else None
    moved, stay, changed = fix(p, root, sound, to, within, only)
    after = table(p, sound, to, *span, clips or None)
    return dict(about, moved=[dict(public(r), was_ms=r["was_ms"]) for r in moved], stay=[public(dict(r, off_ms=r["was_ms"])) for r in stay], before=summary(p, before), after=summary(p, after), hint=hint(p)), changed


def hint(p):
    if p["fps"] >= 50:
        return None
    return f"A picture lasts {1000 / p['fps']:.0f} ms, so a cut can be {500 / p['fps']:.0f} ms off at best. PROJECT rate 60fps brings that to 8 ms"


def step(value, p):
    """A small distance with its sign: 10ms, -10ms, 1f, -2f, 0.05"""
    s = str(value)
    sign = -1 if s.startswith("-") else 1
    return sign * seconds(s.lstrip("+-"), p)


def nudge(p, k, a, root, notes):
    """CLIP nudge ID start|end|both|content BY T. The neighbour goes along, so that no hole appears."""
    form = "Use CLIP nudge ID start|end|both|content BY 10ms. A minus moves to the left, and 1f is one picture"
    a = [str(x) for x in a]
    if len(a) == 3 and a[1].lower() == "by":
        del a[1]
    if len(a) != 2 or a[0].lower() not in ("start", "end", "both", "content"):
        raise EditError("CLIP nudge needs a side and a distance", "syntax", form)
    side, d = a[0].lower(), step(a[1], p)
    c, eps = p["clips"][k], 0.5 / p["fps"]
    if not 0 < abs(d) <= 5:
        raise EditError("CLIP nudge is for small steps of up to 5 seconds", "out_of_range", form)
    a0, b0, out = c["at"], c["at"] + c["dur"], [k]
    attach_ends(c)
    if side == "content":
        c["in"] += d * c["length"] / c["span"]
        return out
    if side == "both":
        if a0 + d < -1e-9:
            raise EditError(f"'{k}' begins at {a0:.3f} s, so it cannot move that far", "out_of_range")
        c["at"] = max(0.0, a0 + d)
        return out
    row = [(j, v) for j, v in p["clips"].items() if j != k and v["track"] == c["track"]]
    other = next((j for j, v in row if abs((v["at"] + v["dur"] if side == "start" else v["at"]) - (a0 if side == "start" else b0)) < eps), None)
    t = (a0 if side == "start" else b0) + d
    if t < -1e-9:
        raise EditError("Nothing can begin before the film", "out_of_range")
    if other:
        left, right = (other, k) if side == "start" else (k, other)
        if abs(p["clips"][left]["at"] + p["clips"][left]["dur"] - p["clips"][right]["at"]) > 1e-9:  # Close a hole of less than a frame first
            p["clips"][left]["dur"] = min(p["clips"][right]["at"] - p["clips"][left]["at"], p["clips"][left]["span"] - p["clips"][left]["offset"])
        done, out = roll(p, root, left, right, t, True), [left, right]
    elif c["dur"] + (-d if side == "start" else d) < min(SHORT, 3 / p["fps"]):
        done = False
    elif (d > 0) == (side == "start"):
        done = begin(p, k, t) if side == "start" and not picture(p, c) and p["tracks"][c["track"]]["type"] != "audio" else shorten(p, k, side == "end", abs(d)) is None
    else:
        done = begin(p, k, t) if side == "start" and not picture(p, c) and p["tracks"][c["track"]]["type"] != "audio" else grow(p, root, k, int(side == "end"), abs(d), True)
    if not done:
        raise EditError(f"There is not enough footage beside this edge for {abs(d) * 1000:.0f} ms", "invalid", "CLIP nudge ID content moves what is shown inside the clip, and a smaller step may fit")
    if p["tracks"][c["track"]]["type"] != "audio" and abs(shown(p, t) - t) > 1e-4:
        notes.append(dict(code="between_frames", clip=k, message=f"A picture lasts {1000 / p['fps']:.1f} ms, so this edge at {t:.3f} s is seen at {shown(p, t):.3f} s. Sound is exact" + (". PROJECT rate 60fps makes the steps finer" if p["fps"] < 50 else "")))
    return out
