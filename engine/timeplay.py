"""Ready-made plays with time: back and forward again, holding still, stuttering, running with the beat.

A play bends the clock of one clip inside a stretch of it. Before and after that stretch nothing
changes, so the clip keeps its length and what follows stays in its place. The result is an ordinary
time curve. It works on footage, on nested clips, and on everything that is drawn, such as scenes."""

import math

from .model import ROUNDING

SMOOTH = 24  # Points of a curve that bends without a corner
MOST = 24  # Plays on one clip

PLAYS = {
    "rewind": dict(about="Runs back quickly and shoots forward again", long=0.9, back=0.8, amount=0.5),
    "reverse": dict(about="Plays backwards", long=None),
    "boomerang": dict(about="Forward and back, again and again", long=None, times=2),
    "stutter": dict(about="Repeats the same short moment, then jumps on", long=0.6, times=4),
    "scratch": dict(about="Back and forth like a record under the hand", long=0.8, amount=0.5),
    "freeze": dict(about="Holds still for a moment, then goes on", long=0.6),
    "velocity": dict(about="Bursts ahead on every beat and slows down before the next", long=None, amount=0.6, beats=True),
    "slow-hit": dict(about="Slows down around one moment and speeds up again", long=1.6, amount=0.7),
    "rush": dict(about="Slow at both ends and fast in the middle", long=1.2, amount=0.7),
    "ramp-up": dict(about="Begins slowly and gets faster", long=None, amount=0.6),
    "ramp-down": dict(about="Begins fast and gets slower", long=None, amount=0.6),
    "stop-motion": dict(about="Few pictures a second, like puppets that are moved by hand", long=None, rate=8),
}
LIMITS = dict(times=(1, 32), back=(0.05, 20), amount=(0, 1), rate=(1, 30), bpm=(20, 400))
USES = {k: {f for f in ("times", "back", "amount", "rate") if f in v} | ({"bpm", "beat", "hits"} if v.get("beats") else set()) for k, v in PLAYS.items()}
TINY = 1e-6


def checked(row, c):
    """One play with all its settings, inside the visible part of a clip. Times are on the clock of the clip."""
    name = row["name"]
    if name not in PLAYS:
        raise ValueError(f"No play with time is called '{name}'")
    usual = PLAYS[name]
    odd = set(row) - {"name", "at", "long"} - USES[name] - ({"on"} if usual.get("beats") else set())
    if odd:
        takes = ", ".join(x.upper() for x in sorted(USES[name])) or "no more settings"
        raise ValueError(f"{name} has no setting {sorted(odd)[0].upper()}. Besides AT and FOR it takes {takes}")
    first, last = c["offset"], c["offset"] + c["dur"]
    row = {**{f: usual[f] for f in ("times", "back", "amount", "rate") if f in usual}, **row}
    at = row.get("at", first)
    if name == "rewind" and "at" not in row:  # It needs something to run back to
        at = first + 0.45 * c["dur"]
    long = row.get("long") or min(usual["long"] or last - at, last - at)
    if name == "slow-hit" and "at" in row:  # The moment that is meant lies in the middle
        at = max(first, at - long / 2)
    if not first - TINY <= at < last - 0.02:
        raise ValueError(f"AT lies outside the clip, which shows {c['dur']:.2f} s")
    long = min(long, last - at)
    if long < 0.04:
        raise ValueError("A play with time needs at least 0.04 s")
    for f, (low, high) in LIMITS.items():
        if f in row and not (isinstance(row[f], (int, float)) and low <= row[f] <= high):
            raise ValueError(f"{f.upper()} is a number from {low} to {high}")
    if "times" in row:
        row["times"] = int(row["times"])
    if name == "rewind":  # Never back to pictures that were cut off
        if at - first < 0.1:
            raise ValueError("There is nothing before AT to run back to. Choose a later AT")
        row["back"] = round(min(row["back"], (at - first) / long), 6)
    if usual.get("beats") and not row.get("hits") and not row.get("bpm"):
        raise ValueError(f"{name} needs the beat: BPM and BEAT, or HITS 1.2,1.8,2.4, or run SYNC beats first")
    return {**row, "at": round(at, 6), "long": round(long, 6)}


def bezier(k):
    """From even (0) to a burst that comes to rest (1)."""
    return f"bezier({0.33 - 0.19 * k:.3f},{0.33 + 0.67 * k:.3f},{0.67 - 0.39 * k:.3f},{0.67 + 0.33 * k:.3f})"


def bend(row, last, step=0.0):
    """[[second on the clip, second that is shown, curve], ...] of one play. Two points at one time are a jump.

    last is the visible end, and step the length of one picture of the footage."""
    name, a, long = row["name"], row["at"], row["long"]
    b, k = a + long, row.get("amount", 0.5)
    out = [[a, a, "linear"]]
    if name == "rewind":
        back = min(row["back"] * long, a)
        out += [[a + (0.52 - 0.12 * k) * long, a - back, "gentle"], [b, b, bezier(0.35 + 0.65 * k)]]
    elif name == "reverse":
        step = min(step, long / 2)  # b itself is the first picture that is no longer used
        out = [[a, b - step, "linear"], [b - step, a, "linear"], [b, a, "linear"]]
    elif name == "boomerang":
        n = row["times"]
        for i in range(1, n + 1):
            out.append([a + i * long / n, a + (long / n if i % 2 else 0), "gentle"])
    elif name == "stutter":
        n = row["times"]
        out = []
        for i in range(n):
            out += [[a + i * long / n, a, "linear"], [a + (i + 1) * long / n, a + long / n, "linear"]]
    elif name == "scratch":
        for u, v in ((0.2, 0.42), (0.34, 0.42 - 0.6 * k), (0.52, 0.62), (0.68, 0.62 - 0.6 * k)):
            out.append([a + u * long, max(0.0, a + v * long), "gentle"])
        out.append([b, b, "snappy"])
    elif name == "freeze":
        out.append([b, a, "linear"])
        if last - b > 0.25 and (last - a) / (last - b) < 2.2:  # Catches up by the end of the clip
            return [*out, [last, last, "linear"]]
    elif name == "velocity":
        for t in marks(row, a, b):
            out.append([t, t, bezier(k)])
        out.append([b, b, bezier(k)])
    elif name in ("slow-hit", "rush", "ramp-up", "ramp-down"):
        sign = 1 if name in ("slow-hit", "ramp-down") else -1
        for i in range(1, SMOOTH + 1):
            u = i / SMOOTH
            if name in ("slow-hit", "rush"):
                v = u + sign * 0.92 * k * math.sin(2 * math.pi * u) / (2 * math.pi)
            else:
                v = u + sign * 0.92 * k * (u - u * u)
            out.append([a + u * long, a + v * long, "linear"])
    elif name == "stop-motion":
        step = 1 / row["rate"]
        n = min(2000, math.ceil(long / step - 1e-9))
        out = [[a + i * step, a + i * step, "hold" if i else "linear"] for i in range(n)] + [[b, a + (n - 1) * step, "linear"]]
    if out[-1][:2] != [b, b]:
        out.append([b, b, "linear"])  # A jump back to where the clip would be without the play
    return out


def marks(row, a, b):
    """The beats inside a stretch, in seconds of the clip."""
    if row.get("hits"):
        return [t for t in sorted(row["hits"]) if a + 0.03 < t < b - 0.03]
    long, first = 60 / row["bpm"], row.get("beat", a)
    n = math.ceil((a + 0.03 - first) / long)
    out = []
    while first + n * long < b - 0.03 and len(out) < 2000:
        out.append(first + n * long)
        n += 1
    return out


def curve(c):
    """The time curve of a clip from all its plays, in shares of its whole length.

    A jump comes a thousandth of a second early. So the picture at that very moment is the new one,
    also when the time was written with three decimals."""
    span, last = c["span"], c["offset"] + c["dur"]
    step = span / c["length"] / c["sourcefps"] if c.get("sourcefps") and c.get("length") else 0.0
    rows, now = [], 0.0
    for row in sorted(c["plays"], key=lambda r: r["at"]):
        if row["at"] < now - 1e-5:
            raise ValueError("Two plays with time lie over each other. Take one off, or move it")
        points = bend(row, last, step)
        if points[0][0] > now + TINY:
            rows.append([now, now, "linear"])
            if abs(points[0][1] - points[0][0]) > TINY:  # It begins with a jump, and until then nothing changes
                rows.append([points[0][0], points[0][0], "linear"])
        rows += points
        now = points[-1][0]
    if rows[0][0] > TINY:
        rows.insert(0, [0.0, 0.0, "linear"])
    if now < span - TINY:
        rows.append([span, span, "linear"])
    places = []  # [second, what is shown until then, how it got there, what is shown from then on]
    for x, y, how in rows:
        if places and x - places[-1][0] < TINY:
            places[-1][3] = y
        else:
            places.append([x, y, how, y])
    out = []
    for i, (x, old, how, new) in enumerate(places):
        jump = abs(new - old) > TINY
        early = ROUNDING if (jump or how == "hold") and TINY < x < span - TINY else 0.0
        if x <= TINY:  # At the very beginning there is nothing to jump from
            old = new
        if jump and early:  # Both sides keep their speed, so all other moments stay exact
            (x0, _, _, y0), (x1, y1, then, _) = places[i - 1], places[i + 1]
            old -= early * (old - y0) / (x - x0) if how == "linear" else 0.0
            new -= early * (y1 - new) / (x1 - x) if then == "linear" else 0.0
            out.append([(x - early - TINY) / span, old / span, how])
            out.append([(x - early) / span, new / span, "linear"])
        else:
            out.append([(x - early) / span, old / span, how])
    return [[min(1.0, max(0.0, x)), min(1.0, max(0.0, y)), how] for x, y, how in out]


def settle(c):
    """Write the time curve of the plays into the clip, or take it away with the last one."""
    if c.get("plays"):
        c["remap"] = curve(c)
    else:
        c.pop("plays", None)
        c.pop("remap", None)


def forget(c):
    """Somebody has given the clip another time curve, so the plays are gone."""
    c.pop("plays", None)


def listing():
    """Every play with a small drawing of its curve, 0..1 in both directions."""
    out = []
    for name, usual in PLAYS.items():
        c = dict(offset=0.0, dur=2.0, span=2.0)
        row = dict(name=name, **({"at": 0.7} if usual["long"] else {}), **({"hits": [0.5, 1.0, 1.5]} if usual.get("beats") else {}))
        c["plays"] = [checked(row, c)]
        from .model import evaluate

        points = curve(c)
        out.append(dict(name=name, about=usual["about"], settings=["AT", "FOR", *(x.upper() for x in sorted(USES[name]))], curve=[round(evaluate(points, i / 40), 3) for i in range(41)]))
    return out
