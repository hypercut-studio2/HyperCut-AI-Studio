"""READ: five seconds of a film as one picture with 50 small ones, and what happens between them in short lines.

An AI reads a film like a page. Picture 23 stands 2.2 seconds after picture 1, and the line 22>23 says what happened
in between, with the exact frame of everything sudden. Every frame is measured, also those that nobody sees. After an
edit the same five seconds are laid out in the same way, so that both pages can be compared place by place.

The page itself is drawn in fifty.py. Measuring is shared with WATCH (watch.py)."""

import base64, math, re, zlib
from bisect import bisect_left

import cv2 as cv, numpy as np

from engine.export import Cancelled
from engine.model import probe
from . import motion, watch
from .board import index_at

VERSION = 2  # Raise it when an answer changes, because answers are remembered
PAGE, EVERY, COUNT = 5.0, 0.1, 50  # Seconds of one page, seconds between two pictures, pictures of one page
MARGIN = 0.5  # Seconds measured before and after a page, so that a movement at its edge is understood
STRETCH = 6  # Pages that are measured in one go. More would fill the memory
STRONG, WEAK = watch.STRONG, 0.25  # Hits in the sound that are written HIT and hit
SIGN, TINT = (96, 54), (24, 14)  # What is kept of a picture to compare it later: its light, and roughly its colours
QUIET, LOUD = 4.0, 10.0  # Between these lies the difference that still counts as noise, see changed()


def number(t, fps):
    return int(round(t * fps))


def span(first, last):
    return f"f{first}" if last <= first else f"f{first}-{last}"


def percent(text):
    found = re.search(r"([\d.]+)%", text)
    return float(found[1]) if found else 0.0


# ---------------------------------------------------------------- what is sudden


def sudden(seen, events, heard, fps):
    """Everything that has an exact frame: [dict(f, to, at, kind, say, tag)] in the order of the film."""
    out = []

    def add(kind, at, say, tag, end=None, f=None):
        f = number(at, fps) if f is None else f
        to = f if end is None else max(f, number(end, fps) - 1)
        out.append(dict(kind=kind, f=f, to=to, at=round(at, 3), say=f"{say} {span(f, to)} ({at:.3f} s)", tag=tag))

    for c in seen["cuts"]:
        add("cut", c, "CUT", f"CUT {number(c, fps)}")
    for e in events:
        kind, quick, way, at, end = e["kind"], e.get("quick"), e.get("way", ""), e["start"], e["end"]
        size = f"{percent(e['words']):.0f}%"
        if kind == "zoom" and quick:
            add(kind, at, f"ZOOM {way} {size}", f"ZOOM {way} {size}", end)
        elif kind == "slide" and quick:
            add(kind, at, f"WHIP {way} {size}", f"WHIP {way}", end)
        elif kind == "turn" and quick:
            add(kind, at, f"SPIN {re.sub(r'[^0-9]', '', e['words'])} degrees", "SPIN", end)
        elif kind == "shake":
            add(kind, at, f"SHAKE {percent(e['words']):.1f}%", "SHAKE", end)
        elif kind == "flash":
            add(kind, e["peak"], f"FLASH light +{size}", f"FLASH {number(e['peak'], fps)}")
        elif kind == "dip":
            add(kind, e["peak"], f"DARK BLINK light -{size}", f"DARK {number(e['peak'], fps)}")
        elif kind == "freeze":
            add(kind, at, "FREEZE", "FREEZE", end)
        elif kind == "black":
            add(kind, at, "BLACK", f"BLACK {number(at, fps)}", end)
        elif kind == "blend":
            word = {"fade_in": "FADE IN", "fade_out": "FADE OUT"}.get(way, "DISSOLVE")
            add(kind, at, word, word, end)
        elif kind == "corner":
            add(kind, at, "EMPTY CORNER", "CORNER!", end)
        elif kind == "odd":
            add(kind, at, "STRAY PICTURE that fits neither side", f"STRAY {number(at, fps)}")
    if heard:
        for t, strength, where in heard["hits"]:
            if strength >= WEAK:
                word = "HIT" if strength >= STRONG else "hit"
                add(word, t, f"{word} {strength:.1f} {where}", f"{word} {number(t, fps)}")
        bars = set(heard["bars"])
        for t in heard["beats"]:
            word = "BAR" if t in bars else "BEAT"
            add(word, t, word, f"{word} {number(t, fps)}")
            out[-1]["say"] = f"{word} f{out[-1]['f']}"
    order = dict(cut=0, HIT=2, hit=3, BAR=4, BEAT=5)
    return sorted(out, key=lambda e: (e["f"], order.get(e["kind"], 1)))


SOUNDS = ("HIT", "hit", "BAR", "BEAT")


# ---------------------------------------------------------------- what is gentle


ROWS, COLUMNS = ("top", "middle", "bottom"), ("left", "centre", "right")


def region(power):
    """Where in the picture something happens, from a map of the changes."""
    whole = float(power.sum())
    if whole <= 0:
        return ""
    h, w = power.shape
    part = np.array([[power[h * r // 3 : h * (r + 1) // 3, w * c // 3 : w * (c + 1) // 3].sum() for c in range(3)] for r in range(3)]) / whole
    r, c = np.unravel_index(int(part.argmax()), part.shape)
    if part[r, c] > 0.36:
        return "centre" if (r, c) == (1, 1) else f"{ROWS[r]} {COLUMNS[c]}"
    if part.sum(axis=0).max() > 0.55:
        return COLUMNS[int(part.sum(axis=0).argmax())]
    if part.sum(axis=1).max() > 0.55:
        return ROWS[int(part.sum(axis=1).argmax())]
    return "all over"


def gentle(seen, i, j, broken):
    """The normal movement between two pictures in a few words. broken says that a cut or a flash lies between."""
    m, small, out = seen["m"], seen["small"], []
    s = slice(i + 1, j + 1)
    sure = m["sure"][s] > 0.42
    if not len(sure):
        return out
    x, y, turn = (float(m[k][s][sure].sum()) for k in ("x", "y", "turn"))
    zoom = float(np.exp(np.log(np.maximum(0.2, 1 + m["zoom"][s][sure])).sum()))
    if not broken:
        way = [f"{name} {100 * abs(v):.1f}%" for v, name in ((x, "right" if x > 0 else "left"), (y, "down" if y > 0 else "up")) if abs(v) >= 0.004]
        if way:
            out.append("moves " + " ".join(way))
        if abs(zoom - 1) >= 0.005:
            out.append(f"zoom {'in' if zoom > 1 else 'out'} {100 * abs(zoom - 1):.1f}%")
        if abs(turn) >= 0.4:
            out.append(f"tilt {turn:+.1f} degrees")
        w, h = motion.SMALL
        way = cv.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -turn, zoom)
        way[:, 2] += [x * w, y * h]
        old = cv.warpAffine(small[i], way, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        there = cv.warpAffine(np.full((h, w), 255, np.uint8), way, (w, h)) > 250
        left = np.where(there, np.maximum(0, cv.absdiff(old, small[j]).astype(np.float32) - 3), 0)  # 3 is noise
        action = float(left.sum() / max(1, there.sum())) / 2.55
        where = region(left)
        if action >= (0.6 if where != "all over" else 1.5):  # A little everywhere is grain, or the edges of a zoom
            out.append(f"action {max(1, action):.0f}% {where}")
    light, colour = float(m["light"][j] - m["light"][i]) / 2.55, 100 * float(m["colour"][j] - m["colour"][i])
    if abs(light) >= 3:
        out.append(f"light {light:+.0f}%")
    if abs(colour) >= 8:
        out.append(f"colour {colour:+.0f}%")
    if not out and not broken and (m["change"][s] < 0.05).all():
        out.append("still")
    return out


# ---------------------------------------------------------------- pictures that words cannot replace


def unseen(small, i, j, told):
    """(how much, index) of the frame between two pictures that shows something neither of them has."""
    if j - i < 2:
        return 0.0, i
    kernel = np.ones((5, 5), np.uint8)  # What only moved a little lies within its surroundings
    low = np.minimum(cv.erode(small[i], kernel), cv.erode(small[j], kernel)).astype(np.int16)
    high = np.maximum(cv.dilate(small[i], kernel), cv.dilate(small[j], kernel)).astype(np.int16)
    best = (0.0, i)
    for k in range(i + 1, j):
        if k in told:
            continue
        over = np.maximum(small[k] - high, low - small[k])
        best = max(best, (float((over > 20).mean()), k))
    return best


# ---------------------------------------------------------------- pages


def sign(code):
    """What is kept of a picture, only to see later whether it has changed."""
    im = cv.imdecode(np.frombuffer(code, np.uint8), cv.IMREAD_COLOR)
    return np.r_[cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), SIGN, interpolation=cv.INTER_AREA).ravel(), cv.resize(im, TINT, interpolation=cv.INTER_AREA).ravel()]


def gap(x, y):
    """(largest difference in one small place, difference of the whole picture)"""
    n = SIGN[0] * SIGN[1]
    off = cv.absdiff(x, y).ravel().astype(np.float32)
    light, tint = off[:n].reshape(SIGN[1], SIGN[0]), off[n:].reshape(TINT[1], TINT[0], 3).mean(axis=2)
    return max(float(cv.blur(light, (3, 3)).max()), float(tint.max())), float(light.mean())


def changed(before, now):
    """Numbers of the pictures that are not the same any more. In a real recording a new compression alone made up to
    6, or 3 when both came from the timeline, and a small white title on snow 26. So the calmest pictures tell the noise."""
    rows = [gap(x, y) for x, y in zip(before, now)]
    limit = min(LOUD, max(QUIET, 2 * float(np.percentile([r[0] for r in rows], 10)))) if rows else QUIET
    return [n for n, (place, whole) in enumerate(rows, 1) if place > limit or whole > 3] + list(range(len(rows) + 1, len(now) + 1))


def page_of(seen, happened, heard, a, b, fps, spare):
    """One page: its pictures, and a row for everything between them."""
    t = seen["m"]["t"]
    at = [a + EVERY * k for k in range(COUNT) if a + EVERY * k < min(b, float(t[-1]) + 1 / fps) - 1e-6]
    shown = [index_at(t, v) for v in at]
    stop = max(shown[-1], bisect_left(t, b - 1e-6) - 1)
    edges = [*shown, stop]
    f = lambda i: number(t[i], fps)  # noqa: E731
    inside = [e for e in happened if f(shown[0]) <= e["f"] <= f(stop) or (e["f"] < f(shown[0]) <= e["to"] and e["kind"] not in SOUNDS)]
    told = {i for e in happened if e["kind"] in ("flash", "dip", "black", "odd") for i in range(bisect_left(t, (e["f"] - 0.5) / fps) - 2, bisect_left(t, (e["to"] + 0.5) / fps) + 3)}
    rows, more = [], []
    opening = [e for e in inside if e["f"] <= f(shown[0])]
    for n, (i, j) in enumerate(zip(edges, edges[1:]), 1):
        first, last = f(i) + 1, f(j)
        here = [e for e in inside if first <= e["f"] <= last]
        going = [e for e in inside if e["f"] < first <= e["to"] and e["kind"] not in SOUNDS and not (e in opening and n == 1)]
        broken = any(e["kind"] in ("cut", "flash", "dip", "black", "odd", "blend") for e in [*here, *going])
        rows.append(dict(n=n, first=first, last=last, sudden=here, going=[e["kind"] for e in going], gentle=gentle(seen, i, j, broken)))
        size, k = unseen(seen["small"], i, j, told)
        if size > 0.012:
            more.append((size, n, k))
    extra = sorted(sorted(more, reverse=True)[:spare], key=lambda x: x[2])
    for _, n, k in extra:
        rows[n - 1]["added"] = f(k)
    thumbs = seen["thumbs"]
    return dict(
        start=round(a, 3), end=round(b, 3), fps=round(fps, 3), first=f(shown[0]), last=f(stop), measured=stop - shown[0] + 1,
        pictures=[dict(n=n, t=round(v, 3), f=f(i), code=thumbs[i]) for n, (v, i) in enumerate(zip(at, shown), 1)],
        extra=[dict(after=n, t=round(float(t[k]), 3), f=f(k), code=thumbs[k]) for _, n, k in extra], opening=opening, rows=rows,
        uneven=bool(len(t) > 3 and np.abs(t * fps - np.round(t * fps)).max() > 0.2),
        sound=heard_in(heard, a, b), light=[round(float(v) / 2.55, 1) for v in seen["m"]["light"][shown]],
    )  # fmt: skip


def heard_in(heard, a, b):
    """The sound of one page: its level at every picture and what the strip needs."""
    if not heard:
        return None
    lo, hi = (round(100 * (v - heard["from"])) for v in (a, b))
    bands = heard["bands"][:, max(0, lo) : hi]
    level = np.sqrt((bands.astype(np.float64) ** 2).sum(axis=0))
    parts = [level[k : k + 10] for k in range(0, len(level), 10) if len(level[k : k + 10])]
    inside = lambda rows: [v for v in rows if a - 1e-6 <= (v[0] if isinstance(v, (list, tuple)) else v) < b]  # noqa: E731
    return dict(
        bands=bands, db=[round(max(-70.0, 20 * math.log10(max(1e-6, float(np.sqrt((v**2).mean())))))) for v in parts],
        hits=inside(heard["hits"]), beats=inside(heard["beats"]), bars=inside(heard["bars"]),
        bpm=heard["bpm"], clear=heard["clear"], loud=heard["loud"], peak=heard["peak"], clipped=heard["clipped"],
    )  # fmt: skip


def read(path, a=0.0, b=None, stop=None, progress=None, zero=0.0, spare=4, speech=False, most=None):
    """[page] of a film between two moments. zero is the time of the first picture of the file in a longer film.

    Returns (pages, facts)."""
    info = probe(path)
    if not info["width"] or info["still"]:
        raise ValueError("There are no moving pictures in this file")
    fps, begin, end = info["fps"] or 30, zero, zero + info["duration"]
    a = max(begin, math.floor(max(0.0, a or 0.0) * fps + 1e-3) / fps)
    b = end if b is None else min(end, b)
    if b - a < 1 / fps:
        raise ValueError("Name two times inside the film, at least two pictures apart")
    count = max(1, math.ceil((b - a) / PAGE - 1e-3))
    left = b
    if most and count > most:
        count, b = most, a + most * PAGE
    edges = [(a + PAGE * k, min(b, a + PAGE * (k + 1))) for k in range(count)]
    heard = watch.hear(path, info, a, b, zero) if info["audio"] else None
    heard = None if heard is None or heard.get("silent") else dict(heard, **{"from": a})
    words = []
    if speech and heard:
        from . import index
        from .subject import model_path

        if model_path("tiny") is None:
            raise ValueError("The speech model is not installed, so --speech cannot be used")
        words = [w for r in index.transcript(path) for w in ([zero + x, zero + y, z] for x, y, z in (r["words"] or [[r["start"], r["end"], r["text"]]]))]
    pages = []
    for k in range(0, count, STRETCH):
        part = edges[k : k + STRETCH]
        u, v = max(begin, part[0][0] - MARGIN), min(end, part[-1][1] + MARGIN)
        further = (lambda x, k=k, n=len(part): progress((k + x * n) / count)) if progress else None
        if stop and stop():
            raise Cancelled("Nobody needs this measurement any more")
        seen = watch.look(path, info, u, v, stop, further, zero, True)
        happened = sudden(seen, watch.happenings(seen, u, v), heard, fps)
        for x, y in part:
            if float(seen["m"]["t"][-1]) + 1 / fps <= x + 1e-6:
                continue  # Only sound is left
            page = page_of(seen, happened, heard, x, y, fps, spare)
            page["words"] = [[number(w[0], fps), round(w[0], 2), w[2].strip()] for w in words if x <= w[0] < y]
            pages.append(page)
    first = cv.imdecode(np.frombuffer(pages[0]["pictures"][0]["code"], np.uint8), cv.IMREAD_GRAYSCALE)
    return pages, dict(size=f"{info['width']}x{info['height']}", shape=round(first.shape[1] / first.shape[0], 2), fps=fps, left=left if left > b + 1e-6 else None)


# ---------------------------------------------------------------- words


GOES_ON = dict(shake="shake", freeze="freeze", black="black", blend="blend", corner="empty corner")


def line(row, last=False):
    n = row["n"]
    bits = [e["say"] for e in row["sudden"]]
    bits += [f"{GOES_ON[k]} goes on" for k in dict.fromkeys(row["going"]) if k in GOES_ON]
    bits += row["gentle"]
    if "added" in row:
        bits.append(f"SEE THE ADDED PICTURE f{row['added']}")
    return f"{n}>{'end' if last else n + 1} {span(row['first'], row['last'])}: " + ("; ".join(bits) or "calm")


def remarks(page):
    """What is probably a mistake, with the exact frame. Everything else is a matter of taste."""
    out, fps = [], page["fps"]
    events = [*page["opening"], *(e for r in page["rows"] for e in r["sudden"])]
    kinds = lambda *k: [e for e in events if e["kind"] in k]  # noqa: E731
    for e in kinds("black"):
        if e["to"] - e["f"] + 1 < 0.12 * fps:
            out.append(f"{span(e['f'], e['to'])}: the picture is black for {e['to'] - e['f'] + 1} frame(s)")
    for e in kinds("corner"):
        out.append(f"{span(e['f'], e['to'])}: a corner of the frame is empty, the picture moved or turned too far")
    for e in kinds("odd"):
        if not any(x["f"] <= e["f"] <= x["to"] for x in kinds("black", "corner")):
            out.append(f"f{e['f']}: one single picture fits neither the one before nor the one after")
    cuts = [e["f"] for e in kinds("cut")]
    for x, y in zip(cuts, cuts[1:]):
        if y - x < 2.5:
            out.append(f"{span(x, y - 1)}: a shot of only {y - x} frame(s)")
    lights = [e["at"] for e in kinds("flash")]
    if any(lights[i + 3] - v < 1 for i, v in enumerate(lights[:-3])):
        out.append("More than three flashes within a second. That is unsafe for people with epilepsy")
    strong, beats = kinds("HIT"), kinds("BEAT", "BAR")
    for e in kinds("cut"):
        near = min(strong, key=lambda h: abs(h["at"] - e["at"]), default=None)
        if near and watch.NEAR < abs(near["at"] - e["at"]) <= 0.11 and all(abs(x["at"] - e["at"]) > watch.NEAR for x in beats):
            gap = near["f"] - e["f"]
            out.append(f"f{e['f']}: this cut comes {abs(gap)} frame(s) {'before' if gap > 0 else 'after'} the strong hit at f{near['f']}. Meant?")
    s = page["sound"]
    if s and s["peak"] > -0.3:
        out.append(f"The sound peaks at {s['peak']:.1f} dB. Leave about 1 dB of room")
    return out


LEGEND = (
    "How to read it: `22>23 f127-132` is what happens after picture 22 up to picture 23, in frames 127 to 132. Words in CAPITALS are sudden and have "
    "their exact frame. CUT f135 means that frame 135 is the first one of the new shot. HIT is a strong hit in the sound, hit a weaker one, BAR the "
    "first beat of a bar. Percent of a movement is a share of the picture's width or height, action is change that is not the camera."
)


def text(page, name, image, number_=1, of=1, legend=True, rate=None, where=(), against=None):
    """The code of one page as a short text."""
    fps, pictures = page["fps"], page["pictures"]
    step = fps * EVERY
    out = [f"# READ {name}, {page['start']:.2f} to {page['end']:.2f} s" + (f" (image {number_} of {of})" if of > 1 else "") + (", after the edit" if against else "") + "\n"]
    each = f"picture n is frame {pictures[0]['f']} + (n - 1) x {step:.0f}" if abs(step - round(step)) < 1e-3 else "the frame of every picture stands under it and in front of its line"
    out.append(
        f"Image: `{image}`, {len(pictures)} pictures, 0.1 s apart. Frames f{page['first']} to f{page['last']}, {fps:g} a second, all {page['measured']} measured; {each}. Second = frame / {fps:g}. "
        + ("Commands take these frames as they are: `135f`." if rate and abs(rate - fps) < 1e-3 else f"This project has {rate:g} frames a second, so give commands seconds and not frames." if rate else "")
    )
    if page["uneven"]:
        out.append("The frames of this file do not come evenly, so a frame number means its time x the rate.")
    if legend:
        out.append("\n" + LEGEND)
    if against:
        out += ["\n## Compared with before\n", *(f"- {x}" for x in against)]
    wrong = [*page.get("holes", ()), *remarks(page)]
    if wrong:
        out += ["\n## Look again\n", *(f"- {x}" for x in wrong)]
    out.append("\n## Between the pictures\n")
    if page["opening"]:
        out.append(f"start f{page['first']}: " + "; ".join(e["say"] for e in page["opening"]))
    rows = page["rows"]
    out += [line(r, last=r is rows[-1]) for r in rows if r["last"] >= r["first"]]
    if page["extra"]:
        out.append("\nAdded pictures, because something is seen only between two others: " + ", ".join(f"f{x['f']} ({x['t']:.3f} s, between {x['after']} and {x['after'] + 1})" for x in page["extra"]))
    s = page["sound"]
    out.append("\n## Sound\n")
    if s:
        beat = f"{s['bpm']:g} beats a minute (clearness {s['clear']:g} of 1)" if s["bpm"] else "no steady beat"
        out.append(f"{s['loud'] if s['loud'] is not None else '?'} LUFS, peak {s['peak']:g} dB, {beat}. Level in dB from picture to picture: " + " ".join(map(str, s["db"])))
    else:
        out.append("None.")
    if page.get("words"):
        out.append("Words (a small model, can be wrong): " + " ".join(f"f{f} {w}" for f, _, w in page["words"]))
    if where:
        out += ["\n## Clips\n", *(f"- {x}" for x in where)]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- before and after


def kept(page):
    """What is remembered of a page to compare it later. Small, and no picture that anybody could look at."""
    signs = np.stack([sign(x["code"]) for x in page["pictures"]])
    events = [e for e in [*page["opening"], *(e for r in page["rows"] for e in r["sudden"])]]
    return dict(start=page["start"], end=page["end"], fps=page["fps"], count=len(signs), signs=base64.b64encode(zlib.compress(signs.tobytes(), 6)).decode(),
                events=[dict(kind=e["kind"], at=round(e["at"] - page["start"], 3), long=round((e["to"] - e["f"]) / page["fps"], 3), say=e["say"]) for e in events])  # fmt: skip


def ranges(numbers):
    out = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{x}" if x == y else f"{x} to {y}" for x, y in out)


def compared(page, old, name, moved=None):
    """(numbers of the pictures that changed, lines about it). moved holds [(second of the new film, second of the old
    one that it shows, how exactly)] when the clips are known. Otherwise the same place is meant."""
    before = np.frombuffer(zlib.decompress(base64.b64decode(old["signs"])), np.uint8).reshape(old["count"], -1)
    now = [sign(x["code"]) for x in page["pictures"]]
    touched = changed(before, now)
    out = [f"Before: {name}, {old['start']:.2f} to {old['end']:.2f} s. Picture 23 stands in the same place in both images."]
    out.append(f"{len(touched)} of {len(now)} pictures changed" + (f": {ranges(touched)}. They have a green outline." if touched else ". The edit is not visible in these pictures."))
    if len(now) != len(before):
        out.append(f"There were {len(before)} pictures before, now there are {len(now)}.")
    small, fps = ("hit", "BEAT", "BAR"), page["fps"]
    new = [e for e in [*page["opening"], *(e for r in page["rows"] for e in r["sudden"])] if e["kind"] not in small]
    gone, away, went, other = [], [], [], []

    def places_of(t):
        """Where a moment of the old film is now, once for every clip that shows it."""
        out = []
        for at, s, near in moved:
            if abs(s - t) <= near + 1e-6 and (not out or at - out[-1] > 0.15):
                out.append(at)
        return out

    for e in (e for e in old["events"] if e["kind"] not in small):
        places = places_of(old["start"] + e["at"]) if moved else [page["start"] + e["at"]]
        # What lasts, such as a shake, begins a little earlier or later each time it is measured
        same = next((x for t in places for x in new if x["kind"] == e["kind"] and (abs(x["at"] - t) < 0.06 or (e["long"] and x["at"] <= t + e["long"] and t <= x["at"] + (x["to"] - x["f"]) / fps))), None)
        if same:
            new.remove(same)
            if moved and abs(number(old["start"] + e["at"], old["fps"]) - same["f"]) > 1:
                went.append(f"{e['say'].split(' f')[0]} f{number(old['start'] + e['at'], old['fps'])} is now f{same['f']}")
        elif not places:
            away.append(e["say"])
        else:
            gone.append(e["say"] + (f", its place is now f{number(places[0], fps)}" if moved else ""))
    for e in list(new) if moved else ():
        at, s, near = min(moved, key=lambda row: abs(row[0] - e["at"]))
        if abs(at - e["at"]) < 1 / fps and not old["start"] - near <= s < old["end"] - near:
            new.remove(e)
            other.append(e["say"])
    if went:
        out.append("Moved with its clip: " + "; ".join(went) + ".")
    out.append("New: " + ("; ".join(e["say"] for e in new) or "nothing sudden") + ".")
    if other:
        out.append(f"From another part of {name}: " + "; ".join(other) + ".")
    if away:
        out.append(f"Cut away from {name}: " + "; ".join(away) + ".")
    out.append(f"Not seen or heard any more: {'; '.join(gone)} (frames of {name})." if gone else "Everything else that was sudden is still there.")
    return touched, out
