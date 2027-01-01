"""Which moments a film shows, in which order and for how long.

Everything here is a plain decision from measurements, with a reason in words. Nothing is
random, so the same files and the same wish give the same film."""

import math

import numpy as np

from .director import stretches

PACE = dict(calm=4.2, normal=2.7, fast=1.4)  # Seconds of a shot when nothing else decides
OPEN = dict(calm=3.4, normal=2.6, fast=1.8)  # Pictures before and after somebody speaks
LEAST = 0.6  # A shorter shot is only a flicker
SHORTEST = dict(calm=2.0, normal=1.3, fast=0.7)  # As short as shots may get, so that every file has its turn


# ---------------------------------------------------------------- music


def pulse(data):
    """The beat of a piece of music as a steady grid, or None when it has no clear one.

    Every steady grid of hits shows as one strong frequency in the times of the hits."""
    hits = data.get("onsets") or []
    if len(hits) < 12:
        return None
    t, v = np.array(hits, float).T
    v = np.minimum(v, np.percentile(v, 90))
    rates = np.arange(1.0, 6.0, min(0.01, 0.2 / max(1.0, t[-1] - t[0])))  # Hits a second, eighth notes included
    spin = np.array([v @ np.exp(-2j * np.pi * r * t) for r in rates]) / v.sum()
    strong = np.abs(spin)
    clear = float(strong.max())
    if clear < max(0.3, 3.2 / math.sqrt(len(t))):
        return None
    i = int(np.flatnonzero(strong > 0.93 * clear)[0])  # Of equally clear grids the slowest
    while 0 < i < len(rates) - 1 and strong[i + 1] > strong[i]:
        i += 1
    step, phase = 1 / rates[i], float(-np.angle(spin[i]) / (2 * np.pi * rates[i])) % (1 / rates[i])
    n = np.round((t - phase) / step).astype(int)
    near = np.abs(t - phase - n * step) < 0.06
    group = min((k for k in (1, 2, 4) if 0.3 <= k * step <= 1.05), key=lambda k: abs(math.log(k * step / 0.52)), default=1)
    accent = lambda size: [float(v[near & (n % size == j)].sum()) for j in range(size)]  # noqa: E731
    first = phase + step * int(np.argmax(accent(4 * group)))  # The strongest of four beats
    return {k: round(float(x), n) for k, x, n in (("beat", group * step, 5), ("first", first, 4), ("bpm", 60 / (group * step), 1), ("clear", clear, 2))}


def section(data, beat, total):
    """(where the music begins, seconds until it opens up or None). Prefers a rise early in the film."""
    level, length = np.array(data.get("rms") or [0.0]), data["media"]["duration"]
    top = max(1e-6, float(np.percentile(level, 95)))
    level = np.minimum(level / top, 1)
    mean = lambda a, b: float(level[int(max(0, a) * 4) : max(int(max(0, a) * 4) + 1, int(b * 4))].mean()) if b > a else 0.0  # noqa: E731
    bar = 4 * beat["beat"] if beat else 2.0
    begin = beat["first"] if beat else 0.0
    rows = [(0.55 * mean(0, total) + 0.2, 0.0 if not beat or begin > 1.5 * bar else begin, None)]
    starts = np.arange(begin, max(begin, length - total) + 1e-6, bar)
    for a in starts[:400]:
        value, open_ = 0.55 * mean(a, a + total), None
        for d in np.arange(bar, 0.45 * total + 1e-6, bar):
            rise = mean(a + d, a + d + 4) - mean(a + d - 4, a + d)
            if rise > 0.2 and value + 0.6 * rise > value + (0.6 * open_[1] if open_ else 0):
                open_ = (round(float(d), 6), rise)
        rows.append((value + (0.6 * open_[1] if open_ else 0) + (0.2 if a < begin + 1e-6 else 0), float(a), open_ and open_[0]))
    _, a, open_ = max(rows, key=lambda r: (round(r[0], 4), -r[1]))
    return round(max(0.0, float(a)), 4), open_


def cuts(total, pace, beat=None, rise=None, longest=None, phase=0.0):
    """Times of all changes of shot, from 0 to total. phase is the time of the first beat."""
    want = min(PACE[pace], longest or 1e9)
    if beat:
        step = beat * min((1, 2, 4, 8, 16), key=lambda k: abs(math.log(beat * k / want)))
        if rise:  # It was rounded somewhere, and a cut a thousandth of a second later would make a shot of one picture
            exact = phase + beat * round((rise - phase) / beat)
            rise = exact if abs(exact - rise) < 0.03 else rise
        while longest and step > longest + 0.02 and step > beat:
            step /= 2
        out, t = [0.0], 0.0
        while total - t > 1e-6:
            size = step
            if t == 0 and 2 * step <= max(3.6, 1.2 * want) and (not longest or 2 * step <= longest):
                size = 2 * step  # Time to arrive and to read a title
            if t == 0:
                size += phase if not longest or size + phase <= longest + 0.02 else phase - beat
            if rise and t < rise - 1e-6 and t + size > rise + 1e-6:
                size = rise - t
            if rise and pace != "calm" and rise - 1e-6 <= t < rise + 2 * step - 1e-6 and step / 2 >= 0.7:
                size = step / 2  # The music opens up, and the pictures follow
            t = total if total - t - size < 0.6 * step and (not longest or total - t <= longest + 0.02) else min(total, t + size)
            out.append(round(t, 6))
        return out
    n = max(1, math.ceil(total / want - 0.35)) if not longest else max(1, math.ceil(total / want - 1e-6))
    weights = np.ones(n)
    if n > 2 and not longest:
        weights[0], weights[-1] = 1.25, 1.2
    return [0.0, *np.round(total * np.cumsum(weights) / weights.sum(), 6).tolist()]


# ---------------------------------------------------------------- pictures


def framed(row, data):
    """Black edges in the footage: (left, top, right, bottom) when they are always there, or None.

    Where a plain edge appears only for a while, the moment counts as spoiled."""
    rows = [w for w in data["motion"] if "exposure" in w]
    bars = np.array([w.get("bars", [0, 0, 0, 0]) for w in rows], float)
    if not len(bars) or bars.max() < 0.012:
        return None
    usual = np.median(bars, axis=0)
    odd = np.abs(bars - usual).max(axis=1) > 0.012
    odd |= np.r_[odd[1:], False]  # It begins somewhere between two looks
    row["spoiled"] = row["spoiled"] | odd
    row["score"] = row["score"] - 0.6 * odd
    grid = np.median([w["luma"] for w in rows], axis=0)
    dark = np.array([grid[:, 0].mean(), grid[0].mean(), grid[:, -1].mean(), grid[-1].mean()]) < 60
    usual = np.where(dark, usual, 0)
    return [round(float(x), 3) for x in usual] if 0.02 < usual.max() < 0.4 else None


def scraps(row, need, start, used):
    """Seconds around a stretch that would be too short for another shot like it."""
    inside = [s for s in row["shots"] if s["start"] - 1e-3 <= start and start + need <= s["end"] + 1e-3]
    if not inside:
        return 0.0
    a, b = inside[0]["start"], inside[0]["end"]
    taken = [(u, v) for k, u, v in used if k == row["asset"]]
    a, b = max([a, *(v for _, v in taken if v <= start + 1e-6)]), min([b, *(u for u, _ in taken if u >= start + need - 1e-6)])
    return sum(x for x in (start - a, b - start - need) if 0.1 < x < need)


def pick(films, need, used, prints, missing=(), last=None, wish=None, hook=False, tight=0.04):
    """The best free stretch of this length, or None. tight says how much scraps count against it."""
    from perception.motion import differing

    best = None
    for row in films:
        k = row["asset"]
        for score, start, inside in stretches(row, need):
            if any(j == k and start < b + 0.15 and start + need > a - 0.15 for j, a, b in used):
                continue
            here = [row["prints"][i] for i in np.flatnonzero(inside)]
            middle = here[len(here) // 2]
            twin = bool(prints) and min(differing(middle, x) for x in prints) <= 6
            value = score - 0.3 * twin + (wish(k, start, start + need) if wish else 0)
            value -= tight * scraps(row, need, start, used) / need
            value += 0.3 * (k in missing) - 0.12 * (k == last) - 0.1 * any(j == k and a > start for j, a, _ in used)
            if hook:  # The first shot should move and show somebody or something
                value += 0.2 * float(row["parts"]["subject"][inside].mean()) + 0.15 * float(row["parts"]["movement"][inside].mean())
            if best is None or value > best["value"] + 1e-9:
                why = {n: float(v[inside].mean()) for n, v in row["parts"].items()}
                best = dict(value=value, asset=k, start=start, score=round(score, 2), why=why, print=middle, twin=twin)
    return best


def reason(got):
    """Why a stretch was chosen, in words."""
    w, out = got["why"], []
    if w["sharp"] > 0.85:
        out.append("very sharp")
    if w["light"] > 0.85:
        out.append("well lit")
    if w["subject"] > 0.75:
        out.append("somebody is in it")
    elif w["subject"] > 0.4:
        out.append("something moves in it")
    elif w["movement"] > 0.5:
        out.append("much movement")
    text = ", ".join(out) or "the best that is left"
    return text + (", although it resembles another shot" if got["twin"] else "")


def montage(films, stills, times, wish=None, words=(), used=None, prints=None, missing=None, name="shot", tight=0.04, only=()):
    """Scenes for these times. Every file is shown once before one is shown again. only names files for a scene."""
    used, prints = [] if used is None else used, [] if prints is None else prints
    missing = {f["asset"] for f in films} if missing is None else missing
    spans, scenes, stills, last = list(zip(times, times[1:])), [], list(stills), None
    turn = max(1, round(len(spans) / len(stills))) if stills else 0
    for i, (a, b) in enumerate(spans):
        got = None
        still = stills and (not films or (len(spans) > 1 and (i % turn == turn // 2 and i > 0 or len(spans) - i <= len(stills) - 1)))
        asked = only[i] if i < len(only) else []
        if asked:  # The storyboard says what is seen here
            still = [k for k in asked if k in stills]
            stills = [*still, *(k for k in stills if k not in still)]
        those = [f for f in films if f["asset"] in asked] or films
        if films and not still:
            got = pick(those, b - a, used, prints, missing, last, wish(words[i]) if wish and i < len(words) and words[i] else None, hook=i == 0, tight=tight)
        if got:
            k = got["asset"]
            used.append((k, got["start"], got["start"] + b - a))
            prints.append(got["print"])
            missing.discard(k)
            scenes.append(dict(id=f"{name}{len(scenes) + 1}", kind="shot", asset=k, at=a, dur=b - a, start=got["start"], why=reason(got), score=got["score"]))
        elif stills:
            k = stills.pop(0)
            scenes.append(dict(id=f"{name}{len(scenes) + 1}", kind="still", asset=k, at=a, dur=b - a, start=0.0, why="a picture, with a slow push so that it does not stand still"))
        else:
            scenes.append(None)
        last = scenes[-1] and scenes[-1]["asset"]
    return scenes


def mixed(scenes):
    """The same shots in an order that shows one file as seldom twice in a row as possible.

    Only shots of the same length change places, so the cuts stay where they are. The first shot was
    chosen to open the film, and it stays."""
    rows = [i for i, s in enumerate(scenes) if s and s["kind"] == "shot"]
    name = lambda i: scenes[i]["asset"] if 0 <= i < len(scenes) and scenes[i] else None  # noqa: E731
    twice = lambda: sum(name(i) is not None and name(i) == name(i + 1) for i in range(len(scenes) - 1))  # noqa: E731
    parts = ("asset", "start", "why", "score")

    def swap(i, j):
        for f in parts:
            scenes[i][f], scenes[j][f] = scenes[j][f], scenes[i][f]

    now = twice()
    for _ in range(3 * len(rows)):
        best = None
        for i in rows[1:]:
            if not now or name(i) not in (name(i - 1), name(i + 1)):
                continue
            for j in rows[1:]:
                if name(i) != name(j) and abs(scenes[i]["dur"] - scenes[j]["dur"]) < 0.02:
                    swap(i, j)
                    n = twice()
                    swap(i, j)
                    if n < now and (best is None or (n, abs(i - j)) < best[0]):
                        best = (n, abs(i - j)), i, j
        if best is None:
            break
        swap(*best[1:])
        now = best[0][0]
    return scenes


def close(scenes, total, fixed):
    """Leave out times without footage. Later shots move up, or the last ones stay longer. (scenes, length)"""
    out, t = [], 0.0
    for s in scenes:
        if s:
            out.append({**s, "at": round(t, 6)})
            t += s["dur"]
    return out, round(min(total, t) if fixed else t, 6)


# ---------------------------------------------------------------- speech


def blocks(words, asset, length, pace="normal"):
    """What is said in one file, cut where the speaker pauses for long. Hesitations alone are left out."""
    rows, out, gap = [w for row in words for w in row], [], dict(calm=1.2, normal=0.8, fast=0.5)[pace]
    for a, b, text in rows:
        if out and (a - out[-1]["b"] <= gap or (out[-1]["b"] - out[-1]["a"] < 1.2 and a - out[-1]["b"] <= 2 * gap)):
            if a - out[-1]["b"] > 0.18 or out[-1]["text"][-1:] in ".!?":
                out[-1]["starts"].append(a)
            out[-1].update(b=b, text=out[-1]["text"] + " " + text.strip())
        else:
            out.append(dict(asset=asset, a=a, b=b, text=text.strip(), starts=[a]))
    plain = lambda s: {w.strip(".,!?;:-").casefold() for w in s.split()}  # noqa: E731
    out = [r for r in out if plain(r["text"]) - {"um", "uh", "erm", "umm", "uhh", "hm", "mm", ""}]
    for i, r in enumerate(out):  # A little air, but nothing of the neighbours
        r["from"] = max(0.0, r["a"] - 0.15, (r["a"] + out[i - 1]["b"]) / 2 if i else 0.0)
        r["to"] = min(length, r["b"] + 0.3, (r["b"] + out[i + 1]["a"]) / 2 if i + 1 < len(out) else length)
    return out


def speaks(words):
    """Real speech, and not a word or two that a recogniser imagines in noise."""
    rows = [w for row in words for w in row]
    return len(rows) >= 8 and sum(b - a for a, b, _ in rows) >= 2.5


def shortened(block, room):
    """As much of a block as fits, up to the end of a sentence or at least to a pause."""
    if block["to"] - block["from"] <= room:
        return block
    ends = [s for s in block["starts"] if s - block["from"] <= room and s > block["from"] + 1.0]
    return {**block, "to": ends[-1] - 0.05} if ends else None


def talk(said, films, stills, total, fixed, pace):
    """A film that somebody tells. Other pictures open and close it and cover the joins. (scenes, length)"""
    used, prints, scenes, extra = [], [], [], bool(films or stills)
    lead = OPEN[pace] if extra else 0.0
    if fixed and total < 3 * lead + 2:
        lead = 0.0
    room, chosen = (total - 2 * lead) if fixed else 1e9, []
    for block in said:
        part = shortened(block, room)
        if part is None and not chosen:  # Rather a cut in the sentence than nothing
            part = {**block, "to": block["from"] + max(1.0, room)}
        if part is None:
            break
        chosen.append(part)
        room -= part["to"] - part["from"]
        if part is not block or room < 0.8:
            break
    t, spare = lead, list(stills)
    if lead:
        scenes += montage(films, spare, [0.0, lead], used=used, prints=prints, name="shot")
        spare = [k for k in spare if not any(s and s["asset"] == k for s in scenes)]
    speech, starts = [], []
    for i, b in enumerate(chosen):
        size = b["to"] - b["from"]
        speech.append(dict(id=f"talk{i + 1}", kind="talk", asset=b["asset"], at=t, dur=size, start=b["from"], why="“" + " ".join(b["text"].split()[:9]) + "…”"))
        starts += [t + s - b["from"] for s in b["starts"] if b["from"] < s < b["to"] - 0.5]
        t += size
    begin, end, over = lead, t, []
    joins = [s["at"] for s in speech[1:] if s["asset"] == speech[0]["asset"]]
    size = min(3.0, max(1.8, OPEN[pace]))
    for j in [*joins, *starts]:  # First the joins, then the beginnings of sentences
        a = j - size * 0.4 if j in joins else j
        a, b = max(a, begin + 2.2), min(a + size, end - 1.2)
        if b - a < 1.4 or any(a < o["at"] + o["dur"] + 2.0 and b > o["at"] - 2.0 for o in over):
            continue
        got = montage([] if spare and len(over) % 2 else films, spare, [a, b], used=used, prints=prints, name="over")[0]
        if got:
            spare = [k for k in spare if k != got["asset"]]
            over.append(got)
    over = [{**o, "id": f"over{i + 1}", "layer": "over"} for i, o in enumerate(sorted(over, key=lambda o: o["at"]))]
    for i, s in enumerate(speech[1:], 1):  # A join that nothing covers looks intended when the size changes
        if not any(o["at"] < s["at"] - 0.05 and o["at"] + o["dur"] > s["at"] + 0.05 for o in over):
            s["closer"] = not speech[i - 1].get("closer", False)
    rest = max(lead, total - t) if fixed else lead
    if extra and rest >= LEAST:
        tail = montage(films, spare, [x + t for x in cuts(rest, pace)] if rest > 1.5 * PACE[pace] else [t, t + rest], used=used, prints=prints, name="last")
        for s in tail:
            if s:
                speech.append({**s, "at": round(t, 6)})
                t += s["dur"]
    scenes = [s for s in scenes if s]
    if lead and not scenes:  # Nothing was left to open with, so the speaker begins
        for s in [*speech, *over]:
            s["at"] -= lead
        t -= lead
    return [*scenes, *speech, *over], round(t, 6)


# ---------------------------------------------------------------- how a shot fills the picture


def framing(info, w, h, place=None):
    """(cover, crop centre or None, share that stays visible) for one source in this format."""
    here, there = info["width"] / info["height"], w / h
    share = min(here / there, there / here)
    if share > 0.72:
        return "cover", None, share
    scale = max(w / info["width"], h / info["height"])
    if place and scale <= 2.05:
        return "crop", place, share
    return "blur", None, share


def centre(data, a, b):
    """Where the main subject is between two moments, or None."""
    for name in ("faces", "moving"):
        rows = [r for r in data.get(name, ()) if a - 0.13 <= r["t"] < b]
        if len(rows) >= max(2, (b - a) * 1.2):
            size = np.array([r["box"][2] * r["box"][3] for r in rows]) + 1e-6
            x = np.array([r["box"][0] + r["box"][2] / 2 for r in rows])
            y = np.array([r["box"][1] + r["box"][3] / 2 for r in rows])
            if name == "moving" and x.std() > 0.18:  # It crosses the picture, so no crop holds it
                return None
            return round(float((x * size).sum() / size.sum()), 3), round(float((y * size).sum() / size.sum()), 3)
    return None


def light(data, a, b):
    """(brightness 0..255, red minus blue) of a stretch, from the measured colours."""
    rows = [r for r in data.get("motion", ()) if a - 0.13 <= r["t"] < b and r.get("histogram")]
    if not rows:
        return None
    h = np.mean([r["histogram"] for r in rows], axis=0).reshape(4, 4, 4)  # blue, green, red
    level = np.array([32.0, 96.0, 160.0, 224.0])
    blue, green, red = (h.sum(axis=ax) @ level / max(1e-6, h.sum()) for ax in ((1, 2), (0, 2), (0, 1)))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue, red - blue


def matching(looks):
    """Small corrections that bring shots closer together: {id: {exposure, temperature}}."""
    rows = {k: v for k, v in looks.items() if v}
    if len(rows) < 3:
        return {}
    bright, warm = (float(np.median([v[i] for v in rows.values()])) for i in (0, 1))
    out = {}
    for k, (y, w) in rows.items():
        e = 0.6 * math.log2(max(20.0, bright) / max(20.0, y))
        t = 0.5 * (warm - w) / 255 * 200  # TEMPERATURE 100 moves red and blue apart by half of the range
        fix = {}
        if abs(e) > 0.12:
            fix["exposure"] = round(max(-0.45, min(0.45, e)), 2)
        if abs(t) > 6:
            fix["temperature"] = round(max(-18.0, min(18.0, t)))
        if fix:
            out[k] = fix
    return out
