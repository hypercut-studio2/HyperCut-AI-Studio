"""WATCH: look at a whole film at once, any file, and tell an editor or an AI what happens in it.

An AI that edits cannot watch a film. It sees single pictures. Here every picture of the film is measured, not a few
samples of it, and the answer has two halves: a short report in words, and a few pictures that show sound and movement
over time (board.py). Everything in the report is a measurement of pixels or samples. The only guess is the speech,
which comes from a small model and can be wrong. What a picture means, and whether a moment moves somebody, is left
to whoever reads it."""

import math
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import av, cv2 as cv, numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfilt

from engine.audio import analyze_file, loudness
from engine.export import Cancelled
from engine.model import RATE, probe
from . import ear, index, motion

VERSION = 2  # Raise it when an answer changes, because answers are remembered
MOST, ALL = 3600, 20000  # Pictures that are measured. Of a longer film every second, third ... one
SIDE = 640  # Longer side of the pictures that are kept for the boards
NEAR = 0.045  # Seconds. Closer than this, a cut and a sound are felt as one
STRONG = 0.45  # Of the strongest hit


# ---------------------------------------------------------------- pictures


def decoded(path, a=0.0, b=None, rate=None, stop=None, zero=0.0):
    """(seconds, picture) of a file between two moments, at most rate a second. zero is the time of its first picture."""
    with av.open(str(path)) as f:
        s = f.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        if rate and float(s.average_rate or 0) > 2 * rate:
            s.codec_context.skip_frame = "NONREF"
        first, due = s.start_time or 0, a
        if a - zero > 1:
            f.seek(first + int((a - zero) / s.time_base), stream=s, backward=True)
        for picture in f.decode(s):
            if stop and stop():
                raise Cancelled("Nobody needs this measurement any more")
            t = zero + float(((picture.pts or 0) - first) * s.time_base)
            if t < a - 1e-6 or (rate and t < due - 1e-6):
                continue
            if b is not None and t >= b - 1e-6:
                return
            due = t + 0.9 / rate if rate else t
            yield round(t, 6), picture


def shrunk(picture, side):
    k = min(1.0, side / max(picture.width, picture.height))
    w, h = (max(2, round(v * k / 2) * 2) for v in (picture.width, picture.height))
    im = picture.reformat(w, h, "bgr24", interpolation="AREA").to_ndarray()
    turn = round((getattr(picture, "rotation", 0) or 0) / 90) % 4  # Phones store upright films lying down
    return np.ascontiguousarray(np.rot90(im, turn)) if turn else im


def together(old, new):
    """How the whole picture moved: [right, down, zoom, turn in degrees, share of details that agree]."""
    pts = cv.goodFeaturesToTrack(old, 150, 0.01, 6)
    if pts is None or len(pts) < 10:
        return [0.0] * 5
    nxt, ok, _ = cv.calcOpticalFlowPyrLK(old, new, pts, None, winSize=(21, 21), maxLevel=3)
    good = ok.ravel() == 1
    if good.sum() < 10:
        return [0.0] * 5
    m, inside = cv.estimateAffinePartial2D(pts[good], nxt[good], ransacReprojThreshold=1.5)
    if m is None:
        return [0.0] * 5
    h, w = new.shape
    move = m @ np.array([w / 2, h / 2, 1]) - [w / 2, h / 2]
    zoom, turn = float(np.hypot(m[0, 0], m[1, 0])), float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    return [float(move[0] / w), float(move[1] / h), zoom - 1, turn, float(inside.mean() * good.mean())]


def facts(old, gray, im, half):
    """What one picture is like, and what happened since the one before. Runs beside the decoder."""
    h, w = gray.shape
    change = float(cv.absdiff(old, gray).mean()) if old is not None else 0.0
    way = together(old, gray) if old is not None and change > 0.05 else [0.0, 0.0, 0.0, 0.0, 1.0]
    small = cv.resize(half, (64, 36), interpolation=cv.INTER_AREA).astype(np.float32)
    top, low = small.max(axis=2), small.min(axis=2)
    ch, cw = max(3, h // 24), max(3, w // 24)
    corners = [float(c.mean()) for c in (gray[:ch, :cw], gray[:ch, -cw:], gray[-ch:, :cw], gray[-ch:, -cw:])]
    code = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 82])[1]
    return (
        [change, float(gray.mean()), float(gray.std()), float(((top - low) / np.maximum(top, 24)).mean()), float(small[:, :, 2].mean() - small[:, :, 0].mean()), *corners, *way],
        cv.resize(gray, motion.SMALL, interpolation=cv.INTER_AREA),
        code,
    )


COLUMNS = "change light contrast colour warmth c0 c1 c2 c3 x y zoom turn sure".split()


def real(cuts, m, small, fps):
    """The cuts that are cuts. A flash or a blink in the middle of a shot looks like two of them, and two shots with
    the same colours look like one when only colours and large shapes are compared."""
    t, n = m["t"], len(m["t"])
    at = {bisect_left(t, c - 1e-6) for c in cuts}
    for i in range(3, n - 3):  # Nothing agrees with the picture before, while everything around agrees
        around = np.r_[i - 3 : i, i + 1 : i + 4]
        if i not in at and m["sure"][i] < 0.12 and (m["sure"][around] > 0.5).all() and m["change"][i] > 8 + 4 * m["change"][around].max():
            at.add(i)
    rows, out = sorted(k for k in at if 0 < k < n), []
    while rows:
        i, gone = rows[0], 0
        for count in range(len(rows), 0, -1):
            j = rows[count - 1]
            if t[j] - t[i] > 0.45:
                continue
            for back in (0, 1, 2, 4, max(5, round(0.1 * fps)), round(0.25 * fps)):  # The light may need a moment to come back
                k = min(n - 1, j + back)
                inside = slice(i, max(i + 1, k))
                paled = max(abs(float(m["light"][v]) - float(m["light"][i - 1])) for v in range(inside.start, inside.stop)) > 24
                if paled and back + j > i and index.structure_match(small[i - 1], small[k]) > 0.82 and abs(float(m["light"][k] - m["light"][i - 1])) < 14:
                    gone = count
                    break
            if gone:
                break
        if not gone:
            out.append(round(float(t[i]), 6))
        rows = rows[max(1, gone) :]
    return out


def left_over(small, i, j):
    """What a mixture of the first and the last picture does not explain of those between, 0 to 1 and more. Of 10
    changes in a real recording the 3 dissolves had 0.36 to 0.48, and the 7 camera moves 0.57 to 1.44."""
    first, way = small[i].astype(np.float32), small[j].astype(np.float32) - small[i]
    power, size = float((way * way).sum()), float(np.abs(way).mean())
    if j - i < 3 or size < 1:
        return 1.0
    rows = [(float(((small[k] - first) * way).sum()) / power, k) for k in range(i + 1, j)]
    middle = [(u, k) for u, k in rows if 0.25 < u < 0.75] or rows
    return float(np.mean([np.abs(small[k] - first - u * way).mean() for u, k in middle])) / size


def leaps(small, i, j):
    """The largest step from one picture to the next, as a share of the whole change, for the middle one of all points.
    In a dissolve every point walks slowly from one picture to the other. When things or the camera move fast, it jumps:
    2 dissolves between moving shots of a game had 0.45 and 0.55, and 8 quick turns that look alike 0.79 to 1.13."""
    rows = np.array(small[i : j + 1]).astype(np.float32).reshape(j - i + 1, -1)
    way = np.abs(rows[-1] - rows[0])
    on = way > 12
    return float(np.median(np.abs(np.diff(rows[:, on], axis=0)).max(axis=0) / way[on])) if on.sum() > 20 and j > i else 1.0


def look(path, info, a, b, stop=None, progress=None, zero=0.0, full=False):
    """Every picture between a and b, measured, and kept as a small JPEG."""
    fps, size = info["fps"] or 30, info["width"] * info["height"]
    step = max(1, math.ceil((b - a) * fps / (ALL if full else MOST) - 1e-6))
    rate = fps / step if step > 1 else None
    area = math.sqrt(256 * 144)
    times, waiting, done = [], deque(), []

    def rows(pool):
        old = None
        for n, (t, picture) in enumerate(decoded(path, a, b, rate, stop, zero)):
            im = shrunk(picture, SIDE)
            half = cv.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv.INTER_AREA) if min(im.shape[:2]) > 300 else im  # Halves are quick to make
            k = math.sqrt(im.shape[1] / im.shape[0])
            gray = cv.cvtColor(cv.resize(half, (round(area * k), round(area / k)), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            times.append(t)
            waiting.append(pool.submit(facts, old, gray, im, half))
            old = gray
            while len(waiting) > 16:
                done.append(waiting.popleft().result())
            if progress and n % 30 == 0:
                progress(min(0.99, (t - a) / max(1e-6, b - a)))
            yield t, cv.resize(half, (256, 144), interpolation=cv.INTER_AREA), None

    with ThreadPoolExecutor(2 if size > 4e6 else 3) as pool:
        found = index.measure(rows(pool), b, False, fps / step, light=True)
        done += [w.result() for w in waiting]
    if not times:
        raise ValueError("There are no pictures in this stretch")
    m = {k: np.array([r[0][i] for r in done]) for i, k in enumerate(COLUMNS)}
    m["t"] = np.array(times)
    cuts = real([s["start"] for s in found["shots"][1:]], m, [r[1] for r in done], fps / step)
    blends, starts = motion.Blends(min(fps / step, 120)), set(cuts)
    for i, t in enumerate(times):
        if t in starts:
            blends.cut()
        blends.add(t, done[i][1])  # Shots that move can dissolve too. Movement alone is ruled out below
    small, mixed = [r[1] for r in done], []
    for e in blends.found:
        i, j = (min(len(times) - 1, bisect_left(times, e[k] - 1e-6)) for k in ("start", "end"))
        if e["kind"] != "dissolve" or (left_over(small, i, j) < 0.6 and leaps(small, i, j) < 0.67):
            mixed.append(e)
    joins = sorted([*cuts, *(round((e["start"] + e["end"]) / 2, 3) for e in mixed if e["kind"] == "dissolve" and all(abs(c - e["start"]) > 0.05 and not e["start"] <= c <= e["end"] for c in cuts))])
    return dict(m=m, cuts=cuts, joins=joins, odd=found["odd_frames"], blends=mixed, small=small, thumbs=[r[2] for r in done], fps=fps / step, every=step)


def runs(on, least=1, gap=0):
    """[(first, last)] of the stretches in which on is true. Short breaks are closed."""
    out = []
    for i in np.flatnonzero(on):
        if out and i - out[-1][1] <= gap + 1:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [(x, y) for x, y in out if y - x + 1 >= least]


def travel(speed, fps, slow, least, still):
    """Stretches in which something moves one way: [(first, last, whole way, highest speed a second)]."""
    out, calm = [], uniform_filter1d(speed, max(1, round(0.07 * fps) | 1), mode="constant") * fps
    for sign in (1, -1):
        for x, y in runs(sign * calm > slow, max(2, round(0.05 * fps)), round(0.05 * fps)):
            way = float(speed[x : y + 1].sum())
            if sign * way > least and not still[x : y + 1].all():
                out.append((x, y, way, float(np.abs(calm[x : y + 1]).max())))
    return sorted(out)


def bare(code):
    """Whether a black corner is empty frame. An empty place ends at straight, hard edges. The tube of a scope, a
    vignette or something dark in front of the camera ends round or softly."""
    im = cv.imdecode(code, cv.IMREAD_GRAYSCALE)
    h, w = im.shape
    count, parts = cv.connectedComponents((im < 10).astype(np.uint8), connectivity=4)
    for k in {int(parts[y, x]) for y in (1, h - 2) for x in (1, w - 2)} - {0}:
        part = (parts == k).astype(np.uint8)
        near, far = ((cv.dilate(part, np.ones((v + 4, v + 4), np.uint8)) > 0) & (cv.dilate(part, np.ones((v, v), np.uint8)) == 0) for v in (5, 17))
        if not far.any() or float(np.median(im[far])) < 20 or float(np.median(im[near])) < max(20, 0.7 * float(np.median(im[far]))):
            continue  # Darkness that fades away, or a dark thing in a dark place
        whole = straight = 0.0
        for line in cv.findContours(part, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)[0]:
            at = line[:, 0]
            inner = (at[:, 0] > 1) & (at[:, 0] < w - 2) & (at[:, 1] > 1) & (at[:, 1] < h - 2)
            if not inner.any() or len(at) < 12:
                continue
            start = 0 if inner.all() else int(np.flatnonzero(~inner)[0])  # Begin at the edge of the frame, so that no edge is torn
            at, inner = np.roll(at, -start, axis=0), np.roll(inner, -start)
            sides = []
            for u, v in runs(inner, 6, 2):
                bend = cv.approxPolyDP(at[u : v + 1].reshape(-1, 1, 2), 2.5, False)[:, 0].astype(float)
                sides += [float(s) for s in np.hypot(*np.diff(bend, axis=0).T)]
            whole += sum(sides)
            straight += sum(sorted(sides, reverse=True)[: 4 if inner.all() else 2])
        if whole > 0.08 * min(h, w) and straight > 0.85 * whole:
            return True
    return False


def happenings(seen, a, b):
    """Everything that moves, stops, flashes or goes dark, as rows with a time, a kind and words for it."""
    m, fps, out = seen["m"], seen["fps"], []
    t, n = m["t"], len(m["t"])
    frame = 1 / fps

    def add(kind, i, j, weight, words, **more):
        out.append(dict(kind=kind, start=round(float(t[i]), 3), end=round(float(min(b, t[j] + frame)), 3), weight=round(float(weight), 2), words=words, **more))

    first = [0, *(bisect_left(t, c - 1e-6) for c in seen["cuts"]), n]
    normal = max(0.4, float(np.median(m["change"][m["change"] > 0.05])) if (m["change"] > 0.05).any() else 0.4)
    still = m["change"] < min(0.3, 0.12 * normal)
    trust = m["sure"] > 0.42
    for i, j in zip(first, first[1:]):
        if j - i < 3:
            continue
        s = slice(i + 1, j)  # The step into a shot is the cut and no movement
        keep = trust[s]
        z = np.where(keep, np.log(np.maximum(0.2, 1 + m["zoom"][s])), 0)
        x, y, turn = (np.where(keep, m[k][s], 0) for k in ("x", "y", "turn"))
        stop = still[s]
        shaken = np.zeros(j - i - 1, bool)
        wide = max(3, round(0.15 * fps) | 1)
        for v in (x, y):
            fast = v - uniform_filter1d(v, wide, mode="nearest")
            sign = np.sign(np.where(np.abs(fast) > 0.0018, fast, 0))
            flips = np.r_[False, sign[1:] * sign[:-1] < 0]
            size = max(4, round(0.22 * fps))
            dense = size * uniform_filter1d(flips.astype(float), size, mode="constant")
            strength = np.sqrt(np.maximum(0, uniform_filter1d(fast**2, size, mode="nearest")))
            shaken |= (dense >= 2.9) & (strength > 0.003)
        for u, v in runs(shaken, max(3, round(0.1 * fps)), round(0.1 * fps)):
            power = float(np.hypot(x[u : v + 1], y[u : v + 1]).max())
            add("shake", i + 1 + u, i + 1 + v, min(3, 40 * power + 0.5), f"shake, up to {100 * power:.1f}% of the picture")
        for u, v, way, top in travel(z, fps, 0.05, 0.03, stop):
            part, kind = 100 * (math.exp(abs(way)) - 1), "in" if way > 0 else "out"
            quick = top > 0.55
            add("zoom", i + 1 + u, i + 1 + v, min(3, 0.5 + 2 * top) if quick else 0.4, f"{'fast ' if quick else 'slow ' if top < 0.12 else ''}zoom {kind} by {part:.0f}%", quick=quick, way=kind)
        for values, names in ((x, ("right", "left")), (y, ("down", "up"))):
            for u, v, way, top in travel(values, fps, 0.12, 0.06, stop):
                if shaken[u : v + 1].mean() > 0.6:
                    continue
                quick, name = top > 1.2, names[way < 0]
                add("slide", i + 1 + u, i + 1 + v, min(3, 0.5 + top) if quick else 0.35, f"{'whips' if quick else 'moves'} {name} by {100 * abs(way):.0f}% of the picture", quick=quick, way=name)
        for u, v, way, top in travel(turn, fps, 7.0, 2.5, stop):
            quick = top > 60
            add("turn", i + 1 + u, i + 1 + v, 1.5 if quick else 0.5, f"{'spins' if quick else 'tilts'} by {abs(way):.0f} degrees", quick=quick)
        quiet = runs(stop, max(3, round(0.1 * fps)))
        if len(quiet) == 1 and quiet[0][1] - quiet[0][0] + 1 >= 0.92 * len(stop):
            add("still", i, j - 1, 0.1, "a still picture")
        else:
            for u, v in quiet:
                add("freeze", i + 1 + u, i + 1 + v, 1.0, f"stands still for {(v - u + 1) / fps:.2f} s")
    light, dark = m["light"], (m["light"] < 9) & (m["contrast"] < 7)
    for u, v in runs(dark, 1, 1):
        add("black", u, v, 0.8, f"black for {(v - u + 1) / fps:.2f} s")
    longest = max(2, round(0.5 * fps))
    padded = np.r_[light[0], light, light[-1]]
    for sign, kind in ((1, "flash"), (-1, "dip")):
        peaks, p = find_peaks(sign * padded, prominence=26, width=(None, longest), rel_height=0.5, plateau_size=(None, longest))
        for k, power, left, right in zip(peaks - 1, p["prominences"], p["left_ips"] - 1, p["right_ips"] - 1):
            left, right, k = max(0, int(round(left))), min(n - 1, int(round(right))), int(np.clip(k, 0, n - 1))
            if dark[left : right + 1].any() or (sum(left - 1 <= c <= right + 2 for c in first[1:-1]) > 1):
                continue  # Darkness is told already, and a short bright shot is no flash
            word = "flash" if kind == "flash" else "dark blink"
            add(kind, left, right, 1 + power / 80, f"{word}, light {'+' if sign > 0 else '-'}{power / 2.55:.0f}%", peak=round(float(t[k]), 3))
    for e in seen["blends"]:
        i, j = (min(n - 1, bisect_left(t, e[k] - 1e-6)) for k in ("start", "end"))
        add("blend", i, j, 0.6, {"fade_in": "fades in", "fade_out": "fades out"}.get(e["kind"], "one picture dissolves into the next"), way=e["kind"])
    # A corner that turns black for a moment while the rest does not: the picture did not fill the frame.
    c = np.stack([m[k] for k in ("c0", "c1", "c2", "c3")])
    for i, j in zip(first, first[1:]):
        if j - i < 4:
            continue
        part, bright = c[:, i:j], ~dark[i:j] & (light[i:j] > 40)
        usual = np.median(part, axis=1) > 25
        open_ = ((part < 3) & usual[:, None]).any(axis=0) & bright
        for u, v in runs(open_, 1, 1):
            if v - u + 1 < 0.4 * (j - i) and 2 * sum(bare(seen["thumbs"][i + k]) for k in (u, (u + v) // 2, v)) > 3:
                add("corner", i + u, i + v, 0.3, "a corner of the frame is empty")
    for o in seen["odd"]:
        i = min(n - 1, bisect_left(t, o - 1e-6))
        add("odd", i, i, 0.5, "one single picture that fits neither side")
    return sorted(out, key=lambda e: (e["start"], e["end"]))


# ---------------------------------------------------------------- sound


def hear(path, info, a, b, zero=0.0):
    """The sound between a and b: level of three ranges every 10 ms, hits, beats, loudness."""
    lag = zero + (info.get("audio_start", 0) or 0)

    def work(x):
        whole = ear.study(x)
        lo, hi = (int(np.clip(round((v - lag) * RATE), 0, len(x))) for v in (a, b))
        part = x[lo:hi]
        n = round((b - a) * 100) + 1
        bands = np.zeros((3, n), np.float32)
        if len(part) < RATE // 20:
            return None
        mono = part.mean(axis=1)
        shift = max(0, round((lag - a) * 100))
        for i, sos in enumerate((butter(2, 180, "low", fs=RATE, output="sos"), butter(2, [180, 3000], "band", fs=RATE, output="sos"), butter(2, 3000, "high", fs=RATE, output="sos"))):
            y = sosfilt(sos, mono)
            y = y[: len(y) // 480 * 480].reshape(-1, 480)
            level = np.sqrt((y**2).mean(axis=1))[: n - shift]
            bands[i, shift : shift + len(level)] = level
        peak = float(np.abs(part).max())
        tail = mono[-RATE // 25 :]
        return dict(bands=bands, loud=loudness(part), peak=round(20 * math.log10(max(1e-5, peak)), 1),
                    clipped=int((np.abs(part) >= 0.9995).sum()), tail=float(np.sqrt((tail**2).mean())), study=whole)  # fmt: skip

    s = analyze_file(path, work)
    if s is None:
        return None
    if s["peak"] < -70:
        return dict(silent=True)
    whole = ear.moved(s.pop("study"), lag) if lag else s.pop("study")
    pulse = whole["pulse"]
    inside = lambda v: a - 1e-6 <= v < b  # noqa: E731
    s.update(hits=[h for h in whole["hits"] if inside(h[0])], beats=[v for v in pulse["beats"] if inside(v)] if pulse else [],
             bars=[v for v in pulse["bars"] if inside(v)] if pulse else [], bpm=pulse and pulse["bpm"], clear=pulse and pulse["clear"])  # fmt: skip
    return s


def rise(values, step, size):
    """Where a curve climbs most: (seconds after the start, mean before, mean after)."""
    n = max(1, round(size / step))
    if len(values) < 3 * n:
        return None
    s = np.r_[0, np.cumsum(values)]
    k = np.arange(n, len(values) - n + 1)
    before, after = (s[k] - s[k - n]) / n, (s[k + n] - s[k]) / n
    i = int(np.argmax(after - before))
    return float(k[i] * step), float(before[i]), float(after[i])


# ---------------------------------------------------------------- together


def nearest(times, t):
    if not len(times):
        return None
    i = bisect_left(times, t)
    return min(times[max(0, i - 1) : i + 1], key=lambda v: abs(v - t))


def matched(times, targets, length):
    """How many moments lie on a sound, and how many would by luck alone."""
    if not times or not targets:
        return None
    off = [t - nearest(targets, t) for t in times]
    grid = np.zeros(max(1, math.ceil(length * 1000)), bool)
    for v in targets:
        grid[max(0, int((v - NEAR) * 1000)) : max(0, int((v + NEAR) * 1000))] = True
    return dict(on=sum(abs(o) <= NEAR for o in off), of=len(times), luck=round(float(grid.mean()), 2), off=[round(1000 * o) for o in off])


def shots_of(seen, events, heard, words, a, b, names=None):
    m, edges, out = seen["m"], [a, *seen["joins"], b], []
    for n, (u, v) in enumerate(zip(edges, edges[1:]), 1):
        on = (m["t"] >= u - 1e-6) & (m["t"] < v - 1e-6)
        inside = m["change"][on][1:]
        row = dict(shot=n, start=round(u, 3), end=round(v, 3), seconds=round(v - u, 3), movement=round(float(inside.mean() / 2.55), 2) if len(inside) else 0.0,
                   light=round(float(m["light"][on].mean() / 2.55)) if on.any() else 0, colour=round(100 * float(m["colour"][on].mean())) if on.any() else 0)  # fmt: skip
        row["happens"] = [dict(at=e["start"], to=e["end"], what=e["words"]) for e in events if u - 1e-6 <= e["start"] < v - 1e-6 and e["kind"] != "odd"]
        if heard and n > 1 and u in seen["cuts"]:
            for key, times in (("beat_ms", heard["beats"]), ("hit_ms", [h[0] for h in heard["hits"] if h[1] >= STRONG])):
                near = nearest(times, u)
                if near is not None and abs(near - u) < 0.25:
                    row[key] = round(1000 * (u - near))
        said = " ".join(w[2].strip() for w in words if u - 1e-6 <= w[0] < v - 1e-6)
        if said:
            row["said"] = said
        if names:
            row["clips"] = names(u, v)
        out.append(row)
    return out


def highlights(seen, events, heard, a, b, most=6):
    """The moments at which most happens at once. They are shown picture by picture."""
    m, rows = seen["m"], []
    strength = np.percentile(m["change"], 95) + 1e-6
    for c in seen["cuts"]:
        i = min(len(m["t"]) - 1, bisect_left(m["t"], c - 1e-6))
        rows.append((c, 0.8 + 0.3 * min(2.0, float(m["change"][i] / strength)), "cut"))
    rows += [(e.get("peak", e["start"]), e["weight"], e["words"]) for e in events if e["kind"] not in ("still", "odd", "corner") and e["weight"] >= 0.5]
    if heard:
        rows += [(h[0], 1.1 * h[1], "hit in the sound") for h in heard["hits"] if h[1] >= STRONG]
    spots = []
    for t, _, _ in rows:
        near = [r for r in rows if abs(r[0] - t) <= 0.12]
        spots.append((sum(r[1] for r in near), t, [r[2] for r in sorted(near, key=lambda r: -r[1])]))
    chosen = []
    for power, t, what in sorted(spots, reverse=True):
        if all(abs(t - c["at"]) >= 0.6 for c in chosen):
            chosen.append(dict(at=round(t, 3), power=round(power, 1), what=list(dict.fromkeys(what))[:4]))
        if len(chosen) == most:
            break
    return sorted(chosen, key=lambda c: c["at"])


def advice(info, seen, events, heard, shots, a, b, whole):
    """(faults, questions). Faults are measured. Questions are things an editor may want on purpose."""
    faults, ask, m, length = [], [], seen["m"], b - a
    kinds = lambda *k: [e for e in events if e["kind"] in k]  # noqa: E731
    say = lambda at, text: faults.append(dict(at=round(at, 3), message=text))  # noqa: E731
    for e in kinds("black"):
        if e["start"] > a + 0.05 and e["end"] < b - 0.05 and e["end"] - e["start"] < 0.12:
            say(e["start"], f"The picture is black for {round((e['end'] - e['start']) * seen['fps'])} frame(s)")
        elif e["start"] <= a + 0.05 and whole and e["end"] - a > 0.4:
            say(e["start"], f"It begins with {e['end'] - a:.1f} s of black")
        elif e["end"] >= b - 0.05 and whole and b - e["start"] > 1.5:
            say(e["start"], f"It ends with {b - e['start']:.1f} s of black")
    for e in kinds("corner"):
        say(e["start"], f"A corner of the frame is empty until {e['end']:.2f} s, so the picture moved or turned too far")
    for e in kinds("odd"):
        if any(abs(f["at"] - e["start"]) < 1.5 / seen["fps"] for f in faults):
            continue  # It is told already what is odd about it
        say(e["start"], "One single picture fits neither the one before nor the one after")
    short = [s for s in shots if s["seconds"] < 2.5 / seen["fps"] and len(shots) > 1]
    for s in short[:4]:
        say(s["start"], f"Shot {s['shot']} lasts only {s['seconds'] * 1000:.0f} ms")
    lights = [e.get("peak", e["start"]) for e in kinds("flash")]
    crowded = next((t for i, t in enumerate(lights) if len(lights) > i + 3 and lights[i + 3] - t < 1.0), None)
    if crowded is not None:
        say(crowded, "More than three flashes within a second. That is unsafe for people with epilepsy")
    if info["audio"] and heard and not heard.get("silent"):
        if heard["peak"] > -0.3:
            say(a, f"The sound peaks at {heard['peak']:.1f} dB. Leave about 1 dB of room")
        if whole and heard["tail"] > 0.05:
            say(b, "The sound is cut off at the end while it is still loud")
        quiet = heard["bands"].sum(axis=0) < 10 ** (-55 / 20)
        for u, v in runs(quiet, 80, 3):
            if u > 5 and v < len(quiet) - 6:
                say(a + u / 100, f"Silence for {(v - u + 1) / 100:.1f} s in the middle")
        hits = [h[0] for h in heard["hits"] if h[1] >= STRONG]
        misses = [s for s in shots if NEAR * 1000 < abs(s.get("hit_ms", 999)) <= 110 and abs(s.get("beat_ms", 999)) > NEAR * 1000]
        if misses:
            ask.append("Just beside a strong sound: " + ", ".join(f"cut at {s['start']:.2f} s ({s['hit_ms']:+d} ms)" for s in misses[:6]) + ". Meant?")
        if hits:
            big = max((h for h in heard["hits"] if h[1] >= STRONG), key=lambda h: h[1])
            near = [e for e in events if e["weight"] >= 0.8 and abs(e.get("peak", e["start"]) - big[0]) < 0.12] or [c for c in seen["cuts"] if abs(c - big[0]) < 0.08]
            if not near:
                ask.append(f"The strongest hit of the sound, at {big[0]:.2f} s, has no answer in the picture")
    elif not info["audio"] or heard is None or heard.get("silent"):
        ask.append("The film has no sound")
    if whole:
        first = min([*seen["cuts"][:1], *[e["start"] for e in events if e["weight"] >= 0.8], b])
        if first - a > 2.5 and length > 6:
            ask.append(f"Nothing changes in the picture before {first:.1f} s. Does the opening give a reason to stay?")
    kept = [e for e in events if e["weight"] >= 0.8 and e["kind"] in ("zoom", "slide", "shake", "flash", "freeze", "turn")]
    for kind in {e["kind"] for e in kept}:
        same = [e for e in kept if e["kind"] == kind]
        if len(same) >= 5 and len(same) >= 0.6 * len(kept):
            ask.append(f"{len(same)} of {len(kept)} strong effects are of one kind ({kind}). Would one of them say more if it were different?")
    lengths = [s["seconds"] for s in shots]
    if len(lengths) >= 6:
        spread = float(np.std(lengths) / np.mean(lengths))
        if spread < 0.22:
            ask.append(f"All shots are nearly the same length (about {np.mean(lengths):.2f} s). Is there a place that should breathe?")
    if len(lengths) >= 5 and whole and lengths[-1] < 0.8 * float(np.median(lengths)) and not kinds("blend", "black"):
        ask.append(f"The last shot lasts {lengths[-1]:.2f} s, shorter than most. Can the ending be felt?")
    if (m["change"][1:] < 0.02).mean() > 0.3 and not kinds("still") and len(m["t"]) > 20:
        ask.append(f"{100 * (m['change'][1:] < 0.02).mean():.0f}% of the pictures repeat the one before, so the footage has fewer pictures a second than the file")
    return faults, ask


def watch(path, a=None, b=None, speech=None, names=None, stop=None, progress=None, zero=0.0, full=False, end=None):
    """Everything about a film or a stretch of it. The pictures are in seen["thumbs"] as JPEG.

    zero and end tell where the file lies in a longer film, when it is only a part of one."""
    info = probe(path)
    if not info["width"] or info["still"]:
        raise ValueError("There are no moving pictures in this file")
    last = zero + info["duration"]
    a, b = max(zero, a or 0.0), min(last, last if b is None else b)
    if b - a < 2 / (info["fps"] or 30):
        raise ValueError("Name two times inside the film, at least two pictures apart")
    whole = a <= 0.05 and b >= (end or last) - 0.05
    seen = look(path, info, a, b, stop, progress, zero, full)
    heard = hear(path, info, a, b, zero) if info["audio"] else None
    if heard and heard.get("silent"):
        heard = None
    events = happenings(seen, a, b)
    words, told = [], "not listened for"
    if heard and (speech or (speech is None and b - a <= 240)):
        from .subject import model_path

        if model_path("tiny") is None:
            told = "the speech model is not installed"
        else:
            rows = index.transcript(path)
            words = [w for r in rows for w in ([zero + x, zero + y, z] for x, y, z in (r["words"] or [[r["start"], r["end"], r["text"]]])) if a <= w[0] < b]
            told = "found by a small model, so names and single words can be wrong" if words else "none found"
    shots = shots_of(seen, events, heard, words, a, b, names)
    moments = highlights(seen, events, heard, a, b)
    faults, ask = advice(info, seen, events, heard, shots, a, b, whole)
    m, lengths, minutes = seen["m"], [s["seconds"] for s in shots], (b - a) / 60
    moving = m["change"].copy()
    for c in seen["cuts"]:
        moving[min(len(moving) - 1, bisect_left(m["t"], c - 1e-6))] = 0
    facts_ = dict(
        size=f"{info['width']}x{info['height']}", fps=round(info["fps"] or 0, 3), start=round(a, 3), end=round(b, 3), seconds=round(b - a, 3), pictures=len(m["t"]), every=seen["every"],
        shots=len(shots), cuts_per_minute=round(len(seen["joins"]) / minutes, 1), shortest=min(lengths), typical=round(float(np.median(lengths)), 3), longest=max(lengths),
        movement=round(float(moving.mean() / 2.55), 2), light=round(float(m["light"].mean() / 2.55), 1), contrast=round(float(m["contrast"].mean() / 2.55), 1), colour=round(100 * float(m["colour"].mean()), 1),
        warmth=round(float(m["warmth"].mean() / 2.55), 1),
        effects={k: sum(e["kind"] == k and (k in ("flash", "freeze", "shake") or e.get("quick", True)) for e in events) for k in ("flash", "shake", "zoom", "slide", "turn", "freeze", "blend")},
    )  # fmt: skip
    if heard:
        strong = [h[0] for h in heard["hits"] if h[1] >= STRONG]
        level = heard["bands"].sum(axis=0)
        up = rise(20 * np.log10(np.maximum(level, 1e-3)), 0.01, min(1.5, (b - a) / 6))
        facts_["sound"] = dict(loudness=heard["loud"], peak=heard["peak"], bpm=heard["bpm"], beat_clear=heard["clear"], hits=len(heard["hits"]), strong_hits=len(strong))
        if up and up[2] - up[1] > 4:
            facts_["sound"].update(biggest_rise=round(a + up[0], 2), rise_db=round(up[2] - up[1], 1))
        shift = lambda v: [x - a for x in v]  # noqa: E731
        facts_["cuts_on_hits"] = matched(shift(seen["cuts"]), shift(strong), b - a)
        facts_["cuts_on_beats"] = matched(shift(seen["cuts"]), shift(heard["beats"]), b - a)
    return dict(facts=facts_, shots=shots, events=events, moments=moments, faults=faults, questions=ask, words=[[round(w[0], 2), round(w[1], 2), w[2]] for w in words], speech=told, seen=seen, heard=heard)


# ---------------------------------------------------------------- words


def share(x):
    return f"{x['on']} of {x['of']} (by luck it would be about {round(x['luck'] * x['of'])})"


def report(r, name, pictures=(), closer=None):
    """The answer as a short text that any AI and any person can read."""
    f, s, out = r["facts"], r["facts"].get("sound"), []
    w, h = map(int, f["size"].split("x"))
    form = "upright" if h > w else "square" if h == w else "wide"
    out.append(f"# What happens in {name}\n")
    out.append(f"{f['seconds']:.2f} s ({f['start']:.2f} to {f['end']:.2f}), {f['size']} {form}, {f['fps']:g} pictures a second. " + (f"All {f['pictures']} pictures were measured." if f["every"] == 1 else f"The film is long, so {f['pictures']} pictures were measured, one of every {f['every']}. A shorter stretch or --full measures all of them."))
    if pictures:
        out += ["\n## Look at these pictures\n", *(f"- `{p}`: {what}" for p, what in pictures)]
    out.append("\n## In short\n")
    out.append(f"- **Cutting:** {f['shots']} shot(s), {f['cuts_per_minute']:g} cuts a minute. Shortest {f['shortest']:.2f} s, typical {f['typical']:.2f} s, longest {f['longest']:.2f} s.")
    names = dict(flash="flashes", shake="shakes", zoom="fast zooms", slide="whips", turn="spins", freeze="freezes", blend="dissolves or fades")
    out.append("- **Effects:** " + (", ".join(f"{v} {names[k]}" for k, v in f["effects"].items() if v) or "none of flash, shake, fast zoom, whip, spin, freeze or dissolve") + ".")
    out.append(f"- **Picture:** movement {f['movement']:.1f}% a picture, light {f['light']:.0f}%, contrast {f['contrast']:.0f}%, colour {f['colour']:.0f}%, {'warm' if f['warmth'] > 3 else 'cool' if f['warmth'] < -3 else 'neutral'}.")
    if s:
        out.append(f"- **Sound:** {s['loudness'] if s['loudness'] is not None else '?'} LUFS, peak {s['peak']:g} dB, " + (f"{s['bpm']:g} beats a minute (clearness {s['beat_clear']:g} of 1), " if s["bpm"] else "no steady beat, ") + f"{s['strong_hits']} strong hits." + (f" It rises most at {s['biggest_rise']:.2f} s, by {s['rise_db']:.0f} dB." if "biggest_rise" in s else ""))
        lines = [f"on a strong hit {share(f['cuts_on_hits'])}" if f.get("cuts_on_hits") else "", f"on the beat {share(f['cuts_on_beats'])}" if f.get("cuts_on_beats") else ""]
        if any(lines):
            out.append("- **Cuts and sound:** " + ", ".join(x for x in lines if x) + ".")
    else:
        out.append("- **Sound:** none.")
    out.append(f"- **Speech:** {r['speech']}.")
    if r["faults"]:
        out += ["\n## Faults\n", *(f"- {x['at']:.2f} s: {x['message']}." for x in r["faults"][:12])]
        if len(r["faults"]) > 12:
            out.append(f"- and {len(r['faults']) - 12} more")
    if r["questions"]:
        out += ["\n## Worth a question\n", *(f"- {x}" for x in r["questions"])]
    if r["moments"]:
        out += ["\n## The strongest moments\n", *(f"- {x['at']:.2f} s: {', '.join(x['what'])}." for x in r["moments"])]
    out.append("\n## Shot by shot\n")
    rows, most = r["shots"], 60
    for x in rows[:most]:
        bits = [f"movement {x['movement']:.1f}%", f"light {x['light']}%"]
        if "hit_ms" in x and abs(x["hit_ms"]) <= 110:
            bits.append(f"cut {x['hit_ms']:+d} ms from a hit")
        elif "beat_ms" in x:
            bits.append(f"cut {x['beat_ms']:+d} ms from the beat")
        if x.get("clips"):
            bits.append("clips " + ", ".join(x["clips"]))
        line = f"- **{x['shot']}** {x['start']:.2f} to {x['end']:.2f} ({x['seconds']:.2f} s): " + ", ".join(bits) + "."
        done = [f"{e['at']:.2f} {e['what']}" for e in x["happens"][:6]]
        if done:
            line += " " + "; ".join(done) + (f"; {len(x['happens']) - 6} more" if len(x["happens"]) > 6 else "") + "."
        if x.get("said"):
            line += f" Said: \"{x['said'][:240]}\""
        out.append(line)
    if len(rows) > most:
        out.append(f"- and {len(rows) - most} more shots")
    if closer and r["moments"]:
        out += ["\n## Look closer\n", "Every picture of a short stretch: " + ", ".join(f"`{closer(x)}`" for x in sorted(r["moments"], key=lambda x: -x["power"])[:3])]
    out.append("\nMeasured from pixels and samples. Nobody has heard the music or felt the film: what it means is for you to judge from the pictures, and for a person to confirm.")
    return "\n".join(out) + "\n"


def compared(x, y, first, second):
    """Two films as one table, and what the first would have to change to come closer to the second."""
    f, g = x["facts"], y["facts"]
    get = lambda r, k: r["sound"].get(k) if r.get("sound") else None  # noqa: E731
    rate = lambda r, k: round(60 * r["effects"][k] / r["seconds"], 1)  # noqa: E731
    on = lambda r, k: None if not r.get(k) else round(100 * r[k]["on"] / r[k]["of"])  # noqa: E731
    rows = [
        ("Length, s", f["seconds"], g["seconds"], None), ("Cuts a minute", f["cuts_per_minute"], g["cuts_per_minute"], ("Cut more often", "Hold shots longer")),
        ("Typical shot, s", f["typical"], g["typical"], None), ("Longest shot, s", f["longest"], g["longest"], None),
        ("Movement, % a picture", f["movement"], g["movement"], ("More movement inside the shots", "Calmer pictures")),
        *((f"{n} a minute", rate(f, k), rate(g, k), (f"More {n.lower()}", f"Fewer {n.lower()}")) for k, n in (("flash", "Flashes"), ("shake", "Shakes"), ("zoom", "Fast zooms"), ("slide", "Whips"), ("turn", "Spins"), ("freeze", "Freezes"), ("blend", "Dissolves"))),
        ("Light, %", f["light"], g["light"], ("Brighter", "Darker")), ("Contrast, %", f["contrast"], g["contrast"], ("More contrast", "Softer contrast")),
        ("Colour, %", f["colour"], g["colour"], ("Stronger colours", "Quieter colours")), ("Warmth", f["warmth"], g["warmth"], ("Warmer", "Cooler")),
        ("Loudness, LUFS", get(f, "loudness"), get(g, "loudness"), ("Louder", "Quieter")), ("Beats a minute", get(f, "bpm"), get(g, "bpm"), None),
        ("Cuts on a strong hit, %", on(f, "cuts_on_hits"), on(g, "cuts_on_hits"), ("Put more cuts on strong hits", None)),
    ]  # fmt: skip
    small = {"Light, %": 5, "Contrast, %": 3, "Colour, %": 6, "Warmth": 4, "Loudness, LUFS": 2, "Cuts on a strong hit, %": 20, "Movement, % a picture": 0.6}
    do = []
    for name, u, v, tips in rows:
        if not tips or u is None or v is None:
            continue
        gap = v - u
        if abs(gap) > small.get(name, 0) and (name in small or abs(gap) > max(2, 0.3 * max(abs(u), abs(v)))):
            tip = tips[gap < 0]
            if tip:
                do.append(f"{tip}: {u:g} here, {v:g} there")
    show = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
    text = [f"# {first} beside {second}\n", f"| | {first} | {second} |", "|---|---|---|", *(f"| {n} | {show(u)} | {show(v)} |" for n, u, v, _ in rows)]
    text += ["\n## To come closer to the second film\n", *([f"- {d}" for d in do] or ["- The measured numbers are already alike"]), "\nNumbers show rhythm, light and sound. They say nothing about taste. Look at both boards before you change anything, and copy the way it is made, never its content.\n"]
    return dict(rows=[dict(what=n, first=u, second=v) for n, u, v, _ in rows], closer=do, text="\n".join(text))
