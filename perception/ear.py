"""What is heard, to about a millisecond: every hit of a sound, and the beat that runs through it.

metrics() in engine/audio.py works in steps of 10 ms, which is enough to choose footage. Here every
hit is found first and then placed in the sound itself, at the sample where the louder part begins.
The beat is one straight line through all hits of a piece, so a small error does not grow with time.
When the music was not played to a machine, the beat follows the hits instead."""

import hashlib, json, math, os, uuid

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from engine.model import RATE

HOP, SIZE = 96, 1024  # Two milliseconds, and the 21 ms that are looked at each time
BANDS = (30, 100, 200, 400, 800, 1600, 3200, 6400, 16000)
RANGES = dict(low=slice(0, 2), mid=slice(2, 6), high=slice(6, 8))
BACK = 5  # A rise is measured against 10 ms before
VERSION = 3
FOUR = 4  # Beats in a bar. Other metres are rare in music for films
DEEP = 1.5  # Low drums carry the beat


def levels(x):
    """Loudness of eight bands every 2 ms, in decibels below the loud parts of each band."""
    window = np.hanning(SIZE).astype(np.float32)
    f = np.fft.rfftfreq(SIZE, 1 / RATE)
    starts = np.searchsorted(f, BANDS[:-1])
    starts[1:] = np.maximum(starts[1:], starts[:-1] + 1)
    stop = int(np.searchsorted(f, BANDS[-1]))
    total, block = len(x) // HOP + 1, 2048
    out = np.empty((total, len(BANDS) - 1), np.float32)
    for i in range(0, total, block):
        n = min(block, total - i)
        a = i * HOP - SIZE // 2
        y = np.asarray(x[max(0, a) : a + (n - 1) * HOP + SIZE], np.float32)
        y = y.mean(axis=1) if y.ndim > 1 else y
        y = np.pad(y, (max(0, -a), 0))
        y = np.pad(y, (0, (n - 1) * HOP + SIZE - len(y)))
        rows = np.lib.stride_tricks.sliding_window_view(y, SIZE)[::HOP]
        power = np.abs(np.fft.rfft(rows * window, axis=1)[:, :stop]) ** 2
        out[i : i + n] = np.add.reduceat(power, starts, axis=1)
    top = np.percentile(out, 97, axis=0)
    quiet = top < max(1e-7, 6e-7 * float(top.max()))  # Nothing is played in this band
    out = 10 * np.log10(np.maximum(out, 1e-12) / np.maximum(top, 1e-12))
    out = np.maximum(out, -45)
    out[:, quiet] = -45
    return out


def rises(level):
    """How much each band grows beyond the loudest moment shortly before, in decibels.

    Two long notes that rub against each other waver all the time, most of all in the low bands, so
    these look back further. Growing from nothing to almost nothing counts little, so noise is not
    full of hits."""
    even = uniform_filter1d(level, 3, axis=0, mode="nearest")
    before = np.empty_like(even)
    for part, long in ((slice(0, 4), 27), (slice(4, None), 11)):  # 54 and 22 ms
        most = maximum_filter1d(even[:, part], long - BACK + 1, axis=0, origin=(long - BACK) // 2, mode="nearest")
        before[:, part] = np.vstack([np.repeat(most[:1], BACK, axis=0), most[:-BACK]])
    before[:, 1:-1] = np.maximum(before[:, 1:-1], np.minimum(before[:, :-2], before[:, 2:]))
    return np.maximum(0, even - before) * np.clip((even + 34) / 30, 0, 1) ** 1.5


def begins(y):
    """Where a louder part begins in y: the split that explains both sides best, and how clear it is.

    This is the picker that finds the first wave of an earthquake, used on drums."""
    n, edge = len(y), 48
    if n < 4 * edge:
        return n // 2, 0.0
    power = np.cumsum(y.astype(np.float64) ** 2)
    k = np.arange(edge, n - edge)
    before, after = power[k - 1] / k, (power[-1] - power[k - 1]) / (n - k)
    floor = max(1e-12, power[-1] / n * 1e-6)
    cost = k * np.log(before + floor) + (n - k) * np.log(after + floor)
    cost[after < before] = np.inf
    if not np.isfinite(cost).any():
        return n // 2, 0.0
    i = int(np.argmin(cost))
    return int(k[i]), float(10 * np.log10((after[i] + floor) / (before[i] + floor)))


def placed(x, centre, low, high):
    """The sample at which a hit begins, searched between two samples around the place that was found."""
    low, high = max(0, low), min(len(x), high)
    y = np.asarray(x[low:high], np.float32)
    y = y.mean(axis=1) if y.ndim > 1 else y
    if len(y) < 256:
        return centre, 0.0
    first, plain = begins(np.diff(y, prepend=y[:1])), begins(y)  # The difference brings out the click of a hit
    best = first if first[1] >= min(9.0, plain[1]) else plain
    return low + best[0], best[1]


def hits(x):
    """[[seconds, strength 0..1, range]] of everything that is struck, plucked or begins suddenly."""
    if len(x) < RATE // 4:
        return []
    rise = rises(levels(x))
    share = np.maximum(np.percentile(rise, 99, axis=0), 6.0)
    parts = rise / share
    strength = parts.mean(axis=1) + 0.5 * parts.max(axis=1)
    top = float(np.percentile(strength, 99.5))
    if top < 0.05:
        return []
    usual = uniform_filter1d(strength, 151, mode="nearest")
    peaks = find_peaks(strength, height=np.maximum(0.16 * top, 1.7 * usual), distance=20)[0]
    peaks = [k for k in peaks if strength[k] >= strength[max(0, k - 12) : k + 13].max() - 1e-9]
    out = []
    for i, k in enumerate(peaks):
        centre, back = k * HOP, round(0.026 * RATE)
        if i:  # The tail of the hit before does not belong to this one
            back = min(back, (k - peaks[i - 1]) * HOP - round(0.012 * RATE))
        at, clear = placed(x, centre, centre - back, centre + round(0.016 * RATE))
        if clear < 1.0:
            at = centre
        kind = {name: float(parts[k, part].mean()) for name, part in RANGES.items()}
        if out and at / RATE - out[-1][0] < 0.02:
            continue
        out.append([round(float(at / RATE), 5), round(min(1.0, float(strength[k]) / top), 3), max(kind, key=kind.get)])
    return out


# ---------------------------------------------------------------- the beat


def spin(t, v, rates):
    """How clearly hits repeat at each rate, with their phase, as complex numbers up to 1."""
    out = np.empty(len(rates), complex)
    for i in range(0, len(rates), 256):
        out[i : i + 256] = np.exp(-2j * np.pi * rates[i : i + 256, None] * t[None]) @ v
    return out / v.sum()


def straight(t, v, step, phase):
    """The line through the hits that lie near it: (step, phase, share of the strength on it)."""
    for width in (0.2 * step, 0.12 * step, 0.03, 0.018, 0.012, 0.012):
        width = min(width, 0.2 * step)
        n = np.round((t - phase) / step)
        off = t - phase - n * step
        near = np.abs(off) < width
        if near.sum() < 6 or np.ptp(n[near]) < 4:
            return None
        w = v[near] / (1 + (off[near] / max(0.002, width / 3)) ** 2)
        a, b = np.polyfit(n[near], t[near], 1, w=np.sqrt(w))
        if not 0.97 * step < a < 1.03 * step:
            return None
        step, phase = float(a), float(b)
    off = t - phase - np.round((t - phase) / step) * step
    return step, phase, float(v[np.abs(off) < 0.012].sum() / v.sum())


def candidates(t, v, end):
    """Lengths of a beat that fit the whole piece, the best first, with the part of a beat that is clearest."""
    rows, long = [], max(4.0, end)
    beats = 60 / np.exp(np.arange(math.log(54), math.log(205), min(0.004, 0.05 / long)))
    parts = {k: np.abs(spin(t, v, k / beats)) for k in (1, 2, 3, 4)}
    usual = np.exp(-0.5 * (np.log2(beats / 0.56) / 0.9) ** 2)  # People tap along at about two a second
    value = (0.8 * parts[1] + parts[2] + 0.5 * parts[3] + parts[4]) * (0.6 + 0.4 * usual)
    tops = find_peaks(value)[0] if len(value) > 2 else []
    for i in sorted(tops, key=lambda i: -value[i])[:14]:
        k = max((1, 2, 4, 3), key=lambda k: parts[k][i])
        rows.append((float(beats[i]), k))
    return rows


def grouped(t, v, kinds, step, phase, only=None):
    """How many steps make one beat, and which step is the first of a bar."""
    n = np.round((t - phase) / step).astype(int)
    near = np.abs(t - phase - n * step) < min(0.03, 0.2 * step)
    even = v / np.where(kinds == "low", DEEP, 1.0)  # A drum and a clap in turns are two beats, not one

    def accent(size, by=even):
        return np.array([by[near & (n % size == j)].sum() for j in range(size)])

    rows = []
    for k in only or range(1, 13):
        long, odd = k * step, k in (5, 7, 9, 10, 11)
        if not 0.29 <= long <= 1.15:
            continue
        got = accent(k)
        part = float(got.max() / max(1e-9, got.sum()))  # How much of it falls on the beat
        if odd and (part < 0.5 or near.sum() < 12):  # Swing puts the small notes late, and then such a grid fits
            continue
        value = -abs(math.log2(long / 0.52)) + 0.9 * min(1.5, part * k - 1) + 0.5 * part - (0.5 if odd else 0.35 if k in (3, 6, 12) else 0)
        rows.append((value, k, part))
    beaten = lambda k, part: any(p >= 0.5 and p > 1.4 * part and math.log2(m / k) % 1 for _, m, p in rows)  # noqa: E731
    rows = [r for r in rows if r[1] == 1 or not beaten(r[1], r[2])]  # Another way to count explains the strong hits far better
    if not rows:
        return None
    k = max(rows)[1]
    j = int(accent(k, v).argmax()) if k > 1 else 0  # The deep drum says where the beat lies
    bar = accent(k * FOUR, v)  # A bar begins with the deep drum
    bar = np.array([bar[(j + k * i) % (k * FOUR)] for i in range(FOUR)])
    return k, j, int(bar.argmax())


def stretches(t, v, step, phase, end):
    """[(from, to, phase)]: where the beat keeps its place. Music that somebody has cut jumps to another one."""
    size, bins = max(6.0, 20 * step), 24
    hop = size / 4
    starts = np.arange(0, max(hop, end - size / 2), hop)
    turns = np.exp(2j * np.pi * np.arange(bins) / bins)
    score = np.zeros((len(starts), bins))
    for i, a in enumerate(starts):
        part = (t >= a) & (t < a + size)
        if part.sum() >= 3:
            z = (v[part] * np.exp(-2j * np.pi * (t[part] - phase) / step)).sum() / v[part].sum()
            score[i] = (z * turns).real / 4  # Every moment lies in four stretches
    best, back = score[0].copy(), []
    for row in score[1:]:
        k = int(best.argmax())
        jump = best[k] - 0.55
        back.append(np.where(best >= jump, np.arange(bins), k))
        best = np.maximum(best, jump) + row
    path = [int(best.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path = np.array(path[::-1])
    cuts, out = [0, *(np.flatnonzero(np.diff(path)) + 1), len(path)], []
    for i, j in zip(cuts, cuts[1:]):
        shift = path[i] / bins * step
        shift = shift - step if shift > step / 2 else shift
        out.append([starts[i] + (size - hop) / 2 if i else 0.0, starts[j] + (size - hop) / 2 if j < len(starts) else end, phase + shift])
    for i, r in enumerate(out):  # The exact place of each stretch, and the hit at which it begins
        for width in (0.2 * step, 0.02, 0.012):
            part = (t >= r[0]) & (t < r[1])
            off = t[part] - r[2] - np.round((t[part] - r[2]) / step) * step
            near = np.abs(off) < min(width, 0.2 * step)
            if near.sum() >= 3:
                r[2] += float(np.average(off[near], weights=v[part][near]))
        if i:
            old, new = out[i - 1][2], r[2]
            on = lambda x, at: np.abs(x - at - np.round((x - at) / step) * step) < 0.014  # noqa: E731
            part = (t > r[0] - size / 2) & (t < r[0] + size / 2)
            x, w = t[part], v[part]
            if len(x):
                gain = np.cumsum(np.r_[0, w * on(x, old)]) + np.r_[np.cumsum((w * on(x, new))[::-1])[::-1], 0]
                k = int(gain.argmax())
                r[0] = out[i - 1][1] = float(x[k] if k < len(x) else x[-1])
    return out


def pulse(rows, end):
    """The beat of a piece from its hits, or None when it has no clear one.

    beat is its length in seconds, exact_ms how far the beats may be wrong, and steady whether one tempo
    goes through the whole piece. jumps are the places where somebody has cut the music."""
    rows = [r for r in rows if r[1] > 0.04]
    if len(rows) < 8 or rows[-1][0] - rows[0][0] < 2.5:
        return None
    t, v = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    kinds = np.array([r[2] for r in rows])
    v = np.minimum(v, np.percentile(v, 90)) ** 1.5 * np.where(kinds == "low", DEEP, 1.0)
    much, best = float(v.sum() ** 2 / (v**2).sum()), None  # As many equally strong hits
    loud = np.sort(np.argsort(-v)[:700])  # Enough to find the tempo. All of them place it
    for beat, k in candidates(t[loud], v[loud], end):
        step = beat / k
        line = straight(t, v, step, float(-np.angle(spin(t, v, np.array([1 / step]))[0]) / (2 * np.pi) * step) % step)
        if not line:
            continue
        step, phase, share = line
        luck = min(0.9, 0.024 / step)  # A fine grid is hit by accident more often
        value, sure = (share - luck) / (1 - luck), (share - luck) / math.sqrt(luck * (1 - luck) / much)
        if best is None or value > best[0] + 0.02:
            best = value, sure, step, phase
    one = None
    if best and best[1] > 6 and best[0] > 0.1:
        parts = stretches(t, v, best[2], best[3], end)
        if len(parts) - 1 <= end / 30:
            one = steady(t, v, kinds, best[2], parts, best[0], end)
    if one and one["clear"] > 0.6:
        return one
    other = alive(t, v, kinds, end)
    if one and other and other["clear"] < one["clear"] + 0.25:  # It follows every hit, so it has to be much better
        return one
    return other or one


def leading(t, v, step, r, k):
    """[(from, to, place, which step is the beat)]: a cut can move the beat to another step of the same grid."""
    if k == 1:
        return [(r[0], r[1], r[2], 0)]
    size = max(6.0, 20 * step)
    hop = size / 4
    starts = np.arange(r[0], max(r[0] + hop, r[1] - size / 2), hop)
    n = np.round((t - r[2]) / step).astype(int)
    near = np.abs(t - r[2] - n * step) < min(0.03, 0.2 * step)
    score = np.zeros((len(starts), k))
    for i, a in enumerate(starts):
        part = near & (t >= a) & (t < min(r[1], a + size))
        got = np.array([v[part & (n % k == j)].sum() for j in range(k)])
        score[i] = got / max(1e-9, got.sum()) / 4
    best, back = score[0].copy(), []
    for row in score[1:]:
        j = int(best.argmax())
        jump = best[j] - 0.3
        back.append(np.where(best >= jump, np.arange(k), j))
        best = np.maximum(best, jump) + row
    path = [int(best.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path = np.array(path[::-1])
    cuts, out = [0, *(np.flatnonzero(np.diff(path)) + 1), len(path)], []
    for i, j in zip(cuts, cuts[1:]):
        a, b = starts[i] + (size - hop) / 2 if i else r[0], starts[j] + (size - hop) / 2 if j < len(starts) else r[1]
        if out:  # The change lies where the two ways to count explain most hits
            old, new, part = out[-1][3], int(path[i]), near & (t > a - size / 2) & (t < a + size / 2)
            x, w = t[part], v[part]
            if len(x):
                gain = np.cumsum(np.r_[0, w * (n[part] % k == old)]) + np.r_[np.cumsum((w * (n[part] % k == new))[::-1])[::-1], 0]
                a = float(x[min(int(gain.argmax()), len(x) - 1)])
            out[-1] = (*out[-1][:1], a, *out[-1][2:])
        out.append((a, b, r[2], int(path[i])))
    return out


def together(t, v, step, parts):
    """The same length of a step for all stretches, and the best place for each of them."""
    for width in (0.02, 0.012, 0.012):
        rows, target, weight = [], [], []
        for i, r in enumerate(parts):
            part = (t >= r[0]) & (t < r[1])
            n = np.round((t[part] - r[2]) / step)
            off = t[part] - r[2] - n * step
            near = np.abs(off) < min(width, 0.2 * step)
            for m, x, w, o in zip(n[near], t[part][near], v[part][near], off[near]):
                row = np.zeros(len(parts) + 1)
                row[0], row[i + 1] = m, 1
                rows.append(row)
                target.append(x)
                weight.append(w / (1 + (o / 0.004) ** 2))
        if len(rows) < 4 * (len(parts) + 1):
            return step, parts
        w = np.sqrt(np.array(weight))
        x, *_ = np.linalg.lstsq(np.array(rows) * w[:, None], np.array(target) * w, rcond=None)
        if abs(x[0] / step - 1) > 0.01:
            return step, parts
        step, parts = float(x[0]), [(r[0], r[1], float(x[i + 1]), *r[3:]) for i, r in enumerate(parts)]
    return step, parts


def steady(t, v, kinds, step, parts, value, end):
    """One tempo through the whole piece, with a new beginning wherever the music was cut."""
    inside = lambda r: (t >= r[0]) & (t < r[1])  # noqa: E731
    part = inside(max(parts, key=lambda r: r[1] - r[0]))
    first = grouped(t[part], v[part], kinds[part], step, max(parts, key=lambda r: r[1] - r[0])[2])
    if not first:
        return None
    k = first[0]
    parts = [x for r in parts for x in leading(t, v, step, r, k)]
    if len(parts) - 1 > end / 20:
        return None
    step, parts = together(t, v, step, parts)
    beats, bars, rows = [], [], []
    for r in parts:
        own, phase = alone(t, v, step, r)
        rows.append((own, (r[0], r[1], phase)))
        part, origin, beat = inside(r), phase + r[3] * own, k * own
        n = np.round((t[part] - origin) / beat).astype(int)
        near = np.abs(t[part] - origin - n * beat) < 0.03
        bar = int(np.argmax([v[part][near & (n % FOUR == j)].sum() for j in range(FOUR)])) if part.any() else 0  # A bar begins with the deep drum
        n = np.arange(math.ceil((r[0] - 0.02 - origin) / beat), math.floor((min(r[1], end) - 0.02 - origin) / beat) + 1)
        at = origin + n * beat
        beats += [float(x) for x in at if x >= 0]
        bars += [float(x) for x, i in zip(at, n) if x >= 0 and (i - bar) % FOUR == 0]
    if len(beats) < 4:
        return None
    beat = k * step
    return dict(beat=round(beat, 6), first=round(bars[0] if bars else beats[0], 5), bpm=round(60 / beat, 3), clear=round(min(1.0, value), 2),
                exact_ms=doubt(t, v, rows), steady=True, jumps=[round(float(r[0]), 3) for r in parts[1:]],
                beats=[round(b, 5) for b in beats], bars=[round(b, 5) for b in bars])  # fmt: skip


def alone(t, v, step, r):
    """A long stretch may keep a length of its own, for music that was not made in one piece."""
    phase, own = r[2], step
    for _ in range(3):
        part = (t >= r[0]) & (t < r[1])
        n = np.round((t[part] - phase) / own)
        off = t[part] - phase - n * own
        near = np.abs(off) < min(0.014, 0.2 * own)
        if near.sum() < 40 or np.ptp(t[part][near]) < 12:
            return step, r[2]
        w = v[part][near] / (1 + (off[near] / 0.005) ** 2)
        a, b = np.polyfit(n[near], t[part][near], 1, w=np.sqrt(w))
        if abs(a / step - 1) > 0.0012:
            return step, r[2]
        own, phase = float(a), float(b)
    return own, phase


def doubt(t, v, rows):
    """How far the beats may be wrong, in milliseconds: the largest distance that the hits of any ten
    seconds have from them on average. Hits that do not belong to the beat are left out."""
    worst = []
    for step, r in rows:
        for a in np.arange(r[0], max(r[0] + 1, r[1] - 5), 10.0):
            part = (t >= a) & (t < min(r[1], a + 10))
            off = t[part] - r[2] - np.round((t[part] - r[2]) / step) * step
            near = np.abs(off) < min(0.02, 0.25 * step)
            if near.sum() >= 6 and near.mean() > 1.5 * min(0.04, 0.5 * step) / step:
                order = np.argsort(off[near])
                w = np.cumsum(v[part][near][order])
                worst.append(abs(float(off[near][order][np.searchsorted(w, w[-1] / 2)])))
    return round(1000 * max(worst), 2) if worst else None


def followed(t, v, beat, first, end):
    """Beats that go along with music that was not played to a machine, in both directions from a sure one."""
    strong = v > 0.2
    t, v = t[strong], v[strong]

    def walk(start, way):
        now, long, out = start, beat, []
        while -0.02 <= now <= end:
            near = np.abs(t - now) < 0.17 * long
            held = near.any()
            if held:
                k = np.flatnonzero(near)[np.argmax(v[near] * (1 - np.abs(t[near] - now) / (0.25 * long)))]
                off = float(t[k] - now)
                now, long = float(t[k]), float(np.clip(long + way * 0.3 * off, 0.75 * beat, 1.33 * beat))
            out.append((now, held))
            now += way * long
        return out

    rows = [*walk(first, -1)[:0:-1], *walk(first, 1)]
    at, held = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    if held.sum() < 4:
        return at
    n = np.arange(len(at))  # Beats without a hit lie evenly between their neighbours
    inside = (n >= n[held][0]) & (n <= n[held][-1])
    at[inside] = np.interp(n[inside], n[held], at[held])
    return at


def wanders(t, v, step, phase, end):
    """How much better short stretches fit a line of their own than the one through the whole piece."""
    size, worse = max(8.0, 16 * step), []
    for a in np.arange(0, max(0.1, end - size / 2), size / 2):
        part = (t >= a) & (t < a + size)
        if part.sum() < 6:
            continue
        x, w = t[part] - a, v[part] / v[part].sum()
        whole = float((w * np.cos(2 * np.pi * (t[part] - phase) / step)).sum())
        rates = np.linspace(0.93, 1.07, 141) / step
        worse.append(float(np.abs(np.exp(-2j * np.pi * rates[:, None] * x[None]) @ w).max()) - whole)
    return float(np.mean(worse)) if worse else 0.0


def alive(t, v, kinds, end):
    """Music with a beat that breathes. A short stretch is steady enough to begin with."""
    length, best, rates = 12.0, None, np.arange(0.9, 7.0, 0.012)
    for a in np.arange(0, max(0.1, end - length / 2), length / 2):
        part = (t >= a) & (t < a + length)
        if part.sum() < 8:
            continue
        z = spin(t[part], v[part], rates)
        c = np.abs(z) * np.exp(-0.5 * (np.log2(2 / rates) / 1.1) ** 2)
        k = int(np.argmax(c))
        if c[k] > 0.4 and c[k] > 2.2 / math.sqrt(part.sum()) and (best is None or c[k] > best[0]):
            best = float(c[k]), 1 / rates[k], float(-np.angle(z[k]) / (2 * np.pi * rates[k])) % (1 / rates[k]), a, part
    if not best:
        return None
    value, step, phase, a, part = best
    got = grouped(t[part], v[part], kinds[part], step, phase)
    if not got:
        return None
    k, j, _ = got
    beat, start = k * step, phase + j * step
    beats = followed(t, v, beat, start + beat * round((a + length / 2 - start) / beat), end)
    beats = beats[(beats >= 0) & (beats < end)]
    if len(beats) < 6:
        return None
    gaps = np.diff(beats)
    if np.percentile(np.abs(np.diff(gaps)), 75) > 0.12 * beat:  # It only runs after every hit
        return None
    fine = np.interp(np.arange(k * (len(beats) - 1) + 1) / k, np.arange(len(beats)), beats)
    off = np.abs(t[:, None] - fine[None]).min(axis=1)
    luck = min(0.9, 0.024 * k / beat)
    value = (float(v[off < 0.012].sum() / v.sum()) - luck) / (1 - luck)
    if value < 0.25:
        return None
    off = off[(v > 0.4 * v.max()) & (off < 0.05)]
    accent = [float(sum(v[np.abs(t - b) < 0.03].sum() for b in beats[i::FOUR])) for i in range(FOUR)]
    bar = int(np.argmax(accent))
    return dict(beat=round(float(np.median(gaps)), 6), first=round(float(beats[bar]), 5), bpm=round(60 / float(np.median(gaps)), 1), clear=round(min(1.0, value), 2),
                exact_ms=round(1000 * float(np.median(off)), 2) if len(off) else None, steady=False, jumps=[],
                beats=[round(float(b), 5) for b in beats], bars=[round(float(b), 5) for b in beats[bar::FOUR]])  # fmt: skip


# ---------------------------------------------------------------- files


def study(x):
    """Hits and beat of a sound at 48 kHz."""
    rows = hits(x)
    return dict(hits=rows, pulse=pulse(rows, len(x) / RATE), seconds=round(len(x) / RATE, 5))


def listen(root, info):
    """Hits and beat of an imported file, in seconds of that file, remembered in cache/."""
    from engine.audio import analyze_file
    from engine.model import safe
    from engine.store import replace

    path, lag = safe(root, info["path"]), info.get("audio_start", 0) or 0
    stat = path.stat()
    key = f"{VERSION}|{path.name}|{stat.st_mtime_ns}|{stat.st_size}|{lag}"
    saved = root / "cache" / f"ear-{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
    try:
        return json.loads(saved.read_text(encoding="utf8"))
    except (OSError, ValueError):
        pass
    data = analyze_file(path, study)
    if lag:
        moved(data, lag)
    part = saved.with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(data), encoding="utf8")
    replace(part, saved)
    return data


def moved(data, by):
    """The same sound when it begins a little later in its file."""
    for r in data["hits"]:
        r[0] = round(r[0] + by, 5)
    if data["pulse"]:
        q = data["pulse"]
        q["first"] = round(q["first"] + by, 5)
        q["beats"], q["bars"], q["jumps"] = ([round(b + by, 5) for b in q[k]] for k in ("beats", "bars", "jumps"))
    return data

