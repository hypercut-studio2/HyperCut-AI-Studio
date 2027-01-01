"""More ready-made effects: hits on the beat, trails in time, and subject against background.

Effects on the beat are strongest on the picture closest to a hit and calm down before the next one.
Trails ask for earlier pictures of the same clip with q.before(). Subject effects ask q.subject() how
much each pixel belongs to the main subject. All of it is drawn here, nothing is taken from another
product."""

import bisect, math
from functools import lru_cache

import cv2 as cv, numpy as np

from .fx import affine, dice, effect, fluid, grid, grow, luma, mix, rows, scatter, screen, shade, small, split, step, tint

LEAST = 0.34  # Seconds between two flashes of the whole picture, so never more than three a second

# ---------------------------------------------------------------- hits


def last(q, hits=None):
    """(seconds since the last hit, its number from 1). (None, 0) before the first one.

    A hit counts from the picture that is closest to it, which may be half a picture early."""
    now, hits = q.t + q.early, q.hits if hits is None else hits
    if hits:
        i = bisect.bisect_right(hits, now + 1e-9)
        return (max(0.0, q.t - hits[i - 1]), i) if i else (None, 0)
    long = 60 / q.bpm if q.bpm else 0.5
    n = math.floor((now - q.beat) / long + 1e-6)
    return max(0.0, q.t - q.beat - n * long), n + 1


def strike(q, fall=0.3, hits=None):
    """1 on a hit, then falling. After fall seconds a twentieth is left."""
    since, _ = last(q, hits)
    return 0.0 if since is None else math.exp(-3 * since / fall)


@lru_cache(64)
def spaced(hits, least):
    out = []
    for t in hits:
        if not out or t - out[-1] >= least:
            out.append(t)
    return tuple(out)


def seldom(q):
    """last() for effects that change the whole picture at once. Hits that come too fast are left out.

    The clock of an effect runs with its SPEED, but eyes do not."""
    least = LEAST * q.speed
    if q.hits:
        return last(q, spaced(tuple(q.hits), least))
    long = 60 / q.bpm if q.bpm else 0.5
    since, n = last(q)
    every = max(1, math.ceil(least / long - 1e-6))
    return since + ((n - 1) % every) * long, (n - 1) // every + 1


def flashing(q, fall):
    since, _ = seldom(q)
    return 0.0 if since is None else math.exp(-3 * since / fall)


def glide(since, long):
    """0 to 1 within long seconds, quick at first."""
    u = min(1.0, max(0.0, since / long))
    return 1 - (1 - u) ** 3


@effect("flash", "beat", "A flash on every hit, at most three a second", color="#ffffff")
def flash(a, q):
    k = min(1.0, 1.25 * q.amount * flashing(q, 0.32))
    return mix(a, np.full_like(a, q.color), k) if k > 0.004 else a


@effect("punch", "beat", "Jumps closer with a blur on every hit, then settles", moves=True)
def punch(a, q):
    k = q.amount * strike(q, 0.42)
    if k < 0.01:
        return a
    out = affine(a, 1 + 0.42 * k)
    s = small(out, 2)
    for i in range(3):
        s = cv.addWeighted(s, 0.5, affine(s, 1 + 0.05 * k * 2**i), 0.5, 0)
    return mix(out, cv.resize(s, (q.w, q.h)), min(1, 1.6 * k))


@effect("shake-hit", "beat", "A short jolt on every hit", moves=True)
def shake_hit(a, q):
    since, n = last(q)
    k = q.amount * strike(q, 0.38)
    if k < 0.01:
        return a
    x, y, turn = (dice(q.seed + n, 1, 3)[0] - 0.5) * 2
    go = math.cos(since * 55)
    size = 0.075 * k * q.h
    out = affine(a, 1 + 0.13 * k, 2.6 * k * turn * go, size * (0.5 + abs(x)) * np.sign(x or 1) * go, size * y * go)
    blur = int(0.55 * size)
    return cv.blur(out, (blur, 1)) if blur > 1 else out


@effect("rgb-hit", "beat", "Colours split on every hit and join again")
def rgb_hit(a, q):
    k = q.amount * strike(q, 0.4)
    d = 0.045 * k * q.w
    return split(a, d, 0.25 * d) if d > 0.3 else a


@effect("blur-hit", "beat", "Out of focus on every hit, sharp again at once")
def blur_hit(a, q):
    r = 0.035 * q.amount * strike(q, 0.42) * q.h
    if r < 0.6:
        return a
    k = 4 if r > 8 and min(a.shape[:2]) > 64 else 1
    s = cv.GaussianBlur(small(a, k) if k > 1 else a, (0, 0), r / k)
    return cv.resize(s, (q.w, q.h), interpolation=cv.INTER_LINEAR) if k > 1 else s


@effect("spin-hit", "beat", "Turns a little on every hit and swings back", moves=True)
def spin_hit(a, q):
    since, n = last(q)
    k = q.amount * strike(q, 0.6)
    if k < 0.005:
        return a
    turn = (1 if n % 2 else -1) * 24 * k * math.cos(since * 9)
    return affine(a, 1 + abs(math.sin(math.radians(turn))) * max(q.w / q.h, q.h / q.w) * 0.8, turn)


@effect("negative-hit", "beat", "Inverted colours for a moment on every hit, at most three a second")
def negative_hit(a, q):
    k = flashing(q, 0.36)
    return mix(a, cv.bitwise_not(a), min(1.0, 2.6 * q.amount * k)) if k > 0.02 else a


@effect("glitch-hit", "beat", "The picture tears on every hit")
def glitch_hit(a, q):
    k = q.amount * strike(q, 0.4)
    if k < 0.03:
        return a
    r, out = step(q, 24), split(a, 0.03 * k * q.w)
    for _ in range(int(3 + 16 * k)):
        y, n = int(r.random() * q.h), max(1, int((0.01 + 0.08 * r.random()) * q.h))
        out[y : y + n] = np.roll(out[y : y + n], int((r.random() - 0.5) * 0.5 * k * q.w), axis=1)
    return out


@effect("bounce", "beat", "Hops up on every hit", moves=True)
def bounce(a, q):
    since, _ = last(q)
    long = 0.36
    if since is None or since > long:
        return a
    up = math.sin(math.pi * (since + q.early) / (long + q.early))
    return affine(a, 1 + 0.27 * q.amount * up, 0, 0, -0.13 * q.amount * up * q.h)


@effect("light-hit", "beat", "Bright parts flare up on every hit")
def light_hit(a, q):
    k = q.amount * flashing(q, 0.5)
    if k < 0.01:
        return a
    s = small(a, 4)
    s = cv.convertScaleAbs(cv.subtract(s, (70,) * 4), alpha=2.6 * k)
    r = q.h / 4
    s = cv.addWeighted(cv.GaussianBlur(s, (0, 0), 0.03 * r + 0.3), 0.8, cv.GaussianBlur(s, (0, 0), 0.11 * r + 0.3), 0.9, 0)
    return screen(cv.convertScaleAbs(a, alpha=1 + 0.35 * k), s)


@effect("lean", "beat", "Tilts to the other side on every hit", moves=True)
def lean(a, q):
    since, n = last(q)
    side = 0 if since is None else (1 if n % 2 else -1) * (2 * glide(since + q.early, 0.2) - 1)
    turn = 9 * q.amount * side
    return affine(a, 1 + math.sin(math.radians(9 * q.amount)) * max(q.w / q.h, q.h / q.w), turn)


@effect("flip-sides", "beat", "Left and right change places on every hit", moves=True)
def flip_sides(a, q):
    _, n = last(q)
    return cv.flip(a, 1) if n % 2 else a


@effect("zoom-steps", "beat", "One step closer on every hit, back after the fourth", moves=True)
def zoom_steps(a, q):
    since, n = last(q)
    if since is None:
        return a
    now, before = (n - 1) % 4, (n - 2) % 4 if n > 1 else 0
    return affine(a, 1 + 0.36 * q.amount * (before + (now - before) * glide(since + q.early, 0.12)))


@effect("multiply", "beat", "One, four, nine pictures, more on every hit", moves=True)
def multiply(a, q):
    _, n = last(q)
    n = (n - 1) % (2 + round(2 * q.amount)) + 1 if n else 1
    if n == 1:
        return a
    out = np.empty_like(a)
    xs, ys = np.linspace(0, q.w, n + 1).astype(int), np.linspace(0, q.h, n + 1).astype(int)
    for i in range(n):
        for j in range(n):
            size = (xs[j + 1] - xs[j], ys[i + 1] - ys[i])
            if min(size) > 0:
                out[ys[i] : ys[i + 1], xs[j] : xs[j + 1]] = cv.resize(a, size, interpolation=cv.INTER_AREA)
    return out


@effect("burst", "beat", "Sparks fly out of the middle on every hit", color="#ffd27a")
def burst(a, q):
    since, n = seldom(q)
    long = 0.85
    if since is None or since > long:
        return a
    k = 2
    w, h = max(2, q.w // k), max(2, q.h // k)
    out, u = np.zeros((h, w), np.uint8), min(1.0, (since + q.early) / long)
    count = int(40 + 130 * q.amount)
    d = dice(q.seed * 7 + n % 97, 170, 4)[:count].T
    turn, far = d[0] * 2 * math.pi, (0.25 + 0.75 * d[1]) * (0.35 + 0.5 * q.amount) * math.hypot(w, h) * 0.62
    go = lambda v: 1 - (1 - min(1, max(0, v))) ** 3  # noqa: E731
    r1, r0 = far * go(u), far * go(u - 0.10)
    drop = 0.12 * h * u * u
    for i in range(count):
        c, s = math.cos(turn[i]), math.sin(turn[i])
        v = int(255 * (1 - u) ** (0.5 + d[2][i]))
        cv.line(out, (int((w / 2 + c * r0[i]) * 16), int((h / 2 + s * r0[i] + drop) * 16)), (int((w / 2 + c * r1[i]) * 16), int((h / 2 + s * r1[i] + drop) * 16)), v, 1 + int(2.2 * d[3][i] * h / 540), cv.LINE_AA, 4)
    glow = cv.GaussianBlur(small(out, 4), (0, 0), 2.2)
    out = cv.add(out, cv.resize(cv.convertScaleAbs(glow, alpha=1.8), (w, h)))
    return screen(a, tint(out, q.color))


# ---------------------------------------------------------------- trails in time


@effect("echo", "trail", "See-through copies follow every movement")
def echo(a, q):
    n = 5
    past = q.before([0.075 * (i + 1) for i in range(n)])
    out = past[-1]
    for b in past[-2::-1]:
        out = cv.addWeighted(out, 0.5, b, 0.5, 0)
    return cv.max(cv.addWeighted(a, 1 - 0.55 * q.amount, out, 0.55 * q.amount, 0), cv.convertScaleAbs(out, alpha=0.75 * q.amount))


@effect("light-trail", "trail", "Bright things draw lines of light")
def light_trail(a, q):
    n, k = 8, 2 if min(q.w, q.h) > 40 else 1
    x = np.arange(256, dtype=np.float32)
    light = np.zeros_like(small(a, k))
    for i, b in enumerate(q.before([(0.025 + 0.04 * q.amount) * (i + 1) for i in range(n)])):
        keep = np.uint8(np.clip((x - 105) * 1.7 * (1 - (i + 1) / (n + 2)) * (0.5 + 0.5 * q.amount), 0, 255))
        light = cv.max(light, cv.LUT(small(b, k), keep))
    return cv.max(a, cv.resize(light, (q.w, q.h), interpolation=cv.INTER_LINEAR))


@effect("colour-delay", "trail", "Red, green and blue come from different moments")
def colour_delay(a, q):
    d = 0.03 + 0.13 * q.amount
    near, far = q.before([d, 2 * d])
    return cv.merge([cv.extractChannel(a, 0), cv.extractChannel(near, 1), cv.extractChannel(far, 2)])


@effect("slit-scan", "trail", "The lower a line, the older it is, so movement melts")
def slit_scan(a, q):
    n = 10
    all_ = [a, *q.before([(0.015 + 0.045 * q.amount) * (i + 1) for i in range(n)])]
    out = a.copy()
    u = np.arange(q.h, dtype=np.float32) / max(1, q.h - 1) * n
    for i in range(n):
        y0, y1 = int(np.searchsorted(u, i)), int(np.searchsorted(u, i + 1)) if i < n - 1 else q.h
        if y1 > y0:
            k = np.repeat((u[y0:y1] - i)[:, None], q.w, axis=1)
            out[y0:y1] = cv.blendLinear(all_[i][y0:y1], all_[i + 1][y0:y1], 1 - k, k)
    return out


@effect("smear", "trail", "Movement leaves a soft blur behind")
def smear(a, q):
    n = 2 + round(6 * q.amount)
    total = a.astype(np.float32)
    for b in q.before([0.034 * (i + 1) for i in range(n)]):
        cv.accumulate(b, total)
    return cv.convertScaleAbs(total, alpha=1 / (n + 1))


# ---------------------------------------------------------------- subject and background


PART = np.arange(256, dtype=np.float32) / 255


def over(front, back, mask):
    """front where the mask is 255, back where it is 0."""
    k = cv.LUT(mask, PART)
    return cv.blendLinear(front, back, k, cv.subtract(1.0, k))


def behind(a, mask, r):
    """The blurred background without colour of the subject in it."""
    k = max(1, int(r // 4))
    s, m = (small(a, k), small(mask, k)) if k > 1 else (a, mask)
    keep = 1 - cv.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32) / 255 + 1e-3
    top = cv.GaussianBlur(s.astype(np.float32) * keep[:, :, None], (0, 0), max(0.5, r / k))
    low = cv.GaussianBlur(keep, (0, 0), max(0.5, r / k))
    return cv.resize(cv.convertScaleAbs(top / low[:, :, None]), (a.shape[1], a.shape[0]), interpolation=cv.INTER_LINEAR)


def widened(mask, r):
    """The mask grown by r pixels, with a smooth edge."""
    k = max(1, int(r // 5))  # Wide edges are drawn on a smaller mask
    s, n = small(mask, k) if k > 1 else mask, max(1, int(round(r / k)))
    s = cv.GaussianBlur(cv.dilate(s, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))), (0, 0), max(0.5, 0.12 * n))
    return cv.resize(s, (mask.shape[1], mask.shape[0]), interpolation=cv.INTER_LINEAR) if k > 1 else s


@effect("portrait", "subject", "The background goes out of focus", still=True)
def portrait(a, q):
    m = q.subject(a)
    return over(a, behind(a, m, (0.006 + 0.03 * q.amount) * q.h), m)


@effect("colour-pop", "subject", "The subject keeps its colour, the background turns grey", still=True)
def colour_pop(a, q):
    return over(a, mix(a, cv.merge([luma(a)] * 3), min(1, 0.4 + q.amount)), q.subject(a))


@effect("dark-background", "subject", "The background goes dark behind the subject", still=True)
def dark_background(a, q):
    return over(a, cv.convertScaleAbs(a, alpha=1 - 0.85 * q.amount), cv.GaussianBlur(q.subject(a), (0, 0), max(0.5, 0.004 * q.h)))


@effect("aura", "subject", "A glowing outline around the subject", color="#35e0ff")
def aura(a, q):
    m = q.subject(a)
    hard = cv.convertScaleAbs(cv.subtract(m, 90), alpha=2.6)
    ring = cv.subtract(widened(hard, 0.006 * q.h), hard)
    s = small(cv.max(ring, cv.subtract(widened(hard, 0.016 * q.h), hard)), 4) if min(q.w, q.h) > 64 else ring
    glow = cv.resize(cv.GaussianBlur(s, (0, 0), max(0.6, 0.02 * q.h / 4)), (q.w, q.h))
    k = (0.7 + 0.3 * math.sin(q.t * 6)) * (0.5 + 1.1 * q.amount)
    dark = cv.convertScaleAbs(a, alpha=1 - 0.35 * q.amount)
    lit = screen(screen(dark, tint(cv.convertScaleAbs(glow, alpha=1.5 * k), q.color)), tint(cv.convertScaleAbs(ring, alpha=min(1, k)), tuple(int(v + (255 - v) * 0.6) for v in q.color)))
    return over(a, lit, m)


@effect("sticker", "subject", "A white edge around the subject, like cut out of paper", still=True, color="#ffffff")
def sticker(a, q):
    m = q.subject(a)
    hard = cv.convertScaleAbs(cv.subtract(m, 90), alpha=2.6)
    edge = widened(hard, (0.006 + 0.014 * q.amount) * q.h)
    d = max(1, int(0.008 * q.h))
    fall = cv.GaussianBlur(cv.warpAffine(edge, np.float32([[1, 0, d], [0, 1, d]]), (q.w, q.h)), (0, 0), max(0.5, 0.008 * q.h))
    back = shade(a, 1 - 0.45 * fall.astype(np.float32) / 255)
    return over(a, over(np.full_like(a, q.color), back, edge), hard)


@effect("clones", "subject", "Smaller copies of the subject stand on both sides", still=True)
def clones(a, q):
    m = q.subject(a)
    hard = cv.convertScaleAbs(cv.subtract(m, 60), alpha=1.6)
    out = a
    x, y, w, h = cv.boundingRect(cv.compare(hard, 128, cv.CMP_GT))
    if not w:
        return a
    foot = min(q.h, y + h)
    for far, size in ((2, 0.62), (1, 0.8)):
        for side in (-1, 1):
            dx = side * far * (0.12 + 0.16 * q.amount) * q.w
            mat = np.float32([[size, 0, (1 - size) * (x + w / 2) + dx], [0, size, (1 - size) * foot]])
            copy, cover = cv.warpAffine(a, mat, (q.w, q.h)), cv.warpAffine(hard, mat, (q.w, q.h))
            out = over(cv.convertScaleAbs(copy, alpha=1 - 0.13 * far), out, cover)
    return over(a, out, m)


# ---------------------------------------------------------------- movement


@effect("tilt-shift", "motion", "Only a band is sharp, so the world looks like a toy", still=True)
def tilt_shift(a, q):
    k = 3 if min(q.w, q.h) > 48 else 1
    s = cv.GaussianBlur(small(a, k) if k > 1 else a, (0, 0), max(0.6, (0.004 + 0.012 * q.amount) * q.h / k))
    soft = cv.resize(s, (q.w, q.h))
    far = np.clip((np.abs(rows(q.h) / q.h - 0.54) - 0.09) * 5.5, 0, 1)
    k = np.repeat(np.float32(far), q.w, axis=1)
    x, more = cv.blendLinear(a, soft, 1 - k, k), 0.45 * q.amount
    return cv.addWeighted(x, 1 + more, cv.merge([luma(x)] * 3), -more, 0)


@effect("four-mirrors", "motion", "One corner reflected into all four", moves=True, still=True)
def four_mirrors(a, q):
    w, h = (q.w + 1) // 2, (q.h + 1) // 2
    x, y = int((q.w - w) * 0.5 * (1 - q.amount)), int((q.h - h) * 0.5 * (1 - q.amount))
    part = a[y : y + h, x : x + w]
    top = np.hstack([part, cv.flip(part, 1)])[:, : q.w]
    return np.ascontiguousarray(np.vstack([top, cv.flip(top, 0)])[: q.h])


@effect("tunnel", "motion", "A picture in the picture in the picture, without end", moves=True)
def tunnel(a, q):
    k = 0.72 - 0.22 * q.amount
    u = (q.t * 0.55) % 1
    out = affine(a, 1 / k**u)
    for i in range(1, 7):
        s = k ** (i - u)
        w, h = int(q.w * s), int(q.h * s)
        if min(w, h) < 4:
            break
        x, y = (q.w - w) // 2, (q.h - h) // 2
        out[y : y + h, x : x + w] = cv.resize(a, (w, h), interpolation=cv.INTER_AREA)
    return out


@effect("float", "motion", "Drifts gently as if on water", moves=True)
def float_(a, q):
    k = q.amount
    return affine(a, 1 + 0.07 * k + 0.02 * k * math.sin(q.t * 0.9), 1.6 * k * math.sin(q.t * 0.7 + 1), 0.018 * k * q.w * math.sin(q.t * 0.8), 0.03 * k * q.h * math.sin(q.t * 1.15 + 0.6))


# ---------------------------------------------------------------- glitch


@effect("pixel-sort", "glitch", "Bright pixels run down like wet paint")
def pixel_sort(a, q):
    k = 3 if min(q.w, q.h) > 60 else 1
    s = small(a, k) if k > 1 else a.copy()
    h, w = s.shape[:2]
    n = max(4, int(h * (0.12 + 0.35 * q.amount)))
    off = int((q.t * 0.09 % 1) * n)
    # Every column begins at another height, so no straight line runs through the picture
    lift = cv.GaussianBlur(np.float32(dice(q.seed + 5, 1, 4096)[0][: w][None]), (0, 0), 1.2)[0]
    lift = np.int32((lift - lift.min()) / max(1e-6, np.ptp(lift)) * n)
    place = (np.arange(h)[:, None] + lift[None]) % h
    s = np.take_along_axis(s, place[:, :, None], axis=0)
    y = luma(s)
    low = float(np.percentile(y, 62 - 40 * q.amount))
    out = s.copy()
    for top in range(-off, h, n):
        u, v = max(0, top), min(h, top + n)
        if v - u < 3:
            continue
        order = np.argsort(-y[u:v].astype(np.int16), axis=0, kind="stable")
        out[u:v] = np.take_along_axis(s[u:v], order[:, :, None], axis=0)
    wild = dice(q.seed, 1, 4096)[0][np.arange(w) * 7 % 4096] < 0.35 + 0.6 * q.amount
    home = np.argsort(place, axis=0, kind="stable")
    out = np.take_along_axis(out, home[:, :, None], axis=0)
    cover = cv.GaussianBlur(np.take_along_axis(np.uint8((y > low) & wild[None]) * 255, home, axis=0), (0, 0), 0.7)
    big = cv.resize(out, (q.w, q.h), interpolation=cv.INTER_LINEAR) if k > 1 else out
    return over(big, a, cv.resize(cover, (q.w, q.h), interpolation=cv.INTER_LINEAR))


@effect("hologram", "glitch", "A blue projection with lines and flicker", color="#3fd8ff")
def hologram(a, q):
    r = step(q, 18)
    g = luma(split(a, 0.006 * q.w * math.sin(q.t * 7)))
    g = cv.addWeighted(g, 0.75, cv.convertScaleAbs(cv.Laplacian(cv.GaussianBlur(g, (0, 0), 1.2), cv.CV_16S, ksize=3), alpha=2.2), 0.7, 0)
    n = max(2, q.h // 180)
    lines = 0.72 + 0.28 * np.cos((rows(q.h) + q.t * 40 * n) * math.pi / n)
    band = 0.25 * np.exp(-(((rows(q.h) / q.h - (q.t * 0.35) % 1.2 + 0.1) / 0.04) ** 2))
    light = shade(cv.merge([g] * 3), np.clip(np.repeat(np.float32(lines + band), q.w, axis=1) * (0.92 + 0.08 * r.random()), 0, 1))
    deep = tint(cv.extractChannel(light, 0), q.color)
    out = cv.add(deep, cv.convertScaleAbs(light, alpha=0.18))
    if r.random() < 0.35:
        y, m = int(r.random() * q.h * 0.9), max(1, int(0.05 * q.h))
        out[y : y + m] = np.roll(out[y : y + m], int((r.random() - 0.5) * 0.08 * q.w), axis=1)
    return mix(a, out, min(1, 0.35 + q.amount))


@effect("scan-lines", "glitch", "Fine dark lines of an old monitor", still=True)
def scan_lines(a, q):
    n = max(2, round(q.h / 270))
    k = 1 - (0.25 + 0.5 * q.amount) * (0.5 + 0.5 * np.cos(rows(q.h) * 2 * math.pi / (2 * n)))
    s = cv.GaussianBlur(small(a, 4), (0, 0), max(0.5, 0.004 * q.h)) if min(q.w, q.h) > 32 else a
    return screen(shade(cv.convertScaleAbs(a, alpha=1.08), np.repeat(np.float32(k), q.w, axis=1)), cv.convertScaleAbs(s, alpha=0.3 * q.amount))


# ---------------------------------------------------------------- light


@effect("shine", "light", "A band of light glides across", color="#ffffff")
def shine(a, q):
    x, y = grid(q.w, q.h)
    at = (q.t * 0.42) % 1.6 - 0.3
    d = x / q.w + 0.35 * y / q.h - at * 1.35
    k = 0.75 * np.exp(-((d / 0.055) ** 2)) + 0.35 * np.exp(-(((d - 0.11) / 0.018) ** 2))
    k = grow(np.float32(k), q.w, q.h) * (0.35 + 0.75 * q.amount)
    return screen(a, tint(cv.convertScaleAbs(np.clip(k, 0, 1), alpha=255), q.color))


@effect("rainbow", "light", "Soft rainbow light lies over the picture")
def rainbow(a, q):
    w, h = 96, 54
    x, y = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32), np.linspace(0, 1, h, dtype=np.float32))
    hue = (x * 0.75 + y * 0.35 + 0.06 * fluid(q, w, h, 0.3, 0.03 * q.t) + q.t * 0.07) % 1
    band = cv.cvtColor(np.dstack([hue * 360, np.full_like(hue, 0.78), np.full_like(hue, 1.0)]), cv.COLOR_HSV2RGB)
    return screen(cv.convertScaleAbs(a, alpha=1 - 0.2 * q.amount), cv.convertScaleAbs(band, alpha=255 * 0.42 * q.amount))


@effect("prism", "light", "Edges repeat in the colours of glass", moves=True)
def prism(a, q):
    k = (0.02 + 0.05 * q.amount) * (1 + 0.15 * math.sin(q.t * 1.4))
    s = small(a, 2) if min(q.w, q.h) > 32 else a
    r, g, b = cv.split(affine(s, 1 + 2.2 * k)), cv.split(affine(s, 1 + 3.4 * k)), cv.split(affine(s, 1 + 4.8 * k))
    ghost = cv.resize(cv.merge([r[0], g[1], b[2]] if len(r) == 3 else [r[0], g[1], b[2], g[3]]), (q.w, q.h))
    x, y = grid(q.w, q.h)
    far = np.clip((grow(np.hypot(x / q.w - 0.5, y / q.h - 0.5), q.w, q.h) - 0.16) * 3.6, 0, 1) * (0.45 + 0.4 * q.amount)
    return cv.blendLinear(a, ghost, 1 - far, far)


# ---------------------------------------------------------------- particles


@effect("fireworks", "particles", "Rockets burst into falling stars")
def fireworks(a, q):
    k = 2
    w, h = max(2, q.w // k), max(2, q.h // k)
    out, every, long = np.zeros((h, w, 3), np.uint8), 0.9 - 0.55 * q.amount, 1.9
    inks = [(255, 90, 90), (255, 210, 90), (110, 220, 255), (170, 255, 140), (225, 140, 255), (255, 170, 210)]
    first = math.floor((q.t - long) / every)
    for n in range(first, math.floor(q.t / every) + 1):
        u = (q.t - n * every) / long
        if not 0 <= u < 1:
            continue
        d = dice(q.seed * 13 + n % 997, 61, 4)
        x, y, size = 0.12 + 0.76 * d[60, 0], 0.16 + 0.36 * d[60, 1], 0.19 + 0.19 * d[60, 2]
        ink = inks[int(d[60, 3] * len(inks)) % len(inks)]
        go, past = 1 - (1 - u) ** 4, 1 - (1 - max(0, u - 0.07)) ** 4
        for turn, far, tone, _ in d[:60]:
            c, s, r = math.cos(turn * 2 * math.pi), math.sin(turn * 2 * math.pi), size * (0.45 + 0.55 * far) * h
            p = [(int((x * w + c * r * v) * 16), int((y * h + s * r * v + 0.16 * h * z * z) * 16)) for v, z in ((past, max(0, u - 0.07)), (go, u))]
            k_ = (1 - u) ** 0.8 * (0.6 + 0.4 * tone) * (1 if u < 0.6 or tone > 0.4 else 0.4)
            cv.line(out, *p, tuple(int(v * k_) for v in ink), max(1, round(h / 300)), cv.LINE_AA, 4)
    glow = cv.resize(cv.GaussianBlur(small(out, 4), (0, 0), 2.5), (w, h)) if min(w, h) > 16 else out
    return screen(cv.convertScaleAbs(a, alpha=1 - 0.5 * q.amount), cv.add(out, cv.convertScaleAbs(glow, alpha=2.2)))


_b = np.linspace(0, 2 * math.pi, 30, endpoint=False)
LEAF = np.column_stack([np.sin(_b) * (0.62 + 0.16 * np.cos(3 * _b)), np.cos(_b)])


@effect("leaves", "particles", "Autumn leaves blow past")
def leaves(a, q):
    n = int(14 + 60 * q.amount)
    d = dice(q.seed, 74, 7)[:n].T
    y = (d[1] + q.t * (0.10 + 0.10 * d[2])) % 1.25 - 0.12
    x = (d[0] + q.t * (0.08 + 0.09 * d[3]) + 0.045 * np.sin(q.t * 1.7 + 6 * d[4])) % 1.25 - 0.12
    flat = 0.25 + 0.75 * np.abs(np.cos(q.t * (1.2 + 1.5 * d[5]) + 6 * d[6]))
    inks = [(214, 98, 32), (232, 152, 42), (178, 62, 30), (238, 190, 74), (140, 84, 40)]
    return scatter(a, q, d, x, y, 0.010 + 0.014 * d[2], q.t * (d[5] - 0.4) * 2.2 + 6 * d[4], flat, [LEAF], inks)


@effect("speed-lines", "particles", "Drawn lines rush towards the middle", color="#ffffff")
def speed_lines(a, q):
    k = 2 if min(q.w, q.h) > 40 else 1
    w, h = q.w // k, q.h // k
    r = np.random.default_rng((q.seed + 1) * 7919 + int(q.t * 14 + 1e-6))
    out, far = np.zeros((h, w), np.uint8), math.hypot(w, h) * 0.56
    n = int(50 + 130 * q.amount)
    turn = (np.arange(n) + r.random(n)) * 2 * math.pi / n
    near = (0.34 - 0.1 * q.amount + 0.24 * r.random(n)) * math.hypot(w, h)
    wide = (0.002 + 0.010 * r.random(n) ** 2) * math.pi
    p = lambda c, s: (int((w / 2 + c) * 16), int((h / 2 + s) * 16))  # noqa: E731
    for t, x, b in zip(turn, near, wide):
        cv.fillPoly(out, [np.int32([p(x * math.cos(t), x * math.sin(t)), p(far * math.cos(t - b), far * math.sin(t - b)), p(far * math.cos(t + b), far * math.sin(t + b))])], 235, cv.LINE_AA, 4)
    mask = cv.resize(out, (q.w, q.h), interpolation=cv.INTER_LINEAR)
    return over(np.full_like(a, q.color), a, cv.convertScaleAbs(mask, alpha=0.55 + 0.45 * q.amount))


# ---------------------------------------------------------------- film and art


@effect("film-grain", "film", "Fine moving grain of real film")
def film_grain(a, q):
    r, k = step(q, 24), max(1.0, q.h / 760)  # As fine as the picture allows
    n = r.integers(0, 255, (max(2, round(q.h / k)), max(2, round(q.w / k))), np.uint8)
    n = cv.resize(n, (q.w, q.h), interpolation=cv.INTER_LINEAR)
    k = 0.3 * q.amount
    return cv.addWeighted(a, 1, cv.merge([n] * 3), k, -127.5 * k)


@effect("vignette", "film", "The corners grow dark", still=True)
def vignette(a, q):
    x, y = np.meshgrid(np.linspace(-1, 1, 64, dtype=np.float32), np.linspace(-1, 1, 36, dtype=np.float32))
    return shade(a, np.clip(1 - (0.25 + 0.75 * q.amount) * np.clip((x * x + y * y - 0.28) / 1.72, 0, 1) ** 1.15, 0, 1))


@effect("film-strip", "film", "A strip of film with holes runs through", moves=True)
def film_strip(a, q):
    out, bar = a.copy(), int(q.h * (0.07 + 0.06 * q.amount))
    if bar < 2:
        return out
    move = int(q.t * 0.35 * q.h)
    inner = q.h - 2 * bar
    out[bar : q.h - bar] = cv.resize(a, (q.w, inner), interpolation=cv.INTER_AREA)[:]
    for y in (0, q.h - bar):
        out[y : y + bar] = (14, 12, 12) if a.shape[2] == 3 else (14, 12, 12, 255)
        gap, w, h = max(4, int(bar * 0.86)), max(2, int(bar * 0.46)), max(2, int(bar * 0.5))
        top = y + (bar - h) // 2
        for x in range(-(move % gap), q.w, gap):
            if x + w > 0:
                out[top : top + h, max(0, x) : x + w] = (226, 220, 206) if a.shape[2] == 3 else (226, 220, 206, 255)
    return out


@effect("chalk", "film", "White chalk on a blackboard", still=True)
def chalk(a, q):
    g = cv.GaussianBlur(luma(a), (0, 0), max(0.6, 0.0016 * q.h))
    e = cv.addWeighted(cv.convertScaleAbs(cv.Sobel(g, cv.CV_16S, 1, 0)), 1, cv.convertScaleAbs(cv.Sobel(g, cv.CV_16S, 0, 1)), 1, 0)
    e = cv.convertScaleAbs(cv.subtract(e, 14), alpha=2.6 + 2 * q.amount)
    rough = np.random.default_rng(q.seed).integers(90, 255, (max(2, q.h // 2 + 1), max(2, q.w // 2 + 1)), np.uint8)
    e = cv.multiply(e, cv.resize(rough, (q.w, q.h), interpolation=cv.INTER_NEAREST), scale=1 / 255)
    dust = cv.resize(cv.convertScaleAbs(fluid(q, 64, 36, 0.8) * 7 + 26), (q.w, q.h))
    board = cv.merge([cv.convertScaleAbs(dust, alpha=k, beta=b) for k, b in ((0.9, 4), (1.0, 22), (0.95, 14))])
    fill = cv.convertScaleAbs(cv.merge([g] * 3), alpha=0.22)
    return mix(a, screen(cv.add(board, fill), cv.GaussianBlur(e, (0, 0), 0.6)), min(1, 0.45 + q.amount))
