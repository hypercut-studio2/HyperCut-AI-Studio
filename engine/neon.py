"""Neon words: glowing letters with light flowing through them, that bend, zoom and slide.

One word or short phrase per clip. Overlap two clips by the exit time and the first hands
over to the second. Every frame depends only on its own time, so seeking and parallel
export agree.
"""

import math
from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import ImageColor
from .type import Drawn, letter_mask

MOVES = dict(zoom=(0, 0), fade=(0, 0), left=(-1, 0), right=(1, 0), up=(0, -1), down=(0, 1))
DEFAULTS = dict(
    text="",
    font="",
    axes={},
    color="#ff1fe0",
    light="#ffffff",
    size=0.32,
    width=0.8,
    weight=0.012,
    skew=0.25,
    angle=4.0,
    flow=1.0,
    wave=1.0,
    glow=1.0,
    enter="zoom",
    exit="zoom",
    enter_time=0.3,
    exit_time=0.18,
    bpm=0.0,
    beat=0.0,
    seed=1,
)
RANGES = dict(
    size=(0.02, 1), width=(0.1, 1), weight=(0, 0.1), skew=(-1, 1), angle=(-90, 90),
    flow=(0, 1), wave=(0, 4), glow=(0, 2), enter_time=(0.02, 3), exit_time=(0.02, 3),
    bpm=(0, 400), beat=(-1e4, 1e4), seed=(0, 1e6),
)  # fmt: skip


def params(given):
    """Checked settings with defaults filled in."""
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown neon setting {sorted(unknown)}. Choose from {', '.join(DEFAULTS)}")
    p = {**DEFAULTS, **given}
    if not isinstance(p["text"], str) or not p["text"].strip():
        raise ValueError("neon needs text")
    for k, (lo, hi) in RANGES.items():
        v = p[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"neon {k} is a number from {lo} to {hi}")
    for k in ("enter", "exit"):
        if p[k] not in MOVES:
            raise ValueError(f"neon {k} is one of {', '.join(MOVES)}")
    for k in ("color", "light"):
        ImageColor.getrgb(p[k])
    return p


@lru_cache(48)
def letters(root, text, font, axes, size, weight):
    """Coverage of the words at one size, with room around them."""
    c = dict(text=text, font=font, size=size / 2, span=1, wrap=1e6, padding=0)
    if axes:
        c["axes"] = dict(axes)
    a = letter_mask(root, c)
    n = round(weight * size)
    if n:
        a = cv.copyMakeBorder(a, 2 * n, 2 * n, 2 * n, 2 * n, cv.BORDER_CONSTANT)
        a = np.where(a > 150, a, 0).astype(np.uint8)  # Specks would grow into dots
        # Thickened along slanted strokes, which keeps torn brush tips sharp.
        for x, y in ((0.35, 1.7), (0.9, 0.35)):
            brush = np.zeros((4 * n + 1,) * 2, np.uint8)
            dx, dy = round(x * n), round(y * n)
            cv.line(brush, (2 * n - dx, 2 * n + dy), (2 * n + dx, 2 * n - dy), 1, 1)
            a = cv.dilate(a, brush)
        a = cv.GaussianBlur(a, (0, 0), 0.8)
    a = cv.copyMakeBorder(a, 4, 4, 4, 4, cv.BORDER_CONSTANT)
    a.setflags(write=False)
    return a


@lru_cache(8)
def noise(seed, n=256):
    """Smooth noise that repeats seamlessly. Mean 0, deviation 1."""
    r = np.random.default_rng(seed)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))) * n
    band = np.where((f > 0) & (f < 14), 1 / np.maximum(f, 1) ** 1.1, 0)
    a = np.fft.ifft2(band * np.exp(2j * np.pi * r.random((n, n)))).real
    return (a / a.std()).astype(np.float32)


@lru_cache(24)
def tiled(seed):
    """Three by three copies of the noise, so that lookups near its edge need no wrapping."""
    a = np.tile(noise(seed), (3, 3))
    a.setflags(write=False)
    return a


def sample(tex, x, y, kx, ky, dx, dy):
    """Noise at (x * kx + dx, y * ky + dy). One unit is the height of the letters."""
    n = len(tex) // 3
    k = n / 4  # The noise spans four units
    # Only the offset grows with time. Taken modulo the noise, it stays inside the copies.
    mx = cv.addWeighted(x, kx * k, x, 0, dx * k % n + n)
    my = cv.addWeighted(y, ky * k, y, 0, dy * k % n + n)
    return cv.remap(tex, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def limited(x):
    return cv.min(cv.max(x, 0), 1)


def veins(x, y, t, seed):
    """Bright moving lines like light under water, 0..1."""
    a, b, c = (tiled(int(seed) * 10 + k) for k in range(3))
    bend = sample(c, x, y, 0.8, 0.8, 0.25 * t, -0.17 * t)
    x, y = cv.addWeighted(x, 1, bend, 0.09, 0), cv.addWeighted(y, 1, bend, -0.09, 0)
    one = sample(a, x, y, 1.35, 1.1, 0.50 * t, 0.20 * t)
    two = sample(b, x, y, 1.55, 1.3, -0.40 * t, 0.28 * t)
    gap = cv.addWeighted(one, 1 / 0.13, two, -1 / 0.13, 0)
    # A line thinner than a pixel breaks up into dots. It is drawn wider and fainter instead.
    steep = cv.magnitude(*(cv.Sobel(gap, cv.CV_32F, *d, scale=1 / 8) for d in ((1, 0), (0, 1))))
    ease = 1 / cv.max(1.25 * steep, 1)
    gap *= ease
    line = cv.exp(cv.multiply(gap, gap, scale=-1)) * (0.45 + 0.55 * ease)
    where = sample(c, x, y, 0.75, 0.75, -0.40 * t, 0.34 * t)
    where = limited(cv.addWeighted(where, 1 / 1.3, where, 0, 0.75 / 1.3))
    flare = limited(cv.addWeighted(one, 1, two, 1, -1.9))  # Broad flashes where both are high
    return cv.min(cv.multiply(cv.addWeighted(line, 1.15, flare, 1, 0), where), 1)


def motion(p, t, span, w, h):
    """Scale, turn, offset, opacity and bend of the word at time t."""
    going_in = min(1, max(0, t / min(p["enter_time"], span / 2)))
    out = min(p["exit_time"], span / 2)
    going = min(1, max(0, (t - span + out) / out))
    settle = 1 - (1 - going_in) ** 4
    s = 0.84 + 0.16 * min(1, max(0, t / span))
    x = y = 0.0
    dx, dy = MOVES[p["enter"]]
    if p["enter"] == "zoom":
        s *= 0.42 + 0.58 * (1 - (1 - going_in) ** 3)
    x += dx * w * 0.8 * (1 - settle)
    y += dy * h * 0.8 * (1 - settle)
    dx, dy = MOVES[p["exit"]]
    if p["exit"] == "zoom":
        s *= 1 + 0.38 * going**2
    x += dx * w * 0.8 * going**3
    y += dy * h * 0.8 * going**3
    # Swings a little past its resting angle, as a hung sign does.
    swing = math.exp(-4.5 * going_in) * math.cos(5.2 * going_in) * (1 - going_in)
    turn = p["angle"] - 11 * swing * (p["enter"] != "fade") + 3 * going**2
    show = min(1, going_in / 0.3) * (1 - going ** (1.6 if p["exit"] in ("zoom", "fade") else 4))
    bend = 0.75 + 2.6 * (1 - going_in) ** 2 + 2.2 * going**2
    s *= 1 + 0.03 * pulse(p, t)
    return s, math.radians(turn), x, y, show, bend


def pulse(p, t):
    """Swells quickly on each beat and fades until the next. Never jumps."""
    if not p["bpm"]:
        return 0.0
    since = (t - p["beat"]) % (60 / p["bpm"])
    rise = min(1, since / 0.08)
    return rise * rise * (3 - 2 * rise) * math.exp(-5 * since)


def render(ctx):
    p = params(ctx.clip.get("params", {}))
    w, h, t, span = ctx.w, ctx.h, ctx.t, ctx.clip["span"]
    axes = tuple(sorted(p["axes"].items()))
    em = p["size"] * h
    probe = letters(ctx.root, p["text"], p["font"], axes, 100, p["weight"])
    wide = (probe.shape[1] + abs(p["skew"]) * probe.shape[0]) / 100
    em = min(em, p["width"] * w / wide)
    big = max(8, round(em * 1.15))  # Drawn above its final size, so growth stays sharp
    src = letters(ctx.root, p["text"], p["font"], axes, big, p["weight"])
    H, W = src.shape
    s, turn, ox, oy, show, bend = motion(p, t, span, w, h)
    if show <= 0.002:
        return None
    tall = H / big  # Height of the letters in em

    def placed(at):
        s, turn, ox, oy, *_ = motion(p, at, span, w, h)
        return s * em, turn, w / 2 + ox, h / 2 + oy

    def back(x, y, at, amount):
        """Canvas pixels to em units from the middle of the word, with the bend undone."""
        k, a, cx, cy = placed(at)
        x, y = (x - cx) / k, (y - cy) / k
        x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
        ripple = p["wave"] * amount * 0.03
        y = y + ripple * np.sin(2.6 * x + 7.5 * at) + 0.5 * ripple * np.sin(5.3 * x - 9.1 * at)
        x = x + p["skew"] * y + 0.8 * ripple * np.sin(4.2 * y + 6.3 * at)
        return x.astype(np.float32), y.astype(np.float32)

    # A fast move is smeared, as a camera shutter does.
    step = 0.8 / ctx.project["fps"]
    a, b = placed(t - step / 2), placed(t + step / 2)
    travel = math.hypot(a[2] - b[2], a[3] - b[3]) + abs(a[0] - b[0]) * wide / 2
    shots = int(min(12, max(1, math.ceil(travel / 5))))

    reach_x = (wide / 2 + 0.25) * s * em + travel
    reach_y = (tall / 2 + 0.25) * s * em + reach_x * abs(math.sin(turn)) + travel
    # What the smear drags in from beyond the edge must be drawn too.
    over = travel + 1 if shots > 1 else 0
    x0, x1 = max(-over, w / 2 + ox - reach_x), min(w + over, w / 2 + ox + reach_x)
    y0, y1 = max(-over, h / 2 + oy - reach_y), min(h + over, h / 2 + oy + reach_y)
    if min(x1, w) - max(x0, 0) < 12 or min(y1, h) - max(y0, 0) < 12:
        return None

    def grid(x0, y0, bw, bh):
        """Every eighth pixel of a box, with one block of rim. Positions change smoothly."""
        return np.meshgrid(
            *(
                a - BLOCK + CELL * np.arange((n + 2 * BLOCK) // CELL, dtype=np.float32) + (CELL - 1) / 2
                for a, n in ((x0, bw), (y0, bh))
            )
        )

    def blocks(a, b):
        """Whole blocks, so that every smaller grid lines up. The last may leave the canvas."""
        a = math.floor(a / BLOCK) * BLOCK
        return a, math.ceil((b - a) / BLOCK) * BLOCK

    (x0, bw), (y0, bh) = blocks(x0, x1), blocks(y0, y1)
    # A smeared picture has no fine detail, so it is made at half size.
    f = 1 if shots < 4 else 2
    passes = math.ceil(math.log2(shots))
    first = t - step / 2 * (1 - 0.5**passes)
    u, v = back(*grid(x0, y0, bw, bh), first, bend)
    cover = placed_letters(src, u * big + W / 2, v * big + H / 2, bw // f, bh // f, f)
    for i in range(passes):
        # Averaging with a copy half as far away each time doubles the moments in the smear.
        gap = step / 2 ** (i + 1)
        m = between(placed(t - gap / 2), placed(t + gap / 2), x0 + (f - 1) / 2, y0 + (f - 1) / 2, f)
        moved = cv.warpAffine(
            cover, m, cover.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        cover = cv.addWeighted(cover, 0.5, moved, 0.5, 0)
    if f == 2:
        cover = cv.resize(cover, (bw, bh), interpolation=cv.INTER_LINEAR)
    cut_x, cut_y = max(0, -x0), max(0, -y0)
    cover = cover[cut_y:, cut_x:]
    x0, y0 = x0 + cut_x, y0 + cut_y
    bw, bh = min(bw - cut_x, -(-w // BLOCK) * BLOCK - x0), min(bh - cut_y, -(-h // BLOCK) * BLOCK - y0)
    cover = cover[:bh, :bw]

    # The light is worked out for every third pixel, with one pixel of rim.
    u, v = (
        cv.resize(q, ((bw + 2 * BLOCK) // 3, (bh + 2 * BLOCK) // 3), interpolation=cv.INTER_LINEAR)
        for q in back(*grid(x0, y0, bw, bh), t, bend)
    )
    rim = BLOCK // 3 - 1
    lit = veins(u[rim:-rim, rim:-rim], v[rim:-rim, rim:-rim], t, p["seed"])
    lit *= p["flow"] / shots**0.7  # Light smears away in a fast move

    # Glow is made small and enlarged. It has no detail to lose.
    small = np.zeros((-(-h // GLOW), -(-w // GLOW)), np.float32)
    part = cv.resize(cover, (bw // GLOW, bh // GLOW), interpolation=cv.INTER_AREA) * SHARE
    part *= 1 + 0.7 * cv.resize(lit[1:-1, 1:-1], part.shape[::-1], interpolation=cv.INTER_AREA)
    view = small[y0 // GLOW :, x0 // GLOW :][: part.shape[0], : part.shape[1]]
    view[:] = part[: view.shape[0], : view.shape[1]]
    r = s * em / GLOW
    halo = sum(
        a * blurred(small, max(0.5, spread * r))
        for a, spread in ((0.6, 0.05), (0.55, 0.16), (0.5, 0.42), (0.5, 0.85))
    )
    strength = p["glow"] * (1 + 0.45 * pulse(p, t))
    halo = 1 - cv.exp(-0.85 * strength * halo)
    return shine(ctx, p, cover, lit, halo, x0, y0, show)


SHARE = np.float32(1 / 255)
CELL, GLOW = 8, 6  # Pixel sizes of the position grid and of the small glow picture
BLOCK = 24  # Divides evenly by both, and by the three of the light
STRIP = 2 * BLOCK  # Rows drawn at a time, few enough to stay in the processor cache


def placed_letters(src, u, v, w, h, f):
    """The letters looked up at the coarse positions u, v. f is the size of a pixel."""
    out, k, rim = np.empty((h, w), np.uint8), CELL // f, BLOCK // f
    for top in range(0, h, STRIP // f):
        n = min(STRIP // f, h - top)
        first, count = BLOCK // CELL - 1 + top // k, n // k + 2  # One spare row on each side
        x, y = (
            cv.resize(
                q[first : first + count], (q.shape[1] * k, count * k), interpolation=cv.INTER_LINEAR
            )[k:-k, rim:-rim]
            for q in (u, v)
        )
        out[top : top + n] = cv.remap(src, x, y, cv.INTER_LINEAR)
    return out


def between(early, late, ox, oy, f):
    """Affine map from a pixel at the later moment to where the same ink was earlier."""
    k = early[0] / late[0]
    c, s = k * math.cos(late[1] - early[1]), k * math.sin(late[1] - early[1])
    m = np.array([[c, -s], [s, c]])
    # Canvas position is f times the pixel plus the offset of the box.
    shift = np.array(early[2:]) - m @ np.array(late[2:])
    box = np.array([ox, oy])
    return np.column_stack([m, (m @ box + shift - box) / f])


def blurred(a, sigma):
    """Gaussian blur. Wide ones are made on a smaller picture, which looks the same."""
    h, w = a.shape
    if sigma < 10 or min(h, w) < 16:
        return cv.GaussianBlur(a, (0, 0), sigma)
    half = cv.resize(a, ((w + 1) // 2, (h + 1) // 2), interpolation=cv.INTER_AREA)
    return cv.resize(blurred(half, sigma / 2), (w, h), interpolation=cv.INTER_LINEAR)


def shine(ctx, p, cover, lit, halo, x0, y0, show):
    """Colour, light and glow in one pass over the rows that show anything."""
    w, h = ctx.w, ctx.h
    ink = [c / 255 for c in ImageColor.getrgb(p["color"])[:3]]
    light = [c / 255 for c in ImageColor.getrgb(p["light"])[:3]]
    top, bottom = y0, min(h, y0 + cover.shape[0])
    left, right = x0, min(w, x0 + cover.shape[1])
    ys = np.flatnonzero(halo.max(axis=1) * show > 0.001)
    xs = np.flatnonzero(halo.max(axis=0) * show > 0.001)
    if len(ys):  # Without a glow only the letters show
        left = min(left, max(0, xs[0] - 1) * GLOW)
        right = max(right, min(w, (xs[-1] + 2) * GLOW))
        top = min(top, max(0, ys[0] - 1) * GLOW) // BLOCK * BLOCK
        bottom = max(bottom, min(h, (ys[-1] + 2) * GLOW))
    grain = dither(w, h)
    # Columns of the letters inside the strip
    a, b = x0 - left, min(w, x0 + cover.shape[1]) - left
    i0, i1 = left // GLOW, -(-right // GLOW)
    j0, j1 = max(0, i0 - 1), min(halo.shape[1], i1 + 1)

    def rows(at, n, black):
        y = top + at
        r0, r1 = y // GLOW, -(-(y + n) // GLOW)
        s0, s1 = max(0, r0 - 1), min(len(halo), r1 + 1)
        glow = cv.resize(
            halo[s0:s1, j0:j1], ((j1 - j0) * GLOW, (s1 - s0) * GLOW), interpolation=cv.INTER_LINEAR
        )
        skip = y - s0 * GLOW
        glow = glow[skip : skip + n, left - j0 * GLOW : right - j0 * GLOW]
        shining = None
        c, d = max(y, y0), min(y + n, y0 + len(cover))  # Rows that hold letters
        if c < d:
            m = np.multiply(cover[c - y0 : d - y0, : b - a], SHARE, dtype=np.float32)
            glow = glow.copy()
            view = glow[c - y : d - y, a:b]
            view += m * (1 - view)
            z = (c - y0) // 3
            band = lit[z : z + -(-(d - c) // 3) + 2]
            band = cv.resize(band, (band.shape[1] * 3, len(band) * 3), interpolation=cv.INTER_LINEAR)
            shining = np.zeros(glow.shape, np.float32)
            shining[c - y : d - y, a:b] = m * band[3 : 3 + d - c, 3 : 3 + b - a]
        speck = cv.threshold(glow, 0.002, 0.35, cv.THRESH_BINARY)[1]
        speck *= grain[y : y + n, left:right]
        level = cv.addWeighted(glow, 255 * show, speck, 1, 0)
        planes = [
            cv.addWeighted(
                level, ink[k], level if shining is None else shining,
                0 if shining is None else 255 * show * (light[k] - ink[k]), 0, dtype=cv.CV_8U,
            )
            for k in range(3)
        ]  # fmt: skip
        if black:
            planes.append(np.full(level.shape, 255, np.uint8))
        else:
            planes.append(cv.addWeighted(level, 1, level, 0, 0, dtype=cv.CV_8U))
        return cv.merge(planes)

    return Drawn(rows, left, top, right - left, bottom - top, STRIP)


@lru_cache(4)
def dither(w, h):
    """Fine noise that hides steps in the dark parts of the glow."""
    return np.random.default_rng(5).standard_normal((h, w), dtype=np.float32)
