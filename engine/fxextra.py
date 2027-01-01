"""More ready-made effects: openings and endings, repairs for weak footage, and more weather, light, art and movement."""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np

from .fx import ALL, LOOKS, Effect, affine, bend, curve, dice, effect, flatten, fluid, grey, grid, look, luma, mix, pop, pulse, rows, screen, shade, small, step, tint, tone
from .fxinside import layers, soft

# ---------------------------------------------------------------- more looks

MORE = {
    "autumn": ("Orange leaves and warm brown shadows", lambda x: tone(curve(pop(x, 1.15) * np.float32([1.08, 0.98, 0.84]), 0.4), (0.28, 0.14, 0.08), (0.6, 0.38, 0.05), 0.45)),
    "winter": ("Cold, pale and clear", lambda x: tone(curve(pop(x, 0.7) * np.float32([0.94, 1.0, 1.1]), 0.25, 0.04), (0.08, 0.18, 0.36), (0.42, 0.48, 0.56), 0.35)),
    "black-gold": ("Black and white where only gold keeps its colour", lambda x: black_gold(x)),
    "infrared": ("Trees turn pink as on infrared film", lambda x: curve(np.clip(x @ np.float32([[0.1, 0.2, 0.5], [1.1, 0.35, 0.5], [-0.15, 0.55, 0.3]]), 0, 1), 0.4)),
    "cross-process": ("Film developed in the wrong bath: green lights, blue shadows", lambda x: np.stack([curve(x[..., 0], 0.9), curve(x[..., 1], 0.6, 0.02), curve(x[..., 2], -0.2, 0.14, 0.86)], -1)),
    "pink-sky": ("Soft pink and violet evening", lambda x: tone(0.05 + 0.95 * pop(x, 1.05), (0.32, 0.12, 0.42), (0.62, 0.34, 0.46), 0.42)),
    "matte-blue": ("Calm, flat and slightly blue", lambda x: tone(curve(pop(x, 0.78), -0.15, 0.09, 0.93), (0.1, 0.2, 0.34), (0.36, 0.4, 0.42), 0.42)),
    "emerald": ("Green shadows and golden lights", lambda x: tone(curve(pop(x, 1.05), 0.55), (0.02, 0.32, 0.2), (0.55, 0.46, 0.14), 0.55)),
}  # fmt: skip


def black_gold(x):
    high, low = x.max(-1), x.min(-1)
    warm = np.clip((x[..., 0] - x[..., 2]) * 3.2, 0, 1) * np.clip(1.6 - np.abs(x[..., 1] / np.maximum(x[..., 0], 1e-3) - 0.72) * 5, 0, 1) * np.clip((high - low) * 3, 0, 1)
    base = curve(grey(x), 0.75)
    return base + (pop(x, 1.35) * np.float32([1.05, 0.95, 0.7]) - base) * warm[..., None]


def anime_pop(x):
    """Vibrance for anime: pale colours gain most, already strong ones little; skin stays clean, shadows go deep teal, lights warm."""
    spread = (x.max(-1) - x.min(-1))[..., None]
    x = grey(x) + (x - grey(x)) * (1.0 + 0.85 * (1 - np.clip(spread * 1.6, 0, 1)) ** 1.5 + 0.25)
    return tone(curve(x, 0.55, 0.01), (0.0, 0.16, 0.26), (0.42, 0.26, 0.06), 0.38)


MORE["anime-pop"] = ("Rich, saturated anime colours: pale tones gain most, teal shadows, warm lights", anime_pop)



for _name, (_about, _f) in MORE.items():
    LOOKS[_name] = (_about, _f)
    ALL[_name] = Effect(_name, "look", _about, look(_name), still=True)


# ---------------------------------------------------------------- openings and endings


def opened(q, long=1.1):
    """0 before it begins, 1 when it is open."""
    u = min(1.0, max(0.0, q.t / long))
    return u * u * (3 - 2 * u)


def closed(q, long=1.0):
    u = min(1.0, max(0.0, (q.length - q.t) / long))
    return u * u * (3 - 2 * u)


def lids(a, q, k):
    """k is how far two eyelids are open."""
    if k >= 0.999:
        return a
    h, w = q.h, q.w
    out = cv.GaussianBlur(a, (0, 0), 0.4 + (1 - k) * 0.022 * h) if k < 0.95 else a
    s = 4
    y, x = np.mgrid[0 : h // s + 1, 0 : w // s + 1].astype(np.float32)
    x, y = (x * s / w - 0.5) * 2, (y * s / h - 0.5) * 2
    gap = 1.35 * k * np.sqrt(np.maximum(0, 1.35 - x * x * 0.9))
    m = np.clip((gap - np.abs(y + 0.05 * (1 - k))) / (0.05 + 0.18 * k), 0, 1)
    return shade(out, np.float32(m * (0.35 + 0.65 * k)))


@effect("eyes-open", "opening", "Opens like eyes that wake up, with one blink")
def eyes_open(a, q):
    t = q.t
    k = 0.55 * opened(q, 0.55) if t < 0.62 else 0.55 * max(0.0, 1 - (t - 0.62) / 0.13) if t < 0.75 else min(1.0, (t - 0.75) / 0.8) ** 0.8 if t < 1.55 else 1.0
    return lids(a, q, k)


@effect("eyes-close", "opening", "Closes like eyes that fall asleep at the end of the clip")
def eyes_close(a, q):
    left = q.length - q.t
    k = 1.0 if left > 1.7 else 0.35 + 0.65 * (left - 1.15) / 0.55 if left > 1.15 else 0.35 + 0.5 * math.sin(math.pi * (1.15 - left) / 0.55) if left > 0.6 else 0.35 * max(0.0, left / 0.6)
    return lids(a, q, k)


def curtain(a, q, k):
    if k >= 0.999:
        return a
    h, w = q.h, q.w
    x = np.arange(w, dtype=np.float32) / w
    side = np.minimum(x, 1 - x) * 2
    edge = 1 - k * 1.08
    pull = 1 - 0.55 * k  # The cloth gathers while it is drawn aside
    fold = 0.5 + 0.5 * np.sin(2 * np.pi * 13 * side / max(0.05, pull) + 0.6 * np.sin(q.t * 3))
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    sway = 0.012 * np.sin(q.t * 4 + 6 * y)
    cover = np.clip((edge + sway - side[None]) * w / 6, 0, 1)
    light = (0.28 + 0.72 * fold[None] ** 1.4) * (0.65 + 0.35 * (1 - y)) * (1 - 0.5 * np.clip((edge - side[None]) < 0.02, 0, 1))
    ink = np.uint8(np.clip(light[..., None] * np.float32([176, 18, 28]) + (fold[None] ** 9 * 40)[..., None], 0, 255))
    return cv.blendLinear(ink, a, np.float32(cover), np.float32(1 - cover))


@effect("curtain-open", "opening", "A red theatre curtain is drawn aside")
def curtain_open(a, q):
    return curtain(a, q, opened(q, 1.5))


@effect("curtain-close", "opening", "A red theatre curtain closes at the end of the clip")
def curtain_close(a, q):
    return curtain(a, q, closed(q, 1.4))


def tube(a, q, k):
    """An old television between off (0) and on (1)."""
    if k >= 0.999:
        return a
    h, w = q.h, q.w
    high = max(0.004, ((k - 0.35) / 0.65) ** 2 if k > 0.35 else 0.004)
    wide = min(1.0, max(0.01, k / 0.35))
    H, W = max(2, int(h * high)), max(2, int(w * wide))
    out = np.zeros_like(a)
    piece = cv.resize(a, (W, H), interpolation=cv.INTER_AREA)
    glare = 1 - max(0.0, (k - 0.35) / 0.65)
    piece = cv.addWeighted(piece, 1, np.full_like(piece, 255), 0.95 * glare, 0)
    t, l = (h - H) // 2, (w - W) // 2
    out[t : t + H, l : l + W] = piece
    s = 8
    glow = cv.GaussianBlur(cv.resize(out, (max(2, w // s), max(2, h // s)), interpolation=cv.INTER_AREA), (0, 0), 0.02 * h / s + 0.6)
    return screen(out, cv.convertScaleAbs(glow, alpha=1.4 * glare))


@effect("tv-on", "opening", "Comes on like an old television")
def tv_on(a, q):
    return tube(a, q, min(1.0, max(0.0, q.t / 0.55)))


@effect("tv-off", "opening", "Goes off like an old television at the end of the clip")
def tv_off(a, q):
    return tube(a, q, min(1.0, max(0.0, (q.length - q.t - 0.08) / 0.45)))


def hole(a, q, k, color=(0, 0, 0)):
    if k >= 0.999:
        return a
    m = np.zeros((q.h, q.w), np.uint8)
    r = k * 0.62 * math.hypot(q.w, q.h)
    if r > 0.5:
        cv.circle(m, (q.w * 8, q.h * 8), int(r * 16), 255, -1, cv.LINE_AA, 4)
    s = cv.LUT(m, np.arange(256, dtype=np.float32) / 255)
    return cv.blendLinear(a, np.full_like(a, color), s, 1 - s)


@effect("circle-open", "opening", "A circle opens from the middle, as in old cartoons")
def circle_open(a, q):
    return hole(a, q, opened(q, 0.9) ** 1.3)


@effect("circle-close", "opening", "A circle closes at the end, waits for a moment and shuts")
def circle_close(a, q):
    left = q.length - q.t
    k = 1.0 if left > 1.5 else 0.17 + 0.83 * ((left - 0.7) / 0.8) ** 2 if left > 0.7 else 0.17 if left > 0.25 else 0.17 * max(0.0, left / 0.2)
    return hole(a, q, k)


@effect("blinds-open", "opening", "Blinds turn and let the picture in")
def blinds_open(a, q):
    k = opened(q, 1.0)
    if k >= 0.999:
        return a
    n = 12
    y = (np.arange(q.h, dtype=np.float32) / q.h * n) % 1
    m = np.clip((k * 1.1 - np.abs(y - 0.5) * 2) * q.h / n / 3 + 0.5, 0, 1)
    slat = np.uint8(np.clip((58 + 60 * (1 - np.abs(y - 0.5) * 2) * (1 - k))[:, None, None] * np.float32([1.0, 0.97, 0.9]), 0, 255))
    ink = np.broadcast_to(slat, a.shape).copy()
    m = np.repeat(np.float32(m)[:, None], q.w, 1)
    return cv.blendLinear(a, ink, m, np.float32(1 - m))


@effect("focus-in", "opening", "Begins bright and out of focus and becomes sharp")
def focus_in(a, q):
    k = opened(q, 1.1)
    if k >= 0.999:
        return a
    r = (1 - k) * (0.012 + 0.05 * q.amount) * q.h
    n = max(1, int(r // 4))
    s = cv.GaussianBlur(small(a, n) if n > 1 else a, (0, 0), max(0.3, r / n))
    out = cv.resize(s, (q.w, q.h), interpolation=cv.INTER_LINEAR) if n > 1 else s
    return cv.convertScaleAbs(out, alpha=1 + 0.8 * (1 - k), beta=40 * (1 - k) ** 2)


@effect("mosaic-in", "opening", "Large squares become smaller until the picture is there")
def mosaic_in(a, q):
    k = opened(q, 1.0)
    size = int(round((1 - k) ** 1.6 * 0.14 * q.h))
    if size < 2:
        return a
    s = cv.resize(a, (max(1, q.w // size), max(1, q.h // size)), interpolation=cv.INTER_AREA)
    return cv.resize(s, (q.w, q.h), interpolation=cv.INTER_NEAREST)


@effect("countdown", "opening", "Three, two, one, as at the beginning of an old film")
def countdown(a, q):
    each = 0.8
    i = int(q.t / each)
    if i >= 3:
        return a
    u = q.t / each - i
    h, w = q.h, q.w
    r = min(h, w)
    out = np.full_like(a, 196)
    m = np.zeros((h, w), np.uint8)
    at = -90 + 360 * u
    cv.ellipse(m, (w // 2, h // 2), (2 * max(w, h),) * 2, 0, -90, at, 255, -1)
    out[m > 0] = 150
    line = dict(color=(24, 24, 24), thickness=max(1, r // 240), lineType=cv.LINE_AA)
    cv.line(out, (0, h // 2), (w, h // 2), **line)
    cv.line(out, (w // 2, 0), (w // 2, h), **line)
    for k in (0.36, 0.41):
        cv.circle(out, (w // 2, h // 2), int(k * r), (240, 240, 240), max(2, r // 110), cv.LINE_AA)
    e = np.radians(at)
    cv.line(out, (w // 2, h // 2), (int(w / 2 + 2 * w * math.cos(e)), int(h / 2 + 2 * w * math.sin(e))), **line)
    text, font = str(3 - i), cv.FONT_HERSHEY_TRIPLEX
    size = 0.013 * r
    thick = max(2, int(0.022 * r))
    (tw, th), _ = cv.getTextSize(text, font, size, thick)
    cv.putText(out, text, ((w - tw) // 2, (h + th) // 2), font, size, (20, 20, 20), thick, cv.LINE_AA)
    g = step(q, 14)
    dust = np.uint8(np.clip(240 + 7 * soft(np.float32(np.linspace(0, 3, w)[None].repeat(h, 0)) + g.random(), np.float32(np.linspace(0, 2, h)[:, None].repeat(w, 1)) + g.random(), 3), 120, 255))
    out = cv.multiply(out, cv.merge([dust] * 3), scale=1 / 255)
    x = int(g.random() * w)
    cv.line(out, (x, 0), (x + g.integers(-9, 9), h), (232, 232, 232), 1, cv.LINE_AA)
    return out


def safe(q, most=4.0):
    """The clock of an effect that lights up large parts of the picture. Above this SPEED it goes no faster, because more
    than three flashes a second can cause seizures."""
    return q.t * min(1.0, most / max(0.01, q.speed))


# ---------------------------------------------------------------- repairs


@effect("crisp", "repair", "Sharper without bright lines along the edges, and without more noise", still=True)
def crisp(a, q):
    y, cr, cb = cv.split(cv.cvtColor(a, cv.COLOR_RGB2YCrCb))
    f = y.astype(np.float32)
    fine, wide = f - cv.GaussianBlur(f, (0, 0), 0.9), f - cv.GaussianBlur(f, (0, 0), 2.6)
    # Noise is small everywhere. Real detail is larger than what the calm parts of the picture show
    noise = 1.4826 * float(np.median(np.abs(fine[::3, ::3]))) + 0.35
    strong = lambda d, n: d * np.clip((np.abs(d) - 1.2 * n) / (2.5 * n), 0, 1)  # noqa: E731
    out = f + strong(fine, noise) * (0.5 + 3.0 * q.amount) + strong(wide, 1.3 * noise) * (0.2 + 0.9 * q.amount)
    k = np.ones((3, 3), np.uint8)  # Never brighter than the brightest neighbour by more than a little
    low, high = cv.erode(y, k).astype(np.float32), cv.dilate(y, k).astype(np.float32)
    room = 2 + 9 * q.amount
    out = np.clip(out, low - room, high + room)
    return cv.cvtColor(cv.merge([np.uint8(np.clip(out + 0.5, 0, 255)), cr, cb]), cv.COLOR_YCrCb2RGB)


@effect("clean", "repair", "Takes out noise. Still parts are averaged over time, moving parts stay sharp", past=True)
def clean(a, q):
    now = a.astype(np.float32)
    total, weight = now.copy(), np.ones(a.shape[:2], np.float32)
    limit = 5 + 16 * q.amount
    base = cv.GaussianBlur(a, (0, 0), 1.1)
    for b in q.before([(i + 1) * 2 * q.early for i in range(2 + int(3 * q.amount))]):  # One picture further back each time
        d = cv.absdiff(cv.GaussianBlur(b, (0, 0), 1.1), base).max(2).astype(np.float32)
        d = cv.GaussianBlur(cv.dilate(d, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
        k = np.exp(-((d / (0.42 * limit)) ** 2))
        total += b * k[:, :, None]
        weight += k
    out = np.uint8(np.clip(total / weight[:, :, None] + 0.5, 0, 255))
    y, cr, cb = cv.split(cv.cvtColor(out, cv.COLOR_RGB2YCrCb))
    k = np.clip(1.6 - weight / 2.2, 0.15, 1)  # What moved was not averaged, so it is smoothed inside the picture instead
    calm = cv.bilateralFilter(y, 5, 8 + 26 * q.amount, 2.2)
    y = cv.blendLinear(calm, y, k, 1 - k)
    cr, cb = (cv.bilateralFilter(c, 7, 10 + 22 * q.amount, 4) for c in (cr, cb))
    return cv.cvtColor(cv.merge([y, cr, cb]), cv.COLOR_YCrCb2RGB)


@effect("clear-air", "repair", "Takes away haze and fog and brings back distant colours", still=True)
def clear_air(a, q):
    k = max(1, min(a.shape[:2]) // 270)
    s = small(a, k).astype(np.float32) / 255 if k > 1 else a.astype(np.float32) / 255
    n = max(3, int(0.03 * min(s.shape[:2]))) | 1
    dark = cv.erode(s.min(2), np.ones((n, n), np.uint8))
    top = dark >= np.quantile(dark, 0.995)
    air = np.clip(np.median(s[top], 0), 0.45, 1.0)
    thin = 1 - 0.92 * cv.erode((s / air).min(2), np.ones((n, n), np.uint8))
    g = cv.cvtColor(np.float32(s), cv.COLOR_RGB2GRAY)
    r = (2 * n + 1, 2 * n + 1)
    mg, mt = cv.blur(g, r), cv.blur(thin, r)
    A = (cv.blur(g * thin, r) - mg * mt) / (cv.blur(g * g, r) - mg * mg + 1e-3)
    B = mt - A * mg
    big = cv.resize(cv.merge([cv.blur(A, r), cv.blur(B, r)]), (q.w, q.h), interpolation=cv.INTER_LINEAR)
    f = a.astype(np.float32) / 255
    t = np.clip(big[:, :, 0] * cv.cvtColor(f, cv.COLOR_RGB2GRAY) + big[:, :, 1], 0.42, 1)
    t = 1 - (1 - t) * min(1, 0.35 + 0.9 * q.amount)
    return np.uint8(np.clip(((f - air) / t[:, :, None] + air) * 255 + 0.5, 0, 255))


@effect("light-up", "repair", "Brightens dark places and leaves lights as they are", still=True)
def light_up(a, q):
    k = max(1, min(a.shape[:2]) // 200)
    s = small(a, k) if k > 1 else a
    top = cv.dilate(s.max(2), np.ones((5, 5), np.uint8)).astype(np.float32) / 255
    top = cv.GaussianBlur(top, (0, 0), 0.05 * min(top.shape))
    top = cv.resize(top, (q.w, q.h), interpolation=cv.INTER_LINEAR)
    want = np.maximum(top, 0.04) ** (1 - 0.62 * q.amount)
    gain = np.clip(want / np.maximum(top, 0.04), 1, 5)
    f = a.astype(np.float32) / 255
    out = 1 - (1 - np.clip(f, 0, 1)) ** gain[:, :, None]
    return np.uint8(np.clip(out * 255 + 0.5, 0, 255))


@effect("smooth-skin", "repair", "Evens out skin and leaves eyes, hair and edges sharp", still=True)
def smooth_skin(a, q):
    ycc = cv.cvtColor(a, cv.COLOR_RGB2YCrCb).astype(np.float32)
    y, cr, cb = cv.split(ycc)
    likely = np.exp(-(((cr - 152) / 17) ** 2 + ((cb - 107) / 16) ** 2)) * np.clip((y - 38) / 40, 0, 1)
    likely = cv.GaussianBlur(np.clip(likely * 1.7 - 0.25, 0, 1), (0, 0), 0.006 * q.h + 0.5)
    r = max(2.0, 0.007 * q.h)
    d = int(2 * round(1.5 * r) + 1)
    s = cv.bilateralFilter(a, min(d, 15), 26 + 34 * q.amount, r)
    fine = a.astype(np.float32) - cv.GaussianBlur(a, (0, 0), 0.8)
    out = s + 0.45 * fine  # Pores stay, blemishes go
    k = (likely * min(1, 0.3 + 0.9 * q.amount))[:, :, None]
    return np.uint8(np.clip(a * (1 - k) + out * k + 0.5, 0, 255))


@effect("no-bands", "repair", "Smooths the steps in skies and other soft gradients", still=True)
def no_bands(a, q):
    f = a.astype(np.float32)
    soft_ = cv.blur(f, (0, 0) if False else (2 * int(0.012 * q.h) + 3,) * 2)
    flat = np.abs(cv.GaussianBlur(f, (0, 0), 1.5) - soft_).max(2)
    k = np.clip(1.6 - cv.dilate(flat, np.ones((5, 5), np.uint8)) / (1.2 + 2.4 * q.amount), 0, 1)
    k = cv.GaussianBlur(np.float32(k), (0, 0), 2)[:, :, None]
    dither = dice(q.seed + 9, 256, 256).astype(np.float32)
    dither = np.tile(dither, (q.h // 256 + 1, q.w // 256 + 1))[: q.h, : q.w, None] - 0.5
    return np.uint8(np.clip(f * (1 - k) + (soft_ + dither) * k + 0.5, 0, 255))


# ---------------------------------------------------------------- movement


@effect("jelly", "motion", "Wobbles like jelly after every hit", moves=True)
def jelly(a, q):
    x, y = grid(q.w, q.h)
    since = min((q.t - h for h in q.hits if h <= q.t + 1e-6), default=9) if q.hits else (q.t - q.beat) % (60 / q.bpm if q.bpm else 1.2)
    k = 0.10 * q.amount * math.exp(-3.2 * since) * math.sin(19 * since)
    u, v = (x / q.w - 0.5) * 2, (y / q.h - 0.5) * 2
    return bend(a, x + q.w * k * u * (1 - v * v) * 0.5, y - q.h * k * v * (1 - u * u) * 0.5)


@effect("shockwave", "motion", "A ring of pressure runs through the picture on every hit", moves=True)
def shockwave(a, q):
    x, y = grid(q.w, q.h)
    since = min((q.t - h for h in q.hits if h <= q.t + 1e-6), default=9) if q.hits else (q.t - q.beat) % (60 / q.bpm if q.bpm else 1.4)
    dx, dy = x - q.w / 2, y - q.h / 2
    r = np.hypot(dx, dy) / q.h + 1e-4
    far = 1.5 * since
    k = -0.11 * q.amount * np.exp(-(((r - far) / 0.075) ** 2)) * math.exp(-1.6 * since) / r
    return bend(a, x + dx * k, y + dy * k)


@effect("double-vision", "motion", "Two pictures drift apart and together, as if dizzy")
def double_vision(a, q):
    d = 0.05 * q.amount * q.w * math.sin(q.t * 1.7)
    e = 0.012 * q.amount * q.h * math.sin(q.t * 2.3 + 1)
    return cv.addWeighted(affine(a, 1.03, 0.6 * math.sin(q.t), d, e), 0.5, affine(a, 1.03, -0.6 * math.sin(q.t), -d, -e), 0.5, 0)


# ---------------------------------------------------------------- weather, light and things that fall


@lru_cache(4)
def signs(size):
    """Small made-up letters as a strip of masks."""
    r = np.random.default_rng(11)
    out = []
    for _ in range(48):
        m = np.zeros((size, size), np.uint8)
        for _ in range(r.integers(3, 6)):
            p = r.integers(1, 5, 4) * (size // 5)
            if r.random() < 0.6:
                p[2 + (r.random() < 0.5)] = p[0 + (p[2] == p[0])]
            cv.line(m, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), 255, max(1, size // 11), cv.LINE_AA)
        out.append(m)
    return np.stack(out)


@effect("code-rain", "particles", "Green signs run down the screen", color="#38ff6a")
def code_rain(a, q):
    size = max(8, q.h // 36)
    columns, lines = q.w // size + 1, q.h // size + 2
    r = dice(q.seed + 5, columns, 3)
    head = ((q.t * (5 + 9 * r[:, 0]) + r[:, 1] * 60) % (lines * 1.7)).astype(np.float32)
    y = np.arange(lines, dtype=np.float32)[:, None]
    back = head[None] - y
    light = np.where(back >= 0, np.exp(-back / (4 + 10 * r[:, 2][None])), 0) * (0.35 + 0.65 * (r[:, 1][None] < 0.35 + 0.65 * q.amount))
    white = np.where((back >= 0) & (back < 1), 1.0, 0)
    pick = (np.arange(lines)[:, None] * 7 + np.arange(columns)[None] * 13 + (q.t * 3 + 9 * r[:, 1][None]).astype(int)) % 48
    glyph = signs(size)[pick].astype(np.float32)  # lines x columns x size x size
    sheet = lambda k: np.uint8(np.clip((glyph * k[:, :, None, None]).transpose(0, 2, 1, 3).reshape(lines * size, columns * size), 0, 255))[: q.h, : q.w]  # noqa: E731
    dark = cv.convertScaleAbs(a, alpha=1 - 0.55 * q.amount)
    body = cv.copyMakeBorder(sheet(light), 0, max(0, q.h - lines * size), 0, max(0, q.w - columns * size), cv.BORDER_CONSTANT)[: q.h, : q.w]
    tip = cv.copyMakeBorder(sheet(white * 0.9), 0, max(0, q.h - lines * size), 0, max(0, q.w - columns * size), cv.BORDER_CONSTANT)[: q.h, : q.w]
    return screen(screen(screen(dark, tint(cv.GaussianBlur(body, (0, 0), 0.35 * size), q.color)), tint(body, q.color)), tint(tip, (220, 255, 225)))


@effect("rain-on-glass", "particles", "Drops on a window, with the picture upside down in each of them")
def rain_on_glass(a, q):
    n = int(50 + 170 * q.amount)
    r = dice(q.seed + 21, n, 6)
    size = (0.006 + 0.022 * r[:, 2] ** 2) * q.h
    runs = r[:, 3] > 0.8
    y = r[:, 1] * 1.2 - 0.1
    slide = np.where(runs, ((q.t * (0.10 + 0.25 * r[:, 4]) + r[:, 5]) % 1.3) - 0.1, y) + np.where(runs, 0.012 * np.sin(9 * q.t + 20 * r[:, 0]), 0)
    order = np.argsort(size)
    k = max(1, int(0.010 * q.h // 3))
    out = cv.resize(cv.GaussianBlur(small(a, k) if k > 1 else a, (0, 0), 0.009 * q.h / k + 0.3), (q.w, q.h)) if q.amount > 0.05 else a.copy()
    tiny = cv.flip(cv.resize(a, (96, 96), interpolation=cv.INTER_AREA), -1)
    for i in order:
        s = size[i]
        x0, y0 = r[i, 0] * q.w, slide[i] * q.h
        d = int(2 * s) | 1
        l, t = int(x0 - d // 2), int(y0 - d // 2)
        if l < 0 or t < 0 or l + d >= q.w or t + d >= q.h or d < 5:
            continue
        v, u = np.mgrid[-1 : 1 : d * 1j, -1 : 1 : d * 1j].astype(np.float32)
        e = np.sqrt(u * u * 1.1 + v * v * (0.8 if runs[i] else 1.0))
        m = np.clip((0.92 - e) * d / 3, 0, 1).astype(np.float32)
        drop = cv.resize(tiny, (d, d), interpolation=cv.INTER_LINEAR).astype(np.float32)
        light = 0.62 + 0.5 * np.clip(v + 0.3, -1, 1) + 0.9 * np.exp(-(((u + 0.35) / 0.16) ** 2 + ((v + 0.42) / 0.14) ** 2))
        spot = out[t : t + d, l : l + d]
        out[t : t + d, l : l + d] = np.uint8(np.clip(spot * (1 - m[:, :, None]) + drop * light[:, :, None] * m[:, :, None], 0, 255))
    return out


@effect("lightning-storm", "particles", "Lightning behind everything, at most twice a second")
def lightning_storm(a, q):
    i = int(q.t / 0.62)
    r = np.random.default_rng((q.seed + 1) * 6007 + i)
    since = q.t / 0.62 - i - 0.35 * r.random()
    dark = cv.convertScaleAbs(cv.multiply(a, np.full_like(a, 1), scale=1), alpha=1 - 0.45 * q.amount)
    if since < 0 or r.random() < 0.35:
        return dark
    k = math.exp(-7.5 * since) * (0.7 + 0.3 * math.sin(60 * since))
    sheet = np.zeros((q.h, q.w), np.uint8)
    from .fxinside import jagged

    x = r.uniform(0.15, 0.85) * q.w
    end = np.float32([x + r.normal(0, 0.13) * q.w, r.uniform(0.55, 0.95) * q.h])
    line = jagged(r, (x, -5), end, 0.13, 7)
    w = max(1, int(0.0035 * q.h))
    cv.polylines(sheet, [np.int32(line * 16)], False, 255, w, cv.LINE_AA, 4)
    for _ in range(4):
        j = r.integers(len(line) // 5, len(line) - 8)
        far = line[j] + np.float32([r.normal(0, 0.14) * q.w, r.uniform(0.08, 0.25) * q.h])
        cv.polylines(sheet, [np.int32(jagged(r, line[j], far, 0.18, 5) * 16)], False, 170, max(1, w // 2), cv.LINE_AA, 4)
    lit = cv.addWeighted(dark, 1, np.full_like(a, (205, 220, 255)), 0.32 * k * q.amount, 0)
    n = max(1, q.h // 180)
    glow = cv.resize(cv.GaussianBlur(small(sheet, n) if n > 1 else sheet, (0, 0), 0.012 * q.h / n + 0.5), (q.w, q.h))
    return screen(screen(lit, tint(cv.convertScaleAbs(glow, alpha=2.6 * k), (150, 180, 255))), tint(cv.convertScaleAbs(sheet, alpha=min(1, 1.3 * k)), (240, 246, 255)))


@effect("shooting-stars", "particles", "Stars fall across the upper part of the picture")
def shooting_stars(a, q):
    sheet = np.zeros((q.h, q.w), np.uint8)
    for i in range(3 + int(9 * q.amount)):
        r = dice(q.seed * 17 + i, 40, 5)
        gap = 1.3 + 1.8 * r[0, 0]
        n = int(q.t / gap + r[1, 0])
        u = (q.t / gap + r[1, 0] - n) * gap / 0.55
        if u > 1:
            continue
        x, y, long, fall, bright = r[n % 40]
        g = math.radians(18 + 24 * fall)
        X, Y = (x * 1.2 - 0.1) * q.w, y * 0.45 * q.h
        far = (0.25 + 0.3 * long) * q.w
        head = X + far * u * math.cos(g), Y + far * u * math.sin(g)
        for j in range(22):
            f = j / 22
            p = head[0] - far * 0.42 * f * u * math.cos(g), head[1] - far * 0.42 * f * u * math.sin(g)
            cv.circle(sheet, (int(p[0] * 16), int(p[1] * 16)), int(max(0.6, 0.004 * q.h * (1 - f)) * 16), int(255 * (1 - f) * math.sin(math.pi * min(1, u * 1.02)) * (0.6 + 0.4 * bright)), -1, cv.LINE_AA, 4)
    glow = cv.GaussianBlur(sheet, (0, 0), 0.006 * q.h + 0.4)
    return screen(screen(a, tint(cv.convertScaleAbs(glow, alpha=1.6), (150, 190, 255))), cv.merge([sheet] * 3))


def falling(a, q, draw, many, slow, size, sway=0.05):
    """Things that fall and turn. draw(sheet, x, y, size, turn, tilt, i) paints one of them."""
    r = dice(q.seed + 61, many, 6)
    near = 0.45 + 0.75 * r[:, 2]
    y = (r[:, 1] * 1.25 + q.t * slow * (0.6 + 0.7 * near)) % 1.25 - 0.12
    x = r[:, 0] * 1.1 - 0.05 + sway * np.sin(q.t * (0.8 + r[:, 3]) + 6.3 * r[:, 4])
    out = a.copy()
    for i in np.argsort(near):
        draw(out, x[i] * q.w, y[i] * q.h, size * near[i] * q.h, 6.3 * r[i, 4] + q.t * (r[i, 5] - 0.5) * 3, math.cos(q.t * (2 + 2.5 * r[i, 3]) + 6.3 * r[i, 5]), i)
    return out


@effect("money", "particles", "Banknotes fall from the sky")
def money(a, q):
    def note(out, x, y, s, turn, tilt, i):
        c, z = math.cos(turn), math.sin(turn)
        wide, high = s, max(0.06, abs(tilt)) * s * 0.45
        box_ = lambda u, v: np.int32([[(x + (c * p * wide * u - z * o * high * v)) * 16, (y + (z * p * wide * u + c * o * high * v)) * 16] for p, o in ((-1, -1), (1, -1), (1, 1), (-1, 1))])  # noqa: E731
        k = 0.72 + 0.28 * tilt
        ink = lambda *v: tuple(int(n * k) for n in v)  # noqa: E731
        cv.fillConvexPoly(out, box_(1, 1), ink(118, 158, 112), cv.LINE_AA, 4)
        cv.polylines(out, [box_(0.88, 0.76)], True, ink(66, 104, 66), max(1, int(0.03 * s)), cv.LINE_AA, 4)
        cv.ellipse(out, ((x, y), (0.62 * wide, 1.1 * high), math.degrees(turn)), ink(74, 116, 74), -1, cv.LINE_AA)

    return falling(a, q, note, int(14 + 50 * q.amount), 0.22, 0.055, 0.07)


@effect("butterflies", "particles", "Butterflies flutter through the picture")
def butterflies(a, q):
    r = dice(q.seed + 71, 40, 7)
    out = a.copy()
    inks = [(255, 148, 38), (72, 150, 255), (255, 214, 70), (226, 96, 200)]
    for i in range(int(4 + 16 * q.amount)):
        p = r[i]
        t = q.t * (0.55 + 0.5 * p[0])
        x = (p[1] + 0.13 * math.sin(1.1 * t + 6 * p[2]) + 0.11 * t * (1 if p[3] > 0.5 else -1)) % 1.2 - 0.1
        y = 0.12 + 0.72 * p[4] + 0.07 * math.sin(2.3 * t + 5 * p[5])
        s = (0.018 + 0.022 * p[6]) * q.h
        flap = 0.25 + 0.75 * abs(math.sin(q.t * (9 + 4 * p[0]) + 6 * p[1]))
        turn = 0.4 * math.sin(1.3 * t + p[2] * 6) + (0.35 if p[3] > 0.5 else -0.35)
        c, z = math.cos(turn), math.sin(turn)
        at = lambda u, v: (int((x * q.w + s * (c * u - z * v)) * 16), int((y * q.h + s * (z * u + c * v)) * 16))  # noqa: E731
        ink = inks[i % 4]
        for side in (-1, 1):
            for wing, k in (([(0, -0.1), (0.75, -1.05), (1.25, -0.75), (0.95, -0.05)], 1.0), ([(0, 0.05), (0.85, 0.1), (0.8, 0.8), (0.3, 0.75)], 0.82)):
                shape_ = np.int32([at(side * u * flap, v) for u, v in wing])
                cv.fillConvexPoly(out, shape_, tuple(int(n * k) for n in ink), cv.LINE_AA, 4)
                cv.polylines(out, [shape_], True, (28, 20, 18), max(1, int(0.07 * s)), cv.LINE_AA, 4)
        cv.line(out, at(0, -0.4), at(0, 0.55), (24, 18, 16), max(1, int(0.14 * s)), cv.LINE_AA, 4)
    return out


@effect("fire-frame", "light", "Flames burn along the lower edge", color="#ff6a1a")
def fire_frame(a, q):
    from .fxinside import heat, ramp

    t = safe(q)

    k = max(1, q.h // 360)
    w, h = q.w // k, q.h // k
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) / h, np.arange(h, dtype=np.float32) / h)
    n = 0.5 + 0.5 * layers(x * 0.42, y * 0.24 + 0.42 * t, q.seed, 4)
    up = (1 - y) / (0.16 + 0.42 * q.amount)
    hot = np.clip(1.22 - up - 0.75 * (1 - n) * (0.35 + up), 0, 1)
    ink = np.uint8(np.clip(ramp(hot, heat(q.color)), 0, 255))
    ink, m = cv.resize(ink, (q.w, q.h), interpolation=cv.INTER_CUBIC), cv.resize(np.float32(np.clip(hot * 2.2, 0, 1)), (q.w, q.h), interpolation=cv.INTER_LINEAR)
    glow = cv.resize(cv.GaussianBlur(np.uint8(hot * 255), (0, 0), 0.05 * h), (q.w, q.h))
    return screen(cv.blendLinear(ink, a, 0.75 * m, 1 - 0.75 * m), cv.addWeighted(cv.multiply(ink, cv.merge([0.35 * m] * 3), dtype=cv.CV_8U), 1, tint(cv.convertScaleAbs(glow, alpha=0.5), q.color), 1, 0))


@effect("police-lights", "light", "Red and blue light turns in from both sides")
def police_lights(a, q):
    x = np.linspace(-1, 1, 64, dtype=np.float32)[None].repeat(36, 0)
    y = np.linspace(-1, 1, 36, dtype=np.float32)[:, None]
    g = safe(q, 1.25) * 2 * math.pi * 1.1
    k = 0.75 * q.amount + 0.15
    side = lambda s, p: np.exp(-(((x - s) / 0.95) ** 2) - (y * 0.7) ** 2) * max(0.0, math.sin(g + p)) ** 1.5 * k  # noqa: E731
    red, blue = side(-1, 0), side(1, math.pi)
    light = np.uint8(np.clip(np.stack([red * 255 + blue * 20, red * 18 + blue * 60, red * 24 + blue * 255], -1), 0, 255))
    return screen(cv.convertScaleAbs(a, alpha=1 - 0.4 * q.amount), light)


@effect("candle-light", "light", "Warm light that flickers softly")
def candle_light(a, q):
    k = 0.86 + 0.09 * math.sin(q.t * 7.3) + 0.05 * math.sin(q.t * 17.1 + 1) + 0.03 * math.sin(q.t * 31)
    y, x = np.mgrid[-1:1:36j, -1:1:64j].astype(np.float32)
    m = np.exp(-(((x - 0.06 * math.sin(q.t * 5)) / 1.15) ** 2 + ((y - 0.15) / 1.0) ** 2)) * k
    warm = 1 - q.amount * (1 - (0.22 + 0.95 * m)[..., None] * np.float32([1.0, 0.80, 0.52]))
    big = cv.resize(np.float32(warm), (q.w, q.h), interpolation=cv.INTER_LINEAR)
    return np.uint8(np.clip(a.astype(np.float32) * big, 0, 255))


# ---------------------------------------------------------------- glitch and art


@effect("signal-loss", "glitch", "The picture rolls and tears as if the aerial had fallen off")
def signal_loss(a, q):
    t = safe(q)
    r = step(q, 9)
    k = q.amount * (0.35 + 0.65 * r.random())
    out = np.roll(a, int(((t * 0.55) % 1) * q.h * (1 if (t * 0.37) % 1 < 0.35 else 0)), 0)
    y = np.arange(q.h, dtype=np.float32) / q.h
    tear = 0.10 * k * np.exp(-(((y - (t * 0.7) % 1.2 + 0.1) / 0.05) ** 2)) + 0.012 * k * np.sin(80 * y + 30 * t)
    x = np.tile(np.arange(q.w, dtype=np.float32), (q.h, 1)) + np.float32(tear * q.w)[:, None]
    out = cv.remap(out, x, np.tile(rows(q.h), (1, q.w)), cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
    n = cv.resize(np.uint8(r.random((q.h // 3, q.w // 5)) * 255), (q.w, q.h), interpolation=cv.INTER_NEAREST)
    band = np.float32(np.clip(np.exp(-(((y - (t * 0.7) % 1.2 + 0.1) / 0.09) ** 2)) * 1.1 * k + 0.13 * k, 0, 1))[:, None].repeat(q.w, 1)
    return cv.blendLinear(cv.merge([n] * 3), out, band, 1 - band)


@effect("melt", "glitch", "Colours run down as if the picture were melting", moves=True)
def melt(a, q):
    n = max(24, q.w // 14)
    r = dice(q.seed + 81, n, 2)
    drop = cv.GaussianBlur(np.float32(r[:, 0])[None], (0, 0), 1.6, borderType=cv.BORDER_REFLECT)[0]
    drop = (drop - drop.min()) / max(1e-6, np.ptp(drop))
    far = np.clip(q.t * 0.16 - 0.22 * drop, 0, None) * (0.25 + 1.1 * q.amount) * (0.35 + 1.1 * drop)
    line = cv.resize(np.float32(np.minimum(far, 0.75))[None], (q.w, 1), interpolation=cv.INTER_LINEAR)
    y = np.tile(rows(q.h), (1, q.w))
    x = np.tile(np.arange(q.w, dtype=np.float32), (q.h, 1))
    return cv.remap(a, x, np.maximum(0, y - line * q.h * np.clip(y / q.h * 1.5, 0, 1)), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


@effect("watercolour", "film", "Painted with water: soft areas, paper and darker rims", still=True)
def watercolour(a, q):
    k = max(1, q.h // 540)
    s = small(a, k) if k > 1 else a
    for _ in range(2):
        s = cv.bilateralFilter(s, 9, 44 + 40 * q.amount, 7)
    s = flatten(s, 9, 1.25)
    y = luma(cv.GaussianBlur(s, (0, 0), 1.0)).astype(np.float32)
    rim = np.clip(np.hypot(cv.Sobel(y, cv.CV_32F, 1, 0), cv.Sobel(y, cv.CV_32F, 0, 1)) / 190, 0, 0.34)
    h, w = s.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) / h, np.arange(h, dtype=np.float32) / h)
    paper = 1 + 0.045 * soft(gx * 1.9, gy * 1.9, 4) + 0.05 * soft(gx * 0.12, gy * 0.12, 6)
    out = (255 - (255 - s.astype(np.float32)) * (0.86 + 0.10 * soft(gx * 0.3, gy * 0.3, 8))[..., None]) * (1 - rim)[..., None] * paper[..., None]
    out = cv.resize(np.uint8(np.clip(out + 7, 0, 255)), (q.w, q.h), interpolation=cv.INTER_LINEAR)
    return mix(a, out, min(1, 0.4 + 1.1 * q.amount))


@effect("stained-glass", "film", "Pieces of coloured glass with lead between them", still=True)
def stained_glass(a, q):
    gap = max(10.0, (0.095 - 0.065 * q.amount) * q.h)
    n, m = int(q.w / gap) + 3, int(q.h / gap) + 3
    r = dice(q.seed + 91, n * m, 2).reshape(m, n, 2)
    k = max(1, q.h // 540)
    y, x = np.mgrid[0 : q.h // k, 0 : q.w // k].astype(np.float32)
    cx, cy = x * k / gap + 1, y * k / gap + 1
    ix, iy = np.floor(cx).astype(int), np.floor(cy).astype(int)
    best = second = np.full(cx.shape, 99.0, np.float32)
    who = np.zeros(cx.shape, np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            jx, jy = np.clip(ix + dx, 0, n - 1), np.clip(iy + dy, 0, m - 1)
            d = np.hypot(cx - jx - r[jy, jx, 0], cy - jy - r[jy, jx, 1]).astype(np.float32)
            closer = d < best
            second = np.where(closer, best, np.minimum(second, d))
            who = np.where(closer, jy * n + jx, who)
            best = np.minimum(best, d)
    s = small(a, k)[: q.h // k, : q.w // k].reshape(-1, 3).astype(np.float32) if k > 1 else a.reshape(-1, 3).astype(np.float32)
    count = np.maximum(1, np.bincount(who.ravel(), minlength=n * m))
    ink = np.stack([np.bincount(who.ravel(), s[:, i], n * m) / count for i in range(3)], -1)
    ink = np.clip((ink - ink.mean(1, keepdims=True)) * 1.7 + ink.mean(1, keepdims=True) * 1.1, 0, 255)
    glass = ink[who] * (0.84 + 0.3 * np.clip(1 - best, 0, 1))[..., None]
    lead = np.clip((second - best) * gap / (0.0055 * q.h) - 0.5, 0, 1)[..., None]
    out = np.uint8(np.clip(glass * lead + 18 * (1 - lead), 0, 255))
    return cv.resize(out, (q.w, q.h), interpolation=cv.INTER_LINEAR)


@effect("blueprint", "film", "White lines on blue paper, like a technical drawing", still=True)
def blueprint(a, q):
    y = cv.bilateralFilter(luma(a), 7, 40, 5).astype(np.float32)
    s = max(0.8, q.h / 900)
    e = cv.GaussianBlur(y, (0, 0), s) - cv.GaussianBlur(y, (0, 0), 1.8 * s)
    line = np.clip(np.abs(e) / (13 - 8 * q.amount), 0, 1)
    out = np.full((q.h, q.w, 3), (24, 62, 130), np.float32)
    gap = max(8, q.h // 27)
    out[::gap] += 14
    out[:, ::gap] += 14
    out[:: gap * 5] += 18
    out[:, :: gap * 5] += 18
    out += (y / 255 * 26)[..., None]
    return np.uint8(np.clip(out + (np.float32([232, 242, 255]) - out) * line[..., None], 0, 255))


@effect("x-ray", "film", "Glows from inside like an X-ray picture", still=True, color="#9fd8ff")
def x_ray(a, q):
    y = luma(a).astype(np.float32) / 255
    k = max(1, q.h // 270)
    base = cv.resize(cv.GaussianBlur(small(np.uint8(y * 255), k), (0, 0), 0.02 * q.h / k), (q.w, q.h)).astype(np.float32) / 255
    e = np.clip(np.abs(y - cv.GaussianBlur(y, (0, 0), 0.004 * q.h + 0.6)) * 5.5, 0, 1)
    v = np.clip((1 - base) * 0.62 + e * 0.8 - 0.12, 0, 1) ** 1.25
    out = np.uint8(np.clip(v[..., None] * np.float32(q.color) * 1.06, 0, 255))
    return mix(a, out, min(1, 0.35 + 1.2 * q.amount))


@effect("four-greens", "film", "Four shades of green in big pixels, like an old pocket game", still=True)
def four_greens(a, q):
    size = max(2, int((0.004 + 0.009 * q.amount) * q.h))
    s = cv.resize(a, (max(8, q.w // size), max(8, q.h // size)), interpolation=cv.INTER_AREA)
    y = luma(s).astype(np.float32)
    lo, hi = np.percentile(y, (3, 97))
    y = np.clip((y - lo) / max(1.0, hi - lo), 0, 1)
    order = np.float32([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - 0.47
    h, w = y.shape
    step_ = np.clip(np.floor(y * 3 + 0.5 + 0.62 * np.tile(order, (h // 4 + 1, w // 4 + 1))[:h, :w]), 0, 3).astype(int)
    ink = np.uint8([[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]])[step_]
    return cv.resize(ink, (q.w, q.h), interpolation=cv.INTER_NEAREST)


del fluid, pulse
