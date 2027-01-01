"""Effects that live inside a cut-out: flames in the white of an eye, veins, lightning, a sky of stars in a person.

q.area is the 8-bit mask of the cut-out on this picture and q.spots says where the things in it are:
(x, y, size, turn, ...). Everything is drawn from the spot, so it moves along with the thing. The light and the
shadow of the picture stay on what is filled in. That is why it seems to be in the scene and not on top of it.

With OUT instead of IN the area is everything around the thing, and the effect fills the background.
Without either, the effect takes the main subject that the small model finds."""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np

from .cuts import unmixed
from .fx import PART, bend, dice, effect, pulse, screen, step, tint
from .neon import noise

FIRE = np.float32([[10, 2, 0], [96, 10, 0], [214, 52, 4], [255, 138, 18], [255, 214, 84], [255, 250, 214]])


class Part:
    """The piece of a picture where an effect happens. Small eyes cost little, a whole background costs more."""

    def __init__(self, a, q, reach=0.0, up=0.0):
        """reach is how far light spreads to all sides, up how far something rises, both against the size of the thing."""
        self.a, self.q, self.outside = a, q, bool(getattr(q, "outside", False))
        h, w = q.h, q.w
        x, y, W, H = cv.boundingRect(np.uint8(q.area > 2))
        size = max([s[2] for s in q.spots or ()], default=max(W, H)) or 1
        self.large = self.outside or size > 0.34 * h  # A body or a background, not an eye
        self.size = float(h) * 0.8 if self.outside else float(size)
        r = int(reach * self.size) + 2
        self.l, self.t = max(0, x - r), max(0, y - r - int(up * self.size))
        self.r, self.b = min(w, x + W + r), min(h, y + H + r)
        self.w, self.h = self.r - self.l, self.b - self.t
        self.mask, self.rest = q.area[self.t : self.b, self.l : self.r], None
        self.back = a[self.t : self.b, self.l : self.r]
        self.X, self.Y = np.meshgrid(np.arange(self.l, self.r, dtype=np.float32), np.arange(self.t, self.b, dtype=np.float32))
        self.spots = [(w / 2, h, self.size, 0.0)] if self.outside or not q.spots else q.spots
        # Every pixel belongs to its closest spot
        far = [((self.X - s[0]) ** 2 + (self.Y - s[1]) ** 2) / s[2] ** 2 for s in self.spots]
        self.who = np.argmin(far, 0) if len(far) > 1 else None

    def frame(self):
        """Places counted from the closest thing, in its own size: u to the right, v down."""
        if self.who is None:
            x, y, s = self.spots[0][:3]
            return (self.X - x) / s, (self.Y - y) / s
        x, y, s = (np.take(np.float32([p[i] for p in self.spots]), self.who) for i in range(3))
        return (self.X - x) / s + 0.37 * self.who, (self.Y - y) / s

    def light(self):
        """Light and shadow of what is there, 1 where it is as bright as usual."""
        g = cv.cvtColor(self.back, cv.COLOR_RGB2GRAY).astype(np.float32)
        inner = g[self.mask > 150]
        usual = max(24.0, float(np.percentile(inner, 70)) if inner.size else 120.0)
        return np.clip(g / usual, 0, 1.35)

    def fill(self, ink, k=1.0):
        """The picture with ink (0..255 floats) inside the area. k is a number or a map."""
        full = cv.LUT(self.mask, PART)
        ink = np.uint8(np.clip(ink, 0, 255))
        if self.rest is None and np.ndim(k) == 0 and k > 0.6:  # Else a line of the old white, or of the old wall, would stay at the edge
            self.rest = unmixed(np.ascontiguousarray(self.back), np.ascontiguousarray(self.mask), False)
        if self.rest is not None and np.ndim(k) == 0 and k > 0.6:
            new = cv.blendLinear(ink, self.rest, full, 1 - full)
            return new if k >= 1 else cv.addWeighted(new, float(k), self.back, 1 - float(k), 0)
        s = np.float32(full * np.float32(k))
        return cv.blendLinear(ink, self.back, s, 1 - s)

    def paste(self, piece):
        out = self.a.copy()
        out[self.t : self.b, self.l : self.r] = piece
        return out


def soft(x, y, seed=0):
    """Smooth noise that repeats after one unit, about -1..1."""
    return cv.remap(noise(seed % 9973), np.float32(x * 256 % 256), np.float32(y * 256 % 256), cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def layers(x, y, seed=0, n=3):
    """Several sizes of noise on top of each other, about -1..1."""
    out, total = 0, 0
    for i in range(n):
        out = out + soft(x * 2**i + 0.31 * i, y * 2**i + 0.17 * i, seed + i) / 1.8**i
        total += 1 / 1.8**i
    return np.float32(out / total)


def ramp(v, colours):
    """Colours for values 0..1."""
    table = np.float32(colours)
    at = np.linspace(0, 1, len(table))
    code = np.uint8(np.clip(v, 0, 1) * 255)
    sheet = np.stack([np.interp(np.arange(256) / 255, at, table[:, i]) for i in range(3)], -1).astype(np.float32)
    return sheet[code]


def heat(color):
    """The colours of a flame in the given tint, from almost black to almost white."""
    c = np.float32(color)
    if tuple(color) == (255, 106, 26):
        return FIRE
    return np.float32([c * 0.03, c * 0.35, c * 0.8, c * 0.9 + 25, c * 0.6 + 102, c * 0.15 + 216])


def risen(mask, u, v, q, high, seed=0):
    """What rises from an area: the mask drawn up in tongues that sway and thin out. 0..1."""
    h, w = mask.shape
    k = max(1, int(max(h, w) / 260))
    s = cv.resize(mask, (max(2, w // k), max(2, h // k)), interpolation=cv.INTER_AREA).astype(np.float32) / 255
    U, V = (cv.resize(np.float32(x), (s.shape[1], s.shape[0]), interpolation=cv.INTER_AREA) for x in (u, v))
    X, Y = np.meshgrid(np.arange(s.shape[1], dtype=np.float32), np.arange(s.shape[0], dtype=np.float32))
    out, n, z = s.copy(), 9, q.size
    for i in range(1, n + 1):
        lift = high * i / n / k
        sway = soft(U * 0.9 / z + 0.13 * i, V * 0.5 / z + 0.55 * q.t - 0.09 * i, seed + 3) * high * 0.22 * i / n / k
        far = cv.remap(s, X + sway, Y + lift, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        out = np.maximum(out, far * (1 - i / (n + 1)) ** 0.8)
    torn = np.clip(0.5 + 0.5 * layers(U * 1.5 / z, V * 0.75 / z + 1.25 * q.t, seed + 5), 0.05, 1.5)
    out = np.clip((out - 0.62 * torn * (1 - s)) * 1.9, 0, 1)
    return cv.resize(cv.GaussianBlur(out, (0, 0), 0.8), (w, h), interpolation=cv.INTER_LINEAR)


INSIDE = dict(own=True, moves=False)


@effect("flames", "inside", "Burns: fire fills the area and rises from it", color="#ff6a1a", takes=("size",), **INSIDE)
def flames(a, q):
    high = 0.30 + 0.75 * q.amount
    p = Part(a, q, 0.35, 0 if q.outside else high)
    u, v = p.frame()
    z = q.size * (1.0 if p.large else 0.62)
    warm = layers(u * 1.3 / z, v * 0.8 / z + 1.1 * q.t, q.seed)
    warm = 0.56 + 0.40 * warm + 0.18 * soft(u * 5 / z, v * 3 / z + 2.6 * q.t, q.seed + 9)
    colours = heat(q.color)
    if q.outside:  # A wall of fire behind the thing, hottest at the bottom
        deep = np.clip((p.Y / q.h - (1 - 0.35 - 0.75 * q.amount)) / 0.55, 0, 1)
        hot = np.clip(deep * 1.25 - 0.55 * (1 - warm), 0, 1)
        out = p.fill(ramp(hot, colours), np.clip(hot * 1.6, 0, 1))
        glow = cv.resize(cv.GaussianBlur(cv.resize(np.uint8(hot * 255), None, fx=0.125, fy=0.125, interpolation=cv.INTER_AREA), (0, 0), 9), (p.w, p.h))
        return p.paste(cv.blendLinear(screen(out, tint(cv.convertScaleAbs(glow, alpha=0.7), colours[2])), out, *halves(p.mask)))
    light = p.light()
    if p.large:  # A body burns at its edge and stays visible
        inner = cv.GaussianBlur(cv.resize(p.mask, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA), (0, 0), max(1, 0.012 * p.size))
        rim = 1 - np.clip(cv.resize(inner, (p.w, p.h)).astype(np.float32) / 255 * 1.9 - 0.9, 0, 1)
        out = p.fill(ramp(warm, colours) * (0.5 + 0.5 * light[..., None]), np.clip((0.12 + 0.8 * rim) * (0.4 + 0.9 * q.amount) * warm * 1.3, 0, 1))
    else:
        out = p.fill(ramp(warm, colours) * (0.35 + 0.65 * np.minimum(light, 1.1))[..., None], min(1, 0.55 + q.amount))
    tongues = risen(p.mask, u, v, q, high * p.size, q.seed)
    free = tongues * (1 - cv.LUT(p.mask, PART) * (0.9 if not p.large else 0.5))
    ink = np.uint8(np.clip(ramp(np.clip(0.25 + tongues * 0.6 + 0.2 * (warm - 0.5), 0, 0.93), colours), 0, 255))
    k = np.float32(np.clip(free * (0.35 + 0.8 * q.amount), 0, 1))
    out = screen(cv.blendLinear(ink, out, 0.72 * k, 1 - 0.72 * k), cv.multiply(ink, cv.merge([0.4 * k] * 3), dtype=cv.CV_8U))
    return p.paste(shine(out, np.uint8(np.clip(tongues, 0, 1) * 255), colours[2], 0.10 * p.size, 0.45 * q.amount + 0.15))


def halves(mask):
    k = cv.LUT(mask, PART)
    return k, 1 - k


def shine(a, light, color, r, k):
    """Light that spreads from somewhere onto what is around it."""
    n = max(1, int(r // 3))
    h, w = a.shape[:2]
    s = cv.resize(light, (max(2, w // n), max(2, h // n)), interpolation=cv.INTER_AREA)
    s = cv.GaussianBlur(s, (0, 0), max(0.6, r / n))
    return screen(a, tint(cv.convertScaleAbs(cv.resize(s, (w, h), interpolation=cv.INTER_LINEAR), alpha=k), color))


@effect("darkness", "inside", "Turns black, with a little smoke that creeps out", takes=("size",), **INSIDE)
def darkness(a, q):
    p = Part(a, q, 0.3 if not q.outside else 0.0)
    u, v = p.frame()
    if q.outside:  # The world behind goes dark, and fog moves in it
        fog = layers(u * 0.35 / q.size, v * 0.35 / q.size + 0.05 * q.t, q.seed)
        g = p.back.astype(np.float32) * (0.16 + 0.10 * fog[..., None]) + np.float32([4, 5, 9])
        return p.paste(p.fill(g, min(1, 1.35 * q.amount)))
    light = p.light()
    wet = np.clip((light - 1.12) * 5, 0, 1) * (0 if p.large else 1)  # Highlights stay, so an eye still looks wet
    ink = 7 + 26 * np.clip(light - 0.55, 0, 1) ** 2 + 205 * wet
    if p.large:  # A whole body: smoke moves slowly in the black
        ink = ink + 30 * np.clip(0.15 + layers(u * 0.5 / q.size, v * 0.42 / q.size + 0.16 * q.t, q.seed), 0, 1)
    out = p.fill(np.repeat(ink[..., None], 3, -1) * np.float32([0.95, 0.96, 1.08]), min(1, 0.45 + 1.1 * q.amount))
    if q.amount > 0.3 and not p.large:
        creep = risen(p.mask, u, v * 0.6, q, 0.22 * p.size, q.seed + 20)
        around = cv.GaussianBlur(np.maximum(creep, cv.GaussianBlur(p.mask, (0, 0), 0.05 * p.size + 0.5).astype(np.float32) / 255 * 0.7), (0, 0), 0.02 * p.size + 0.4)
        k = np.float32(np.clip(around * (1 - cv.LUT(p.mask, PART)) * (q.amount - 0.2) * 0.75, 0, 1))
        out = cv.blendLinear(np.full_like(out, 8), out, k, 1 - k)
    return p.paste(out)


@lru_cache(12)
def vessels(seed):
    """Fine veins in the white of an eye, in half widths of the eye, as lines that run from the corners inwards.

    Returns [(points, thickness, when it begins 0..1, when it ends)]. They branch and wind like real ones."""
    r = np.random.default_rng(seed)
    out = []

    def grow(x, y, turn, thick, long, begin, deep, aim):
        points, n = [(x, y)], max(5, int(long / 0.02))
        bent, last = r.normal(0, 0.1), 0
        for i in range(n):
            bent = 0.74 * bent + r.normal(0, 0.26)
            turn += 0.5 * bent - 0.10 * math.sin(turn - aim)
            x, y = x + 0.02 * math.cos(turn), y + 0.02 * math.sin(turn)
            points.append((x, y))
            if deep < 3 and i - last > 4 and r.random() < 0.16:
                last, share = i, i / n
                away = r.choice([-1, 1]) * r.uniform(0.45, 1.15)
                grow(x, y, turn + away, thick * r.uniform(0.5, 0.72), long * r.uniform(0.22, 0.5) * (1.2 - share), begin + (1 - begin) * share * 0.8, deep + 1, aim + 0.8 * away)
        out.append((np.float32(points), thick, begin, min(1.0, begin + (1 - begin) * (0.6 + 0.4 * long))))

    for side in (-1, 1):
        level = np.linspace(-0.32, 0.25, 9) + r.normal(0, 0.03, 9)
        for y in r.permutation(level):
            aim = (math.pi if side > 0 else 0.0) + side * 0.35 * y
            x = side * (1.02 - 0.55 * abs(y) ** 1.3)
            grow(x, y, aim + r.normal(0, 0.18), r.uniform(0.006, 0.0135), r.uniform(0.35, 0.95), r.uniform(0, 0.45), 0, aim)
    return out


@effect("veins", "inside", "Fine red veins grow into the white of the eye, as under great strain. AMOUNT is how far", color="#b3090c", takes=("size",), own=True)
def veins(a, q):
    p = Part(a, q)
    beat = 1 + 0.10 * math.sin(2 * math.pi * 1.15 * q.t) if not q.hits else 1 + 0.35 * pulse(q)
    grown, n = min(1.0, 0.1 + 1.05 * q.amount), 4 if p.size < 260 else 2
    lines = np.zeros((p.h * n, p.w * n), np.uint8)
    red = np.zeros((p.h, p.w), np.float32)
    for x, y, size, turn, *more in p.spots:
        half, c, s = size / 2, math.cos(turn), math.sin(turn)
        gx, gy = more[:2] if len(more) >= 2 else (0.0, 0.0)  # The veins turn with the eyeball
        for points, thick, begin, end in vessels(q.seed):
            k = np.clip((grown - 0.75 * begin) / max(1e-3, 0.75 * end - 0.75 * begin + 0.25), 0, 1)
            m = int(round(k * (len(points) - 1)))
            if m < 1:
                continue
            u, v = points[: m + 1, 0] + 0.75 * gx, points[: m + 1, 1] + 0.75 * gy
            X, Y = x + half * (c * u - s * v) - p.l, y + half * (s * u + c * v) - p.t
            at = np.int32(np.round((np.stack([X, Y], 1) + 0.5) * n * 16 - 8))
            wide = thick * half * n * q.size * (0.75 + 0.5 * q.amount) * beat
            shade = int(255 * min(1.0, max(0.3, wide) * (0.62 + 38 * thick * (1 - 14 * thick))))  # Thin ones are paler
            cv.polylines(lines, [at], False, shade, max(1, int(round(wide))), cv.LINE_AA, 4)
        d = np.abs(((p.X - x) * c + (p.Y - y) * s) / half - 0.4 * gx)
        red = np.maximum(red, np.clip((d - 0.15) / 0.85, 0, 1) ** 1.3)
    thin = cv.resize(lines, (p.w, p.h), interpolation=cv.INTER_AREA).astype(np.float32) / 255
    blush = red * (0.10 + 0.42 * q.amount) * beat
    base = p.back.astype(np.float32)
    ink = np.float32(q.color)
    sore = base * (1 - blush[..., None] * np.float32([0.06, 0.62, 0.60]))  # The white itself turns red towards the corners
    k = np.clip(thin * (0.75 + 0.35 * q.amount), 0, 0.96)[..., None]
    light = np.minimum(p.light(), 1.05)[..., None]
    halo = cv.GaussianBlur(thin, (0, 0), 0.012 * p.size + 0.35)[..., None]
    sore = sore * (1 - 0.35 * halo * np.float32([0.1, 1, 1]))
    return p.paste(p.fill(sore * (1 - k) + ink * (0.45 + 0.6 * light) * k))


def jagged(r, a, b, rough=0.26, deep=5):
    """A line of lightning between two points."""
    points = np.float32([a, b])
    for i in range(deep):
        mid = (points[:-1] + points[1:]) / 2
        d = points[1:] - points[:-1]
        mid += np.stack([-d[:, 1], d[:, 0]], 1) * (r.normal(0, rough, len(mid)) * 0.9**i)[:, None].astype(np.float32)
        points = np.insert(points, np.arange(1, len(points)), mid, 0)
    return points


@effect("lightning", "inside", "Electric flashes crackle in the area and jump out of it", color="#ff2a1e", takes=("size",), **INSIDE)
def lightning(a, q):
    p = Part(a, q, 0.45)
    n = 3 if p.size < 200 else 1
    core, wide = (np.zeros((p.h * n, p.w * n), np.uint8) for _ in range(2))
    rate = 13
    edge = max(cv.findContours(np.uint8(p.mask > 110), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], key=len, default=None)
    if edge is None or len(edge) < 6:
        return a
    for old in range(2):  # The last flash still glows a little
        f = int(q.t * rate) - old
        r = np.random.default_rng((q.seed + 1) * 7919 + f)
        k = (1.0 if old == 0 else 0.35) * (0.45 + 0.55 * r.random())
        for spot in p.spots:
            x, y, size = spot[0] - p.l, spot[1] - p.t, spot[2]
            for _ in range(2 + int((5 if p.large else 7) * q.amount)):
                if p.large:  # Along the outline of a body
                    i = r.integers(len(edge))
                    j = (i + int(r.uniform(0.03, 0.12) * len(edge))) % len(edge)
                    A, B = edge[i][0], edge[j][0]
                else:  # From the iris to the corners and sometimes beyond
                    g = r.choice([0, math.pi]) + r.normal(0, 0.32) + spot[3]
                    A = x + 0.14 * size * math.cos(g), y + 0.14 * size * math.sin(g)
                    far = size * r.uniform(0.38, 0.56 + 0.35 * q.amount)
                    B = x + far * math.cos(g), y + far * math.sin(g)
                line = np.int32(np.round((jagged(r, A, B) + 0.5) * n * 16 - 8))
                w = max(1, int(round(0.007 * size * n * q.size * r.uniform(0.6, 1.5))))
                cv.polylines(core, [line], False, int(255 * k), w, cv.LINE_AA, 4)
                cv.polylines(wide, [line], False, int(255 * k), w * 3, cv.LINE_AA, 4)
    core, wide = (cv.resize(x, (p.w, p.h), interpolation=cv.INTER_AREA) for x in (core, wide))
    if not p.large:  # In front of the skin only a little
        out_ = cv.LUT(cv.dilate(p.mask, np.ones((3, 3), np.uint8)), PART)
        core = np.uint8(core * (0.30 + 0.70 * out_))
        wide = np.uint8(wide * (0.25 + 0.75 * out_))
    out = p.back
    if not p.large:
        out = p.fill(p.back.astype(np.float32) * (1 - 0.45 * q.amount) + np.float32(q.color) * 0.10)
    out = shine(out, wide, q.color, 0.035 * p.size * q.size + 1, 1.7)
    out = shine(out, wide, q.color, 0.11 * p.size * q.size + 2, 0.8 * q.amount + 0.4)
    out = screen(out, tint(wide, q.color))
    return p.paste(screen(out, tint(core, tuple(0.35 * c + 166 for c in q.color))))


@effect("shining", "inside", "Lights up from within and lets light fall around it", color="#ffe27a", takes=("size",), **INSIDE)
def shining(a, q):
    p = Part(a, q, 0.0 if q.outside else 0.9 * q.size)
    k = (0.88 + 0.12 * math.sin(q.t * 5.1)) if q.hits is None else 0.55 + 0.45 * pulse(q)
    c = np.float32(q.color)
    ink = (c * 0.55 + 115) * (0.75 + 0.3 * np.minimum(p.light(), 1.2))[..., None]
    out = p.fill(ink, min(1, (0.25 + 1.0 * q.amount) * k) * (0.55 if p.large else 1))
    if q.outside:
        return p.paste(out)
    for r, much in ((0.06, 0.75), (0.2, 0.7), (0.5, 0.55)):
        out = shine(out, p.mask, q.color, r * p.size * q.size, much * (0.3 + q.amount) * k * (0.45 if p.large else 1))
    return p.paste(out)


@effect("laser", "inside", "Beams shoot out of it. ANGLE is where to, 0 to the right, 90 up", color="#ff1f1f", takes=("size", "angle"), **INSIDE)
def laser(a, q):
    light, core = (np.zeros((q.h, q.w), np.uint8) for _ in range(2))
    g, long = -math.radians(q.angle), 2.2 * max(q.w, q.h)
    r = step(q, 24)
    for x, y, size, turn, *more in q.spots:
        if len(more) >= 2:  # Out of the iris
            x += 0.5 * size * (more[0] * math.cos(turn) - more[1] * math.sin(turn))
            y += 0.5 * size * (more[0] * math.sin(turn) + more[1] * math.cos(turn))
        w = size * (0.10 + 0.16 * q.amount) * q.size * (0.85 + 0.3 * r.random())
        d, e = np.array([math.cos(g), math.sin(g)]), np.array([-math.sin(g), math.cos(g)])
        o = np.array([x, y])
        for sheet, k in ((light, 1.0), (core, 0.42)):
            shape = [o - e * w * 0.35 * k, o + e * w * 0.35 * k, o + d * long + e * w * k, o + d * long - e * w * k]
            cv.fillPoly(sheet, [np.int32(np.round(np.array(shape) * 16))], 255, cv.LINE_AA, 4)
            cv.circle(sheet, (int(x * 16), int(y * 16)), int(w * (0.8 if k == 1 else 0.6) * 16), 255, -1, cv.LINE_AA, 4)
    size = max(s[2] for s in q.spots)
    out = shine(a, light, q.color, 0.42 * size * q.size, 0.9)
    out = shine(out, light, q.color, 0.12 * size * q.size, 1.4)
    out = screen(out, tint(cv.GaussianBlur(light, (0, 0), 0.02 * size + 0.5), q.color))
    return screen(out, tint(cv.GaussianBlur(core, (0, 0), 0.02 * size + 0.5), (255, 236, 226)))


@effect("lava", "inside", "Glowing rock with a dark crust that breaks open", color="#ff5a14", takes=("size",), **INSIDE)
def lava(a, q):
    p = Part(a, q, 0.25)
    u, v = p.frame()
    z = q.size * (0.55 if p.large else 0.8)
    x, y = 0.30 * u / z + 0.012 * q.t, 0.30 * v / z + 0.02 * q.t
    x, y = x + 0.035 * soft(x * 1.7, y * 1.7 + 0.03 * q.t, q.seed), y + 0.035 * soft(x * 1.7 + 0.5, y * 1.7, q.seed + 1)
    crack = 1 - np.abs(layers(x * 1.3, y * 1.3, q.seed + 2, 4)) * 2.6
    hot = np.clip(crack * 0.9 + 0.18 * math.sin(q.t * 1.7) * soft(x, y, q.seed + 4), 0, 1) ** 1.6
    colours = heat(q.color)
    ink = ramp(0.10 + 0.82 * hot, colours) + (1 - hot)[..., None] * np.float32([34, 24, 22]) * (0.6 + 0.4 * soft(x * 6, y * 6, 5))[..., None]
    out = p.fill(ink * (0.55 + 0.45 * np.minimum(p.light(), 1.1))[..., None], min(1, 0.3 + 1.2 * q.amount))
    return p.paste(out if q.outside else shine(out, cv.multiply(p.mask, np.uint8(hot * 255), scale=1 / 255), colours[2], 0.08 * p.size, 0.9 * q.amount))


@effect("galaxy", "inside", "A sky full of stars and coloured clouds", takes=("size",), **INSIDE)
def galaxy(a, q):
    p = Part(a, q, 0.2)
    u, v = p.frame()
    z = q.size * 1.1
    x, y = u / z, v / z
    turn = 0.06 * q.t
    x, y = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
    c1, c2 = layers(x * 0.55 + 0.01 * q.t, y * 0.55, q.seed), layers(x * 0.8 + 0.4, y * 0.8 - 0.01 * q.t, q.seed + 7)
    ink = np.float32([10, 8, 30]) + np.clip(0.45 + 0.75 * c1, 0, 1)[..., None] ** 1.5 * np.float32([70, 40, 170]) + np.clip(0.2 + 0.9 * c2, 0, 1)[..., None] ** 2 * np.float32([210, 50, 130]) + np.clip(c1 * c2 * 3, 0, 1)[..., None] * np.float32([60, 150, 230])
    for i, (many, bright) in enumerate(((34, 0.55), (15, 1.0))):  # Stars in cells, each at its own place in the cell
        cx, cy = x * many, y * many
        ix, iy = np.floor(cx), np.floor(cy)
        code = np.uint32((ix.astype(np.int64) * 73856093 ^ iy.astype(np.int64) * 19349663 ^ (q.seed + i) * 83492791) & 0xFFFFFFFF)
        code = (code ^ (code >> 13)) * np.uint32(1274126177)
        r1, r2, r3 = ((code >> s & 255).astype(np.float32) / 255 for s in (0, 8, 16))
        d = np.hypot(cx - ix - 0.2 - 0.6 * r1, cy - iy - 0.2 - 0.6 * r2)
        blink = 0.65 + 0.35 * np.sin(q.t * (2 + 5 * r3) + 40 * r1)
        px = many / max(1.0, p.size * z)  # A pixel in cells, so that stars never fall between pixels
        star = np.clip(1.15 - d / np.maximum(0.05 + 0.07 * r3, 0.8 * px), 0, 1) * (r3 > 0.62) * blink * bright
        ink += (star * 255)[..., None]
    out = p.fill(ink * (0.6 + 0.4 * np.minimum(p.light(), 1.1))[..., None], min(1, 0.35 + 1.2 * q.amount))
    return p.paste(out if q.outside else shine(out, p.mask, (120, 80, 255), 0.09 * p.size, 0.55 * q.amount))


@effect("ice", "inside", "Frozen: pale blue with cracks and small sparkles", takes=("size",), **INSIDE)
def ice(a, q):
    p = Part(a, q, 0.12)
    u, v = p.frame()
    z = q.size
    many = 7 if p.large else 4.5
    cx, cy = u * many / z, v * many / z
    best = second = np.full(u.shape, 9.0, np.float32)
    ix, iy = np.floor(cx), np.floor(cy)
    seeds = dice(q.seed + 3, 64 * 64, 2).reshape(64, 64, 2)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            jx, jy = ix + dx, iy + dy
            at_ = seeds[(jy % 64).astype(int), (jx % 64).astype(int)]
            d = np.hypot(cx - jx - at_[..., 0], cy - jy - at_[..., 1]).astype(np.float32)
            second = np.where(d < best, best, np.minimum(second, d))
            best = np.minimum(best, d)
    crack = np.clip(1 - (second - best) * 9, 0, 1)
    g = cv.cvtColor(p.back, cv.COLOR_RGB2GRAY).astype(np.float32)[..., None]
    ink = np.float32([92, 158, 205]) * 0.45 + g * np.float32([0.42, 0.60, 0.72]) + (crack * 105)[..., None] + (30 * soft(cx * 0.6, cy * 0.6, 3))[..., None]
    twinkle = np.clip(soft(cx * 1.9, cy * 1.9, 8) * 2.2 - 2.9 + 0.8 * math.sin(q.t * 3), 0, 1)
    out = p.fill(ink + (twinkle * 200)[..., None], min(1, 0.25 + 1.1 * q.amount))
    return p.paste(out if q.outside else shine(out, p.mask, (150, 215, 255), 0.07 * p.size, 0.45 * q.amount))


@effect("recolour", "inside", "Another colour with the same light and shadow, for eyes, clothes or walls", color="#2fb6ff", still=True)
def recolour(a, q):
    lab = cv.cvtColor(a, cv.COLOR_RGB2LAB)
    want = cv.cvtColor(np.uint8([[q.color]]), cv.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    inner = lab[q.area > 150] if q.area is not None and (q.area > 150).any() else lab.reshape(-1, 3)
    usual = float(np.median(inner[:, 0]))
    k = min(1.0, 0.15 + 1.25 * q.amount)
    l, x, y = cv.split(lab)
    table = np.arange(256, dtype=np.float32)
    bright = np.clip((table - 0.35 * usual) / max(1.0, 0.65 * usual), 0, 1)  # A pupil and folds stay dark
    shifted = np.clip(table + (want[0] - usual) * 0.6 * bright, 0, 255)
    strong = cv.LUT(l, np.float32(0.10 + 0.90 * bright * np.clip((262 - table) / 40, 0.3, 1)))  # And highlights white
    l = cv.LUT(l, np.uint8(table + (shifted - table) * k))
    x = x + (128 + (want[1] - 128) * strong - x) * k
    y = y + (128 + (want[2] - 128) * strong - y) * k
    return cv.cvtColor(cv.merge([l, np.uint8(np.clip(x, 0, 255)), np.uint8(np.clip(y, 0, 255))]), cv.COLOR_LAB2RGB)


@effect("black-smoke", "inside", "Dark smoke rises from it", color="#15151c", takes=("size",), **INSIDE)
def black_smoke(a, q):
    high = 0.6 + 1.1 * q.amount
    p = Part(a, q, 0.4, high)
    u, v = p.frame()
    slow = type(q)(**{**vars(q), "t": 0.45 * q.t, "size": 1.8 * q.size})
    k = risen(p.mask, u, v, slow, high * p.size, q.seed + 30)
    k = cv.GaussianBlur(k, (0, 0), 0.05 * p.size + 0.5) * 1.15
    own = cv.LUT(p.mask, PART)
    k = np.float32(np.clip(k * (1 - 0.85 * own) * (0.4 + 0.9 * q.amount), 0, 0.95))
    ink = np.float32(q.color) + (18 * layers(u, v + 0.5 * q.t, q.seed))[..., None]
    return p.paste(cv.blendLinear(np.uint8(np.clip(np.broadcast_to(ink, p.back.shape), 0, 255)), p.back, k, 1 - k))


@effect("sparks", "inside", "Glowing sparks fly off it", color="#ffb347", takes=("size",), **INSIDE)
def sparks(a, q):
    p = Part(a, q, 1.6, 0.6)
    n = 2
    sheet = np.zeros((p.h, p.w), np.uint8)
    each = int(26 + 70 * q.amount)
    for i, spot in enumerate(p.spots):
        rows = dice(q.seed * 131 + i, each, 6)
        life = 0.45 + 0.8 * rows[:, 0]
        turn = np.floor(q.t / life + rows[:, 1])
        age = (q.t / life + rows[:, 1]) % 1
        g = 2 * np.pi * ((rows[:, 2] + 0.618 * turn) % 1)
        size = spot[2]
        speed = size * (0.5 + 1.3 * ((rows[:, 3] + 0.37 * turn) % 1))
        for f, w in ((age, 1.0), (np.maximum(0, age - 0.05), 0.5)):
            x = spot[0] - p.l + np.cos(g) * (0.36 * size + speed * f * 0.8)
            y = spot[1] - p.t + np.sin(g) * (0.16 * size + speed * f * 0.7) - 0.35 * size * f + 0.8 * size * f * f
            for X, Y, k, r in zip(x, y, (1 - age) * w, rows[:, 4]):
                cv.circle(sheet, (int(X * 16), int(Y * 16)), max(8, int((0.006 + 0.012 * r) * size * q.size * 16)), int(255 * max(0, k)), -1, cv.LINE_AA, 4)
    del n
    out = shine(p.back, sheet, q.color, 0.03 * p.size + 1, 1.6)
    return p.paste(screen(out, tint(sheet, tuple(0.45 * c + 140 for c in q.color))))


@effect("neon-line", "inside", "Its outline is a neon tube with light running along it", color="#22e6ff", takes=("size",), **INSIDE)
def neon_line(a, q):
    p = Part(a, q, 0.3)
    w = max(1.0, (0.008 if p.large else 0.025) * p.size * q.size * (0.6 + 0.8 * q.amount))
    k = np.ones((2 * int(w + 1) + 1,) * 2, np.uint8)
    line = cv.subtract(cv.dilate(p.mask, k), cv.erode(p.mask, k))
    line = cv.GaussianBlur(line, (0, 0), 0.35 * w + 0.4)
    u, v = p.frame()
    run_ = 0.62 + 0.38 * np.sin(3 * np.arctan2(v, u) - 4.5 * q.t)
    line = np.uint8(line * np.float32(run_))
    out = shine(p.back, line, q.color, 3.5 * w, 1.3)
    out = shine(out, line, q.color, 12 * w, 0.5 + 0.6 * q.amount)
    return p.paste(screen(out, tint(line, tuple(0.55 * c + 115 for c in q.color))))


@effect("outline-waves", "inside", "Its outline spreads in waves, again and again or on the beat", color="#ff4fd8", takes=("size",), **INSIDE)
def outline_waves(a, q):
    p = Part(a, q, 0.0 if q.outside else 0.75 * q.size)
    k = max(1, int(max(p.w, p.h) / 420))
    small_ = cv.resize(p.mask, (max(2, p.w // k), max(2, p.h // k)), interpolation=cv.INTER_AREA)
    far = cv.distanceTransform(np.uint8(small_ < 128), cv.DIST_L2, 5) * k / p.size
    sheet = np.zeros(far.shape, np.float32)
    ages = [q.t - h for h in q.hits if 0 <= q.t - h < 1.6][-4:] if q.hits else [(q.t % 0.55) + 0.55 * i for i in range(3)]
    for age in ages:
        d = 0.42 * q.size * (1 - math.exp(-2.1 * age))
        sheet = np.maximum(sheet, np.clip(1 - np.abs(far - d) / (0.012 * q.size + 0.9 * k / p.size), 0, 1) * math.exp(-1.9 * age))
    line = cv.resize(np.uint8(sheet * 255), (p.w, p.h), interpolation=cv.INTER_LINEAR)
    line = cv.multiply(line, cv.bitwise_not(p.mask), scale=(0.6 + 0.8 * q.amount) / 255)
    out = shine(p.back, line, q.color, 0.03 * p.size, 1.4)
    return p.paste(screen(out, tint(line, tuple(0.6 * c + 100 for c in q.color))))


@effect("dust-away", "inside", "Crumbles into dust that the wind takes along. ANGLE is where the wind blows to", takes=("size", "angle"), **INSIDE)
def dust_away(a, q):
    from .fxmore import behind

    p = Part(a, q, 1.2)
    gone = min(1.0, q.t / 2.6) * min(1.0, 2 * q.amount) * 1.45
    if gone <= 0:
        return a
    g = -math.radians(q.angle)
    d = np.float32([math.cos(g), math.sin(g)])
    u, v = p.frame()
    along = u * d[0] + v * d[1]
    inner = along[p.mask > 100]
    if not inner.size:
        return a
    lo, hi = float(inner.min()), float(inner.max())
    when = 0.72 * (hi - along) / max(1e-3, hi - lo) + 0.28 * (0.5 + 0.5 * layers(u * 1.5, v * 1.5, q.seed))
    k = np.clip((when - gone + 0.06) / 0.06, 0, 1)
    empty = behind(p.back, p.mask, max(3, int(0.05 * p.size)))
    own = cv.LUT(p.mask, PART)
    left = np.float32(1 - own * (1 - k))
    out = cv.blendLinear(p.back, empty, left, 1 - left)
    gap = max(2, int(round(0.012 * p.size * q.size)))
    Y, X = np.mgrid[0 : p.h : gap, 0 : p.w : gap]
    Y, X = Y.ravel(), X.ravel()
    r = dice(q.seed + 50, len(Y), 3)
    age = gone - when[Y, X]
    use = (p.mask[Y, X] > 110) & (age > 0) & (age < 0.75)
    X, Y, age, r = X[use], Y[use], age[use], r[use]
    ink = p.back[Y, X].astype(np.float32)
    move = p.size * age * (0.55 + 1.5 * r[:, 0])
    x = X + d[0] * move + 0.16 * p.size * age * np.sin(9 * age + 6.3 * r[:, 1])
    y = Y + d[1] * move + 0.16 * p.size * age * np.cos(8 * age + 6.3 * r[:, 2]) - 0.10 * p.size * age
    fade = np.clip(1.25 - age / 0.6, 0, 1)
    size = max(1, int(round(0.75 * gap)))
    for X, Y, c, f in zip(np.int32(x), np.int32(y), ink, fade):
        if 0 <= X < p.w - size and 0 <= Y < p.h - size and f > 0.03:
            spot = out[Y : Y + size, X : X + size]
            spot[:] = np.uint8(spot * (1 - f) + c * f)
    return p.paste(out)


@effect("wavy", "motion", "Waves run through the picture. SPEED is waves a second, SIZE how long they are, ANGLE where they run to", moves=True, takes=("size", "angle"))
def wavy(a, q):
    from .fx import grid

    g = -math.radians(q.angle)
    long, high = 0.24 * q.h * q.size, 0.045 * q.h * q.amount * min(1.6, q.size**0.5)
    x, y = grid(q.w, q.h)
    if long < 240:  # Short waves need finer steps than the usual ones
        x, y = np.meshgrid(np.arange(q.w, dtype=np.float32), np.arange(q.h, dtype=np.float32))
    way = (x * math.cos(g) + y * math.sin(g)) / long
    lift = np.float32(high * (np.sin(2 * np.pi * (way - q.t)) + 0.28 * np.sin(2 * np.pi * (1.63 * way - 1.31 * q.t) + 1.1)))
    if q.hits is not None:
        lift = lift * np.float32(0.15 + 0.95 * pulse(q))
    return bend(a, x - lift * math.sin(g), y + lift * math.cos(g))
