"""Ready-made effects by name. Each takes an 8-bit picture and returns one.

An effect is a small function of the picture and of its own clock, so any frame can be
drawn alone and parallel export agrees with the preview. All of them are drawn by code
here. No recordings, templates or presets of other products are used.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from PIL import ImageColor
from .cuts import unmixed
from .neon import noise
from .visual import POOL, STRIP

GROUPS = "look beat motion trail subject inside opening repair glitch light particles film".split()


@dataclass
class Effect:
    name: str
    group: str
    about: str
    draw: object
    moves: bool = False  # Displaces pixels, so transparency must move along
    still: bool = False  # Looks the same at every moment
    color: str = ""
    takes: tuple = ()  # Settings beyond those that every effect has: size, angle
    own: bool = False  # Draws into a cut-out by itself, and may reach beyond its edge
    past: bool = False  # Looks at earlier pictures of the same clip


ALL = {}


def effect(name, group, about, moves=False, still=False, color="", takes=(), own=False, past=False):
    def add(f):
        ALL[name] = Effect(name, group, about, f, moves, still, color, tuple(takes), own, past or group == "trail")
        return f

    return add


# ---------------------------------------------------------------- tools


@lru_cache(4)
def grid(w, h):
    """Coarse pixel positions. Smooth displacements need no more."""
    gw, gh = w // 12 + 2, h // 12 + 2
    x, y = np.meshgrid(
        np.linspace(0, w - 1, gw, dtype=np.float32), np.linspace(0, h - 1, gh, dtype=np.float32)
    )
    return x, y


def grow(a, w, h):
    """Corner-aligned enlargement of a coarse grid."""
    gh, gw = a.shape[:2]
    m = np.float32([[(gw - 1) / (w - 1), 0, 0], [0, (gh - 1) / (h - 1), 0]])
    return cv.warpAffine(
        a.astype(np.float32), m, (w, h),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE,
    )  # fmt: skip


def bend(a, x, y, border=cv.BORDER_REFLECT_101):
    h, w = a.shape[:2]
    if x.shape != (h, w):
        x, y = grow(x, w, h), grow(y, w, h)
    return cv.remap(a, x, y, cv.INTER_LINEAR, borderMode=border)


def affine(a, scale=1.0, turn=0.0, dx=0.0, dy=0.0):
    """Zoom, turn and shift around the middle. Edges mirror, so no gaps appear."""
    h, w = a.shape[:2]
    m = cv.getRotationMatrix2D((w / 2 - 0.5, h / 2 - 0.5), turn, scale)
    m[:, 2] += dx, dy
    return cv.warpAffine(a, m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)


def screen(a, light):
    """Add light without burning out. light has one or three 8-bit channels of any size."""
    h, w = a.shape[:2]
    if light.shape[:2] != (h, w):
        light = cv.resize(light, (w, h), interpolation=cv.INTER_LINEAR)
    if light.ndim == 2:
        light = cv.merge([light] * 3)
    return cv.bitwise_not(cv.multiply(cv.bitwise_not(a), cv.bitwise_not(light), scale=1 / 255))


def shade(a, k):
    """Darken by a float mask of any size, 0..1."""
    h, w = a.shape[:2]
    k = cv.convertScaleAbs(k, alpha=255)
    if k.shape[:2] != (h, w):
        k = cv.resize(k, (w, h), interpolation=cv.INTER_LINEAR)
    return cv.multiply(a, cv.merge([k] * 3) if k.ndim == 2 else k, scale=1 / 255)


def mix(a, b, k):
    return b if k >= 1 else a if k <= 0 else cv.addWeighted(a, 1 - k, b, k, 0)


def tint(mask, color):
    """A one-channel light in a colour."""
    r, g, b = (c / 255 for c in color)
    return cv.merge([cv.convertScaleAbs(mask, alpha=k) for k in (r, g, b)])


def small(a, k):
    return cv.resize(a, (max(2, a.shape[1] // k), max(2, a.shape[0] // k)), interpolation=cv.INTER_AREA)


def fluid(q, w, h, size, dx=0.0, dy=0.0, seed=0):
    """Moving soft noise, mean 0, deviation about 1."""
    n = noise((q.seed * 31 + seed) % 9973)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    k = 256 * size / w
    return cv.remap(n, (x * k + dx * 256) % 256, (y * k + dy * 256) % 256, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


@lru_cache(64)
def dice(seed, n, k):
    a = np.random.default_rng(seed).random((n, k))
    a.setflags(write=False)
    return a


def step(q, rate):
    """A random generator that changes rate times a second."""
    return np.random.default_rng((q.seed + 1) * 100003 + int(q.t * rate + 1e-6))


def pulse(q, rate=2.0):
    """1 on each beat, falling to 0 before the next."""
    if q.hits:
        since = min((q.t - h for h in q.hits if h <= q.t + 1e-6), default=1e3)
    else:
        since = (q.t - q.beat) % (60 / q.bpm if q.bpm else 1 / rate)
    rise = min(1, since / 0.05)
    return rise * math.exp(-6 * since)


def luma(a):
    return cv.cvtColor(a, cv.COLOR_RGB2GRAY)


def flatten(a, n, strength=1.15):
    """Few steps of brightness with the colour kept, so greys never turn green."""
    y, cr, cb = cv.split(cv.cvtColor(a, cv.COLOR_RGB2YCrCb))
    x = np.arange(256) / 255
    y = cv.LUT(y, np.uint8(np.round(x * (n - 1)) / (n - 1) * 235 + 10))
    push = np.uint8(np.clip((np.round((np.arange(256) - 128) / 6) * 6) * strength + 128, 0, 255))
    return cv.cvtColor(cv.merge([y, cv.LUT(cr, push), cv.LUT(cb, push)]), cv.COLOR_YCrCb2RGB)


def rows(h):
    return np.arange(h, dtype=np.float32)[:, None]


# ---------------------------------------------------------------- looks


def curve(x, power=0.0, lift=0.0, gain=1.0):
    """S-curve contrast, then lifted blacks and scaled whites."""
    s = x * x * (3 - 2 * x)
    return lift + (x + (s - x) * power) * (gain - lift)


def tone(x, low, high, k):
    """Colour shadows and highlights separately."""
    y = (x @ np.float32([0.299, 0.587, 0.114]))[..., None]
    low, high = (np.float32(c) - np.mean(c) for c in (low, high))
    return x + k * ((1 - y) ** 2 * low + y**2 * high)


def grey(x):
    return np.repeat((x @ np.float32([0.299, 0.587, 0.114]))[..., None], 3, -1)


def pop(x, k):
    return grey(x) + (x - grey(x)) * k


TEAL, AMBER = (0.0, 0.35, 0.45), (0.55, 0.35, 0.1)
LOOKS = {
    "cinematic": ("Teal shadows and warm skin, as in many films", lambda x: tone(curve(pop(x, 1.05), 0.6, 0.02), TEAL, AMBER, 0.42)),
    "teal-orange": ("Strong teal and orange", lambda x: tone(curve(pop(x, 1.2), 0.5), TEAL, AMBER, 0.85)),
    "warm": ("Sunny and friendly", lambda x: tone(x * np.float32([1.06, 1.0, 0.9]), (0.3, 0.2, 0.1), AMBER, 0.2)),
    "cool": ("Fresh and blue", lambda x: tone(x * np.float32([0.92, 1.0, 1.08]), (0.05, 0.2, 0.4), (0.2, 0.3, 0.4), 0.2)),
    "vintage": ("Old photo with soft blacks", lambda x: tone(curve(pop(x, 0.75), 0.2, 0.08, 0.94), (0.3, 0.15, 0.35), (0.5, 0.42, 0.2), 0.4)),
    "faded": ("Low contrast, matte", lambda x: curve(pop(x, 0.8), 0, 0.13, 0.92)),
    "noir": ("Hard black and white", lambda x: curve(grey(x), 1.0)),
    "silver": ("Soft black and white", lambda x: tone(curve(grey(x), 0.3, 0.03), (0.2, 0.22, 0.28), (0.3, 0.3, 0.32), 0.3)),
    "sepia": ("Brown antique print", lambda x: curve(grey(x), 0.3, 0.05) * np.float32([1.06, 0.9, 0.68]) + np.float32([0.04, 0.02, 0])),
    "vivid": ("Bright, saturated colours", lambda x: curve(pop(x, 1.45), 0.45)),
    "pastel": ("Light and gentle", lambda x: 0.16 + 0.84 * pop(x, 0.75) ** 0.8),
    "cyberpunk": ("Magenta lights, cyan shadows", lambda x: tone(curve(pop(x, 1.3), 0.6), (0.05, 0.25, 0.6), (0.75, 0.2, 0.6), 0.8)),
    "golden-hour": ("Low evening sun", lambda x: tone(x * np.float32([1.1, 0.98, 0.8]), (0.35, 0.18, 0.2), (0.6, 0.4, 0.05), 0.5)),
    "moonlight": ("Day turned into blue night", lambda x: tone(pop(x, 0.55) * np.float32([0.42, 0.55, 0.85]), (0.05, 0.15, 0.4), (0.2, 0.3, 0.45), 0.3)),
    "forest": ("Deep greens", lambda x: tone(curve(pop(x, 1.05), 0.4), (0.05, 0.3, 0.18), (0.4, 0.42, 0.2), 0.5)),
    "bleach": ("Silver and harsh, war-film style", lambda x: curve(pop(x, 0.45), 0.9, 0, 1.04)),
    "duotone": ("Two colours only, violet to peach", lambda x: np.float32([0.16, 0.06, 0.38]) + curve(grey(x), 0.4) * np.float32([0.84, 0.7, 0.32])),
    "thermal": ("Heat camera colours", lambda x: heat(grey(x)[..., 0])),
    "night-vision": ("Green goggles", lambda x: curve(grey(x) ** 0.7, 0.4) * np.float32([0.18, 1.0, 0.3])),
    "negative": ("Inverted colours", lambda x: 1 - x),
}  # fmt: skip


def heat(y):
    stops = np.float32([[0, 0, 0.15], [0.35, 0, 0.6], [0.9, 0.1, 0.35], [1, 0.6, 0], [1, 1, 0.7]])
    at = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(y, at, stops[:, k]) for k in range(3)], -1)


@lru_cache(40)
def table(name, amount):
    """A look baked into a colour table, blended with the unchanged colours."""
    n = 25
    g = np.linspace(0, 1, n, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    x = np.stack([r, gg, b], -1)
    y = np.clip(LOOKS[name][1](x), 0, 1)
    out = np.clip((x + (y - x) * amount) * 255 + 0.5, 0, 255).astype(np.uint8)
    # Where each 8-bit value falls between the entries of the table.
    at = np.arange(256, dtype=np.float32) * ((n - 1) / 255)
    low = np.minimum(np.floor(at), n - 2)
    part = (at - low).astype(np.float32)
    return out.reshape(n * n, n, 3).copy(), at, (low * n).astype(np.float32), part, n


def look(name):
    def draw(a, q):
        sheet, at, low, part, n = table(name, round(min(1, q.amount * 1.25), 3))
        out = np.empty_like(a)

        def work(y):
            r, g, b = cv.split(a[y : y + STRIP])
            x, u = cv.LUT(r, at), cv.add(cv.LUT(g, at), cv.LUT(b, low))
            near = cv.remap(sheet, x, u, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            far = cv.remap(sheet, x, cv.add(u, n), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            k = cv.LUT(b, part)
            out[y : y + STRIP] = cv.blendLinear(near, far, cv.subtract(1.0, k), k)

        list(POOL.map(work, range(0, len(a), STRIP)))
        return out

    return draw


for _name, (_about, _) in LOOKS.items():
    ALL[_name] = Effect(_name, "look", _about, look(_name), still=True)


# ---------------------------------------------------------------- motion


@effect("wave", "motion", "The picture waves like a flag", moves=True)
def wave(a, q):
    x, y = grid(q.w, q.h)
    k = 0.05 * q.amount * q.h
    return bend(a, x + 0.4 * k * np.sin(y / q.h * 9 + q.t * 3.1), y + k * np.sin(x / q.w * 8 - q.t * 4))


@effect("water", "motion", "Seen through moving water", moves=True)
def water(a, q):
    x, y = grid(q.w, q.h)
    h, w = x.shape
    k = 0.022 * q.amount * q.h
    one = fluid(q, w, h, 0.45, 0.05 * q.t, 0.03 * q.t)
    two = fluid(q, w, h, 0.45, -0.04 * q.t, 0.06 * q.t, 1)
    return bend(a, x + k * one, y + k * two)


@effect("ripple", "motion", "Rings spread from the middle", moves=True)
def ripple(a, q):
    x, y = grid(q.w, q.h)
    dx, dy = x - q.w / 2, y - q.h / 2
    r = np.hypot(dx, dy) / q.h + 1e-4
    k = 0.03 * q.amount * np.sin(26 * r - 8 * q.t) * np.exp(-1.2 * r) / r
    return bend(a, x + dx * k, y + dy * k)


@effect("water-drop", "motion", "One drop on calm water: a clear wave runs out once", moves=True)
def water_drop(a, q):
    """A single splash at the middle, from the moment the clip starts: the picture is only bent, never painted over.
    A crest and a few smaller ones behind it run outwards and die away; a weaker second ring follows."""
    x, y = grid(q.w, q.h)
    dx, dy = x - q.w * 0.5, y - q.h * 0.49
    d = np.hypot(dx, dy) + 1e-3
    r = d / q.w
    slope = np.zeros_like(r)
    for start, strength in ((0.0, 1.0), (0.34, 0.55), (0.66, 0.3)):
        t = q.t - start
        if t <= 0:
            continue
        front = 0.72 * t**0.82
        u = r - front
        wave = np.sin(2 * np.pi * u / 0.085) * np.exp(-(u / np.where(u > 0, 0.028, 0.115)) ** 2)
        slope = slope + wave * (strength * min(1.0, t / 0.07) * np.exp(-0.9 * t) / (1.0 + 0.9 * front))
    push = slope * (0.036 * q.amount * q.w)
    out = bend(a, x - dx / d * push, y - dy / d * push)
    light = slope * (-(dx + dy) / (d * 1.414)) * (46 * q.amount)  # Light from the upper left glints on one side of each crest
    light = cv.resize(light.astype(np.float32), (out.shape[1], out.shape[0]), interpolation=cv.INTER_LINEAR)
    rgb = np.clip(out[..., :3].astype(np.float32) + light[..., None], 0, 255).astype(np.uint8)
    out = out.copy()
    out[..., :3] = rgb
    return out


@effect("heat-haze", "motion", "Hot air shimmers", moves=True)
def haze(a, q):
    x, y = grid(q.w, q.h)
    h, w = x.shape
    k = 0.009 * q.amount * q.h * (0.35 + y / q.h)
    return bend(a, x + k * fluid(q, w, h, 1.3, 0, 0.45 * q.t), y + 0.6 * k * fluid(q, w, h, 1.3, 0.3, 0.5 * q.t, 2))


@effect("swirl", "motion", "Twists around the middle and back", moves=True)
def swirl(a, q):
    x, y = grid(q.w, q.h)
    dx, dy = x - q.w / 2, y - q.h / 2
    r = np.hypot(dx, dy) / (0.6 * q.h)
    turn = 2.6 * q.amount * math.sin(q.t * 1.6) * np.exp(-(r**2))
    c, s = np.cos(turn), np.sin(turn)
    return bend(a, q.w / 2 + c * dx - s * dy, q.h / 2 + s * dx + c * dy)


@effect("bulge", "motion", "Swells towards you, like a lens", moves=True, still=True)
def bulge(a, q):
    x, y = grid(q.w, q.h)
    dx, dy = x - q.w / 2, y - q.h / 2
    r = np.clip(np.hypot(dx, dy) / (0.75 * q.h), 0, 1)
    k = 1 - 0.65 * q.amount * (1 - r**2) ** 2
    return bend(a, q.w / 2 + dx * k, q.h / 2 + dy * k)


@effect("fisheye", "motion", "Wide action-camera lens", moves=True, still=True)
def fisheye(a, q):
    x, y = grid(q.w, q.h)
    dx, dy = (x - q.w / 2) / q.h, (y - q.h / 2) / q.h
    corner = (q.w**2 / q.h**2 + 1) / 4
    k = (1 + 1.2 * q.amount * (dx * dx + dy * dy)) / (1 + 1.2 * q.amount * corner)
    return bend(a, q.w / 2 + dx * k * q.h, q.h / 2 + dy * k * q.h)


@effect("zoom-pulse", "motion", "Jumps closer on every beat", moves=True)
def zoom_pulse(a, q):
    return affine(a, 1 + 0.22 * q.amount * pulse(q))


@effect("slow-zoom", "motion", "Creeps closer for the whole clip", moves=True)
def slow_zoom(a, q):
    return affine(a, 1 + 0.5 * q.amount * min(1, max(0, q.t / q.length)))


@effect("handheld", "motion", "Gentle movement of a camera in the hand", moves=True)
def handheld(a, q):
    k = q.amount * q.h
    go = lambda f, p: math.sin(q.t * f + p) + 0.5 * math.sin(q.t * f * 2.3 + 2 * p)
    return affine(a, 1 + 0.06 * q.amount, 0.9 * q.amount * go(1.1, 1), 0.012 * k * go(1.7, 0), 0.012 * k * go(1.3, 2))


@effect("earthquake", "motion", "Hard shaking with blur", moves=True)
def earthquake(a, q):
    r = step(q, 30)
    dx, dy, turn = (r.random(3) - 0.5) * 2
    k = 0.045 * q.amount * q.h
    a = affine(a, 1 + 0.08 * q.amount, 1.6 * q.amount * turn, k * dx, k * dy)
    n = max(1, int(0.7 * k * abs(dx)))
    return cv.blur(a, (n, 1))


@effect("swing", "motion", "Tilts from side to side", moves=True)
def swing(a, q):
    turn = 12 * q.amount * math.sin(q.t * 3)
    return affine(a, 1 + abs(math.sin(math.radians(turn))) * q.w / q.h, turn)


@effect("spin-blur", "motion", "Edges whirl around a calm middle", moves=True, still=True)
def spin_blur(a, q):
    s = small(a, 2)
    out = np.zeros(s.shape, np.float32)
    for i in range(9):
        cv.accumulate(affine(s, 1, (i - 4) * 1.9 * q.amount), out)
    out = cv.resize(cv.convertScaleAbs(out, alpha=1 / 9), (q.w, q.h))
    x, y = grid(q.w, q.h)
    r = grow(np.hypot(x / q.w - 0.5, y / q.h - 0.5), q.w, q.h)
    k = np.clip((r - 0.12) * 4.5, 0, 1)
    return cv.blendLinear(a, out, 1 - k, k)


@effect("zoom-blur", "motion", "Speed lines towards the middle", moves=True, still=True)
def zoom_blur(a, q):
    s = small(a, 2)
    for i in range(3):  # Each pass doubles the length of the streak
        s = cv.addWeighted(s, 0.5, affine(s, 1 + 0.045 * q.amount * 2**i), 0.5, 0)
    s = cv.resize(s, (q.w, q.h))
    x, y = grid(q.w, q.h)
    k = np.clip((grow(np.hypot(x / q.w - 0.5, y / q.h - 0.5), q.w, q.h) - 0.08) * 5, 0, 1)
    return cv.blendLinear(a, s, 1 - k, k)


@effect("mirror", "motion", "Left half reflected on the right", moves=True, still=True)
def mirror(a, q):
    out = a.copy()
    n = q.w // 2
    out[:, q.w - n :] = cv.flip(a[:, :n], 1)
    return out


@effect("kaleidoscope", "motion", "Turning six-fold pattern", moves=True)
def kaleidoscope(a, q):
    x, y = np.meshgrid(np.arange(0, q.w, 2, dtype=np.float32), np.arange(0, q.h, 2, dtype=np.float32))
    x, y = x - q.w / 2, y - q.h / 2
    r, turn = cv.cartToPolar(x, y)
    wedge = math.pi / 3
    turn = np.abs((turn + 0.25 * q.t) % wedge - wedge / 2) + 0.4 * q.t
    x, y = cv.polarToCart(r * (1.1 - 0.5 * q.amount), turn)
    out = cv.remap(a, x + q.w / 2, y + q.h / 2, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    return cv.resize(out, (q.w, q.h), interpolation=cv.INTER_LINEAR)


@effect("split-screen", "motion", "Three copies side by side, each a little closer", moves=True, still=True)
def split_screen(a, q):
    out, n = a.copy(), 3
    for i in range(n):
        x0, x1 = i * q.w // n, (i + 1) * q.w // n
        part = affine(a, 1 + 0.35 * i * q.amount)
        mid = (q.w - (x1 - x0)) // 2
        out[:, x0:x1] = part[:, mid : mid + x1 - x0]
    return out


# ---------------------------------------------------------------- glitch


def split(a, dx, dy=0):
    """Red and blue pulled apart."""
    h, w = a.shape[:2]
    move = lambda c, k: cv.warpAffine(
        c, np.float32([[1, 0, k * dx], [0, 1, k * dy]]), (w, h), borderMode=cv.BORDER_REPLICATE
    )
    c = list(cv.split(a))
    c[0], c[2] = move(c[0], 1), move(c[2], -1)
    return cv.merge(c)


@effect("rgb-split", "glitch", "Colours drift apart")
def rgb_split(a, q):
    k = 0.016 * q.amount * q.w
    return split(a, k * math.sin(q.t * 5), 0.4 * k * math.cos(q.t * 7))


@effect("glitch", "glitch", "Digital tearing in bursts")
def glitch(a, q):
    r = step(q, 14)
    if r.random() > 0.35 + 0.6 * q.amount:
        return a
    out = split(a, q.w * 0.02 * q.amount * (r.random() - 0.3))
    for _ in range(int(3 + 11 * q.amount)):
        y = int(r.random() * q.h)
        n = int(q.h * (0.01 + 0.07 * r.random()))
        out[y : y + n] = np.roll(out[y : y + n], int((r.random() - 0.5) * 0.3 * q.amount * q.w), axis=1)
    return out


@effect("block-glitch", "glitch", "Broken video blocks")
def block_glitch(a, q):
    r = step(q, 10)
    out, n = a.copy(), max(8, q.h // 27)
    for _ in range(int(60 * q.amount * r.random())):
        x, y = int(r.random() * q.w // n) * n, int(r.random() * q.h // n) * n
        bw, bh = n * int(1 + 6 * r.random()), n * int(1 + 2 * r.random())
        sx = int(np.clip(x + (r.random() - 0.5) * q.w * 0.3, 0, max(0, q.w - bw)))
        part = a[y : y + bh, sx : sx + bw]
        view = out[y : y + bh, x : x + bw]
        part = part[: view.shape[0], : view.shape[1]]
        view[: part.shape[0], : part.shape[1]] = part[:, :, ::-1] if r.random() < 0.3 else part
    return out


@effect("vhs-tape", "glitch", "Worn video cassette")
def vhs_tape(a, q):
    # Tape keeps brightness sharp and smears colour.
    yuv = cv.cvtColor(a, cv.COLOR_RGB2YCrCb)
    n = max(3, int(0.03 * q.amount * q.w))
    y, cr, cb = cv.split(yuv)
    cr, cb = (cv.blur(c, (n, 3)) for c in (cr, cb))
    m = np.float32([[1, 0, n * 0.5], [0, 1, 0]])
    cr = cv.warpAffine(cr, m, (q.w, q.h), borderMode=cv.BORDER_REPLICATE)
    out = cv.cvtColor(cv.merge([y, cr, cb]), cv.COLOR_YCrCb2RGB)
    r = step(q, 30)
    line = np.convolve(r.normal(size=q.h), np.ones(9) / 9, "same").astype(np.float32)
    at = (q.t * 0.23 % 1.3) * q.h
    band = np.exp(-(((np.arange(q.h) - at) / (0.035 * q.h)) ** 2)).astype(np.float32)
    shift = q.amount * q.w * (0.0022 * line + 0.03 * band * r.normal())
    x = np.arange(q.w, dtype=np.float32)[None, :] + shift[:, None]
    out = cv.remap(out, x, np.repeat(rows(q.h), q.w, 1), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    snow = r.integers(0, 255, (q.h // 3, q.w // 6), np.uint8)
    snow = cv.resize(snow, (q.w, q.h), interpolation=cv.INTER_NEAREST).astype(np.float32)
    snow *= 0.10 * q.amount + 0.6 * band[:, None]
    return screen(out, cv.convertScaleAbs(snow))


@effect("old-tv", "glitch", "Curved tube with scan lines", moves=True)
def old_tv(a, q):
    x, y = grid(q.w, q.h)
    u, v = x / q.w * 2 - 1, y / q.h * 2 - 1
    k = 0.10 * q.amount
    alpha = a[:, :, 3:] if a.shape[2] == 4 else None
    out = bend(a, (u * (1 + k * v * v) + 1) * q.w / 2, (v * (1 + k * u * u) + 1) * q.h / 2, cv.BORDER_CONSTANT)
    rgb = split(out[:, :, :3], 0.0018 * q.w * q.amount)
    n = max(2, round(q.h / 270))
    line = 1 - 0.45 * q.amount * (0.5 + 0.5 * np.cos(rows(q.h) * 2 * math.pi / n + q.t * 9))
    roll = 1 + 0.12 * q.amount * np.sin(rows(q.h) / q.h * 3 - q.t * 4)
    k = np.clip(line * roll * (1.08 + 0.03 * math.sin(q.t * 60)), 0, 1.3) / 1.3
    rgb = cv.multiply(rgb, np.repeat(np.repeat(np.uint8(k * 255), q.w, 1)[:, :, None], 3, 2), scale=1.3 / 255)
    return np.dstack([rgb, out[:, :, 3]]) if alpha is not None else rgb


@effect("static", "glitch", "TV snow")
def static(a, q):
    r = step(q, 30)
    n = r.integers(0, 256, (q.h // 2, q.w // 2), np.uint8)
    n = cv.resize(n, (q.w, q.h), interpolation=cv.INTER_NEAREST)
    return mix(a, cv.merge([n] * 3), 0.75 * q.amount)


@effect("strobe", "glitch", "Flashes to black, at most three times a second. Can trigger photosensitive viewers")
def strobe(a, q):
    if q.hits or q.bpm:
        from .fxmore import flashing

        dark = flashing(q, 0.3) > 0.3
    else:  # Three flashes a second are the usual safety limit, also with a higher SPEED
        dark = q.t * 3 / max(1.0, q.speed) % 1 > 0.6
    return cv.convertScaleAbs(a, alpha=1 - q.amount) if dark else a


# ---------------------------------------------------------------- light


@effect("bloom", "light", "Bright areas glow softly", still=True)
def bloom(a, q):
    s = small(a, 4)
    s = cv.convertScaleAbs(cv.subtract(s, (110,) * 4), alpha=1.6 * q.amount + 0.4)
    r = q.h / 4
    s = cv.addWeighted(cv.GaussianBlur(s, (0, 0), 0.02 * r), 0.6, cv.GaussianBlur(s, (0, 0), 0.07 * r), 0.7, 0)
    return screen(a, s)


@effect("dreamy", "light", "Soft focus with a gentle glow", still=True)
def dreamy(a, q):
    s = cv.GaussianBlur(small(a, 4), (0, 0), 0.012 * q.h * 0.25 * (1 + q.amount))
    soft = cv.resize(s, (q.w, q.h))
    return mix(a, screen(cv.convertScaleAbs(soft, alpha=0.95), cv.convertScaleAbs(s, alpha=0.35)), 0.35 + 0.5 * q.amount)


@effect("light-leak", "light", "Warm light spills over the edge", color="#ff7a2a")
def light_leak(a, q):
    w, h = 64, 36
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    one = fluid(q, w, h, 0.10, 0.06 * q.t, 0.02 * q.t)
    side = 0.5 + 0.5 * math.sin(q.t * 0.7 + q.seed)
    k = np.clip(1.25 - 2.4 * np.abs(x - side) + 0.45 * one, 0, 1) ** 1.5 * q.amount
    c = np.float32(q.color)
    light = k[:, :, None] * (c + (255 - c) * 0.45 * k[:, :, None])
    return screen(a, cv.GaussianBlur(cv.convertScaleAbs(light), (0, 0), 2))


@effect("lens-flare", "light", "A sun glare drifts through", color="#ffd9a0")
def lens_flare(a, q):
    w, h = q.w // 4, q.h // 4
    at = min(1, max(0, q.t / max(q.length, 1e-6)))
    x, y = w * (0.12 + 0.55 * at), h * (0.24 + 0.08 * math.sin(q.t))
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    r = np.hypot(X - x, Y - y) / h
    k = 1.4 * np.exp(-((r / 0.035) ** 2)) + 0.5 * np.exp(-r / 0.13)
    k += 0.75 * np.exp(-np.abs(Y - y) / (0.006 * h)) * np.exp(-np.abs(X - x) / (0.42 * w))
    light = k[:, :, None] * np.float32(q.color)
    dx, dy = w / 2 - x, h / 2 - y
    for u, size, shade in ((0.6, 0.05, (60, 90, 40)), (1.3, 0.09, (40, 60, 90)), (1.7, 0.035, (90, 50, 70)), (2.2, 0.13, (35, 50, 35))):
        d = np.hypot(X - x - u * dx, Y - y - u * dy) / h
        light += np.clip((size - d) / 0.008, 0, 1)[:, :, None] * np.float32(shade) * 0.6
    return screen(a, cv.convertScaleAbs(light, alpha=0.35 + 0.8 * q.amount))


@effect("sun-rays", "light", "Beams from bright areas at the top", color="#ffe9c0")
def sun_rays(a, q):
    s = cv.subtract(luma(small(a, 6)), 120)
    h, w = s.shape
    s = cv.convertScaleAbs(s, alpha=3)
    s = cv.multiply(s, cv.convertScaleAbs(fluid(q, w, h, 0.5, 0.04 * q.t, 0) * 45 + 170), scale=1 / 255)
    top = (w * (0.5 + 0.2 * math.sin(q.t * 0.25)), -0.25 * h)
    for i in range(5):
        s = cv.addWeighted(s, 0.6, cv.warpAffine(s, cv.getRotationMatrix2D(top, 0, 1 + 0.035 * 2**i), (w, h)), 0.6, 0)
    return screen(a, tint(cv.convertScaleAbs(s, alpha=0.5 + 1.6 * q.amount), q.color))


@effect("neon-edges", "light", "Outlines glow on a dark picture", color="#20e0ff")
def neon_edges(a, q):
    g = cv.GaussianBlur(luma(small(a, 2)), (0, 0), 1.2)
    e = cv.addWeighted(cv.convertScaleAbs(cv.Sobel(g, cv.CV_16S, 1, 0)), 1, cv.convertScaleAbs(cv.Sobel(g, cv.CV_16S, 0, 1)), 1, 0)
    e = cv.convertScaleAbs(cv.subtract(e, 22), alpha=2.4)
    e = cv.addWeighted(e, 1, cv.GaussianBlur(small(e, 4), (0, 0), 3).repeat(4, 0).repeat(4, 1)[: e.shape[0], : e.shape[1]] if min(e.shape) % 4 == 0 else cv.GaussianBlur(e, (0, 0), 9), 0.9, 0)
    dark = cv.convertScaleAbs(a, alpha=1 - 0.88 * min(1, q.amount * 1.4))
    return screen(dark, tint(cv.convertScaleAbs(e, alpha=0.9 + 0.25 * math.sin(q.t * 5)), q.color))


@effect("spotlight", "light", "A soft circle of light, dark around it")
def spotlight(a, q):
    w, h = q.w // 8, q.h // 8
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x, y = w * (0.5 + 0.16 * math.sin(q.t * 0.9)), h * (0.5 + 0.08 * math.sin(q.t * 1.3))
    r = np.hypot(X - x, Y - y) / h
    return shade(a, 1 - q.amount * (1 / (1 + np.exp(-(r - 0.42) * 16))))


@effect("disco", "light", "Coloured lights sweep around")
def disco(a, q):
    w, h = 96, 54
    X, Y = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32), np.linspace(0, 1, h, dtype=np.float32))
    light = np.zeros((h, w, 3), np.float32)
    for i, c in enumerate(((255, 40, 120), (40, 120, 255), (60, 255, 120), (255, 200, 40))):
        x, y = 0.5 + 0.5 * math.sin(q.t * (1.1 + 0.3 * i) + i * 1.7), 0.5 + 0.5 * math.cos(q.t * (0.9 + 0.2 * i) + i)
        light += np.exp(-(((X - x) * 1.78) ** 2 + (Y - y) ** 2) / 0.06)[:, :, None] * np.float32(c)
    a = cv.convertScaleAbs(a, alpha=1 - 0.35 * q.amount)
    return screen(a, cv.convertScaleAbs(light, alpha=q.amount * (0.75 + 0.5 * pulse(q))))


# ---------------------------------------------------------------- particles


def dots(q, n, place, size, level, blur=0.0, k=2):
    """Soft round lights on a reduced canvas. place gives x and y as 0..1."""
    w, h = q.w // k, q.h // k
    out = np.zeros((h, w), np.uint8)
    x, y = place
    for i in range(n):
        r = max(0.6, size[i] * h)
        v = int(np.clip(level[i], 0, 1) * 255)
        if v and -r < x[i] * w < w + r and -r < y[i] * h < h + r:
            cv.circle(out, (int(x[i] * w * 16), int(y[i] * h * 16)), int(r * 16), v, -1, cv.LINE_AA, 4)
    return cv.GaussianBlur(out, (0, 0), blur * h) if blur else out


@effect("snow", "particles", "Snow falls gently")
def snow(a, q):
    n = int(90 + 330 * q.amount)
    d = dice(q.seed, 420, 5)[:n].T
    near = 0.35 + 0.65 * d[2]
    y = (d[1] + q.t * 0.14 * near * 1.6) % 1.1 - 0.05
    x = (d[0] + 0.03 * np.sin(q.t * (0.5 + d[3]) + 6 * d[4]) + 0.02 * q.t * near) % 1.1 - 0.05
    return screen(a, dots(q, n, (x, y), 0.0016 + 0.0045 * near**3, 0.45 + 0.5 * near, 0.0012))


@effect("rain", "particles", "Heavy rain with streaks")
def rain(a, q):
    k, n = 2, int(120 + 480 * q.amount)
    w, h = q.w // k, q.h // k
    d = dice(q.seed, 600, 4)[:n].T
    near = 0.4 + 0.6 * d[2]
    y = (d[1] + q.t * 2.1 * near) % 1.3 - 0.15
    x = (d[0] - 0.18 * y + 0.1) % 1.2 - 0.1
    out = np.zeros((h, w), np.uint8)
    for i in range(n):
        p = (int(x[i] * w * 16), int(y[i] * h * 16))
        e = (int((x[i] - 0.18 * 0.075 * near[i]) * w * 16), int((y[i] + 0.075 * near[i]) * h * 16))
        cv.line(out, p, e, int(50 + 110 * near[i]), 1, cv.LINE_AA, 4)
    a = cv.convertScaleAbs(a, alpha=1 - 0.18 * q.amount)
    return screen(a, tint(out, (205, 220, 255)))


@effect("fog", "particles", "Mist drifts across")
def fog(a, q):
    w, h = 160, 90
    k = 0.6 * fluid(q, w, h, 0.22, 0.035 * q.t, 0) + 0.35 * fluid(q, w, h, 0.5, 0.06 * q.t, 0.01 * q.t, 1)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    k = np.clip(0.42 + 0.3 * k + 0.3 * (y - 0.4), 0, 1) * min(1, 1.15 * q.amount)
    return screen(a, tint(cv.convertScaleAbs(k, alpha=225), (232, 238, 245)))


@effect("smoke", "particles", "Dark smoke rises")
def smoke(a, q):
    w, h = 160, 90
    k = fluid(q, w, h, 0.28, 0.02 * q.t, 0.10 * q.t) + 0.6 * fluid(q, w, h, 0.7, -0.02 * q.t, 0.17 * q.t, 1)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    k = np.clip(0.3 * k + 0.75 * y - 0.1, 0, 1) * q.amount
    k = cv.resize(k, (q.w, q.h))
    out = cv.multiply(a, cv.merge([cv.convertScaleAbs(1 - 0.9 * k, alpha=255)] * 3), scale=1 / 255)
    return screen(out, cv.convertScaleAbs(k, alpha=46))


@effect("dust", "particles", "Specks float in the light")
def dust(a, q):
    n = int(40 + 160 * q.amount)
    d = dice(q.seed, 200, 6)[:n].T
    x = (d[0] + 0.02 * q.t * (d[3] - 0.3) + 0.02 * np.sin(q.t * d[4] + 6 * d[5])) % 1
    y = (d[1] - 0.012 * q.t * d[2]) % 1
    level = (0.25 + 0.55 * d[2]) * (0.6 + 0.4 * np.sin(q.t * (1 + 2 * d[4]) + 6 * d[3]))
    return screen(a, tint(dots(q, n, (x, y), 0.001 + 0.004 * d[2] ** 3, level, 0.0015), (255, 244, 220)))


@effect("embers", "particles", "Glowing sparks rise from a fire", color="#ff8a2a")
def embers(a, q):
    n = int(40 + 170 * q.amount)
    d = dice(q.seed, 210, 6)[:n].T
    life = (d[1] + q.t * (0.13 + 0.25 * d[2])) % 1
    x = d[0] + 0.05 * np.sin(q.t * (1 + 2 * d[3]) + 6 * d[4]) * life
    level = np.minimum(1, 6 * life) * (1 - life) * (0.75 + 0.5 * np.sin(q.t * 17 * (0.5 + d[5]) + 9 * d[4]))
    m = dots(q, n, (x, 1.05 - 1.1 * life), 0.0014 + 0.0035 * d[2], 1.5 * level)
    halo = cv.GaussianBlur(small(m, 4), (0, 0), 0.009 * q.h / 8)
    a = screen(a, tint(cv.convertScaleAbs(halo, alpha=2.6), q.color))
    return screen(a, tint(m, [min(255, c + 70) for c in q.color]))


@effect("fireflies", "particles", "Small lights wander and blink", color="#d8ff6a")
def fireflies(a, q):
    n = int(10 + 45 * q.amount)
    d = dice(q.seed, 55, 8)[:n].T
    x = d[0] + 0.08 * np.sin(q.t * (0.3 + 0.5 * d[2]) + 6 * d[3]) + 0.03 * np.sin(q.t * 1.7 * d[4] + d[5])
    y = d[1] + 0.07 * np.cos(q.t * (0.3 + 0.4 * d[4]) + 6 * d[5])
    level = np.clip(np.sin(q.t * (0.8 + 1.4 * d[6]) + 6 * d[7]), 0, 1) ** 1.5
    m = dots(q, n, (x, y), 0.0022 + 0.002 * d[2], level)
    halo = cv.GaussianBlur(small(m, 4), (0, 0), 0.016 * q.h / 8)
    return screen(screen(a, tint(cv.convertScaleAbs(halo, alpha=7), q.color)), m)


@effect("bokeh", "particles", "Large soft discs of light", color="#ffcf8a")
def bokeh(a, q):
    n = int(10 + 30 * q.amount)
    d = dice(q.seed, 40, 6)[:n].T
    k = 4
    w, h = q.w // k, q.h // k
    x = (d[0] + 0.015 * q.t * (d[2] - 0.5)) % 1.2 - 0.1
    y = (d[1] - 0.012 * q.t * d[3]) % 1.2 - 0.1
    level = (0.10 + 0.22 * d[4]) * (0.7 + 0.3 * np.sin(q.t * (0.4 + d[5]) + 6 * d[2]))
    light = np.zeros((h, w), np.float32)
    for i in range(n):
        disc = np.zeros((h, w), np.uint8)
        p, r = (int(x[i] * w), int(y[i] * h)), int((0.03 + 0.07 * d[3][i]) * h)
        cv.circle(disc, p, r, 190, -1, cv.LINE_AA)
        cv.circle(disc, p, r, 255, max(1, r // 9), cv.LINE_AA)
        light += disc * np.float32(level[i])
    return screen(a, tint(cv.GaussianBlur(cv.convertScaleAbs(light), (0, 0), 1), q.color))


@effect("sparkle", "particles", "Bright points twinkle on highlights")
def sparkle(a, q):
    g = luma(small(a, 4))
    h, w = g.shape
    n = int(12 + 40 * q.amount)
    beat = int(q.t * 5)
    out = np.zeros((h, w), np.uint8)
    for b in (beat - 1, beat):
        d = dice((q.seed + 7) * 1009 + b % 997, 200, 3)
        px, py = (d[:, 0] * (w - 1)).astype(int), (d[:, 1] * (h - 1)).astype(int)
        best = np.argsort(-g[py, px].astype(int), kind="stable")[: n // 2]
        life = (q.t * 5 - b) / 2
        size = math.sin(math.pi * min(1, max(0, life)))
        for i in best:
            r = int(h * (0.012 + 0.045 * d[i, 2]) * size)
            v = int(60 + 0.75 * g[py[i], px[i]])
            for dx, dy in ((r, 0), (0, r)):
                cv.line(out, (px[i] - dx, py[i] - dy), (px[i] + dx, py[i] + dy), v, 1, cv.LINE_AA)
            cv.circle(out, (int(px[i]), int(py[i])), max(1, r // 5), min(255, v + 60), -1, cv.LINE_AA)
    return screen(a, cv.addWeighted(out, 1, cv.GaussianBlur(out, (0, 0), 2), 1.2, 0))


@effect("stars", "particles", "Flying through stars")
def stars(a, q):
    n = int(120 + 380 * q.amount)
    d = dice(q.seed, 500, 3)[:n].T
    z = (d[2] - q.t * 0.28) % 1 * 0.97 + 0.03
    k = 2
    w, h = q.w // k, q.h // k
    out = np.zeros((h, w), np.uint8)
    u, v = (d[0] - 0.5) * 0.9, (d[1] - 0.5) * 0.9
    for i in range(n):
        x, y = (0.5 + u[i] / z[i] / 2) * w, (0.5 + v[i] / z[i] / 2) * h
        back = z[i] + 0.012
        x2, y2 = (0.5 + u[i] / back / 2) * w, (0.5 + v[i] / back / 2) * h
        if 0 <= x < w and 0 <= y < h:
            cv.line(out, (int(x2 * 16), int(y2 * 16)), (int(x * 16), int(y * 16)), int(255 * (1 - z[i]) ** 0.7), 1 + int(1.6 * (1 - z[i]) ** 3), cv.LINE_AA, 4)
    return screen(a, out)


def scatter(a, q, d, x, y, size, turn, flat, shapes, colors):
    """Small solid shapes painted onto the picture."""
    out = a.copy()
    for i in range(len(x)):
        p = shapes[i % len(shapes)] * [size[i] * flat[i], size[i]] * q.h
        c, s = math.cos(turn[i]), math.sin(turn[i])
        p = p @ [[c, s], [-s, c]] + [x[i] * q.w, y[i] * q.h]
        cv.fillPoly(out, [np.int32(p * 16)], colors[i % len(colors)], cv.LINE_AA, 4)
    return out


BOX = np.float32([[-1, -0.6], [1, -0.6], [1, 0.6], [-1, 0.6]])
_a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
HEART = np.column_stack([np.sin(_a) ** 3, -(13 * np.cos(_a) - 5 * np.cos(2 * _a) - 2 * np.cos(3 * _a) - np.cos(4 * _a)) / 15])
PETAL = np.column_stack([np.sin(_a) * (1 - 0.35 * np.cos(_a)), 0.62 * np.cos(_a)])


@effect("confetti", "particles", "Coloured paper falls")
def confetti(a, q):
    n = int(40 + 170 * q.amount)
    d = dice(q.seed, 210, 7)[:n].T
    y = (d[1] + q.t * (0.18 + 0.22 * d[2])) % 1.2 - 0.1
    x = d[0] + 0.03 * np.sin(q.t * (1 + 2 * d[3]) + 6 * d[4])
    flip = np.cos(q.t * (3 + 6 * d[5]) + 6 * d[6])
    colors = [(255, 70, 90), (255, 200, 40), (60, 200, 255), (90, 230, 120), (190, 110, 255)]
    return scatter(a, q, d, x, y, 0.006 + 0.006 * d[2], q.t * (d[3] - 0.5) * 5 + 6 * d[4], 0.25 + 0.75 * np.abs(flip), [BOX], colors)


@effect("hearts", "particles", "Hearts float up")
def hearts(a, q):
    n = int(8 + 36 * q.amount)
    d = dice(q.seed, 44, 6)[:n].T
    y = 1.1 - (d[1] + q.t * (0.10 + 0.14 * d[2])) % 1.2
    x = d[0] + 0.025 * np.sin(q.t * (1 + d[3]) + 6 * d[4])
    size = (0.010 + 0.022 * d[2]) * (1 + 0.12 * np.sin(q.t * 5 + 6 * d[5]))
    return scatter(a, q, d, x, y, size, 0.25 * np.sin(q.t * 1.3 + 6 * d[4]), np.ones(n), [HEART], [(255, 60, 100), (255, 110, 150), (230, 30, 80)])


@effect("petals", "particles", "Blossom drifts on the wind")
def petals(a, q):
    n = int(18 + 70 * q.amount)
    d = dice(q.seed, 88, 7)[:n].T
    y = (d[1] + q.t * (0.07 + 0.08 * d[2])) % 1.2 - 0.1
    x = (d[0] + q.t * (0.05 + 0.05 * d[3]) + 0.03 * np.sin(q.t * 1.4 + 6 * d[4])) % 1.2 - 0.1
    flat = 0.35 + 0.65 * np.abs(np.cos(q.t * (0.8 + d[5]) + 6 * d[6]))
    return scatter(a, q, d, x, y, 0.007 + 0.009 * d[2], q.t * (d[5] - 0.3) * 1.5 + 6 * d[4], flat, [PETAL], [(255, 190, 210), (255, 214, 226), (250, 168, 196)])


@effect("bubbles", "particles", "Soap bubbles rise")
def bubbles(a, q):
    n = int(8 + 34 * q.amount)
    d = dice(q.seed, 42, 6)[:n].T
    k = 2
    w, h = q.w // k, q.h // k
    y = 1.12 - (d[1] + q.t * (0.05 + 0.10 * (1 - d[2]))) % 1.24
    x = d[0] + 0.03 * np.sin(q.t * (0.7 + d[3]) + 6 * d[4])
    out = np.zeros((h, w, 3), np.uint8)
    for i in range(n):
        r = int((0.014 + 0.05 * d[2][i]) * h)
        p = (int(x[i] * w), int(y[i] * h))
        cv.circle(out, p, r, (120, 170, 190), max(1, r // 14), cv.LINE_AA)
        cv.ellipse(out, p, (int(r * 0.8),) * 2, 0, 200, 250, (190, 150, 210), max(1, r // 9), cv.LINE_AA)
        cv.circle(out, (p[0] - r // 3, p[1] - r // 3), max(1, r // 7), (255, 255, 255), -1, cv.LINE_AA)
    return screen(a, cv.GaussianBlur(out, (0, 0), 0.8))


# ---------------------------------------------------------------- film and art


@effect("old-film", "film", "Scratches, dirt and flicker of a silent film")
def old_film(a, q):
    r = step(q, 16)
    out = affine(a, 1.01, 0, 0, q.h * 0.004 * q.amount * r.normal())
    out = cv.convertScaleAbs(out, alpha=1 + 0.10 * q.amount * r.normal())
    marks = np.full((q.h // 2, q.w // 2), 0, np.uint8)
    lines = np.random.default_rng(q.seed + int(q.t * 1.5))
    for _ in range(int(1 + 4 * q.amount)):
        x = int(lines.random() * q.w / 2 + 3 * r.normal())
        cv.line(marks, (x, 0), (x, q.h // 2), int(30 + 90 * r.random()), 1, cv.LINE_AA)
    for _ in range(r.poisson(5 * q.amount)):
        p = (int(r.random() * q.w / 2), int(r.random() * q.h / 2))
        cv.ellipse(marks, p, (int(1 + 5 * r.random()), int(1 + 2 * r.random())), r.random() * 180, 0, 360, 210, -1, cv.LINE_AA)
    out = screen(out, marks)
    grain = r.integers(0, 70, (q.h // 2, q.w // 2), np.uint8)
    grain = cv.resize(grain, (q.w, q.h))
    out = cv.subtract(cv.add(out, cv.convertScaleAbs(cv.merge([grain] * 3), alpha=0.6 * q.amount)), (21 * q.amount,) * 4)
    return shade(out, edge(q, 0.55 * q.amount))


@lru_cache(8)
def _edge(w, h, k):
    x, y = np.meshgrid(np.linspace(-1, 1, 64, dtype=np.float32), np.linspace(-1, 1, 36, dtype=np.float32))
    return np.clip(1 - k * (x * x + y * y) ** 1.3 * 0.7, 0, 1)


def edge(q, k):
    return _edge(q.w, q.h, round(k, 3))


@effect("letterbox", "film", "Wide cinema bars slide in")
def letterbox(a, q):
    n = int(q.h * 0.16 * q.amount * min(1, q.t / 0.6) * (2 - min(1, q.t / 0.6)))
    out = a.copy()
    if n:
        out[:n] = 0
        out[-n:] = 0
    return out


@effect("polaroid", "film", "White instant-photo frame", still=True)
def polaroid(a, q):
    k = 1 - 0.14 * min(1, 2 * q.amount)
    w, h = int(q.w * k), int(q.h * k * 0.94)
    out = np.full_like(a, 244)
    x, y = (q.w - w) // 2, (q.w - w) // 2 if q.w <= q.h else (q.h - h) // 3
    crop = int(q.h * 0.03)
    part = cv.resize(a[crop : q.h - crop], (w, h), interpolation=cv.INTER_AREA)
    out[y : y + h, x : x + w] = cv.convertScaleAbs(part, alpha=0.92, beta=14)
    return out


@effect("camcorder", "film", "Recording display with a running clock")
def camcorder(a, q):
    out = a.copy()
    m, s, n = int(q.w * 0.04), q.h / 1080, max(1, round(q.h / 360))
    L, white = int(q.h * 0.06), (240, 240, 240)
    for x, y, i, j in ((m, m, 1, 1), (q.w - m, m, -1, 1), (m, q.h - m, 1, -1), (q.w - m, q.h - m, -1, -1)):
        cv.line(out, (x, y), (x + i * L, y), white, n, cv.LINE_AA)
        cv.line(out, (x, y), (x, y + j * L), white, n, cv.LINE_AA)
    at = (int(m * 1.7), int(m * 1.7 + 18 * s))
    if q.t % 1 < 0.6:
        cv.circle(out, (at[0], at[1] - int(10 * s)), int(11 * s) + 1, (235, 30, 40), -1, cv.LINE_AA)
    write = lambda text, p: cv.putText(out, text, p, cv.FONT_HERSHEY_SIMPLEX, 1.15 * s, white, n, cv.LINE_AA)
    write("REC", (at[0] + int(26 * s), at[1]))
    f = int(max(0, q.t) * 30 + 1e-6)
    write(f"{f // 108000:02d}:{f // 1800 % 60:02d}:{f // 30 % 60:02d}:{f % 30:02d}", (at[0], q.h - int(m * 1.6)))
    return out


@effect("comic", "film", "Printed comic with dots and ink lines", still=True)
def comic(a, q):
    s = small(a, 2)
    flat = cv.bilateralFilter(s, 5, 60, 5)
    flat = flatten(flat, 6, 1.5)
    g = cv.GaussianBlur(luma(s), (0, 0), 1)
    ink = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, max(9, q.h // 90) | 1, 7)
    h, w = g.shape
    n = max(4, q.h // 150)
    dots_ = np.uint8(127 + 63 * (np.sin(np.arange(w) * 6.283 / n)[None, :] + np.sin(np.arange(h) * 6.283 / n)[:, None]))
    dark = cv.compare(g, cv.convertScaleAbs(dots_, alpha=0.62), cv.CMP_GT)
    out = cv.min(flat, cv.merge([cv.max(dark, 165)] * 3))
    out = cv.min(cv.convertScaleAbs(out, alpha=1.15), cv.merge([ink] * 3))
    return mix(a, cv.resize(out, (q.w, q.h)), min(1, 0.4 + q.amount))


@effect("sketch", "film", "Pencil drawing", still=True)
def sketch(a, q):
    g = luma(a)
    s = small(cv.bitwise_not(g), 2)
    s = cv.resize(cv.GaussianBlur(s, (0, 0), 0.006 * q.h), (q.w, q.h))
    out = cv.divide(g, cv.max(cv.bitwise_not(s), 1), scale=250)
    out = cv.LUT(out, np.uint8(255 * (np.arange(256) / 255) ** 2.6))
    return mix(a, cv.merge([out] * 3), min(1, 0.4 + 1.2 * q.amount))


@effect("oil-paint", "film", "Thick painted strokes", still=True)
def oil_paint(a, q):
    s = small(a, 3)
    n = 3 + 2 * int(1 + 3 * q.amount)
    s = cv.medianBlur(s, n)
    s = cv.addWeighted(s, 1.7, cv.GaussianBlur(s, (0, 0), 3), -0.7, 0)
    return cv.resize(s, (q.w, q.h), interpolation=cv.INTER_CUBIC)


@effect("poster", "film", "Few flat colours", still=True)
def poster(a, q):
    n = int(round(7 - 4 * q.amount))
    return flatten(a, max(2, n), 1.3)


@effect("pixel-art", "film", "Big square pixels", still=True)
def pixel_art(a, q):
    n = max(2, int(q.h / 1080 * (6 + 34 * q.amount)))
    s = cv.resize(a, (max(2, q.w // n), max(2, q.h // n)), interpolation=cv.INTER_AREA)
    s = flatten(s, 9, 1.2)
    return cv.resize(s, (q.w, q.h), interpolation=cv.INTER_NEAREST)


@effect("halftone-print", "film", "Newspaper dots", still=True)
def halftone_print(a, q):
    n = q.h / 1080 * (6 + 12 * q.amount)
    x, y = np.meshgrid(np.arange(q.w, dtype=np.float32), np.arange(q.h, dtype=np.float32))
    u, v = (x + y) * (math.pi / n / 1.414), (x - y) * (math.pi / n / 1.414)
    cell = np.float32(127.5 + 63.7 * (np.cos(u) + np.cos(v)))
    g = cv.GaussianBlur(luma(a), (0, 0), n / 4).astype(np.float32)
    ink = cv.convertScaleAbs(np.clip((g - 255 + cell) * 2.2 + 127, 0, 255))
    paper = cv.merge([cv.convertScaleAbs(ink, alpha=k, beta=b) for k, b in ((0.89, 24), (0.87, 22), (0.80, 26))])
    return mix(a, paper, min(1, 0.4 + 1.2 * q.amount))


# ---------------------------------------------------------------- use

DEFAULTS = dict(amount=0.5, speed=1.0, bpm=0.0, beat=0.0, seed=1, size=1.0, angle=0.0)
RHYTHM = {"zoom-pulse", "disco", "strobe", "shining", "veins", "outline-waves", "wavy", "jelly", "shockwave"}  # Effects of other groups that follow the beat
LIMITS = dict(amount=(0, 1), speed=(0, 10), bpm=(0, 400), beat=(-1e5, 1e5), seed=(0, 1e6), size=(0.1, 10), angle=(-3600, 3600))
BENT = ("amount", "speed", "size", "angle")  # Settings that can change while the effect runs
FADE = 0.25


def settings(row):
    """Checked settings of one effect in a stack."""
    if row.get("name") not in ALL:
        raise ValueError(f"Unknown effect '{row.get('name')}'")
    unknown = set(row) - {"name", "color", "from", "to", "hits", "on", "in", "out", *DEFAULTS}
    if unknown:
        raise ValueError(f"Unknown effect setting {sorted(unknown)}")
    if "in" in row and "out" in row:
        raise ValueError("Use IN or OUT, not both")
    for k in ("size", "angle"):
        if k in row and k not in ALL[row["name"]].takes:
            able = ", ".join(sorted(n for n, e in ALL.items() if k in e.takes))
            raise ValueError(f"{row['name']} has no setting {k}. Those that have it: {able}")
    for k, (lo, hi) in LIMITS.items():
        v = row.get(k, DEFAULTS[k])
        if isinstance(v, list) and k in BENT:
            good = 1 <= len(v) <= 400 and all(isinstance(p, list) and len(p) == 2 and all(isinstance(x, (int, float)) for x in p) and lo <= p[1] <= hi for p in v)
            if not good or any(b[0] <= a[0] for a, b in zip(v, v[1:])):
                raise ValueError(f"{k.upper()} is a number from {lo} to {hi}, or a course such as 0:1,2:4 with rising seconds")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"{k} is a number from {lo} to {hi}")
    if "color" in row:
        ImageColor.getrgb(row["color"])
        if not ALL[row["name"]].color:
            raise ValueError(f"{row['name']} has no colour setting")
    if row.get("from", 0) < 0 or row.get("to", 1e9) <= row.get("from", 0):
        raise ValueError("from must come before to")
    if "hits" in row:
        hits = row["hits"]
        if not isinstance(hits, list) or not 1 <= len(hits) <= 2000 or not all(isinstance(h, (int, float)) and -10 <= h <= 1e5 for h in hits):
            raise ValueError("hits is a list of up to 2000 times in seconds of the clip, for example 1.2,2.4,3.1")
        if ALL[row["name"]].group != "beat" and row["name"] not in RHYTHM:
            raise ValueError(f"{row['name']} does not follow hits. Those that do: the group beat, and {', '.join(sorted(RHYTHM))}")
    return row


def constant(stack):
    """Whether a stack looks the same at every moment."""
    return all(ALL[r["name"]].still and "from" not in r and "to" not in r and not any(isinstance(r.get(k), list) for k in BENT) for r in stack)


def at(course, t):
    """The value of a setting at a moment. A course holds [second, value] pairs with straight lines between them."""
    if not isinstance(course, list):
        return course
    x, y = zip(*course)
    return float(np.interp(t, x, y))


def run(speed, t):
    """How far the clock of an effect has come after t seconds. When the speed changes, the clock only goes faster or
    slower. It never jumps, so a wave can speed up without tearing."""
    if not isinstance(speed, list):
        return t * speed
    if t <= 0:
        return t * speed[0][1]
    total, last, v = 0.0, 0.0, at(speed, 0.0)
    for x, y in [p for p in speed if p[0] > 0] + [[math.inf, speed[-1][1]]]:
        if t <= x:
            return total + (t - last) * (v + at(speed, t)) / 2
        total += (x - last) * (v + y) / 2
        last, v = x, y
    return total


def clock(c, row, t):
    """Local second and strength of an effect, fading at the ends of its own range."""
    a, b = row.get("from"), row.get("to")
    start = a or 0
    now, k = t - c.get("offset", 0), 1.0
    if a is not None:
        k = min(k, (now - a) / FADE)
    if b is not None:
        k = min(k, (b - now) / FADE)
    return now - start, min(1.0, max(0.0, k)), (b if b is not None else c["dur"]) - start


class Trial:
    """Stands in for the memory of a renderer when there is only one picture. It pretends that the
    picture moved, and that the subject stands in the middle, so that every effect can be shown."""

    fps = 30

    def __init__(self, root=None, now=0.0):
        self.root, self.now = root, now

    def keep(self, i, img):
        pass

    def before(self, i, img, dt):
        h, w = img.shape[:2]
        far = 0.16 * w * (math.sin(2.2 * self.now + 0.4) - math.sin(2.2 * (self.now - dt) + 0.4))  # It swings to and fro
        return cv.warpAffine(img, np.float32([[1, 0, -far], [0, 1, 0.25 * far]]), (w, h), borderMode=cv.BORDER_REPLICATE)

    def cut(self, name):
        """A stand-in for a cut-out: two eyes for the parts of eyes, otherwise a figure."""
        return None

    def subject(self, rgb):
        if self.root is not None:
            from perception.subject import model_path, outline

            if model_path("u2netp.onnx", self.root):
                return outline(rgb, self.root)
        h, w = rgb.shape[:2]
        out = np.zeros((h, w), np.uint8)
        cv.ellipse(out, (w // 2, int(0.56 * h)), (max(1, int(0.17 * h)), max(1, int(0.36 * h))), 0, 0, 360, 255, -1, cv.LINE_AA)
        return out


def asks(c, group):
    """Whether a clip has effects of a group that need more than its own picture. An effect that lives inside a
    cut-out asks for the subject when nobody has named a cut-out."""
    rows = [r for r in c.get("fx", ()) if r["name"] in ALL]
    lost = group == "subject" and any(ALL[r["name"]].group == "inside" and not {"in", "out"} & set(r) for r in rows)
    return lost or any(ALL[r["name"]].group == group for r in rows)


PART = np.arange(256, dtype=np.float32) / 255


def through(front, back, area):
    """front where the mask is, back where it is not, and a mixture where a pixel belongs to both."""
    k = cv.LUT(area, PART)
    return cv.blendLinear(front, back, k, 1 - k)


def separate(new, flat, area):
    """(the changed picture without the part that stays, the old one without the part that changes), at the edge of area.

    A pixel on the edge is a mixture of both sides. Without this, a thin line of the old wall would stay around a person,
    and the effect would be calculated from colours that are half skin and half wall."""
    edge = (area > 4) & (area < 251)
    if not edge.any():
        return new, flat
    changed = float(np.abs(new[edge].astype(np.int16) - flat[edge]).mean())
    k = min(1.0, max(0.0, (changed - 6) / 24))  # Not for a slight change of colour, where nobody could see it
    if k <= 0:
        return new, flat
    x, y, w, h = cv.boundingRect(np.uint8(edge))
    part, out = (slice(max(0, y - 30), y + h + 30), slice(max(0, x - 30), x + w + 30)), []
    for picture, side in ((new, True), (flat, False)):
        pure, picture = unmixed(np.ascontiguousarray(picture[part]), np.ascontiguousarray(area[part]), side), picture.copy()
        picture[part] = pure if k >= 1 else cv.addWeighted(pure, k, picture[part], 1 - k, 0)
        out.append(picture)
    return out


def within(img, row, memory):
    """(8-bit mask of the place where an effect works, [(x, y, size, turn)] of what lies there)"""
    name = row.get("in") or row.get("out")
    if name:
        found = memory.cut(name)
        if found is None:
            return None, None
        area, spots = found
    else:
        area = memory.subject(cv.cvtColor(img, cv.COLOR_RGBA2RGB))
        spots = places(area)
    return (cv.bitwise_not(area) if "out" in row else area), spots


def places(area):
    """Where the thing in a mask is and how large it is, when nobody has measured it."""
    x, y, w, h = cv.boundingRect(np.uint8(area > 90))
    return [(x + w / 2, y + h / 2, float(max(w, h, 2)), 0.0)] if w else []


def apply(img, c, t, memory=None):
    """Run the effects of a clip over its straight-alpha 8-bit RGBA picture.

    memory gives earlier pictures of the same clip and the outline of its subject."""
    memory = memory or Trial(now=t)
    h, w = img.shape[:2]
    solid = cv.minMaxLoc(cv.extractChannel(img, 3))[0] == 255
    for i, row in enumerate(c["fx"]):
        e = ALL[row["name"]]
        if e.past:
            memory.keep(i, img)
        now, k, length = clock(c, row, t)
        q = {**DEFAULTS, **row}
        for x in BENT:
            if x != "speed":
                q[x] = at(q[x], now)
        q["amount"] *= k
        if q["amount"] <= 0:
            continue
        course, speed = q["speed"], at(q["speed"], now)
        area = spots = None
        if "in" in row or "out" in row or e.group == "inside":
            area, spots = within(img, row, memory)
            if area is None or not area.any():
                continue
        color = ImageColor.getrgb(row.get("color") or e.color or "#ffffff")[:3]
        start, here = row.get("from") or 0, img
        hits = [run(course, x - start) for x in sorted(row["hits"])] if "hits" in row else None
        if isinstance(course, list) and q["bpm"] and hits is None:  # Beats stay where they are when the speed changes
            gap = 60 / q["bpm"]
            hits = [run(course, x) for x in np.arange((q["beat"] - start) % gap - gap, now + 2 * gap, gap)]
        q = SimpleNamespace(
            **{x: q[x] for x in DEFAULTS if x != "beat"},
            t=run(course, now), length=run(course, length), beat=q["beat"] * speed, w=w, h=h, color=color, area=area, spots=spots, outside="out" in row,
            hits=hits, early=0.5 * speed / memory.fps,
            before=lambda times, i=i, here=here, speed=speed: [cv.cvtColor(memory.before(i, here, d / max(0.05, speed)), cv.COLOR_RGBA2RGB) for d in sorted(times, reverse=True)][::-1],
            subject=lambda a: memory.subject(a),
        )  # fmt: skip
        q.seed = int(q.seed)
        if q.bpm and speed:
            q.bpm /= speed
        if solid or not e.moves:
            flat = cv.cvtColor(img, cv.COLOR_RGBA2RGB)
            rgb = e.draw(flat, q)
            if area is not None and not e.own:
                rgb = through(*separate(rgb, flat, area), area)
            if solid:
                img = cv.cvtColor(rgb, cv.COLOR_RGB2RGBA)
            else:
                img = np.dstack([rgb, img[:, :, 3]])
            continue
        # Moving a cut-out moves its transparency too, without dragging hidden colour in.
        a = cv.extractChannel(img, 3)
        flat = before = cv.multiply(img, cv.merge([a, a, a, np.full_like(a, 255)]), scale=1 / 255)
        flat = e.draw(flat, q)
        if area is not None and not e.own:
            flat = through(flat, before, area)
        a = cv.max(cv.extractChannel(flat, 3), 1)
        rgb = cv.divide(flat, cv.merge([a, a, a, np.full_like(a, 255)]), scale=255)
        rgb[:, :, 3] = flat[:, :, 3]
        img = rgb
    return img


def listing(group=None):
    rows = [
        dict(name=e.name, group=e.group, about=e.about, **(dict(color=e.color) if e.color else {}))
        for e in ALL.values()
        if group in (None, e.group)
    ]
    return sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["name"]))


SHOWN = {"whip-in": 0.16, "whip-out": 2.84, "red-burn": 0.24, "burn-out": 2.7, "dive-out": 2.85, "slash-out": 2.75, "ink-flood": 1.6, "sweep-light": 0.7, "ink-burst": 1.08, "jitter-hit": 1.05, "police-lights": 1.12, "shooting-stars": 0.62, "eyes-open": 0.36, "eyes-close": 2.2, "curtain-open": 0.72, "curtain-close": 2.25, "tv-on": 0.36, "tv-off": 2.62, "circle-open": 0.42, "circle-close": 2.05, "blinds-open": 0.5, "focus-in": 0.42, "mosaic-in": 0.36, "countdown": 1.25,
         "dust-away": 1.5, "melt": 2.4, "shockwave": 0.24, "jelly": 0.1, "outline-waves": 1.2, "lightning-storm": 1.29, "strobe": 0.25, "letterbox": 2.0, "burst": 1.16, "bounce": 1.17, "lean": 1.3, "zoom-steps": 1.4, "multiply": 0.8, "flip-sides": 1.2}


def tried(frame, name, amount=0.65, root=None):
    """One effect on a small opaque picture, at a moment where it shows well."""
    now = SHOWN.get(name, 1.03 if ALL[name].group == "beat" else 1.37)
    return apply(frame, dict(fx=[dict(name=name, amount=amount)], offset=0, dur=3.0), now, Trial(root, now))


def sheet(frame, names, columns=5, root=None):
    """A labelled picture of several effects, for choosing between them."""
    h, w = frame.shape[:2]
    cells = []
    for name in names:
        a = cv.copyMakeBorder(tried(frame, name, root=root)[:, :, :3], 20, 4, 2, 2, cv.BORDER_CONSTANT, value=(18, 21, 26))
        cv.putText(a, name, (4, 14), cv.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv.LINE_AA)
        cells.append(a)
    while len(cells) % columns:
        cells.append(np.full_like(cells[0], 18))
    return np.vstack([np.hstack(cells[i : i + columns]) for i in range(0, len(cells), columns)])


from . import fxmore  # noqa: E402, F401  The effects that need hits, earlier pictures or the subject
from . import fxinside  # noqa: E402, F401  The effects that live inside a cut-out
from . import fxextra  # noqa: E402, F401  Openings, repairs, and more of everything
from . import fxink  # noqa: E402, F401  Burning, whips, a sword cut and ink
from . import fxshake  # noqa: E402, F401  Hard, soft and zoom shakes, twitch and impact
from . import fxlooks_new  # noqa: E402, F401  Sixteen hue-aware colour looks
from . import fxfamous  # noqa: E402, F401  Fifty-eight famous camera, glitch, light, anime and stylise effects
