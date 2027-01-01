"""Ready-made effects of dark ink edits: burning in and out of one colour, whips with torn edges, a dive, a sword cut,
light that sweeps over darkness, rising ink, a glint in an eye, and spikes of ink on a hit."""

import math

import cv2 as cv
import numpy as np

from .fx import affine, bend, dice, effect, fluid, luma, mix, screen, shade, small, split, tint
from .fxmore import last, strike

RED = "#ff1408"


def soft(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def merged(rgb, a):
    """rgb with the transparency of a, when a has one."""
    return rgb if a.shape[2] == 3 else np.dstack([rgb, a[:, :, 3]])


def print_in(a, color, low=60, high=150):
    """The picture as a print in one colour on black. The brightest places turn a little lighter."""
    y = cv.LUT(luma(a[:, :, :3]), np.uint8(np.clip((np.arange(256) - low) / (high - low), 0, 1) * 255))
    return tint(y, color)


def streak(a, long, angle, defocus=0.0):
    """Blur along a line of long pixels. Long lines are drawn on a smaller picture."""
    h, w = a.shape[:2]
    k = max(1, min(int(long // 36), min(h, w) // 24, 8))
    s, n = small(a, k) if k > 1 else a, int(long / k) | 1
    if n >= 3:
        line, r = np.zeros((n, n), np.float32), n // 2
        dx, dy = math.cos(math.radians(angle)) * r, -math.sin(math.radians(angle)) * r
        cv.line(line, (round(r - dx), round(r - dy)), (round(r + dx), round(r + dy)), 1.0, 1)
        s = cv.filter2D(s, -1, line / line.sum(), borderType=cv.BORDER_REFLECT_101)
    if defocus / k > 0.4:
        s = cv.GaussianBlur(s, (0, 0), defocus / k)
    return cv.resize(s, (w, h), interpolation=cv.INTER_LINEAR) if k > 1 else s


def torn(a, amount, seed):
    """Lines of the picture slip sideways, so upright edges look torn."""
    h, w = a.shape[:2]
    if amount * w < 0.5:
        return a
    n = max(2, min(h // 5, 110))  # Teeth of about a hundredth of the height, large enough to be seen
    slip = np.float32((dice(seed, n, 1) - 0.5) * 2 * amount * w)
    slip = cv.resize(slip, (1, h), interpolation=cv.INTER_LINEAR)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return bend(a, x + slip, y)


def whip(a, q, k, side):
    """k is 1 in full flight and 0 at rest."""
    if k < 0.004:
        return a
    turn = math.radians(q.angle)
    go = 0.34 * k * q.amount * side
    out = affine(a, 1 + 0.5 * k * q.amount, -7 * k * q.amount * side, go * math.cos(turn) * q.w, -go * math.sin(turn) * q.h)
    out = streak(out, 0.42 * k * q.amount * q.w, q.angle, 0.02 * k * q.amount * q.h)
    return torn(out, 0.02 * q.amount * 4 * min(k, 0.5) * (1 - min(k, 0.98)), q.seed + 5)


@effect("whip-in", "opening", "Flies in as a long blur with torn edges and settles", moves=True, takes=("angle",))
def whip_in(a, q):
    return whip(a, q, (1 - min(1.0, q.t / 0.55)) ** 3, -1)


@effect("whip-out", "opening", "Flies away as a long blur at the end of the clip", moves=True, takes=("angle",))
def whip_out(a, q):
    return whip(a, q, (1 - min(1.0, max(0.0, q.length - q.t) / 0.4)) ** 3, 1)


@effect("red-burn", "opening", "Comes out of the dark as a print in one colour, then its own colours bloom", color=RED)
def red_burn(a, q):
    u = q.t / 0.6
    if u >= 1:
        return a
    ink = streak(print_in(a, q.color), 0, 0, 0.012 * q.h * (1 - soft(u / 0.5)))
    ink = cv.convertScaleAbs(ink, alpha=soft(u / 0.25 + 0.12))
    return mix(a, mix(ink, a, soft((u - 0.45) / 0.55)), min(1.0, q.amount * 1.6))


@effect("burn-out", "opening", "Burns down to one colour and goes dark at the end of the clip", color=RED)
def burn_out(a, q):
    u = 1 - max(0.0, q.length - q.t) / 0.5
    if u <= 0:
        return a
    ink = streak(print_in(a, q.color, 60 + 60 * u, 150 + 60 * u), 0, 0, 0.03 * q.h * soft((u - 0.4) / 0.6))
    ink = cv.convertScaleAbs(ink, alpha=1 - 0.9 * soft((u - 0.55) / 0.45))
    return mix(a, mix(a, ink, soft(u / 0.35)), min(1.0, q.amount * 1.6))


@effect("dive-out", "opening", "Falls into the middle of the picture in one colour at the end of the clip", moves=True, color=RED)
def dive_out(a, q):
    u = 1 - max(0.0, q.length - q.t) / 0.4
    if u <= 0:
        return a
    out = affine(a, 1 + 9 * q.amount * u**4)
    k = min(1.0, 1.5 * q.amount) * soft((u - 0.35) / 0.4)
    if k > 0.003:
        y = cv.convertScaleAbs(luma(out[:, :, :3]), alpha=0.95, beta=18)
        flat = tint(y, q.color)
        if a.shape[2] == 4:  # Colour never exceeds the transparency
            flat = np.minimum(flat, out[:, :, 3:])
        out = mix(out, merged(flat, out), k)
    return out


@effect("slash-out", "opening", "A sword cut: one inverted ink picture, then both halves slide apart into black", color=RED, takes=("angle",))
def slash_out(a, q):
    u = 1 - max(0.0, q.length - q.t) / 0.5
    if u <= 0:
        return a
    h, w = q.h, q.w
    turn = math.radians(q.angle or 62)
    along, across = np.float32([math.cos(turn), -math.sin(turn)]), np.float32([math.sin(turn), math.cos(turn)])
    mid, size = np.float32([w / 2, h / 2]), math.hypot(w, h)
    if u < 0.34:
        out = a
        if u >= 0.18:  # Black and white change places, the chosen colour stays for the cut
            y = cv.GaussianBlur(luma(a), (0, 0), max(0.5, h / 1500))
            out = cv.merge([cv.LUT(y, np.uint8(np.clip((150 - np.arange(256.0)) * 9, 0, 255)))] * 3)
        else:
            out = a.copy()
        go = soft(u / 0.2)
        tip, tail = mid + along * size * (go - 0.5), mid - along * size * 0.5
        thick = 0.016 * h * (1.2 - u)
        blade = np.int32([tail, (tip + tail) / 2 + across * thick, tip, (tip + tail) / 2 - across * thick])
        cv.fillPoly(out, [blade], q.color, cv.LINE_AA)
        return mix(a, out, min(1.0, 2 * q.amount))
    v = (u - 0.34) / 0.66
    far, light = (0.03 + 0.4 * v**1.6) * q.amount * 1.6, 1 - 0.95 * soft((v - 0.35) / 0.65)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    side, out = (x - mid[0]) * across[0] + (y - mid[1]) * across[1], np.zeros_like(a)
    for way in (1, -1):
        d = way * (across * far * 0.55 + along * far) * h
        m = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        part = np.uint8(np.clip(way * side + 0.5, 0, 1) * 255)
        half = cv.multiply(a, cv.merge([part] * 3), scale=1 / 255)
        out = cv.add(out, cv.warpAffine(half, m, (w, h)))
    out = streak(out, 0.22 * v * q.amount * w, q.angle or 62, 0.008 * v * h)
    return mix(a, cv.convertScaleAbs(out, alpha=light), min(1.0, 2 * q.amount))


@effect("sweep-light", "light", "Everything is dark, and only where a band of light passes can it be seen", takes=("size", "angle"))
def sweep_light(a, q):
    long = max(1.2, 0.9 * q.speed)  # Never quicker than eyes should bear, whatever SPEED says
    u = (q.t / long) % 2
    u = soft(u if u < 1 else 2 - u)
    turn = math.radians(q.angle)
    dx, dy = math.cos(turn), -math.sin(turn)
    w, h = max(8, q.w // 4), max(8, q.h // 4)
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, w, dtype=np.float32), np.linspace(-0.5, 0.5, h, dtype=np.float32))
    along = (x * dx + y * dy) / (abs(dx) + abs(dy)) + 0.5
    wide = 0.34 * q.size
    near = np.clip((wide - np.abs(along - (-0.15 + 1.3 * u))) / 0.05 + 0.5, 0, 1)
    return shade(a, 1 - min(1.0, 1.9 * q.amount) * (1 - near))


@effect("ink-flood", "film", "Ink rises from below over the length of the clip. AMOUNT is how high", color="#b00008", takes=("size",))
def ink_flood(a, q):
    u = soft(q.t / max(0.3, 0.8 * q.length))
    w, h = max(8, q.w // 4), max(8, q.h // 4)
    n = fluid(q, w, h, 0.9 / q.size, 0.02 * q.t, 0.05 * q.t) + 0.5 * fluid(q, w, h, 3 / q.size, 0, 0.09 * q.t, 3)
    y = np.linspace(1, 0, h, dtype=np.float32)[:, None]
    m = np.clip((1.25 * q.amount * u + 0.09 * n * min(1.0, 5 * u) - y) / 0.06, 0, 1)
    m = cv.resize(np.uint8(255 * m), (q.w, q.h), interpolation=cv.INTER_LINEAR)
    ink = tint(cv.convertScaleAbs(luma(a), alpha=0.75, beta=26), q.color)
    m = cv.merge([m] * 3)
    return cv.add(cv.multiply(ink, m, scale=1 / 255), cv.multiply(a, cv.bitwise_not(m), scale=1 / 255))


def glint(a, q):
    """Where the small bright spot in the chosen colour is, 0..1, or nothing."""
    s = np.float32(small(a[:, :, :3], max(1, min(q.w, q.h) // 90)))
    c = np.float32(q.color)
    pure = c - c.min()
    if pure.max() < 1:
        m = s.min(-1)
    else:  # How much more light lies in this colour than in the others
        m = (s * (pure / pure.sum())).sum(-1) - (s * ((pure.max() - pure) / max(1.0, (pure.max() - pure).sum()))).sum(-1)
    m = cv.GaussianBlur(m, (0, 0), 1.2) - cv.GaussianBlur(m, (0, 0), 7)  # Large areas in this colour do not count
    _, top, _, (x, y) = cv.minMaxLoc(m)
    return ((x + 0.5) / m.shape[1], (y + 0.5) / m.shape[0]) if top > 6 else None


@effect("eye-flare", "light", "A glint with long rays on the small bright spot in this colour, or on a cut-out", color=RED, own=True, takes=("size",))
def eye_flare(a, q):
    spots = [(x / q.w, y / q.h) for x, y, *_ in q.spots or []] or [glint(a, q) or (0.5, 0.5)]
    w, h = max(8, q.w // 2), max(8, q.h // 2)
    x, y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    k, r, light = q.amount * (1 + 0.13 * math.sin(q.t * 11) + 0.07 * math.sin(q.t * 27)), 0.05 * h * q.size, np.zeros((h, w), np.float32)
    bell = lambda d, size: np.exp(-0.5 * (d / max(0.6, size)) ** 2)
    for cx, cy in spots:
        dx, dy = x - cx * w, y - cy * h
        for ax, ay, power in ((0.13 * r, 5.5 * r, 1.0), (7 * r, 0.1 * r, 0.7), (0.9 * r, 0.8 * r, 0.9), (3.6 * r, 3.2 * r, 0.3)):
            light += power * np.outer(bell(dy, ay), bell(dx, ax))
    light *= 255 * min(1.2, 1.3 * k)
    glow = tint(np.uint8(np.clip(light, 0, 255)), q.color)
    core = np.uint8(np.clip((light - 205) * 1.6, 0, 255))
    return screen(screen(a, glow), core)


@effect("jitter-hit", "beat", "A short hard jitter on every hit: the picture jumps from side to side and its edges tear like a saw", moves=True, takes=("size", "angle"))
def jitter_hit(a, q):
    since, n = last(q)
    long = 0.2 * q.size
    if since is None or since >= long:
        return a
    k, i = q.amount * (1 - soft((since / long - 0.55) / 0.45)), int(since * 30 / q.speed + 0.01)
    x, y, turn, grow = dice(q.seed + 101 * n + i, 1, 4)[0]
    way = 1 if (i + n) % 2 else -1
    out = affine(a, 1 + 0.09 * k * (0.5 + grow), way * (1 + 2.2 * turn) * k, way * (0.018 + 0.03 * x) * k * q.w, (y - 0.5) * 0.05 * k * q.h)
    out = streak(out, 0.05 * k * q.w, (q.angle or 35) * way, 0.0025 * k * q.h)
    out = torn(out, 0.02 * k, q.seed + 7 * n + i)
    return split(out, 0.007 * k * q.w * way) if a.shape[2] == 3 else out


@effect("ink-burst", "beat", "Spikes of ink and thin rays shoot out of the middle on every hit", color=RED, takes=("size",))
def ink_burst(a, q):
    since, n = last(q)
    k = q.amount * strike(q, 0.4)
    if k < 0.02:
        return a
    h, w = q.h, q.w
    mid, d = np.float32([w / 2, h / 2]), dice(q.seed + 17 * n, 90, 3)
    reach = q.size * h * (0.2 + 0.25 * soft((since + q.early) / 0.12))
    ink, rays = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for i, (p, r, s) in enumerate(d):
        turn = (i + p) / len(d) * 2 * math.pi
        go, side = np.float32([math.cos(turn), math.sin(turn)]), np.float32([-math.sin(turn), math.cos(turn)])
        inner, outer, wide = reach * (0.45 + 0.1 * s), reach * (0.65 + 0.5 * r), reach * (0.02 + 0.03 * s)
        cv.fillPoly(ink, [np.int32([mid + go * inner - side * wide, mid + go * outer, mid + go * inner + side * wide])], 255, cv.LINE_AA)
        if i % 5 == 0:
            cv.line(rays, tuple(map(int, mid + go * outer)), tuple(map(int, mid + go * (outer + (0.3 + r) * w))), int(120 + 130 * s), max(1, h // 540), cv.LINE_AA)
    inner = int(0.5 * reach)
    cv.circle(ink, (w // 2, h // 2), inner, 255, max(1, int(0.12 * reach)), cv.LINE_AA)
    m = cv.convertScaleAbs(ink, alpha=min(1.0, 2.2 * k))
    out = cv.multiply(a, cv.bitwise_not(cv.merge([m] * 3)), scale=1 / 255)
    edge = cv.subtract(cv.GaussianBlur(ink, (0, 0), max(0.6, h / 160)), ink)
    return screen(out, tint(cv.convertScaleAbs(cv.add(edge, rays), alpha=min(1.0, 1.8 * k)), q.color))
