"""Pictures whose exact cut-out is known: circles, stars, blobs, hair, and made-up faces with eyes that move and blink.

Nothing here shows a real person. Everything is worked out in a finer grid than the picture and then made smaller, so
the true share of every pixel is known to about one part in a hundred."""

import math

import cv2 as cv
import numpy as np

from footage import texture

FINE = 6  # Finer than the picture, for the edges of shapes
FACE = 4  # The same for faces


def shape(kind, w, h, seed=0, cx=None, cy=None, r=None, turn=0.0, time=0.0):
    """The share 0..1 of a shape in each pixel. amoeba and limb change their form with time, in seconds."""
    q = np.random.default_rng(seed)
    cx = w * (0.5 + q.uniform(-0.1, 0.1)) if cx is None else cx
    cy = h * (0.5 + q.uniform(-0.1, 0.1)) if cy is None else cy
    r = 0.27 * min(w, h) if r is None else r
    out = np.zeros((h * FINE, w * FINE), np.uint8)
    at = lambda p: np.int32(np.round(((np.asarray(p, float) + 0.5) * FINE - 0.5) * 16))  # noqa: E731
    fill = lambda x, y: cv.fillPoly(out, [at(np.c_[cx + x, cy + y])], 255, cv.LINE_AA, 4)  # noqa: E731
    t = np.linspace(0, 2 * np.pi, 900, endpoint=False)
    if kind == "circle":
        cv.circle(out, tuple(int(v) for v in at((cx, cy))), int(round(r * FINE * 16)), 255, -1, cv.LINE_AA, 4)
    elif kind == "ellipse":
        x, y, c, s = 1.4 * r * np.cos(t), 0.7 * r * np.sin(t), math.cos(turn + 0.5), math.sin(turn + 0.5)
        fill(c * x - s * y, s * x + c * y)
    elif kind == "star":
        a, d = np.arange(10) * np.pi / 5 + turn, r * np.tile([1.2, 0.5], 5)
        fill(d * np.sin(a), -d * np.cos(a))
    elif kind == "amoeba":  # Everything bends
        p = q.uniform(0, 6.3, 8)
        d = r * (1 + sum(0.09 * np.cos(k * t + p[k]) * math.sin(3 * time + p[k + 2]) for k in (2, 3, 5)))
        fill(d * np.cos(t), d * np.sin(t))
    elif kind == "limb":  # A body that swings an arm
        p = q.uniform(0, 6.3, 8)
        d, g = r * (0.8 + 0.08 * np.cos(2 * t + p[0]) + 0.05 * np.cos(3 * t)), -0.6 + 0.8 * math.sin(3.2 * time + p[1])
        fill(d * np.cos(t), d * np.sin(t))
        ends = [tuple(int(v) for v in at((cx + f * r * math.cos(g), cy + f * r * math.sin(g)))) for f in (0.55, 1.65)]
        cv.line(out, *ends, 255, int(0.24 * r * FINE), cv.LINE_AA, 4)
    else:  # blob or hair
        d = r * (1 + sum(q.uniform(0.03, 0.13) * np.cos(k * t + q.uniform(0, 6.3)) for k in (2, 3, 5, 7)))
        fill(d * np.cos(t + turn), d * np.sin(t + turn))
        for _ in range(260 if kind == "hair" else 0):
            g, long, bent, m = q.uniform(0, 2 * np.pi), r * q.uniform(0.15, 0.5), q.normal(0, 0.5), np.linspace(0, 1, 14)
            far, way = 0.92 * r + 1.1 * long * m, g + 0.6 * bent * m**2 + turn
            cv.polylines(out, [at(np.c_[cx + far * np.cos(way), cy + far * np.sin(way)])], False, 255, max(1, int(FINE * q.uniform(0.5, 1.3))), cv.LINE_AA, 4)
    return cv.resize(out, (w, h), interpolation=cv.INTER_AREA).astype(np.float32) / 255


def skin(contrast, w, h, seed=0):
    """What a thing itself looks like: one colour with a soft pattern."""
    q = np.random.default_rng(seed + 77)
    pattern = cv.resize(texture(seed + 40, 500, 320, 5), (w, h), interpolation=cv.INTER_CUBIC).astype(np.float32) - 125
    return np.clip(q.uniform(20, 235, 3) + pattern * contrast, 0, 255).astype(np.float32)


def compose(share, fore, back, blur=0.6, noise=2.0, seed=0):
    """(picture, true share) of a thing in front of a background, a little soft and noisy like a real picture."""
    x = fore * share[..., None] + back.astype(np.float32) * (1 - share[..., None])
    x, real = cv.GaussianBlur(x, (0, 0), blur), cv.GaussianBlur(share, (0, 0), blur)
    return np.uint8(np.clip(x + np.random.default_rng(seed).normal(0, noise, x.shape) + 0.5, 0, 255)), real


def unsharp(kind, w, h, seed=0, blur=0.0, move=0):
    """(picture, true share) of a thing that is out of focus, or that moves sideways while the picture is taken, in front
    of a sharp wall."""
    share, fore = shape(kind, w, h, seed), skin(0.35, w, h, seed)
    back = cv.resize(texture(seed + 60, 900, 560, 24), (w, h)).astype(np.float32)
    soft = (lambda v: cv.blur(v, (move, 1))) if move else (lambda v: cv.GaussianBlur(v, (0, 0), blur))
    real = soft(share)
    x = soft(fore * share[..., None]) + back * (1 - real[..., None])
    x, real = cv.GaussianBlur(x, (0, 0), 0.6), cv.GaussianBlur(real, (0, 0), 0.6)
    return np.uint8(np.clip(x + np.random.default_rng(seed).normal(0, 2, x.shape) + 0.5, 0, 255)), real


def score(got, real):
    """How far both edges are apart on average, in pixels, and how much both masks have in common."""
    long = float(np.hypot(cv.Sobel(real, cv.CV_32F, 1, 0) / 8, cv.Sobel(real, cv.CV_32F, 0, 1) / 8).sum())
    off = np.abs(got.astype(np.float32) - real).sum()
    return dict(edge=float(off) / max(1e-6, long), iou=float(np.minimum(got, real).sum() / max(1e-6, np.maximum(got, real).sum())))


TONES = [(244, 208, 180), (224, 172, 138), (198, 140, 104), (150, 98, 68), (98, 62, 44), (232, 190, 160)]
IRISES = [(70, 45, 28), (95, 130, 165), (85, 115, 70), (52, 34, 24), (120, 95, 50), (110, 140, 150)]


class Face:
    """A drawn face that moves, looks around and blinks. eye is the width of one eye in pixels."""

    def __init__(self, seed=0, w=640, h=360, eye=60.0, tone=None):
        q = np.random.default_rng(seed)
        self.w, self.h, self.eye, self.seed = w, h, eye, seed
        self.tone = np.float32(TONES[seed % 6 if tone is None else tone]) + q.normal(0, 5, 3)
        self.iris = np.float32(IRISES[int(q.integers(6))])
        self.high, self.low = q.uniform(0.30, 0.40), q.uniform(0.15, 0.22)
        self.lean, self.sag = q.uniform(-0.18, 0.18), q.uniform(-0.15, 0.15)
        self.r, self.pupil = q.uniform(0.205, 0.235), q.uniform(0.36, 0.5)
        self.light, self.phase, self.tilt = q.uniform(-1, 1), q.uniform(0, 6.3, 8), q.uniform(-10, 10)
        self.back = cv.GaussianBlur(cv.resize(texture(seed + 9, 900, 560, 6), (w, h)), (0, 0), 3)
        self.pores = cv.GaussianBlur(q.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)
        self.hair = np.float32(q.uniform(15, 90, 3))
        self.lashes = [(q.uniform(-0.95, 0.95), q.uniform(0.07, 0.16), q.normal(0, 0.35)) for _ in range(46)]
        self.streaks = q.uniform(0.6, 1.35, 90).astype(np.float32)

    def pose(self, t):
        """Middle between the eyes, size, turn, where they look, and how far they are open."""
        p, e = self.phase, self.eye
        x = self.w * 0.5 + e * (0.9 * math.sin(0.9 * t + p[0]) + 0.12 * math.sin(5.1 * t + p[1]))
        y = self.h * 0.45 + e * (0.35 * math.sin(1.3 * t + p[2]) + 0.06 * math.sin(6.3 * t + p[3]))
        glance = np.random.default_rng(int(t * 1.6) + 31 * self.seed)
        look = glance.uniform(-0.2, 0.2), glance.uniform(-0.05, 0.06)
        since = (t + p[6]) % 2.3  # It blinks every 2.3 seconds
        shut = max(0.0, 1 - abs(since - 0.12) / 0.11)
        return x, y, 1 + 0.06 * math.sin(0.7 * t + p[4]), math.radians(self.tilt + 6 * math.sin(0.8 * t + p[5])), look, max(0.03, 1 - 0.97 * shut)

    def lids(self, u, open_):
        low = self.low * (1 - u * u) * (1 + self.sag * u)
        up = -self.high * (1 - u * u) * (1 + self.lean * u)
        return low + (up - low) * open_, low

    def draw(self, t, noise=2.2, blur=0.75):
        """(RGB picture, {opening, white, iris, pupil: true share}, [facts of each eye]). The true white is what is
        visible of it behind the lashes."""
        x0, y0, s, turn, look, open_ = self.pose(t)
        w, h, e = self.w, self.h, self.eye * s
        c, z = math.cos(turn), math.sin(turn)
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = (X - x0) / e, (Y - y0) / e
        fx, fy = c * dx + z * dy, c * dy - z * dx  # In eye widths, straightened
        bump = lambda v, a, b=2: np.exp(-(np.abs(v / a) ** b))  # noqa: E731
        face = (fx / 1.75) ** 2 + ((fy - 0.55) / 2.35) ** 2
        shade = 1 - 0.22 * np.clip(face, 0, 1.4) + 0.07 * self.light * fx - 0.13 * sum(bump(fx - m, 0.75) * bump(fy + 0.05, 0.5) for m in (-1, 1))
        shade += 0.07 * bump(fx, 0.16) * (fy > -0.2) * (fy < 1.25) - 0.28 * sum(bump(fx - m, 0.1) * bump(fy - 1.3, 0.06) for m in (-0.16, 0.16))
        mix = lambda a, b, k: a * (1 - k[..., None]) + b * k[..., None]  # noqa: E731
        flesh = mix(self.tone * shade[..., None] + 3.2 * self.pores[..., None], np.float32([170, 80, 78]), 0.55 * bump(fx, 0.62, 4) * bump(fy - 1.9, 0.13))
        for k in (-1, 1):
            flesh = mix(flesh, self.hair, 0.8 * bump(fx - 1.02 * k, 0.62, 6) * bump(fy + 0.52 + 0.10 * (1 - ((fx - k) / 0.62) ** 2), 0.075))
        im = mix(self.back.astype(np.float32), flesh, np.clip((1 - face) * 14, 0, 1))
        top = np.clip((0.15 * np.sin(fx * 9) - fy - 1.25) * 9, 0, 1) * np.clip((1.25 - (fx / 1.95) ** 2 - ((fy - 0.35) / 2.5) ** 2) * 9, 0, 1)
        im = mix(im, self.hair + 22 * np.sin(fx * 70)[..., None], top)
        real, facts = {k: np.zeros((h, w), np.float32) for k in ("opening", "white", "iris", "pupil")}, []
        for side in (-1, 1):
            facts.append(self.one(im, real, x0 + side * e * c, y0 + side * e * z, e * 0.5, turn, look, open_, e))
        im = cv.GaussianBlur(im, (0, 0), blur)
        im = np.uint8(np.clip(im + np.random.default_rng(int(t * 1000) + self.seed).normal(0, noise, im.shape) + 0.5, 0, 255))
        return im, {k: cv.GaussianBlur(v, (0, 0), blur) for k, v in real.items()}, [f for f in facts if f]

    def one(self, im, real, ex, ey, a, turn, look, open_, e):
        """One eye, in a finer grid, into the picture and into the true masks."""
        r, (h, w) = int(e * 0.85) + 4, im.shape[:2]
        left, top, n = int(ex) - r, int(ey) - r, 2 * r
        if left < 0 or top < 0 or left + n >= w or top + n >= h:
            return None
        c, z = math.cos(turn), math.sin(turn)
        q = (np.arange(n * FACE) + 0.5) / FACE - 0.5
        U, V = np.meshgrid(q + left - ex, q + top - ey)
        u, v = np.float32((c * U + z * V) / a), np.float32((c * V - z * U) / a)
        up, low = self.lids(u, open_)
        hole = (np.abs(u) < 1) & (v > up) & (v < low)
        ix, iy, ir = look[0] * 1.6, look[1] - 0.06, 2 * self.r
        d, way = np.hypot(u - ix, v - iy), np.arctan2(v - iy, u - ix)
        bump = lambda x, k: np.exp(-((x / k) ** 2))  # noqa: E731
        part = cv.resize(im[top : top + n, left : left + n], (n * FACE, n * FACE), interpolation=cv.INTER_LINEAR)
        part *= (1 - 0.22 * bump(v - up + 0.17, 0.035) * (np.abs(u) < 1.02))[..., None]
        white = np.float32([232, 226, 220]) * (0.62 + 0.38 * np.clip(self.tone.mean() / 200, 0.55, 1.05)) * (1 - 0.22 * np.abs(u) ** 3 - 0.30 * np.exp(-(v - up) / 0.16))[..., None]
        white[..., 0] += 9 * u**2
        streak = np.interp((way + np.pi) / (2 * np.pi) * 89, np.arange(90), self.streaks)
        iris = self.iris * np.float32(streak * (1 - 0.55 * np.clip((d / ir - 0.8) / 0.2, 0, 1)) * (1 - 0.25 * np.exp(-(v - up) / 0.2)))[..., None]
        iris = np.where((d < ir * self.pupil)[..., None], np.float32([9, 8, 8]), iris)
        shine = bump(u - ix + 0.12, 0.06) * bump(v - iy + 0.14, 0.06)
        inner = np.where((d < ir)[..., None], iris, white) * (1 - shine[..., None]) + 255 * shine[..., None]
        part = np.where(hole[..., None], inner, part)
        line = bump(v - up + 0.015, 0.045) * (np.abs(u) < 1.03)
        part = np.float32(part * (1 - 0.85 * line)[..., None] * (1 - 0.25 * bump(v - low, 0.03) * (np.abs(u) < 1))[..., None]).copy()
        cover = np.zeros(part.shape[:2], np.uint8)
        for g, long, bent in self.lashes:
            y = float(self.lids(np.float64(g), open_)[0])
            ends = [(g, y), (g * 1.12 + bent * 0.06, y - long * (1.2 - 0.3 * abs(g)) * (0.4 + 0.6 * open_))]
            (xa, ya), (xb, yb) = ((int((((c * i - z * j) * a + ex - left + 0.5) * FACE - 0.5) * 16), int((((z * i + c * j) * a + ey - top + 0.5) * FACE - 0.5) * 16)) for i, j in ends)
            for sheet, ink in ((part, (22, 17, 16)), (cover, 255)):
                cv.line(sheet, (xa, ya), (xb, yb), ink, max(1, int(FACE * e / 95)), cv.LINE_AA, 4)
        im[top : top + n, left : left + n] = cv.resize(part, (n, n), interpolation=cv.INTER_AREA)
        see = (1 - 0.85 * line) * (1 - cover / 255.0)
        for name, mask in dict(opening=hole, white=(hole & (d >= ir)) * see, iris=hole & (d < ir), pupil=hole & (d < ir * self.pupil)).items():
            real[name][top : top + n, left : left + n] += cv.resize(np.float32(mask), (n, n), interpolation=cv.INTER_AREA)
        return dict(x=ex, y=ey, half=a, open=open_)
