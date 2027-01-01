"""Pull-based CPU compositor.

Layers travel as cropped tiles. Only the pixels a tile covers are converted to
float and blended. Pictures that cannot have changed are reused.
"""

import av, json, math, threading, numpy as np, cv2 as cv
from collections import OrderedDict
from functools import lru_cache
from PIL import ImageColor
from . import cuts, fx, transitions_new
from . import steady as hold
from .hdr import rgba
from .type import Drawn, Tile, typography_tile, text_clock
from .nodes import gpu_over, perspective, combine, graphic, masks, interpolate_onnx
from .model import ROUNDING, animated, ends, source, ease, safe, shows
from .registry import Context, get as node_for
from .visual import (
    EFFECTS,
    POINTWISE,
    TIMED_EFFECTS,
    blend,
    grade,
    graded,
    matte,
    picture,
    rgb,
    sat,
    soft,
    to_bytes,
)

ANIMS = "fade pop zoom zoom-out slide push whip spin glitch burn flash wipe luma leak black white shake swing pendulum distort bounce flip".split()
# Smooth transitions: both shots move together, slow at the ends and fastest at the cut, with the blur of their speed.
SMOOTH = "zoom-blur whip-left whip-right whip-up whip-down spin-blur blur flash-zoom impact rgb-split stretch dive".split()
ANIMS += SMOOTH + list(transitions_new.NAMES)


def flow(a, b, u):
    x, y = [cv.cvtColor(i, cv.COLOR_RGBA2GRAY) for i in (a, b)]
    if np.mean(cv.absdiff(x, y)) > 75:
        return a if u < 0.5 else b
    grid = np.indices(x.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)

    def warp(im, p, q, t):
        d = cv.calcOpticalFlowFarneback(p, q, None, 0.5, 4, 19, 4, 5, 1.2, 0)
        return cv.remap(
            im,
            grid - np.float32(t) * d,
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    return cv.addWeighted(warp(a, x, y, u), 1 - u, warp(b, y, x, 1 - u), u, 0)


class Reader:
    """Forward decoder. Pixels convert to RGBA only when a frame is used."""

    def __init__(self, path, threads=0):
        """threads limits the decoder. Each thread holds several whole pictures."""
        self.threads = threads
        self._begin(path)
        self.a = self.b = None
        self.opaque = False

    def _begin(self, path):
        self.file = av.open(str(path), options={"protocol_whitelist": "file,pipe"})
        self.stream = self.file.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        if self.threads:
            self.stream.codec_context.thread_count = self.threads
        self.start = self.stream.start_time or 0

    def _open(self, t):
        s = self.stream
        try:
            self.file.seek(self.start + int(t / s.time_base), stream=s, backward=True)
        except av.FFmpegError:  # A single JPEG has no other place to go to
            path = self.file.name
            self.file.close()
            self._begin(path)

    def _load(self):
        s = self.stream
        self.it = (
            [((f.pts or 0) - self.start) * float(s.time_base), f, None]
            for f in self.file.decode(s)
        )
        self.a = next(self.it, None)
        if self.a is None:
            raise ValueError("No decodable picture in " + self.file.name[-60:])
        self.b = next(self.it, None)

    def seek(self, t):
        """Make the picture shown at t current and return its timestamp."""
        if self.a is None or t < self.a[0] - ROUNDING or (self.b and t > self.b[0] + 2):
            if self.a is not None or t > 2:
                self._open(t)
            self._load()
            if self.a[0] > t + ROUNDING and self.a[0] > 0 and t > 0:
                self._open(0)  # Inaccurate container index
                self._load()
        while self.b and self.b[0] <= t + ROUNDING:  # Matroska and WebM write 67 ms for the picture at 66.7
            self.a = self.b
            self.b = next(self.it, None)
        return self.a[0]

    def _pixels(self, entry):
        if entry[2] is None:
            frame, entry[1] = entry[1], None
            fmt = frame.format
            self.opaque = not (
                fmt.name.startswith("pal") or any(c.is_alpha for c in fmt.components)
            )
            entry[2] = rgba(frame)
        return entry[2]

    def read(self, t, optical=False, model=None):
        self.seek(t)
        a = self._pixels(self.a)
        if optical and self.b and t > self.a[0] + 1e-8:
            u = (t - self.a[0]) / (self.b[0] - self.a[0])
            b = self._pixels(self.b)
            return interpolate_onnx(model, a, b, u) if model else flow(a, b, u)
        return a


# Edge treatments that need neighbouring canvas pixels.
WHOLE = {"whip", "glitch", "distort", "wipe", *SMOOTH, *transitions_new.NAMES}


def edges(c, t):
    a, z = ends(c)
    return [c[k][0] for k, q in (("intro", t - a), ("outro", z - t)) if k in c and q < c[k][1]]


def _go(u):
    """Where the move is, 0..1: still at both ends, fastest in the middle (quartic ease in and out)."""
    if u <= 0 or u >= 1:
        return min(1.0, max(0.0, u))
    return 8 * u**4 if u < 0.5 else 1 - (2 - 2 * u) ** 4 / 2


def _speed(u):
    """How fast the move is at u, 1 in the middle."""
    e = 0.004
    return (_go(min(1, u + e)) - _go(max(0, u - e))) / (2 * e) / 4


def _between(a, b, x):
    x = min(1.0, max(0.0, (x - a) / (b - a)))
    return x * x * (3 - 2 * x)


def _radial(img, k, n=7):
    """Zoom blur of strength k, drawn on a smaller picture."""
    if k < 0.004:
        return img
    h, w = img.shape[:2]
    s = cv.resize(img, (max(2, w // 2), max(2, h // 2)), interpolation=cv.INTER_AREA)
    sh, sw = s.shape[:2]
    acc = s.astype(np.float32)
    for i in range(1, n):
        m = cv.getRotationMatrix2D((sw / 2, sh / 2), 0, 1 + k * i / (n - 1))
        acc += cv.warpAffine(s, m, (sw, sh), borderMode=cv.BORDER_REFLECT)
    return cv.resize(np.uint8(acc / n + 0.5), (w, h), interpolation=cv.INTER_LINEAR)


def _turnblur(img, deg, n=6):
    if abs(deg) < 0.3:
        return img
    h, w = img.shape[:2]
    s = cv.resize(img, (max(2, w // 2), max(2, h // 2)), interpolation=cv.INTER_AREA)
    sh, sw = s.shape[:2]
    acc = np.zeros(s.shape, np.float32)
    for i in range(n):
        acc += cv.warpAffine(s, cv.getRotationMatrix2D((sw / 2, sh / 2), deg * (i / (n - 1) - 0.5), 1), (sw, sh), borderMode=cv.BORDER_REFLECT)
    return cv.resize(np.uint8(acc / n + 0.5), (w, h), interpolation=cv.INTER_LINEAR)


def _line(img, long, horizontal=True):
    """Motion blur along x or y of long pixels, on a quarter picture when it is long."""
    if long < 1.5:
        return img
    h, w = img.shape[:2]
    k = 4 if long > 24 else 1
    s = cv.resize(img, (max(2, w // k), max(2, h // k)), interpolation=cv.INTER_AREA) if k > 1 else img
    n = max(1, int(long / k))
    s = cv.blur(s, (n, 1) if horizontal else (1, n), borderType=cv.BORDER_REFLECT)
    return cv.resize(s, (w, h), interpolation=cv.INTER_LINEAR) if k > 1 else s


def _warp(layer, scale=1.0, turn=0.0, dx=0.0, dy=0.0, sx=1.0):
    """Move the picture inside its own frame. Edges mirror, so no gap or corner ever shows."""
    h, w = layer.shape[:2]
    m = cv.getRotationMatrix2D((w / 2, h / 2), turn, scale)
    m[0, :] *= sx
    m[0, 2] += (1 - sx) * w / 2 * 0 + dx
    m[1, 2] += dy
    if sx != 1:
        m[0, 2] = w / 2 - sx * (m[0, 0] / sx * w / 2 + m[0, 1] * h / 2) + dx
    return cv.warpAffine(layer, m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)


def _dive(layer, m, k, incoming):
    """Into the eyes: the outgoing shot rushes into a point a little above the middle, blurring and burning out to white;
    the incoming shot opens out of the white and settles."""
    lh, lw = layer.shape[:2]
    px, py = lw * 0.5, lh * 0.40
    z = 1 + 8.5 * m**2.2 if not incoming else 1 + 0.22 * m**1.5
    layer = cv.warpAffine(layer, np.float32([[z, 0, px * (1 - z)], [0, z, py * (1 - z)]]), (lw, lh), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    layer = _radial(layer, (0.30 if not incoming else 0.12) * k).copy()
    white = 0.95 * m**2.4 if not incoming else 0.9 * m**1.8
    layer[:, :, :3] = cv.addWeighted(layer[:, :, :3], 1 - white, np.full_like(layer[:, :, :3], 255), white, 0)
    return layer


def smooth(layer, c, name, u, incoming, w, h):
    """One side of a smooth transition. u runs 0..1 across the whole overlap on both shots."""
    m = 2 * _go(min(u, 0.5)) if not incoming else 2 * (1 - _go(max(u, 0.5)))  # 0 at rest, 1 at the cut
    k = _speed(u)
    lw, lh = layer.shape[1], layer.shape[0]
    if incoming:
        c["opacity"] = c.get("opacity", 1) * _between(0.4, 0.6, u)  # They change places where both are blurred most
    way = -1 if not incoming else 1
    if name == "zoom-blur":
        layer = _radial(_warp(layer, 1 + 0.9 * m), 0.35 * k)
    elif name.startswith("whip"):
        side = {"whip-left": (-1, 0), "whip-right": (1, 0), "whip-up": (0, -1), "whip-down": (0, 1)}[name]
        g = _go(u)
        shift = g if not incoming else g - 1  # Both travel together, so the move never stops at the cut
        layer = _warp(layer, 1.0, 0, side[0] * shift * lw, side[1] * shift * lh)
        layer = _line(layer, 0.3 * k * (lw if side[0] else lh), horizontal=bool(side[0]))
    elif name == "spin-blur":
        layer = _turnblur(_warp(layer, 1 + 0.25 * m, -way * 70 * m), 26 * k)
    elif name == "blur":
        layer = _warp(layer, 1 + 0.06 * m)
        if m > 0.01:
            layer = cv.GaussianBlur(layer, (0, 0), 0.025 * m * max(lw, lh))
    elif name == "flash-zoom":
        layer = _radial(_warp(layer, 1 + 0.22 * m), 0.12 * k).copy()
        layer[:, :, :3] = cv.addWeighted(layer[:, :, :3], 1 - 0.9 * m**2, np.full_like(layer[:, :, :3], 255), 0.9 * m**2, 0)
    elif name == "impact":
        r = np.random.default_rng(int(u * 40))
        jolt = m if incoming else 0.0  # The next shot lands with a shake that calms down
        layer = _warp(layer, 1 + 0.32 * m + 0.04 * jolt, (r.random() - 0.5) * 4 * jolt, (r.random() - 0.5) * 0.06 * jolt * lw, (r.random() - 0.5) * 0.05 * jolt * lh)
        layer = _radial(layer, 0.22 * k).copy()
        layer[:, :, :3] = cv.addWeighted(layer[:, :, :3], 1 - 0.6 * m**3, np.full_like(layer[:, :, :3], 255), 0.6 * m**3, 0)
    elif name == "rgb-split":
        layer = _warp(layer, 1 + 0.14 * m).copy()
        d = int(0.035 * m * lw)
        if d:
            layer[:, :, 0] = np.roll(layer[:, :, 0], d, axis=1)
            layer[:, :, 2] = np.roll(layer[:, :, 2], -d, axis=1)
        layer = _line(layer, 0.08 * k * lw)
    elif name == "dive":
        layer = _dive(layer, m, k, incoming)
    elif name == "stretch":
        layer = _line(_warp(layer, 1 + 0.05 * m, sx=1 + 1.3 * m), 0.18 * k * lw)
    return layer


def transition(layer, c, t, w, h):
    a, z = ends(c)
    for key, q in [("intro", t - a), ("outro", z - t)]:
        if key not in c:
            continue
        name, d, curve = c[key]
        if q >= d:
            continue
        if name in SMOOTH:
            layer = smooth(layer, c, name, q / d if key == "intro" else 1 - q / d, key == "intro", w, h)
            continue
        if name in transitions_new.NAMES:
            layer = transitions_new.apply(layer, c, name, q / d if key == "intro" else 1 - q / d, key == "intro", w, h, q=q, d=d)
            continue
        f = ease(q / d, curve)
        v = 1 - f
        if name in (
            "fade",
            "pop",
            "zoom",
            "zoom-out",
            "spin",
            "bounce",
            "shake",
            "swing",
            "pendulum",
            "flip",
            "distort",
        ):
            c["opacity"] = c.get("opacity", 1) * f
        if name in ("pop", "zoom", "zoom-out", "bounce"):
            c["scale"] = (
                c.get("scale", 1)
                * (
                    {
                        "pop": 0.6 + 0.4 * ease(q / d, "spring"),
                        "bounce": 0.5 + 0.5 * ease(q / d, "bounce"),
                        "zoom": 0.4 + 0.6 * f,
                        "zoom-out": 1 + v,
                    }[name]
                )
            )
        if name in ("slide", "push", "whip"):
            c["x"] = c.get("x", 0.5) + v * (-1 if key == "intro" else 1)
        if name == "whip":
            layer = cv.blur(layer, (max(1, int(70 * v)), 1))
        if name == "spin":
            c["rotation"] = 360 * v
        if name in ("pendulum", "swing"):
            c["rotation"] = v * 40 * math.sin(10 * f)
        if name == "flip":
            c["sx"] = math.cos(v * math.pi * 0.5)
        if name == "shake":
            c["shake"] = 30 * v
        if name in ("glitch", "distort"):
            layer = layer.copy()
            layer[::3] = np.roll(layer[::3], int(v * w * 0.2), axis=1)
            c["aberration"] = v * 12
        if name == "wipe":
            layer = layer.copy()
            layer[:, int(f * w) :, 3] = 0
        if name == "luma":
            layer = layer.copy()
            layer[cv.cvtColor(layer, cv.COLOR_RGBA2GRAY) < 255 * v, 3] = 0
        if name in ("black", "white", "flash", "burn", "leak"):
            color = {
                "black": [0] * 3,
                "burn": [255, 83, 0],
                "leak": [255, 180, 125],
            }.get(name, [255] * 3)
            layer = layer.copy()
            layer[:, :, :3] = (
                sat(layer[:, :, :3] / 255 * f + np.array(color) / 255 * v) * 255
            )
    return layer


def to_float(a):
    return cv.multiply(a, (1 / 255,) * 4, dtype=cv.CV_32F)


def wrap(a):
    """Crop a full-canvas layer to its visible pixels."""
    alpha = cv.extractChannel(a, 3)
    if cv.minMaxLoc(alpha)[0] == 255:
        return Tile(a, opaque=True)
    x, y, w, h = cv.boundingRect(alpha)
    return Tile(a[y : y + h, x : x + w], x, y) if w else None


@lru_cache(64)
def shape_tile(state, w, h):
    c = json.loads(state)
    a = np.empty((h, w, 4), np.uint8)
    a[:, :, :3] = rgb(c.get("color") or "#ffffff")
    a[:, :, 3] = matte(c, w, h)
    tile = wrap(a)
    if tile and not tile.opaque:
        tile.img = tile.img.copy()  # Release the full canvas
        tile.fill = rgb(c.get("color") or "#ffffff")
    return tile


SHAPE_KEYS = """mask mx my mw mh radius points angle expand feather invert progress
color""".split()


@lru_cache(16)
def mask_alpha(state, w, h):
    alpha = masks(json.loads(state), w, h)
    alpha.setflags(write=False)
    return alpha


def keyed(layer, c):
    """Make a colour transparent, in place."""
    col = np.float32(rgb(c["chroma"])) / 255
    dist = np.linalg.norm(layer[:, :, :3] - col, axis=2)
    layer[:, :, 3] *= sat((dist - c.get("similarity", 0.24)) / max(0.001, c.get("smooth", 0.15)))
    k = col.argmax()
    layer[:, :, k] *= 1 - c.get("spill", 0) * (1 - layer[:, :, 3])


def placement(c, w, h):
    """Affine map from layer pixels to canvas pixels."""
    center = (w * c.get("ax", 0.5), h * c.get("ay", 0.5))
    mat = cv.getRotationMatrix2D((0, 0), c.get("rotation", 0), c.get("scale", 1))
    mat[:, :2] *= [
        c.get("sx", 1) * (-1 if c.get("fliph") else 1),
        c.get("sy", 1) * (-1 if c.get("flipv") else 1),
    ]
    mat[:, 2] = [w * c.get("x", 0.5), h * c.get("y", 0.5)] - mat[:, :2] @ center
    return mat


def played(c, t):
    """The moment of a drawing that is shown at t. A time curve bends it like footage."""
    if c["kind"] in ("clip", "compound", "adjust", "shape", "waveform") or not ("remap" in c or c.get("reverse")):
        return t
    return float(source({"in": 0.0, **c, "length": c["span"]}, t, 0.0))


ROWS = 32  # Strips this high stay in the processor cache, which is several times faster
SHARE = np.arange(256, dtype=np.float32) / 255


def lay(canvas, layer, x, y, opacity=1.0, flat=False):
    """Put an 8-bit RGBA layer over an opaque canvas. flat says colour is multiplied already."""
    under = canvas.bytes()
    drawn = isinstance(layer, Drawn)
    h, w = layer.size if drawn else layer.shape[:2]
    if drawn and canvas.black and opacity == 1:
        # Rows go from the effect into the finished picture without a detour.
        out = np.empty_like(under)
        out[:y], out[y + h :] = under[:y], under[y + h :]
        out[y : y + h, :x], out[y : y + h, x + w :] = under[y : y + h, :x], under[y : y + h, x + w :]
        for top in range(0, h, layer.step):
            n = min(layer.step, h - top)
            out[y + top : y + top + n, x : x + w] = layer.rows(top, n, True)
        return Canvas(out, opaque=True, own=True)
    out = under if canvas.own else under.copy()
    step = layer.step if drawn else ROWS
    solid, weight = np.full((step, w), 255, np.uint8), SHARE * np.float32(opacity)
    for top in range(0, h, step):
        part = layer.rows(top, min(step, h - top), False) if drawn else layer[top : top + step]
        alpha = cv.extractChannel(part, 3)
        low, high = cv.minMaxLoc(alpha)[:2]
        if high == 0:
            continue
        view = out[y + top : y + top + len(part), x : x + w]
        if low == 255 and opacity == 1:
            view[:] = part
        elif flat:
            if opacity != 1:
                part = cv.convertScaleAbs(part, alpha=opacity)
                alpha = cv.extractChannel(part, 3)
            rest = cv.multiply(view, cv.merge([cv.bitwise_not(alpha)] * 4), scale=1 / 255)
            view[:] = cv.add(part, rest)
        else:
            k = cv.LUT(alpha, weight)
            mixed = cv.blendLinear(part, view, k, cv.subtract(1.0, k))
            cv.insertChannel(solid[: len(part)], mixed, 3)
            view[:] = mixed
    return Canvas(out, opaque=True, own=True)


def multiplied(a):
    """A straight 8-bit layer with its colour multiplied by alpha."""
    out = np.empty_like(a)
    for top in range(0, len(a), ROWS):
        part = a[top : top + ROWS]
        alpha = cv.extractChannel(part, 3)
        cover = cv.merge([alpha, alpha, alpha, np.full_like(alpha, 255)])
        out[top : top + ROWS] = cv.multiply(part, cover, scale=1 / 255)
    return out


class Canvas:
    """Accumulated picture. Stays 8-bit until an operation needs precision."""

    def __init__(self, u8=None, f32=None, opaque=False, own=False, exact=None, black=False):
        self.u8, self.f32, self.opaque = u8, f32, opaque
        self.black = black  # Still the plain black background
        self.own = own  # Nothing else uses these 8-bit pixels, so they may be edited
        self.exact = exact  # Read-only float original of a shared background

    def float(self):
        if self.f32 is None:
            self.f32 = to_float(self.u8) if self.exact is None else self.exact.copy()
            self.u8, self.exact, self.black = None, None, False
        return self.f32

    def bytes(self):
        """Opaque picture in 8 bits. Edit it only when own is set."""
        if self.u8 is None:
            self.u8, self.f32, self.own = to_bytes(self.f32), None, True
        return self.u8

    def copy(self):
        """Shares the 8-bit pixels, so neither canvas may edit them from now on."""
        self.own = False
        f32 = None if self.f32 is None else self.f32.copy()
        return Canvas(self.u8, f32, self.opaque, exact=self.exact, black=self.black)

    def picture(self):
        if self.f32 is None:
            return self.u8
        return to_bytes(self.f32)


def edged(layer, c):
    """A cut-out with what lies behind it: a shadow, light, and edges like those of a sticker.

    Takes and returns a straight float picture."""
    h, w = layer.shape[:2]
    mask = cv.convertScaleAbs(layer[:, :, 3], alpha=255)
    out = None

    def under(cover, color):
        nonlocal out
        r, g, b, a = (v / 255 for v in ImageColor.getcolor(color, "RGBA"))
        k = cover.astype(np.float32) * (a / 255)
        part = cv.merge([k * r, k * g, k * b, k])
        out = part if out is None else part + out * (1 - k[:, :, None])

    for soft_ in ([c["shadow"]] if c.get("shadow") else []) + list(c.get("glows", ())):
        x, y, r, color = soft_.split(",")
        moved = cv.warpAffine(mask, np.float32([[1, 0, float(x)], [0, 1, float(y)]]), (w, h))
        k = max(1, int(float(r) // 6))
        small = cv.resize(moved, (max(1, w // k), max(1, h // k)), interpolation=cv.INTER_AREA) if k > 1 else moved
        small = cv.GaussianBlur(small, (0, 0), max(0.4, float(r) / k))
        under(cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR) if k > 1 else small, color)
    for color, width in sorted(c.get("strokes", ()), key=lambda s: -s[1]):
        n = max(1, round(width))
        hard = cv.convertScaleAbs(cv.subtract(mask, 60), alpha=1.6)
        under(cv.GaussianBlur(cv.dilate(hard, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))), (0, 0), 0.8), color)
    if out is None:
        return layer
    a = layer[:, :, 3:]
    top = np.concatenate([layer[:, :, :3] * a, a], axis=2)
    out = top + out * (1 - a)
    out[:, :, :3] /= np.maximum(out[:, :, 3:], 1e-6)
    return np.clip(out, 0, 1)


class Trail:
    """Earlier pictures of clips whose effects look back in time.

    Several workers draw every second or third picture of an export. They share one trail, so what
    one of them has drawn already need not be drawn again."""

    def __init__(self, room=280_000_000):
        self.rows, self.guard, self.room, self.used = OrderedDict(), threading.Lock(), room, 0

    def put(self, key, image):
        with self.guard:
            old = self.rows.pop(key, None)
            self.rows[key] = image
            self.used += image.nbytes - (old.nbytes if old is not None else 0)
            while self.used > self.room and len(self.rows) > 1:
                self.used -= self.rows.popitem(last=False)[1].nbytes

    def get(self, key):
        with self.guard:
            return self.rows.get(key)


def asset_of(c, t):
    """The file that a clip shows at a moment. A clip with several cameras changes between files."""
    asset = c["asset"]
    for switch, name in c.get("angles", []):
        if t >= switch:
            asset = name
    return asset


def fitted(c, W, H, w, h):
    """Scale and place of a picture of W x H on a canvas of w x h."""
    f = (max if c.get("cover") else min)(w / W, h / H)
    dx, dy = c.get("framecenter", [0.0, 0.0])
    return f, (w - W * f) / 2 + dx * w, (h - H * f) / 2 + dy * h


def framing(c, W, H, w, h, second=None):
    """The way from the pixels of a file to the canvas, with crop and fit, and held still at that second of the file."""
    left, top, right, bottom = 0, 0, W, H
    if "crop" in c:
        l, t, r, b = c["crop"]
        left, top, right, bottom = int(l * W), int(t * H), int(r * W), int(b * H)
    f, x, y = fitted(c, max(1, right - left), max(1, bottom - top), w, h)
    m = np.array([[f, 0, x - f * left], [0, f, y - f * top]])
    return m @ hold.matrix(c["steady"], second, W, H) if "steady" in c and second is not None else m


class Memory:
    """What effects may ask about their clip: how it looked a moment ago, and where its subject is."""

    def __init__(self, renderer, name, c, t, time, w, h):
        self.r, self.name, self.c, self.t, self.time, self.w, self.h = renderer, name, c, t, time, w, h
        self.fps = renderer.p["fps"]

    def key(self, i, n):
        return self.name, i, n, self.w, self.h

    def keep(self, i, img):
        """The picture before effect number i, for whoever looks back at it."""
        self.r.trail.put(self.key(i, round(self.time * self.fps)), img)

    def before(self, i, img, dt):
        item = self.r.p["clips"][self.name]
        first = max(0, math.ceil(item["at"] * self.fps - 1e-3))
        n = max(first, round((self.time - dt) * self.fps))
        if n >= round(self.time * self.fps):
            return img
        found = self.r.trail.get(self.key(i, n))
        if found is None:
            found = self.r.earlier(self.name, i, n / self.fps, self.w, self.h)
            self.r.trail.put(self.key(i, n), found)
        return found

    def subject(self, rgb):
        from perception.subject import outline

        if not self.c.get("hold"):
            return outline(rgb, self.r.root)
        # A quick preview looks for the subject only a few times a second
        key = self.name, "subject", int(self.t / self.c["hold"] + 1e-6), self.w, self.h
        found = self.r.trail.get(key)
        if found is None or found.shape[:2] != rgb.shape[:2]:
            found = outline(rgb, self.r.root)
            self.r.trail.put(key, found)
        return found

    def cut(self, name):
        return self.r.cut_mask(self.c, self.t, self.w, self.h, name)


class Renderer:
    """Evaluate one immutable project. Returned frames are read-only."""

    def __init__(self, p, root, decode=0):
        self.p = p
        self.root = root
        self.decode = decode  # Threads of each video decoder, 0 for as many as it likes
        self.readers, self.borrowed = {}, False
        self.children = {}
        self.shared = {}
        self.order = [
            (name, c)
            for track, tr in p["tracks"].items()
            if not tr.get("hide") and tr["type"] != "audio"
            for name, c in p["clips"].items()
            if c["track"] == track
        ]
        self.trail = Trail()
        self.cuts = {}  # Cut-outs of photos, which stay the same while they move
        self.mattes = {}  # Open files with exact cut-outs
        self.last = (None, None)
        self.kept = {}  # Last picture of clips drawn by a node, with its identity
        self.base = None
        self.held = 0

    def borrow(self, readers):
        """Use files that somebody else has opened and will close. Two drawings of the same moment
        then read a film once, and not twice from its last key picture on."""
        self.readers, self.borrowed = readers, True
        return self

    def close(self):
        for r in self.readers.values() if not self.borrowed else ():
            r.file.close()
        for r in self.children.values():
            r.close()
        for r in self.mattes.values():
            r.close()
        self.mattes = {}

    def cut_mask(self, c, t, w, h, name):
        """(8-bit mask, places) of an exact cut-out on the canvas, as the footage lies there before the clip is moved.
        None when the clip shows another file, or a moment that was never looked at."""
        about = self.p.get("cuts", {}).get(name)
        if about is None:
            raise ValueError(f"There is no cut-out called '{name}'. CUTOUT show lists them")
        if c["kind"] != "clip":
            return None
        asset, info = c["asset"], self.p["assets"][c["asset"]]
        for switch, other in c.get("angles", []):
            asset = other if t >= switch else asset
        if asset != about["asset"]:
            return None
        path = safe(self.root, about["file"])
        if path not in self.mattes:
            if not path.is_file():
                raise ValueError(f"The file of the cut-out '{name}' is gone. CUTOUT again {name} measures it once more")
            self.mattes[path] = cuts.Cut(path)
        cut = self.mattes[path]
        reader, ts, model = self._locate(c, t)
        if ts < 0:
            return None
        i, known = cut.at(reader.seek(ts))
        if not known:
            return None
        W, H = info["width"], info["height"]
        m = framing(c, W, H, w, h, ts)
        k = np.array([[W / cut.width, 0, 0.5 * W / cut.width - 0.5], [0, H / cut.height, 0.5 * H / cut.height - 0.5], [0, 0, 1]])
        m = m @ k  # From the pixels in which it was measured to those of the canvas
        scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
        grow, soft_ = about.get("grow", 0) * scale * cut.width / 1920, about.get("soft", 0) * scale * cut.width / 1920
        mask = cut.draw(i, about["layers"], m, w, h, grow, soft_)
        if (c.get("flow") or model) and reader.b and i + 1 < len(cut.times) and ts > reader.a[0] + 1e-8:  # A picture in between
            u = (ts - reader.a[0]) / max(1e-6, reader.b[0] - reader.a[0])
            mask = cv.addWeighted(mask, 1 - u, cut.draw(i + 1, about["layers"], m, w, h, grow, soft_), u, 0)
        spots = [(*(m[:, :2] @ [x, y] + m[:, 2]), size * scale, *more) for x, y, size, *more in cut.places(i)]
        return mask, spots or fx.places(mask)

    def earlier(self, name, i, time, w, h):
        """A clip at another moment with its first i effects. A renderer of its own reads the footage,
        so that nobody has to go back and forth in a file."""
        c = self.p["clips"][name]
        if c["kind"] == "adjust":  # What lies below a layer over everything
            keep = {}
            for k, v in self.order:
                if k == name:
                    break
                keep[k] = v
            # Drawn exactly as in the film itself. Otherwise a trail would depend on which worker was faster
            t = time - c["at"] + c["offset"]
            now = animated(c, t)
            canvas = self.child(("below", name), {**self.p, "clips": keep}).canvas(time)
            image = self.coloured(canvas, now, t).picture()
        else:
            part = self.child(("earlier", name), self.p)
            t = time - c["at"] + c["offset"]
            now = animated(c, t)
            tile = part.dressed(dict(now), t, time, w, h)
            image = tile.straight().full(w, h) if tile else np.zeros((h, w, 4), np.uint8)
        rows = [r for r in c["fx"][:i] if not fx.ALL[r["name"]].past]  # A trail of a trail would never end
        return fx.apply(image, {**now, "fx": rows}, time - c["at"] + c["offset"], Memory(self, name, now, 0, time, w, h)) if rows else image

    def child(self, key, project):
        if key not in self.children:
            self.children[key] = Renderer(project, self.root, self.decode)
        return self.children[key]

    def context(self, c, t, time, w, h):
        return Context(self.root, self.p, c, t, time, w, h, self.shared)

    def _join(self, c, t):
        seq = c["sequence"]
        first, second, kind, curve = c["join"]
        start = seq["clips"][second]["at"]
        stop = seq["clips"][first]["dur"]
        clock = source(c, t)

        def branch(k):
            part = {**seq, "clips": {k: seq["clips"][k]}}
            return self.child((id(seq), k), part).frame(clock)

        if clock <= start:
            return branch(first)
        if clock >= stop:
            return branch(second)
        u = ease((clock - start) / (stop - start), curve)
        return combine(branch(first), branch(second), u, kind)

    def _locate(self, c, t):
        """Resolve a footage clip to a reader, source time and interpolation model."""
        asset = c["asset"]
        delay = 0
        for switch, name in c.get("angles", []):
            if t >= switch:
                asset = name
                delay = c.get("angle_offsets", {}).get(str(switch), 0)
        info = self.p["assets"][asset]
        path = safe(self.root, info["path"])
        if path not in self.readers:
            self.readers[path] = Reader(path, self.decode)
        ts = source(c, t, 2 * ROUNDING if c.get("reverse") else None)  # Backwards it begins with the last picture that is used
        model = None
        if c.get("rife", "off") != "off":
            from perception.subject import model_path

            model = safe(self.root / "models", c["rife"])
            if not model.is_file() and c["rife"] == "rife49.onnx":
                model = model_path("rife49.onnx", self.root)
            if not model or not model.is_file():
                raise ValueError("Missing RIFE weights in models/")
        return self.readers[path], ts + delay - info.get("video_start", 0), model

    def _footage(self, c, t, w, h):
        reader, ts, model = self._locate(c, t)
        if ts < 0:
            return None
        a = reader.read(ts, c.get("flow", False) or model is not None, model)
        opaque = reader.opaque
        if "steady" in c and asset_of(c, t) == c["asset"]:
            return self.steadied(c, a, ts, w, h, opaque)
        if "crop" in c:
            l, top, r, b = c["crop"]
            H, W = a.shape[:2]
            a = a[int(top * H) : int(b * H), int(l * W) : int(r * W)]
            if not a.size:
                return None
        H, W = a.shape[:2]
        f, x, y = fitted(c, W, H, w, h)
        if (H, W) == (h, w) and not (x or y):
            return Tile(a, opaque=opaque)
        if opaque and max(x, y) <= 1e-6 and x + W * f >= w - 1e-6 and y + H * f >= h - 1e-6:
            # It covers everything. The last row and column would be a little see-through, which shows as a
            # faint line, and every picture would take the slow way for see-through pictures
            return Tile(cv.warpAffine(a, np.float32([[f, 0, x], [0, f, y]]), (w, h), borderMode=cv.BORDER_REPLICATE), opaque=True)
        a = cv.warpAffine(a, np.float32([[f, 0, x], [0, f, y]]), (w, h))
        x0, y0 = max(0, math.floor(x) - 1), max(0, math.floor(y) - 1)
        x1 = min(w, math.ceil(x + W * f) + 1)
        y1 = min(h, math.ceil(y + H * f) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        if opaque and x <= 0 and y <= 0 and x + (W - 1) * f >= w - 1:
            if y + (H - 1) * f >= h - 1:
                return Tile(a, opaque=True)
        return Tile(a[y0:y1, x0:x1], x0, y0)

    def steadied(self, c, a, second, w, h, opaque):
        """Footage that is held still. Moving, cropping and fitting happen in one step, so it is only blurred once."""
        H, W = a.shape[:2]
        m = framing(c, W, H, w, h, second)
        scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
        if scale < 0.6:  # warpAffine takes single pixels, so a large picture is made smaller before
            n = max(2, round(0.8 / scale))
            a = cv.resize(a, (max(1, W // n), max(1, H // n)), interpolation=cv.INTER_AREA)
            k = np.array([[W / a.shape[1], 0, 0.5 * W / a.shape[1] - 0.5], [0, H / a.shape[0], 0.5 * H / a.shape[0] - 0.5], [0, 0, 1]])
            m = m @ k
        out = cv.warpAffine(a, m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        l, top, r, b = c.get("crop", (0, 0, 1, 1))
        f, x, y = fitted(c, max(1, int(r * W) - int(l * W)), max(1, int(b * H) - int(top * H)), w, h)
        x1, y1 = x + f * max(1, int(r * W) - int(l * W)), y + f * max(1, int(b * H) - int(top * H))
        if opaque and max(x, y) <= 1e-6 and x1 >= w - 1e-6 and y1 >= h - 1e-6:
            return Tile(out, opaque=True)
        x, y, x1, y1 = max(0, round(x)), max(0, round(y)), min(w, round(x1)), min(h, round(y1))
        return Tile(out[y:y1, x:x1], x, y) if x1 > x and y1 > y else None

    def tile(self, c, t, time, w, h):
        """Uncomposited pixels for one clip, or None when nothing is visible."""
        kind = c["kind"]
        if kind == "clip":
            return self._footage(c, t, w, h)
        t = played(c, t)
        if kind == "text":
            return typography_tile(self.root, c, t, w, h)
        if kind == "shape":
            state = json.dumps({k: c[k] for k in SHAPE_KEYS if k in c})
            c.pop("mask", None)
            return shape_tile(state, w, h)
        if kind in ("waveform", "lottie"):
            return wrap(graphic(self, c, t, w, h))
        if kind == "compound":
            if "join" in c:
                return wrap(self._join(c, t))
            seq = c["sequence"]
            return wrap(self.child(id(seq), seq).frame(source(c, t)))
        node = node_for(kind)
        if node is None:
            raise ValueError(f"Unknown clip kind '{kind}'. Load its plugin first")
        ctx = self.context(c, t, time, w, h)
        moving = [c.get(k) for k in c.get("keys", {})]
        name, key = json.dumps([kind, c.get("scene"), c.get("params"), moving]), None
        if node.key and (key := node.key(ctx)) is not None:
            kept = self.kept.get(name)
            if kept and kept[0] == key:  # Holds still above something that moves
                return kept[1]
        tile = self.made(node, ctx, kind, w, h)
        if key is not None:
            self.kept[name] = key, tile
            while len(self.kept) > 4:
                del self.kept[next(iter(self.kept))]
        return tile

    def made(self, node, ctx, kind, w, h):
        a = node.render(ctx)
        if a is None or isinstance(a, Tile):
            return a
        if a.shape != (h, w, 4) or a.dtype != np.uint8:
            raise ValueError(f"Node '{kind}' must return uint8 RGBA {w}x{h}")
        return wrap(a)

    def layer(self, c, t, w, h):
        """Full-canvas copy of one clip before transforms."""
        tile = self.tile(dict(c), t, c.get("at", 0) + t - c.get("offset", 0), w, h)
        return tile.straight().full(w, h) if tile else np.zeros((h, w, 4), np.uint8)

    def identity(self, item, t, time, w, h):
        """Hashable description of a clip's pixels, or None if they always change."""
        if edges(item, t) or any(item.get(k) for k in TIMED_EFFECTS):
            return None
        if item.get("fx") and not fx.constant(item["fx"]):
            return None
        keyed = any(m.get("keys") for m in item.get("masks", []))
        c = animated(item, t) if item["keys"] or keyed else item
        if any(k in item["keys"] for k in TIMED_EFFECTS):
            return None
        state = json.dumps(
            [[c[k] for k in item["keys"] if k in c], c["masks"] if keyed else 0]
        )
        kind = item["kind"]
        if kind == "clip":
            reader, ts, model = self._locate(c, t)
            if ts < 0:
                return state, "blank"
            if (c.get("flow") or model) and not self.p["assets"][c["asset"]]["still"]:
                return None
            return state, id(reader), reader.seek(ts)
        if kind == "text":
            return state, text_clock(c, played(c, t))
        if kind in ("shape", "adjust"):
            return state, 0
        if kind == "compound" and "join" not in item:
            seq = item["sequence"]
            part = self.child(id(seq), seq).signature(source(c, t))
            return None if part is None else (state, part)
        node = node_for(kind)
        if node and node.key:
            key = node.key(self.context(c, played(c, t), time, w, h))
            return None if key is None else (state, key)
        return None

    def active(self, time):
        merged = set()
        for name, item in self.order:
            if not shows(item, time):
                continue
            if item["kind"] in ("clip", "waveform"):
                ref = self.p["assets"].get(item.get("asset"), {})
                if "asset" in item and not ref["width"]:
                    continue
            node = node_for(item["kind"])
            if node and node.merged:
                if item["kind"] in merged:
                    continue
                merged.add(item["kind"])
            yield name, item, max(0.0, time - item["at"]) + item["offset"]

    def signature(self, time):
        w, h = self.p["width"], self.p["height"]
        if self.p.get("backdrop", [""])[0] == "blur":
            return None
        rows = []
        for name, item, t in self.active(time):
            part = self.identity(item, t, time, w, h)
            if part is None:
                return None
            rows.append((name, part))
        return tuple(rows)

    def _background(self, time, w, h):
        p = self.p
        mode, *values = p.get("backdrop", ["solid"])
        if mode == "blur":
            base = next(
                (
                    v
                    for v in p["clips"].values()
                    if v["kind"] == "clip"
                    and shows(v, time)
                    and p["assets"][v["asset"]]["width"]
                    and not p["tracks"][v["track"]].get("hide")
                    and p["tracks"][v["track"]]["type"] != "audio"
                ),
                None,
            )
            if base:
                a = self.layer(
                    {**base, "cover": True}, max(0.0, time - base["at"]) + base["offset"], w, h
                )
                filled = lambda x: cv.minMaxLoc(cv.extractChannel(x, 3))[0] == 255  # noqa: E731
                solid = filled(a)
                a = soft(a, int(values[0]) if values else 16)
                if solid and not filled(a):  # Rounding leaves 254 here and there
                    a = np.dstack([a[:, :, :3], np.full((h, w), 255, np.uint8)])
                # Otherwise every clip over it takes the slow way for see-through pictures
                return Canvas(a, opaque=solid)
        if "background" not in self.shared:
            color = ImageColor.getcolor(p["background"], "RGBA")
            if mode == "gradient":
                f = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
                a = np.ones((h, w, 4), np.float32)
                a[:, :, :3] = ((1 - f) * rgb(values[0]) + f * rgb(values[1])) / 255
                canvas = Canvas(to_bytes(a), opaque=True, exact=a)
            elif mode == "image":
                still = dict(kind="clip", asset=values[0], cover=True, span=1, length=1)
                a = self.layer({**still, "in": 0}, 0, w, h)
                canvas = Canvas(a, opaque=bool(a[:, :, 3].min() == 255))
            else:
                a = np.empty((h, w, 4), np.uint8)
                a[:] = color
                canvas = Canvas(a, opaque=color[3] == 255, black=color == (0, 0, 0, 255))
            self.shared["background"] = canvas
        return self.shared["background"].copy()

    def canvas(self, time):
        """Everything at an instant, not yet rounded, for a layer that works on what lies below it."""
        w, h = self.p["width"], self.p["height"]
        out = self._background(time, w, h)
        for name, item, t in self.active(time):
            out = self._paint(out, animated(item, t), t, time, w, h, name)
        return out

    def coloured(self, canvas, c, t):
        """The colours of a layer over everything below it."""
        k = max(0.0, min(1.0, c.get("opacity", 1)))
        if graded(c):
            x = canvas.float()
            a = x[:, :, :3].copy()
            b = grade(a, c, t, self.root)
            x[:, :, :3] = b if k == 1 else a + (b - a) * np.float32(k)
        return canvas

    def dressed(self, c, t, time, w, h):
        """The picture of a clip with its entrance or exit, before its effects. Moving ones change c."""
        tile = self.tile(c, t, time, w, h)
        if tile is None:
            return None
        names = edges(c, t)
        if tile.flat and (names or c.get("fx")):
            tile = tile.straight()
        if names:
            if WHOLE.intersection(names):
                tile = Tile(tile.full(w, h))
            image = transition(tile.img, c, t, w, h)
            tile = Tile(
                image, tile.x, tile.y, tile.opaque and not ({"wipe", "luma"} | transitions_new.ALPHA) & set(names)
            )
        return tile

    def frame(self, time):
        """Composite the sequence at an instant. Do not modify the result."""
        w, h = self.p["width"], self.p["height"]
        rows = list(self.active(time))
        moving = self.p.get("backdrop", [""])[0] == "blur" or self.p.get("gpu")
        keys = []
        if not moving:
            for name, item, t in rows:
                part = self.identity(item, t, time, w, h)
                if part is None:
                    break
                keys.append((name, part))
            if len(keys) == len(rows) and self.last[1] is not None:
                if keys == self.last[0]:
                    self.held += 1
                    return self.last[1]
        # Reuse the longest run of unchanged layers under the first moving one.
        start = 0
        if self.base and keys[: len(self.base[0])] == self.base[0]:
            start, canvas = len(self.base[0]), self.base[1].copy()
        else:
            canvas = self._background(time, w, h)
        common = 0
        for a, b in zip(keys, self.last[0] or []):
            if a != b:
                break
            common += 1
        for i, (name, item, t) in enumerate(rows):
            if i < start:
                continue
            canvas = self._paint(canvas, animated(item, t), t, time, w, h, name)
            if i + 1 == common < len(rows):
                self.base = keys[:common], canvas.copy()
        out = canvas.picture()
        self.last = keys, out if len(keys) == len(rows) and not moving else None
        return out

    def _paint(self, canvas, c, t, time, w, h, name=None):
        memory = Memory(self, name, c, t, time, w, h) if c.get("fx") and name is not None else None
        if c["kind"] == "adjust":
            k = max(0.0, min(1.0, c.get("opacity", 1)))
            canvas = self.coloured(canvas, c, t)
            if c.get("fx") and k > 0:
                a = canvas.picture()
                b = fx.apply(a, c, t, memory)
                b = b if k == 1 else cv.addWeighted(a, 1 - k, b, k, 0)
                return Canvas(b, opaque=canvas.opaque)
            return canvas
        tile = self.dressed(c, t, time, w, h)
        if tile is None:
            return canvas
        opacity = max(0.0, min(1.0, c.get("opacity", 1)))
        if opacity <= 0:
            return canvas
        if c.get("fx"):
            solid = tile.opaque and tile.size == (h, w)
            tile = Tile(fx.apply(tile.full(w, h), c, t, memory), opaque=solid)
        mode = c.get("blend", "normal")
        mat = placement(c, w, h)
        still = np.allclose(mat, [[1, 0, 0], [0, 1, 0]], atol=1e-9)
        masked = "mask" in c or bool(c.get("masks"))
        tilt = c.get("tiltx") or c.get("tilty")
        gpu = self.p.get("gpu") and mode == "normal"
        change = graded(c)
        spatial = masked or tilt or gpu or c.get("cutout")
        spatial = spatial or any(c.get(k) for k in EFFECTS)
        plain = not (spatial or change or "chroma" in c)
        quick = canvas.opaque and mode == "normal" and not gpu
        if tile.flat and not (quick and plain):
            tile = tile.straight()
        solid = tile.opaque and plain and mode == "normal"
        if solid and still and opacity == 1 and tile.size == (h, w):
            return Canvas(tile.img, opaque=True)
        if spatial and (tile.x or tile.y or tile.size != (h, w)):
            tile = Tile(tile.full(w, h))
        full = tile.size == (h, w)
        bare = not (masked or tilt or gpu or c.get("cutout") or "chroma" in c)
        if tile.opaque and full and bare and still and opacity == 1:
            if mode == "normal":
                return Canvas(picture(tile.img, c, t, self.root), opaque=True, own=True)
        if quick and plain:
            if still and isinstance(tile, Drawn):  # Always lies inside the canvas
                return lay(canvas, tile, tile.x, tile.y, opacity, True)
            if still:
                x, y = tile.x, tile.y
                H, W = tile.size
                x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + W), min(h, y + H)
                if x0 >= x1 or y0 >= y1:
                    return canvas
                part = tile.img[y0 - y : y1 - y, x0 - x : x1 - x]
                return lay(canvas, part, x0, y0, opacity, tile.flat)
            layer = tile.img if tile.opaque or tile.flat else multiplied(tile.img)
        else:
            layer = None if c.get("cutout") else to_float(tile.img)
        if layer is None:
            layer = self.cut_out(c, t, tile, masked, change)
            if tilt:
                layer = perspective(layer, c)
        elif masked:
            state = {k: c[k] for k in [*SHAPE_KEYS, "masks"] if k in c}
            layer[:, :, 3] *= mask_alpha(json.dumps(state), w, h)
        if not c.get("cutout"):
            if "chroma" in c:
                keyed(layer, c)
            if change:
                layer[:, :, :3] = grade(layer[:, :, :3].copy(), c, t, self.root)
            if layer.dtype != np.uint8 and not (tile.opaque and plain):
                layer[:, :, :3] *= layer[:, :, 3:]
            if tilt:
                layer = perspective(layer, c)
        if gpu:
            a = gpu_over(canvas.float(), layer, mat, opacity)
            return Canvas(f32=a, opaque=canvas.opaque)
        x, y = tile.x, tile.y
        if not still:
            if abs(np.linalg.det(mat[:, :2])) < 1e-9:
                return canvas
            H, W = layer.shape[:2]
            corners = (
                mat[:, :2]
                @ np.array([[x - 1, x + W, x + W, x - 1], [y - 1, y - 1, y + H, y + H]])
                + mat[:, 2:]
            )
            x0, y0 = np.maximum(0, np.floor(corners.min(axis=1)).astype(int) - 1)
            x1, y1 = np.minimum([w, h], np.ceil(corners.max(axis=1)).astype(int) + 2)
            if x0 >= x1 or y0 >= y1:
                return canvas
            mat[:, 2] += mat[:, :2] @ [x, y] - [x0, y0]
            layer = cv.warpAffine(layer, mat, (int(x1 - x0), int(y1 - y0)))
            x, y = int(x0), int(y0)
        else:
            H, W = layer.shape[:2]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + W), min(h, y + H)
            if x0 >= x1 or y0 >= y1:
                return canvas
            layer = layer[y0 - y : y1 - y, x0 - x : x1 - x]
            x, y = x0, y0
        if quick:
            if layer.dtype != np.uint8:
                layer = to_bytes(layer)
            return lay(canvas, layer, x, y, opacity, flat=True)
        if opacity != 1 and mode == "normal":
            layer = cv.multiply(layer, (opacity,) * 4)
        H, W = layer.shape[:2]
        under = canvas.float()[y : y + H, x : x + W]
        alpha_b = layer[:, :, 3:]
        b = layer[:, :, :3] / np.maximum(alpha_b, 1e-7)
        ba = sat(alpha_b if mode == "normal" else alpha_b * np.float32(opacity))
        a, aa = under[:, :, :3], under[:, :, 3:]
        alpha = aa + ba - aa * ba
        color = (
            a * aa * (1 - ba)
            + b * ba * (1 - aa)
            + blend(np.ascontiguousarray(a), b, mode) * aa * ba
        )
        under[:, :, :3] = sat(color / np.maximum(alpha, 1e-7))
        under[:, :, 3:] = alpha
        return canvas

    def cut_out(self, c, t, tile, masked, change):
        """The subject of a picture with its colour multiplied by alpha. A photo is cut out once."""
        from perception.subject import outline

        w, h = self.p["width"], self.p["height"]
        key = None
        if c["kind"] == "clip" and self.p["assets"][c["asset"]]["still"] and not any(c.get(k) for k in TIMED_EFFECTS) and not c.get("fx") and not edges(c, t):
            names = [*POINTWISE, *EFFECTS, *SHAPE_KEYS, "asset", "crop", "cover", "masks", "chroma", "similarity", "smooth", "spill", "strokes", "shadow", "glows", "framecenter", "cutout"]
            key = json.dumps([{k: c[k] for k in names if k in c}, self.p.get("cuts", {}).get(c["cutout"]) if isinstance(c["cutout"], str) else 0], default=str)
            if key in self.cuts:
                return self.cuts[key]
        layer = to_float(tile.img)
        if masked:
            layer[:, :, 3] *= mask_alpha(json.dumps({k: c[k] for k in [*SHAPE_KEYS, "masks"] if k in c}), w, h)
        if "chroma" in c:
            keyed(layer, c)
        if isinstance(c["cutout"], str):  # An exact one that was measured before
            found = self.cut_mask(c, t, w, h, c["cutout"])
            mask = found[0] if found else np.zeros((h, w), np.uint8)
            if found:  # The colours of the thing alone, so that no old background sticks to its edge
                clean = cuts.unmixed if c.get("rough") else cuts.apart  # A quick preview only calculates the edge itself
                layer[:, :, :3] = clean(cv.cvtColor(tile.img, cv.COLOR_RGBA2RGB), mask).astype(np.float32) / 255
            layer[:, :, 3] *= mask.astype(np.float32) / 255
        else:
            layer[:, :, 3] *= outline(cv.cvtColor(tile.img, cv.COLOR_RGBA2RGB), self.root).astype(np.float32) / 255
        if change:
            layer[:, :, :3] = grade(layer[:, :, :3].copy(), c, t, self.root)
        if c.get("strokes") or c.get("shadow") or c.get("glows"):
            layer = edged(layer, c)
        layer[:, :, :3] *= layer[:, :, 3:]
        if key is not None:
            self.cuts[key] = layer
            while len(self.cuts) > 3:
                del self.cuts[next(iter(self.cuts))]
        return layer

    def sample(self, t, fps):
        n = self.p.get("samples", 1)
        if n == 1:
            return self.frame(t)
        parts = [
            self.frame(t + i * self.p["shutter"] / (360 * n * fps)) for i in range(n)
        ]
        if all(part is parts[0] for part in parts):
            return parts[0]
        total = np.zeros(parts[0].shape, np.float32)
        for part in parts:
            cv.accumulate(part, total)
        return cv.convertScaleAbs(total, alpha=1 / n)
