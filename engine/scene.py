"""Structured motion graphics stored as project data. Format: docs/SCENES.md.

Shapes use exact-area coverage. The result has a transparent background unless the scene sets one, so scenes composite like clips.
"""

import json, math, re, threading
from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import ImageColor
from . import figure, raster, rig
from .model import ease, safe
from .motion import KINDS, check, value
from .type import Tile, text_clock, typography_tile
from .visual import strip, to_bytes

LIMITS = dict(layers=600, particles=6000, samples=16, depth=24, points=20000, copies=400, nested=4)
TYPES = "group rect ellipse polygon path formula text image particles trail figure rig scene".split()
COMMON = """id type parent x y z rotation scale sx sy skew opacity fill stroke width trim glow blur
blend in out follow look_at children cap matte mask repeat enter leave attach""".split()
FIELDS = dict(
    group=[],
    rect=["w", "h", "radius"],
    ellipse=["rx", "ry"],
    polygon=["points", "closed", "sides", "radius", "inner"],
    path=["d", "closed", "keys"],
    formula=["tex", "size", "font", "align", "write", "parts", "made", "box"],
    text="text size font style unit stagger cps tracking leading wrap align origin axes shadow strokes gradient glowtext box padding highlight words spans cycle span letters count".split(),
    image=["asset", "w", "h"],
    particles="rate life speed angle spread gravity drag size color shape seed burst area start stop count wind".split(),
    trail=["of", "length", "samples", "joint"],
    figure="height motion poses gait impacts facing colors balance lift follow".split(),
    rig="bones poses motion ik lag".split(),
    scene="scene start speed loop".split(),
)
TOP = "size duration background vars camera layers events shutter samples loop hits".split()
SHAPES = ("rect", "ellipse", "polygon", "path")
# Where a layer comes from, or goes to, while it enters or leaves.
HOW = dict(
    fade={},
    rise=dict(y=90),
    drop=dict(y=-90),
    left=dict(x=-180),
    right=dict(x=180),
    zoom=dict(scale=0.35),
    grow=dict(scale=0.0),
    shrink=dict(scale=1.7),
    spin=dict(rotation=140, scale=0.5),
    swing=dict(rotation=35),
)
MULTIPLY = {"normal": 0, "add": 1, "screen": 2}


def color(c):
    v = ImageColor.getcolor(c, "RGBA")
    return np.float32(v) / 255


# ---------------------------------------------------------------- paths


@lru_cache(512)
def flatten(d, steps=20):
    """SVG path data to polylines."""
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.svgLib.path import parse_path

    pen = RecordingPen()
    try:
        parse_path(d, pen)
    except Exception as exc:
        raise ValueError(f"Invalid SVG path: {exc}") from None
    out, now = [], []
    u = np.linspace(0, 1, steps + 1)[1:, None]
    for op, args in pen.value:
        pts = [np.array(p, float) for p in args if p is not None]
        if op == "moveTo":
            now = [pts[0]]
            out.append([now, False])
        elif op == "lineTo":
            now.append(pts[0])
        elif op == "curveTo":
            a, (b, c, e) = now[-1], pts
            now.extend(
                (1 - u) ** 3 * a
                + 3 * u * (1 - u) ** 2 * b
                + 3 * u * u * (1 - u) * c
                + u**3 * e
            )
        elif op == "qCurveTo":
            for k, b in enumerate(pts[:-1]):
                e = pts[-1] if k == len(pts) - 2 else (b + pts[k + 1]) / 2
                a = now[-1]
                now.extend((1 - u) ** 2 * a + 2 * u * (1 - u) * b + u * u * e)
        elif op == "closePath":
            out[-1][1] = True
    lines = [(np.array(p), closed) for p, closed in out if len(p) > 1]
    if sum(len(p) for p, _ in lines) > LIMITS["points"]:
        raise ValueError("Path has too many points")
    return lines


def resample(p, n, closed=False):
    if closed:
        p = np.vstack([p, p[:1]])
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.linspace(0, arc[-1], n, endpoint=not closed)
    return np.column_stack([np.interp(s, arc, p[:, k]) for k in (0, 1)])


def trimmed(p, a, b, closed):
    """Part of a line between two fractions of its length."""
    if closed:
        p = np.vstack([p, p[:1]])
    if a <= 0 and b >= 1:
        return p
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    lo, hi = arc[-1] * max(0, a), arc[-1] * min(1, b)
    if hi <= lo:
        return None
    keep = (arc > lo) & (arc < hi)
    ends = [[np.interp(v, arc, p[:, k]) for k in (0, 1)] for v in (lo, hi)]
    return np.vstack([ends[0], p[keep], ends[1]])


def share(v):
    """Where the drawn part of a line begins and ends, 0..1 of its length. One number means from the beginning."""
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return v
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        return 0.0, v
    raise ValueError("trim is a share of the line such as 0.4, or [from, to] such as [0, 0.4]")


def path_at(lines, u):
    p = lines[0][0]
    if lines[0][1]:
        p = np.vstack([p, p[:1]])
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = min(1, max(0, u)) * arc[-1]
    k = min(len(p) - 1, max(1, int(np.searchsorted(arc, s))))
    dx, dy = p[k] - p[k - 1]
    return (
        np.interp(s, arc, p[:, 0]),
        np.interp(s, arc, p[:, 1]),
        math.degrees(math.atan2(-dy, dx)),
    )


def morph(rows, t):
    """Blend between SVG shapes after equal-length resampling."""

    if t <= rows[0][0]:
        return flatten(rows[0][1])
    for (s, a, *_), (e, b, *rest) in zip(rows, rows[1:]):
        if t <= e:
            u = ease((t - s) / (e - s), rest[0] if rest else "ease-in-out")
            if u in (0, 1):
                return flatten(b if u else a)
            A, B = flatten(a), flatten(b)
            if len(A) != len(B):
                raise ValueError("Morph shapes need the same number of contours")
            out = []
            for (p, ca), (q, _) in zip(A, B):
                p, q = resample(p, 160, ca), resample(q, 160, ca)
                if ca:  # Align start points to avoid twisting
                    shift = [
                        np.sum((np.roll(q, -k, 0) - p) ** 2) for k in range(0, 160, 4)
                    ]
                    q = np.roll(q, -4 * int(np.argmin(shift)), 0)
                out.append((p + (q - p) * u, ca))
            return out
    return flatten(rows[-1][1])


# ---------------------------------------------------------------- scene


class Scene:
    def __init__(self, doc):
        self.doc = doc
        self.size = doc.get("size", [1920, 1080])
        self.vars = {k: v for k, v in doc.get("vars", {}).items()}
        self.layers, self.order = {}, []

        def visit(rows, parent, depth):
            if depth > LIMITS["depth"]:
                raise ValueError("Scene groups are nested too deeply")
            for i, row in enumerate(rows):
                name = row.get("id") or f"{parent or 'layer'}_{i}"
                if name in self.layers:
                    raise ValueError(f"Duplicate layer id '{name}'")
                row = {**row, "id": name}
                if parent and "parent" not in row:
                    row["parent"] = parent
                self.layers[name] = row
                self.order.append(name)
                visit(row.get("children", []), name, depth + 1)

        visit(doc.get("layers", []), None, 0)
        if len(self.order) > LIMITS["layers"]:
            raise ValueError(f"A scene can hold {LIMITS['layers']} layers")
        self.motion = {}
        # A layer that only cuts out another one is not shown itself.
        self.hidden = {r["matte"]["layer"] for r in self.layers.values() if isinstance(r.get("matte"), dict) and "layer" in r["matte"]}

    def family(self, name):
        """A layer and everything inside it, in painting order."""
        inside = {name}
        out = []
        for k in self.order:
            if k == name or self.layers[k].get("parent") in inside:
                inside.add(k)
                out.append(k)
        return out

    def passing(self, row, t):
        """What an entrance or exit does at a time: offsets, factors and opacity."""
        out = dict(x=0.0, y=0.0, scale=1.0, rotation=0.0, opacity=1.0)
        for key in ("enter", "leave"):
            spec = row.get(key)
            if not spec:
                continue
            long = max(1e-3, spec.get("time", 0.5))
            if key == "enter":
                u = (t - spec.get("at", row.get("in", 0))) / long
                away = 1 - rig.feel(u, spec.get("feel", "ease-out"))
                seen = min(1.0, max(0.0, u * 2.5))
            else:
                u = (t - spec.get("at", row.get("out", self.doc.get("duration") or 1e9) - long)) / long
                away = rig.feel(u, spec.get("feel", "ease-in"))
                seen = 1 - min(1.0, max(0.0, u * 1.4 - 0.4))
            far = {**HOW[spec.get("how", "fade")], **{k: spec[k] for k in ("x", "y", "scale", "rotation") if k in spec}}
            if away:
                out["x"] += far.get("x", 0) * away
                out["y"] += far.get("y", 0) * away
                out["rotation"] += far.get("rotation", 0) * away
                out["scale"] *= max(0.0, 1 + (far.get("scale", 1) - 1) * away)
            out["opacity"] *= seen
        return out

    def names(self, t):
        length = self.doc.get("duration") or 1
        return {**{k: value(v, t, {}) for k, v in self.vars.items()}, "u": t / length}

    def get(self, row, key, t, names, default=0.0):
        return value(row[key], t, names) if key in row else default

    def camera(self, t, names):
        c = self.doc.get("camera", {})
        W, H = self.size
        out = [
            self.get(c, k, t, names, d)
            for k, d in (
                ("x", W / 2),
                ("y", H / 2),
                ("zoom", 1),
                ("rotation", 0),
                ("z", 0),
            )
        ]
        for hit in c.get("impacts", []):
            q = t - hit["t"]
            if 0 <= q < 1.5:
                from .expr import noise

                power = hit.get("power", 1) * math.exp(-7 * q)
                out[0] += 26 * power * noise(q * 22, hit["t"])
                out[1] += 20 * power * noise(q * 25, hit["t"] + 9)
                out[2] *= 1 + 0.03 * power
        return out

    def local(self, row, t, names):
        x, y = self.get(row, "x", t, names), self.get(row, "y", t, names)
        turn = self.get(row, "rotation", t, names)
        if "follow" in row:
            f = row["follow"]
            px, py, angle = path_at(
                flatten(f["d"]), value(f.get("progress", 0), t, names)
            )
            x, y = x + px, y + py
            if f.get("orient"):
                turn += angle
        s = self.get(row, "scale", t, names, 1.0)
        if "enter" in row or "leave" in row:
            now = self.passing(row, t)
            x, y, turn, s = x + now["x"], y + now["y"], turn + now["rotation"], s * now["scale"]
        a = math.radians(turn)
        sx, sy = (
            s * self.get(row, "sx", t, names, 1.0),
            s * self.get(row, "sy", t, names, 1.0),
        )
        k = math.tan(math.radians(self.get(row, "skew", t, names)))
        ca, sa = math.cos(a), math.sin(a)
        # Counterclockwise rotation in a y-down space, matching clip transforms.
        return np.array(
            [
                [ca * sx, (sa + ca * k) * sy, x],
                [-sa * sx, (ca - sa * k) * sy, y],
                [0, 0, 1],
            ]
        )

    def world(self, name, t, names, seen=()):
        """Transform, opacity and depth inherited through parents."""
        if name in seen:
            raise ValueError(f"Parent loop at layer '{name}'")
        row = self.layers.get(name)
        if row is None:
            raise ValueError(f"Unknown layer '{name}'")
        m = self.local(row, t, names)
        alpha = min(1.0, max(0.0, self.get(row, "opacity", t, names, 1.0)))
        z = self.get(row, "z", t, names)
        if not row.get("in", 0) <= t < row.get("out", math.inf):
            alpha = 0.0
        if "enter" in row or "leave" in row:
            alpha *= self.passing(row, t)["opacity"]
        if "attach" in row:
            hold = row["attach"]
            pm, pa, pz = self.world(hold["to"], t, names, (*seen, name))
            (px, py), turn = limb(self, hold["to"], hold["joint"], t, names)
            a = math.radians(turn if hold.get("orient") else 0)
            place = np.array([[math.cos(a), math.sin(a), px], [-math.sin(a), math.cos(a), py], [0, 0, 1]])
            m, alpha, z = pm @ place @ m, alpha * pa, z + pz
        elif row.get("parent"):
            pm, pa, pz = self.world(row["parent"], t, names, (*seen, name))
            m, alpha, z = pm @ m, alpha * pa, z + pz
        if "look_at" in row and len(seen) < 2:
            target = self.world(row["look_at"], t, names, (*seen, name))[0]
            dx, dy = target[0, 2] - m[0, 2], target[1, 2] - m[1, 2]
            size = np.hypot(m[0, 0], m[1, 0])
            turn = math.atan2(dy, dx)
            m[:2, :2] = size * np.array(
                [[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]
            )
        return m, alpha, z

    def view(self, cam, z, k):
        """World to output pixels. z is distance behind the focal plane."""
        x, y, zoom, turn, cz = cam
        focal = 1000.0
        depth = focal + z - cz
        if depth <= 20:
            return None
        s = zoom * focal / depth * k
        a = math.radians(turn)
        r = s * np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        m = np.eye(3)
        m[:2, :2] = r
        m[:2, 2] = np.array(self.size) * k / 2 - r @ [x, y]
        return m


@lru_cache(64)
def parsed(text):
    return Scene(json.loads(text))


def load(p, name):
    try:
        doc = p["scenes"][name]
    except KeyError:
        raise ValueError(f"Unknown scene '{name}'") from None
    return parsed(json.dumps(doc))


# ---------------------------------------------------------------- drawing


USED = threading.local()


def mark(x0, y0, x1, y1):
    """Remember which part of the canvas has been painted. The rest need not be looked at."""
    a, b, c, d = USED.box
    USED.box = min(a, x0), min(b, y0), max(c, x1), max(d, y1)


def put(canvas, ink, alpha, x, y, mode="normal"):
    """Composite colour with an 8-bit coverage mask onto premultiplied float RGBA."""
    h, w = alpha.shape
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    mark(x0, y0, x1, y1)
    rows = strip(x1 - x0, 16)
    for row in range(y0, y1, rows):
        end = min(y1, row + rows)
        part = alpha[row - y : end - y, x0 - x : x1 - x]
        if not part.any():
            continue
        a = part.astype(np.float32) * float(ink[3] / 255)
        top = cv.merge([a * float(ink[0]), a * float(ink[1]), a * float(ink[2]), a])
        blend_into(canvas[row:end, x0:x1], top, a, mode)


def blend_into(under, top, a, mode):
    if mode == "add":
        # Light adds colour. Coverage grows so it also shows on transparency.
        under += top
        under[:, :, 3] = np.minimum(1, under[:, :, 3])
    elif mode == "screen":
        under += top - under * top
    else:
        under[:] = cv.add(cv.multiply(under, cv.merge([1 - a] * 4)), top)


def coverage(lines, W, H, width=0, fill=True, spread=0):
    """Anti-aliased mask of polygons or strokes, cropped to the canvas."""
    pts = np.vstack(lines)
    pad = width / 2 + 2 + spread
    x0, y0 = np.floor(pts.min(0) - pad).astype(int)
    x1, y1 = np.ceil(pts.max(0) + pad).astype(int)
    x0, y0 = max(-int(spread) - 2, int(x0)), max(-int(spread) - 2, int(y0))
    x1, y1 = min(W + int(spread) + 2, int(x1)), min(H + int(spread) + 2, int(y1))
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    lines = [p - [x0, y0] for p in lines]
    if width <= 0:
        return raster.coverage(lines, w, h), x0, y0
    if width < 1 and not fill and w * h <= SMALL:
        return hairlines(lines, w, h, width), x0, y0
    thin = min(1.0, width)  # Hairlines fade instead of breaking up
    rings = [ring for p in lines for ring in raster.stroke(p, max(1.0, width))]
    mask = raster.coverage(rings, w, h, evenodd=False)
    if fill:
        mask = np.maximum(mask, raster.coverage(lines, w, h))
    elif thin < 1:
        mask = cv.convertScaleAbs(mask, alpha=thin)
    return mask, x0, y0


SMALL = 700_000  # Pixels up to which hairlines are drawn larger first


def hairlines(lines, w, h, width):
    """Lines thinner than a pixel, drawn in a larger size and made smaller.

    Where hundreds of them cross, the picture gets as bright as the large one does. Fading each shape as
    a whole would leave a flat grey there, which previews and small pictures once showed."""
    k = min(5, math.ceil(1 / width))
    if w * h * k * k > 9_000_000:
        k = max(1, int(math.sqrt(9_000_000 / (w * h))))
    wide = width * k
    rings = [ring for p in lines for ring in raster.stroke(np.asarray(p) * k, max(1.0, wide))]
    mask = raster.coverage(rings, w * k, h * k, evenodd=False)
    if wide < 1:
        mask = cv.convertScaleAbs(mask, alpha=wide)
    return cv.resize(mask, (w, h), interpolation=cv.INTER_AREA) if k > 1 else mask


def soften(mask, r):
    return cv.GaussianBlur(mask, (0, 0), max(0.3, r))


def copies(row, t):
    """[(time, transform, opacity)] of a layer that is repeated, or one entry."""
    spec = row.get("repeat")
    if not spec:
        return [(t, None, 1.0)]
    out, count = [], int(spec["count"])
    turn, size = math.radians(spec.get("rotation", 0)), spec.get("scale", 1.0)
    a, b = size * math.cos(turn), size * math.sin(turn)
    step = np.array([[a, b, spec.get("x", 0)], [-b, a, spec.get("y", 0)], [0, 0, 1]])
    now = np.eye(3)
    for i in range(count):
        if "circle" in spec:
            c = 2 * math.pi * i / count
            place = np.array([[math.cos(c), math.sin(c), 0], [-math.sin(c), math.cos(c), 0], [0, 0, 1]])
            place = place @ np.array([[1, 0, spec["circle"]], [0, 1, 0], [0, 0, 1]])
            if spec.get("upright"):
                place[:2, :2] = np.eye(2)
            place = place @ now
        else:
            place = now
        out.append((t - i * spec.get("delay", 0), place, spec.get("opacity", 1.0) ** i))
        now = now @ step
    return out


def shape_lines(scene, row, t, names):
    """Local outlines as (points, closed)."""
    kind = row["type"]

    def g(k, d=0.0):
        return scene.get(row, k, t, names, d)

    if kind == "rect":
        w, h = g("w", 100) / 2, g("h", 100) / 2
        r = max(0, min(g("radius"), abs(w), abs(h)))
        if r < 0.05:
            return [(np.array([[-w, -h], [w, -h], [w, h], [-w, h]]), True)]
        q = np.linspace(0, math.pi / 2, 13)
        out = []
        for cx, cy, s in (
            (w - r, h - r, 0),
            (r - w, h - r, 1),
            (r - w, r - h, 2),
            (w - r, r - h, 3),
        ):
            a = q + s * math.pi / 2
            out.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
        return [(np.vstack(out), True)]
    if kind == "ellipse":
        a = np.linspace(-math.pi / 2, 1.5 * math.pi, 128, endpoint=False)
        rx = g("rx", 50)
        return [(np.column_stack([rx * np.cos(a), g("ry", rx) * np.sin(a)]), True)]
    if kind == "polygon":
        if "points" in row:
            return [(np.array(g("points"), float), row.get("closed", True))]
        n, r = int(g("sides", 5)), g("radius", 50)
        inner = g("inner", 1.0)
        count = n * 2 if inner != 1 else n
        a = np.arange(count) * 2 * math.pi / count - math.pi / 2
        rad = np.where(np.arange(count) % 2, inner, 1) * r
        return [(np.column_stack([rad * np.cos(a), rad * np.sin(a)]), True)]
    if row.get("type") == "formula":
        return [line for d in row["parts"] for line in flatten(d)]
    if "keys" in row:
        return morph(row["keys"], t)
    return flatten(row["d"])


def apply(m, p):
    return np.asarray(p) @ m[:2, :2].T + m[:2, 2]


def draw_shape(scene, canvas, row, m, alpha, t, names):
    H, W = canvas.shape[:2]
    lines = [(apply(m, p), c) for p, c in shape_lines(scene, row, t, names)]
    size = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    mode, blurred = row.get("blend", "normal"), scene.get(row, "blur", t, names) * size
    paints = []
    fill = row.get("fill", None if "stroke" in row else "#ffffff")
    if fill and any(c for _, c in lines):
        paints.append((fill, [p for p, c in lines if c], 0, True))
    if "stroke" in row:
        a, b = share(value(row.get("trim", [0, 1]), t, names))
        cut = [q for p, c in lines if (q := trimmed(p, a, b, c)) is not None]
        width = scene.get(row, "width", t, names, 4.0) * size
        if cut and width > 0:
            paints.append((row["stroke"], cut, width, False))
    glow = row.get("glow")
    for ink, group, width, solid in paints:
        gradient = isinstance(ink, dict)
        rgba = color(ink["gradient"][0] if gradient else value(ink, t, names))
        rgba = rgba * [1, 1, 1, alpha]
        spread = blurred * 3
        if glow:
            r = value(glow.get("radius", 20), t, names) * size
            made = coverage(group, W, H, width, solid, r * 3)
            if made:
                mask, x, y = made
                k = min(1.0, value(glow.get("strength", 0.8), t, names))
                tone = color(glow["color"]) if "color" in glow else rgba
                put(canvas, [*tone[:3], alpha * k], wide(mask, r), x, y, "add")
        made = coverage(group, W, H, width, solid, spread)
        if not made:
            continue
        mask, x, y = made
        if blurred > 0.2:
            mask = wide(mask, blurred)
        if gradient:
            put_gradient(canvas, ink, mask, x, y, group, alpha, mode)
        else:
            put(canvas, rgba, mask, x, y, mode)


def draw_formula(scene, canvas, row, m, alpha, t, names):
    """A formula, either as it is or while it writes itself: outline first, then the ink, sign after sign."""
    spec = row.get("write")
    if not spec:
        return draw_shape(scene, canvas, row, m, alpha, t, names)
    spec = {"time": spec} if isinstance(spec, (int, float)) else spec
    parts, long = row["parts"], max(1e-3, spec.get("time", 1.2))
    u = (t - spec.get("at", row.get("in", 0))) / long
    if spec.get("back"):  # It vanishes the same way from that moment on
        u = min(u, 1 - (t - spec["back"]) / max(1e-3, spec.get("over", long)))
    if u >= 1:
        return draw_shape(scene, canvas, row, m, alpha, t, names)
    n = len(parts)
    each = 1 / (1 + 0.22 * (n - 1))  # Several signs are on their way at the same time
    go = [min(1.0, max(0.0, (u - i * 0.22 * each) / each)) for i in range(n)]
    done = [d for d, v in zip(parts, go) if v >= 1]
    if done:
        draw_shape(scene, canvas, {**row, "parts": done}, m, alpha, t, names)
    ink = value(row.get("fill", "#ffffff") if not isinstance(row.get("fill"), dict) or "gradient" not in row["fill"] else row["fill"]["gradient"][0], t, names)
    thin = max(1.2, 0.022 * value(row.get("size", 80), t, names))
    for d, v in zip(parts, go):
        if 0 < v < 1:
            line = {**row, "parts": [d], "stroke": row.get("stroke", ink), "width": row.get("width", thin), "trim": [0, ease(min(1, v / 0.72), "ease-in-out")]}
            line["fill"] = None
            draw_shape(scene, canvas, line, m, alpha * min(1.0, (1.12 - v) / 0.4 if v > 0.72 else 1), t, names)
            if v > 0.5:
                draw_shape(scene, canvas, {**{k: x for k, x in row.items() if k not in ("stroke", "glow")}, "parts": [d]}, m, alpha * min(1.0, (v - 0.5) / 0.45), t, names)


def wide(mask, r):
    """Large blurs run on a reduced mask."""
    k = max(1, int(r // 6))
    if k == 1 or min(mask.shape) < 4 * k:
        return soften(mask, r)
    h, w = mask.shape
    small = cv.resize(
        mask, (max(1, w // k), max(1, h // k)), interpolation=cv.INTER_AREA
    )
    return cv.resize(soften(small, r / k), (w, h), interpolation=cv.INTER_LINEAR)


def put_gradient(canvas, spec, mask, x, y, group, alpha, mode):
    a, b = map(color, spec["gradient"])
    pts = np.vstack(group)
    lo, hi = pts.min(0), pts.max(0)
    h, w = mask.shape
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    mark(x0, y0, x1, y1)
    across, down = np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32)
    if spec.get("radial"):
        c, r = (lo + hi) / 2, max(1e-6, *(hi - lo) / 2)
        far = [np.float32((v - m) / r) ** 2 for v, m in ((across, c[0]), (down, c[1]))]
    else:
        turn = math.radians(spec.get("angle", 90))
        d = np.array([math.cos(turn), math.sin(turn)])
        s = pts @ d
        long = max(1e-6, np.ptp(s))
        far = [np.float32((across * d[0] - s.min()) / long), np.float32(down * d[1] / long)]
    rows = strip(x1 - x0, 32)
    for top in range(0, y1 - y0, rows):
        cover = mask[y0 - y + top : min(y1, y0 + top + rows) - y, x0 - x : x1 - x]
        if not cover.any():
            continue
        u = np.add.outer(far[1][top : top + len(cover)], far[0])
        u = np.sqrt(u) if spec.get("radial") else u
        u = cv.min(cv.max(u, 0), 1)
        # Each channel runs from one colour to the other. The opacity goes into all of them.
        share = cv.multiply(cover, cv.addWeighted(u, float(b[3] - a[3]), u, 0, float(a[3])), scale=float(alpha) / 255, dtype=cv.CV_32F)
        planes = [cv.multiply(cv.addWeighted(u, float(q - p), u, 0, float(p)), share) for p, q in zip(a[:3], b[:3])]
        blend_into(canvas[y0 + top : y0 + top + len(cover), x0:x1], cv.merge([*planes, share]), share, mode)


def put_flat(canvas, layer, m, alpha, mode):
    """Warp premultiplied decimals whose local origin is their centre."""
    h, w = layer.shape[:2]
    H, W = canvas.shape[:2]
    corners = apply(m, [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    x0, y0 = np.maximum(0, np.floor(corners.min(0)).astype(int) - 1)
    x1, y1 = np.minimum([W, H], np.ceil(corners.max(0)).astype(int) + 2)
    if x0 >= x1 or y0 >= y1 or abs(np.linalg.det(m[:2, :2])) < 1e-9:
        return
    shift = m[:2].copy()
    shift[:, 2] += shift[:, :2] @ [-(w - 1) / 2, -(h - 1) / 2] - [x0, y0] - 0.5
    layer = cv.warpAffine(layer, shift, (int(x1 - x0), int(y1 - y0)), flags=cv.INTER_LINEAR)
    mark(int(x0), int(y0), int(x1), int(y1))
    if alpha != 1:
        layer = layer * np.float32(alpha)
    blend_into(canvas[y0:y1, x0:x1], layer, layer[:, :, 3], mode)


def put_bitmap(canvas, img, m, alpha, mode):
    """Warp straight-alpha pixels whose local origin is their centre."""
    h, w = img.shape[:2]
    H, W = canvas.shape[:2]
    corners = apply(
        m, [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]
    )
    x0, y0 = np.maximum(0, np.floor(corners.min(0)).astype(int) - 1)
    x1, y1 = np.minimum([W, H], np.ceil(corners.max(0)).astype(int) + 2)
    if x0 >= x1 or y0 >= y1 or abs(np.linalg.det(m[:2, :2])) < 1e-9:
        return
    shift = m[:2].copy()
    shift[:, 2] += shift[:, :2] @ [-(w - 1) / 2, -(h - 1) / 2] - [x0, y0] - 0.5
    a = cv.extractChannel(img, 3)
    layer = cv.multiply(img, cv.merge([a, a, a, np.full_like(a, 255)]), scale=1 / 255)
    size = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    how = cv.INTER_LINEAR
    if size < 0.6:
        layer = cv.resize(layer, None, fx=size, fy=size, interpolation=cv.INTER_AREA)
        shift[:, :2] /= size
    layer = cv.warpAffine(layer, shift, (int(x1 - x0), int(y1 - y0)), flags=how)
    mark(int(x0), int(y0), int(x1), int(y1))
    rows = strip(int(x1 - x0), 16)
    for top in range(0, len(layer), rows):
        part = layer[top : top + rows]
        if part.any():
            part = part * np.float32(alpha / 255)
            view = canvas[y0 + top : y0 + top + len(part), x0:x1]
            blend_into(view, part, part[:, :, 3], mode)


COUNT = dict(at=0.0, time=1.2, decimals=0, group=",", point=".", feel="ease-out")


def counted(spec, t, text="{}"):
    """A number that counts: from one value to another, or along keys [[second, value], ...]. {} in the text is its place."""
    spec = {**COUNT, **spec}
    if "keys" in spec:
        times, values = zip(*spec["keys"])
        now = float(np.interp(t, times, values))
    else:
        u = min(1.0, max(0.0, (t - spec["at"]) / max(1e-6, spec["time"])))
        now = spec.get("from", 0) + (spec["to"] - spec.get("from", 0)) * ease(u, spec["feel"])
    number = f"{abs(now):,.{spec['decimals']}f}".replace(",", "\0").replace(".", spec["point"]).replace("\0", spec["group"])
    sign = "-" if now < 0 and any(ch in "123456789" for ch in number) else ""
    return (text if "{}" in text else "{}").replace("{}", sign + number)


def typeface(scene, row, t, names, q=1):
    """Settings of a text layer for the type renderer. q enlarges the letters."""
    start = row.get("in", 0)
    c = dict(
        kind="text",
        text=counted(row["count"], t, str(row["text"])) if "count" in row else str(value(row["text"], t, names)),
        color=row.get("fill", "#ffffff"),
    )
    for k in FIELDS["text"]:
        if k == "axes" and k in row:
            c[k] = {tag: value(v, t, names) for tag, v in row[k].items()}
        elif k in row and k not in ("text", "letters", "count"):
            c[k if k != "glowtext" else "glowcolor"] = value(row[k], t, names)
    c["size"] = c.get("size", 80) * q
    for k in ("tracking", "wrap", "padding"):
        if k in c:
            c[k] *= q
    c.setdefault("wrap", 1e6)
    c.setdefault(
        "span", max(0.1, row.get("out", scene.doc.get("duration") or 4) - start)
    )
    if "strokes" in c:
        c["strokes"] = [[ink, r * q] for ink, r in c["strokes"]]
    if "shadow" in c:
        x, y, r, ink = c["shadow"].split(",")
        c["shadow"] = f"{float(x) * q},{float(y) * q},{float(r) * q},{ink}"
    return c, max(0, t - start)


# Arabic and its relatives, Mongolian, and the scripts of India that hang from a line.
JOINED = re.compile("[\u0600-\u07ff\u0860-\u08ff\u0900-\u0a7f\u1800-\u18af\ufb50-\ufdff\ufe70-\ufeff]")


def pieces(root, c, tile, unit):
    """The drawn text cut into letters, words or lines: [(x0, y0, x1, y1)] in tile pixels.

    The cuts lie halfway between neighbours, so outlines and shadows stay with their letter,
    and the pieces together are exactly the whole text."""
    text = c["text"]
    if unit == "char" and JOINED.search(text):
        unit = "word"  # These scripts join their letters. A cut would break the line between them
    if unit == "line":
        spans, at = [], 0
        for line in text.split("\n"):
            spans.append((at, at + len(line)))
            at += len(line) + 1
    else:
        spans = [m.span() for m in re.finditer(r"\S+" if unit == "word" else r"\S", text)]
    boxes, bare = [], {k: v for k, v in c.items() if k not in ("shadow", "strokes", "glowcolor", "gradient", "box", "highlight", "style", "glows")}
    for a, b in spans:
        if b <= a:
            continue
        one = typography_tile(root, {**bare, "color": "#00000000", "spans": [{"from": a, "to": b, "color": "#ffffff"}]}, 0, 4096, 4096)
        h, w = one.img.shape[:2]
        if w > 1:  # A mark that joins the letter before it has no picture of its own
            boxes.append([one.x - tile.x, one.y - tile.y, one.x - tile.x + w, one.y - tile.y + h])
    H, W = tile.img.shape[:2]
    lines = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        middle = (b[1] + b[3]) / 2
        if lines and middle < lines[-1][-1][3]:
            lines[-1].append(b)
        else:
            lines.append([b])
    out = {}
    for i, line in enumerate(lines):
        low = lambda rows: min(r[1] for r in rows)
        high = lambda rows: max(r[3] for r in rows)
        top = 0 if i == 0 else round((high(lines[i - 1]) + low(line)) / 2)
        bottom = H if i == len(lines) - 1 else round((high(line) + low(lines[i + 1])) / 2)
        line.sort()
        for j, b in enumerate(line):
            left = 0 if j == 0 else round((line[j - 1][2] + b[0]) / 2)
            right = W if j == len(line) - 1 else round((b[2] + line[j + 1][0]) / 2)
            out[tuple(b)] = (left, top, max(left + 1, right), max(top + 1, bottom))
    return [out[tuple(b)] for b in boxes]


def arrival(spec, count, t):
    """Progress of every letter at a time, or None when all of them have arrived."""
    each, long, start = spec.get("each", 0.04), max(1e-3, spec.get("time", 0.45)), spec.get("at", 0.0)
    order = list(range(count))
    way = spec.get("order", "forward")
    if way == "backward":
        order = order[::-1]
    elif way in ("middle", "edges"):
        far = [abs(i - (count - 1) / 2) for i in range(count)]
        order = [round(v if way == "middle" else max(far) - v) for v in far]
    elif way == "random":
        order = np.random.default_rng(spec.get("seed", 1)).permutation(count).tolist()
    if t >= start + max(order, default=0) * each + long:
        return None
    return [(t - start - k * each) / long for k in order]


def draw_letters(scene, ctx, canvas, row, m, alpha, t, names):
    """Each letter, word or line comes in on its own. Returns False once all are in place."""
    spec = row["letters"]
    size = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    q = 2 ** (round(math.log2(max(0.05, min(8, size))) * 4) / 4)
    c, local = typeface(scene, row, t, names, q)
    c.pop("style", None)
    tile = typography_tile(ctx.root, c, 0, 4096, 4096)
    parts = pieces(ctx.root, c, tile, spec.get("unit", "char"))
    ways = arrival(spec, len(parts), local)
    if ways is None:
        return False
    away = spec.get("from", dict(y=60, opacity=0))
    fit = np.diag([1 / q, 1 / q, 1])
    for (x0, y0, x1, y1), u in zip(parts, ways):
        if u <= 0 and away.get("opacity", 0) <= 0:
            continue
        k = 1 - rig.feel(u, spec.get("feel", "snap"))
        shown = min(1.0, max(0.0, u * 2.5)) if away.get("opacity", 0) < 1 else 1.0
        shown = away.get("opacity", 0) + (1 - away.get("opacity", 0)) * shown
        a, s = math.radians(away.get("rotation", 0) * k), max(0.0, 1 + (away.get("scale", 1) - 1) * k)
        if s <= 0.01:
            continue
        cx = tile.x + (x0 + x1) / 2 - 2048 + away.get("x", 0) * q * k
        cy = tile.y + (y0 + y1) / 2 - 2048 + away.get("y", 0) * q * k
        own = np.array([[s * math.cos(a), s * math.sin(a), cx], [-s * math.sin(a), s * math.cos(a), cy], [0, 0, 1]])
        put_bitmap(canvas, tile.img[y0:y1, x0:x1], m @ fit @ own, alpha * shown, row.get("blend", "normal"))
    return True


def draw_text(scene, ctx, canvas, row, m, alpha, t, names):
    if "letters" in row and draw_letters(scene, ctx, canvas, row, m, alpha, t, names):
        return
    size = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    # Rasterize near the final size, in quarter-octave steps, to stay sharp.
    q = 2 ** (round(math.log2(max(0.05, min(8, size))) * 4) / 4)
    # A nominal square canvas makes tile offsets relative to the text origin.
    tile = typography_tile(ctx.root, *typeface(scene, row, t, names, q), 4096, 4096)
    h, w = tile.img.shape[:2]
    shift = np.eye(3)
    shift[:2, 2] = [tile.x + w / 2 - 2048, tile.y + h / 2 - 2048]
    fit = np.diag([1 / q, 1 / q, 1])
    put_bitmap(canvas, tile.img, m @ fit @ shift, alpha, row.get("blend", "normal"))


@lru_cache(16)
def picture(path, stamp):
    a = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("Unreadable image " + path.name)
    if a.ndim == 2:
        a = cv.cvtColor(a, cv.COLOR_GRAY2BGR)
    if a.dtype != np.uint8:
        a = cv.convertScaleAbs(a, alpha=255 / np.iinfo(a.dtype).max)
    return cv.cvtColor(a, cv.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv.COLOR_BGR2RGBA)


def draw_image(scene, ctx, canvas, row, m, alpha, t, names):
    name = row["asset"]
    info = ctx.project["assets"].get(name)
    path = safe(ctx.root, info["path"]) if info else safe(ctx.root / "assets", name)
    if not path.is_file():
        raise ValueError(f"Scene image '{name}' is missing")
    a = picture(path, path.stat().st_mtime_ns)
    h, w = a.shape[:2]
    sx = scene.get(row, "w", t, names, 0) / w
    sy = scene.get(row, "h", t, names, 0) / h
    sx, sy = sx or sy or 1, sy or sx or 1
    put_bitmap(canvas, a, m @ np.diag([sx, sy, 1]), alpha, row.get("blend", "normal"))


def draw_particles(scene, canvas, row, view, t, names):
    """Closed-form particles. Any frame can be rendered without earlier frames."""
    seed = int(row.get("seed", 1))
    life = row.get("life", 1.0)
    lo, hi = life if isinstance(life, list) else (life * 0.6, life)
    rate, start = row.get("rate", 0), row.get("start", row.get("in", 0))
    stop = row.get("stop", row.get("out", math.inf))
    births = []
    if rate:
        first = max(0, math.ceil((t - hi - start) * rate))
        last = math.floor((min(t, stop) - start) * rate)
        births += [(start + i / rate, i) for i in range(first, last + 1)]
    bursts = row.get("burst", [])
    for j, b in enumerate(bursts):
        if 0 <= t - b["t"] < hi:
            births += [
                (b["t"], 1_000_000 * (j + 1) + i)
                for i in range(int(b.get("count", 40)))
            ]
    if not births:
        return
    births = births[-LIMITS["particles"] :]
    ids = np.array([i for _, i in births], np.uint64)
    born = np.array([b for b, _ in births])

    def rand(k):
        """Independent uniform values from particle identity."""
        x = ids * np.uint64(2654435761) + np.uint64(seed * 7919 + k * 104729 + 1)
        x ^= x >> np.uint64(15)
        x *= np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> np.uint64(29)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        return ((x >> np.uint64(12)) & np.uint64(0xFFFFF)).astype(float) / 0xFFFFF

    age = t - born
    span = lo + (hi - lo) * rand(0)
    live = (age >= 0) & (age < span)
    if not live.any():
        return
    cache = {}

    def emitter(b):
        if b not in cache:
            cache[b] = scene.world(row["id"], b, scene.names(b))[0]
        return cache[b]

    speed = row.get("speed", [50, 150])
    speed = speed if isinstance(speed, list) else [speed, speed]
    angle = np.radians(row.get("angle", 90) + row.get("spread", 360) * (rand(1) - 0.5))
    v = speed[0] + (speed[1] - speed[0]) * rand(2)
    area = row.get("area", [0, 0])
    ox, oy = (rand(3) - 0.5) * area[0], (rand(4) - 0.5) * area[1]
    drag = max(1e-4, row.get("drag", 0.0))
    move = (1 - np.exp(-drag * age)) / drag
    fall = (
        row.get("gravity", 0) * (age - move) / drag
        if drag > 1e-3
        else 0.5 * row.get("gravity", 0) * age**2
    )
    x = ox + np.cos(angle) * v * move + row.get("wind", 0) * age
    y = oy - np.sin(angle) * v * move + fall
    vx, vy = (
        np.cos(angle) * v * np.exp(-drag * age),
        -np.sin(angle) * v * np.exp(-drag * age) + row.get("gravity", 0) * move,
    )
    u = age / span
    size = row.get("size", [6, 0])
    size = size if isinstance(size, list) else [size, size]
    tone = row.get("color", ["#ffffff", "#ffffff00"])
    tone = tone if isinstance(tone, list) else [tone, tone]
    stops = np.array([color(c) for c in tone])
    at = u * (len(stops) - 1)
    rgba = np.column_stack(
        [np.interp(at, range(len(stops)), stops[:, k]) for k in range(4)]
    )
    H, W = canvas.shape[:2]
    lit = np.zeros((H, W, 3), np.uint8)
    zoom = math.sqrt(abs(np.linalg.det(view[:2, :2])))
    streak = row.get("shape", "dot") == "streak"
    alpha = (
        scene.world(row["id"], t, names)[1]
        if row.get("in", 0) <= t < row.get("out", math.inf)
        else 1.0
    )
    box = [W, H, 0, 0]
    for i in np.flatnonzero(live):
        m = emitter(float(born[i]))
        p = apply(view, [m[:2, 2] + m[:2, :2] @ [x[i], y[i]]])[0]
        r = (size[0] + (size[1] - size[0]) * u[i]) * zoom * (0.5 + rand_scale(i, ids))
        if not (-50 < p[0] < W + 50 and -50 < p[1] < H + 50) or r <= 0.05:
            continue
        shade = [int(255 * c * rgba[i, 3] * alpha * min(1, r)) for c in rgba[i, :3]]
        c = (round(p[0] * 16 - 8), round(p[1] * 16 - 8))
        reach = r + 2
        if streak:
            d = view[:2, :2] @ m[:2, :2] @ [vx[i], vy[i]] * 0.03
            e = (round((p[0] - d[0]) * 16 - 8), round((p[1] - d[1]) * 16 - 8))
            cv.line(lit, c, e, shade, max(1, round(r)), cv.LINE_AA, 4)
            reach += max(abs(d[0]), abs(d[1]))
        else:
            cv.circle(lit, c, max(8, round(r * 16)), shade, -1, cv.LINE_AA, 4)
        box = [
            min(box[0], p[0] - reach),
            min(box[1], p[1] - reach),
            max(box[2], p[0] + reach),
            max(box[3], p[1] + reach),
        ]
    glow = row.get("glow")
    r = glow.get("radius", 10) * zoom if glow else 0
    x0, y0 = max(0, int(box[0] - 3 * r)), max(0, int(box[1] - 3 * r))
    x1, y1 = min(W, int(box[2] + 3 * r) + 1), min(H, int(box[3] + 3 * r) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    mark(x0, y0, x1, y1)
    a = lit[y0:y1, x0:x1]
    if glow:
        a = a.astype(np.float32) / 255
        a = a + cv.GaussianBlur(a, (0, 0), max(0.3, r)) * glow.get("strength", 1.0)
    rows = strip(x1 - x0, 16)
    for top in range(0, y1 - y0, rows):
        part = a[top : top + rows]
        if not part.any():
            continue
        if not glow:
            part = part * np.float32(1 / 255)
        planes = cv.split(part)
        cover = cv.max(cv.max(planes[0], planes[1]), planes[2])
        view = canvas[y0 + top : y0 + top + len(part), x0:x1]
        blend_into(view, cv.merge([*planes, cover]), cv.min(cover, 1), row.get("blend", "add"))


def rand_scale(i, ids):
    return (int(ids[i]) * 40503 % 65536) / 65536


def draw_trail(scene, canvas, row, view_for, t):
    """Tapered ribbon through recent positions of another layer."""
    n = max(3, min(64, row.get("samples", 18)))
    length = row.get("length", 0.3)
    pts = []
    for k in range(n + 1):
        s = t - length * k / n
        if s < 0:
            break
        names = scene.names(s)
        m, _, z = scene.world(row["of"], s, names)
        p = [0, 0]
        if "joint" in row:
            p = joint(scene, scene.layers[row["of"]], row["joint"], s)
        view = view_for(z)
        if view is None:
            return
        pts.append(apply(view @ m, [p])[0])
    pts = np.array(pts)
    if len(pts) > 3:  # Only the latest sweep. A ribbon that turns back would fold over itself
        way = np.diff(pts, axis=0)
        long = np.hypot(*way.T)
        for i in range(1, len(way)):
            if long[i] > 0.05 and way[i] @ way[i - 1] < 0.1 * long[i] * long[i - 1]:
                pts = pts[: i + 1]
                break
    if len(pts) < 3:
        return
    d = np.gradient(pts, axis=0)
    size = np.hypot(*d.T)
    if size.max() < 0.15:
        return
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(size, 1e-6)[:, None]
    width = row.get("width", 12)
    scale = math.sqrt(abs(np.linalg.det(view[:2, :2])))
    taper = np.linspace(1, 0, len(pts))[:, None] * width * scale / 2
    ring = np.vstack([pts + normal * taper, (pts - normal * taper)[::-1]])
    names = scene.names(t)
    ink = color(row.get("fill", "#ffffff"))
    ink = ink * [1, 1, 1, scene.get(row, "opacity", t, names, 1.0)]
    H, W = canvas.shape[:2]
    glow = row.get("glow")
    if glow:
        r = glow.get("radius", 16) * scale
        made = coverage([ring], W, H, 0, True, r * 3)
        if made:
            mask, x, y = made
            tone = color(glow.get("color", row.get("fill", "#ffffff")))
            put(
                canvas,
                [*tone[:3], ink[3] * min(1, glow.get("strength", 0.8))],
                wide(mask, r),
                x,
                y,
                "add",
            )
    made = coverage([ring], W, H)
    if made:
        put(canvas, ink, *made, row.get("blend", "add"))


def rows_for(scene, row):
    if row["id"] not in scene.motion:
        scene.motion[row["id"]] = figure.keyframes(row)
    return scene.motion[row["id"]]


def body_map(row):
    h = row.get("height", 400)
    return np.array([h * row.get("facing", 1), -h])


def joint(scene, row, name, t):
    if row["type"] == "rig":
        return np.array(skeleton(scene, row, t)[name][1])
    return np.array(figure.solve(row, t, rows_for(scene, row))[name]) * body_map(row)


# The point before each joint of a figure, which gives the direction of the limb.
BEFORE = dict(
    hand_l="elbow_l", hand_r="elbow_r", elbow_l="shoulder_l", elbow_r="shoulder_r", head="neck", neck="hip",
    foot_l="knee_l", foot_r="knee_r", knee_l="pelvis_l", knee_r="pelvis_r",
)  # fmt: skip


def skeleton(scene, row, t, names=None):
    """The solved bones of a rig. Layers can be targets for its inverse kinematics."""
    name = row["id"]
    if name not in scene.motion:
        scene.motion[name] = dict(row, _rows=rig.keyframes(row), _bones=rig.depth(row))
    names = names or scene.names(t)

    def goal(other, now):
        # Without the rig itself in between, or a hand that holds its own target would loop.
        a, b = (scene.world(k, now, scene.names(now))[0] for k in (other, name))
        return (np.linalg.inv(b) @ a)[:2, 2]

    return rig.solve(scene.motion[name], t, names, goal)


def limb(scene, name, which, t, names):
    """((x, y), direction in degrees) of a joint in the coordinates of its layer."""
    row = scene.layers.get(name)
    if row is None or row["type"] not in ("rig", "figure"):
        raise ValueError(f"attach needs a figure or a rig, and '{name}' is neither")
    if row["type"] == "rig":
        made = skeleton(scene, row, t, names)
        if which not in made:
            raise ValueError(f"'{name}' has no bone '{which}'")
        return made[which][1], made[which][2]
    made = figure.solve(row, t, rows_for(scene, row))
    if which not in BEFORE:
        raise ValueError(f"'{name}' has no joint '{which}'. Joints: {', '.join(BEFORE)}")
    a, b = (np.array(made[k]) * body_map(row) for k in (BEFORE[which], which))
    return b, math.degrees(math.atan2(a[1] - b[1], b[0] - a[0]))


def draw_rig(scene, canvas, row, m, alpha, t, names):
    H, W = canvas.shape[:2]
    for p, ink in rig.outlines(row, skeleton(scene, row, t, names)):
        made = coverage([apply(m, p)], W, H)
        if made:
            put(canvas, color(ink) * [1, 1, 1, alpha], *made, row.get("blend", "normal"))


def draw_scene(scene, ctx, canvas, row, m, alpha, t, names, depth):
    """Another scene as one layer, with its own clock, camera and size."""
    if depth >= LIMITS["nested"]:
        raise ValueError(f"Scenes can be nested {LIMITS['nested']} deep")
    inner = load(ctx.project, row["scene"])
    now = (t - row.get("start", row.get("in", 0))) * row.get("speed", 1.0)
    if now < 0:
        return
    long = inner.doc.get("duration")
    now = now % long if long and row.get("loop") else clock(inner, now)
    W, H = inner.size
    size = math.sqrt(abs(np.linalg.det(m[:2, :2])))
    most = 1.5 * max(ctx.w / W, ctx.h / H)
    k = min(most, max(0.05, 2 ** (math.ceil(math.log2(max(0.05, size)) * 4) / 4)))  # As large as it is shown
    w, h = max(2, round(W * k)), max(2, round(H * k))
    keep, USED.box = USED.box, (w, h, 0, 0)
    try:
        a = paint(inner, ctx, now, depth + 1, (w, h))
        x0, y0, x1, y1 = USED.box
    finally:
        USED.box = keep
    if x0 >= x1 or y0 >= y1:
        return
    a = a[y0:y1, x0:x1]
    # The centre of the inner scene is the origin of the layer.
    shift = np.eye(3)
    shift[:2, 2] = [(x0 + x1) / 2 - w / 2, (y0 + y1) / 2 - h / 2]
    put_flat(canvas, a, m @ np.diag([W / w, H / h, 1]) @ shift, alpha, row.get("blend", "normal"))


def draw_figure(scene, canvas, row, m, alpha, t):
    H, W = canvas.shape[:2]
    j = figure.solve(row, t, rows_for(scene, row))
    colors = {
        **dict(body="#1b2233", shade="#111725", accent="#ff5a3c", skin="#e9c6a3"),
        **row.get("colors", {}),
    }
    rim = colors.get("rim")
    lines = [
        (apply(m, p * body_map(row)), c)
        for p, c in figure.outlines(
            j, [colors[k] for k in ("body", "shade", "accent", "skin")]
        )
    ]
    if rim:
        made = [coverage([p], W, H, 5 * abs(m[0, 0]) + 2) for p, _ in lines]
        for part in filter(None, made):
            put(canvas, color(rim) * [1, 1, 1, alpha], *part)
    for p, c in lines:
        made = coverage([p], W, H)
        if made:
            put(canvas, color(c) * [1, 1, 1, alpha], *made)


def value_back(doc, t, names):
    back = doc.get("background")
    return (
        back if isinstance(back, dict) and "gradient" in back else value(back, t, names)
    )


@lru_cache(6)
def backdrop(state, w, h):
    """Premultiplied background picture."""
    back = json.loads(state)
    canvas = np.zeros((h, w, 4), np.float32)
    if isinstance(back, dict):
        a, b = map(color, back["gradient"])
        turn = math.radians(back.get("angle", 90))
        Y, X = np.ogrid[:h, :w]
        u = np.broadcast_to(X / w * math.cos(turn) + Y / h * math.sin(turn), (h, w))
        u = ((u - u.min()) / max(1e-6, np.ptp(u))).astype(np.float32)[:, :, None]
        canvas[:] = a + (b - a) * u
        canvas[:, :, :3] *= canvas[:, :, 3:]
    elif back:
        ink = color(back)
        canvas[:] = [*(ink[:3] * ink[3]), ink[3]]
    canvas.setflags(write=False)
    return canvas


def paint(scene, ctx, t, depth=0, size=None):
    doc, (W, H) = scene.doc, scene.size
    w, h = size or (ctx.w, ctx.h)
    k = min(w / W, h / H)
    names = scene.names(t)
    cam = scene.camera(t, names)
    if doc.get("background"):
        canvas = backdrop(json.dumps(value_back(doc, t, names)), w, h).copy()
        mark(0, 0, w, h)
    else:
        canvas = np.zeros((h, w, 4), np.float32)  # Memory is only used where painted
    center = np.array([(w - W * k) / 2, (h - H * k) / 2])

    def view_for(z):
        v = scene.view(cam, z, k)
        if v is not None:
            v[:2, 2] += center
        return v

    def one(canvas, name, t):
        """Draw a layer without its matte and mask."""
        row = scene.layers[name]
        kind = row["type"]
        if kind == "group":
            return
        if kind == "trail":
            if row.get("in", 0) <= t < row.get("out", math.inf):
                draw_trail(scene, canvas, row, view_for, t)
            return
        base = scene.names(t) if "repeat" in row else names
        if kind == "particles":
            m, alpha, z = scene.world(name, t, base)
            view = view_for(z)
            if view is not None:
                draw_particles(scene, canvas, row, view, t, base)
            return
        for now, place, share in copies(row, t):
            own = base if now == t else scene.names(now)
            m, alpha, z = scene.world(name, now, own)
            view, alpha = view_for(z), alpha * share
            if view is None or alpha <= 0.001:
                continue
            m = view @ m if place is None else view @ m @ place
            if kind == "text":
                draw_text(scene, ctx, canvas, row, m, alpha, now, own)
            elif kind == "image":
                draw_image(scene, ctx, canvas, row, m, alpha, now, own)
            elif kind == "figure":
                draw_figure(scene, canvas, row, m, alpha, now)
            elif kind == "rig":
                draw_rig(scene, canvas, row, m, alpha, now, own)
            elif kind == "scene":
                draw_scene(scene, ctx, canvas, row, m, alpha, now, own, depth)
            elif kind == "formula":
                draw_formula(scene, canvas, row, m, alpha, now, own)
            else:
                draw_shape(scene, canvas, row, m, alpha, now, own)

    def apart(rows):
        """Layers on a canvas of their own, with the box that they fill."""
        keep, USED.box = USED.box, (w, h, 0, 0)
        try:
            a = np.zeros((h, w, 4), np.float32)
            several(a, rows, True)
            return a, USED.box
        finally:
            USED.box = keep

    def cover(row, name, box):
        """How much of a layer its matte and mask let through, inside a box."""
        x0, y0, x1, y1 = box
        share = np.ones((y1 - y0, x1 - x0), np.float32)
        spec = row.get("matte")
        if spec:
            a, _ = apart(scene.family(spec["layer"]))
            a = a[y0:y1, x0:x1]
            part = a[:, :, 3] if spec.get("mode", "alpha") == "alpha" else a[:, :, :3] @ np.float32([0.2126, 0.7152, 0.0722])
            share *= np.clip(1 - part if spec.get("invert") else part, 0, 1)
        spec = row.get("mask")
        if spec:
            m, _, z = scene.world(name, t, names)
            view = view_for(z)
            if view is not None:
                shape = {"type": "rect", **spec}
                own = scene.local(shape, t, names)
                rows = [(apply(view @ m @ own, p), c) for p, c in shape_lines(scene, shape, t, names)]
                soft = scene.get(shape, "feather", t, names) * math.sqrt(abs(np.linalg.det((view @ m)[:2, :2])))
                part = np.zeros((h, w), np.uint8)
                made = coverage([p for p, _ in rows], w, h, 0, True, soft * 3)
                if made:
                    a, x, y = made
                    a = wide(a, soft) if soft > 0.3 else a
                    u0, v0, u1, v1 = max(0, x), max(0, y), min(w, x + a.shape[1]), min(h, y + a.shape[0])
                    if u0 < u1 and v0 < v1:
                        part[v0:v1, u0:u1] = a[v0 - y : v1 - y, u0 - x : u1 - x]
                part = part[y0:y1, x0:x1].astype(np.float32) / 255
                share *= 1 - part if spec.get("invert") else part
        return share

    def several(canvas, rows, cutting=False):
        done = set()
        for name in rows:
            if name in done or (not cutting and under(scene, name)):
                continue
            row = scene.layers[name]
            if not ("matte" in row or "mask" in row):
                one(canvas, name, t)
                continue
            inside = scene.family(name)  # A group is cut out as a whole
            done.update(inside)
            keep, USED.box = USED.box, (w, h, 0, 0)
            try:
                a = np.zeros((h, w, 4), np.float32)
                one(a, name, t)
                if inside[1:]:
                    several(a, inside[1:], cutting)
                box = USED.box
            finally:
                USED.box = keep
            x0, y0, x1, y1 = box
            if x0 >= x1 or y0 >= y1:
                continue
            part = a[y0:y1, x0:x1] * cover(row, name, box)[:, :, None]
            mark(*box)
            blend_into(canvas[y0:y1, x0:x1], part, part[:, :, 3], row.get("blend", "normal") if not inside[1:] else "normal")

    several(canvas, scene.order)
    return canvas


def under(scene, name):
    """Whether a layer lies inside one that only cuts out another."""
    row = scene.layers[name]
    while row is not None:
        if row["id"] in scene.hidden:
            return True
        row = scene.layers.get(row.get("parent"))
    return False


def stopped(t, hits):
    """Hit-stop. The clock stands still for a moment at each hit and then catches up.

    With catch 0 it does not catch up, and everything after the hit comes later."""
    out = t
    for h in sorted(hits, key=lambda h: h["t"]):
        at, hold = h["t"], h.get("hold", 0.07)
        catch = h.get("catch", 0.25)
        if t < at:
            break
        if t < at + hold:
            return at + (out - t)
        if catch and t < at + hold + catch:  # Faster for a while, until the lost time is made up
            out = at + (t - at - hold) * (hold + catch) / catch + (out - t)
        elif not catch:
            out -= hold
    return out


def clock(scene, t):
    if scene.doc.get("hits"):
        t = stopped(t, scene.doc["hits"])
    length = scene.doc.get("duration")
    if not length:
        return t
    return t % length if scene.doc.get("loop") else min(t, length)


def moments(scene, ctx):
    """The scene times that one frame shows. More than one with motion blur."""
    n = scene.doc.get("samples", 1)
    step = scene.doc.get("shutter", 180) / 360 / ctx.project["fps"] / n
    if scene.doc.get("hits"):  # The shutter stays open while the clock stands still
        return [clock(scene, ctx.t + i * step) for i in range(n)]
    return [clock(scene, ctx.t) + i * step for i in range(n)]


def shown_at(doc, t):
    """The clip second at which the scene reaches a moment, after all stops before it."""
    hits = doc.get("hits")
    if not hits:
        return t
    lo, hi = 0.0, t + sum(h.get("hold", 0.07) for h in hits) + 1e-3
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if stopped(mid, hits) >= t - 1e-9 else (mid, hi)
    return hi


def render(ctx):
    scene = load(ctx.project, ctx.clip["scene"])
    USED.box = ctx.w, ctx.h, 0, 0
    parts = [paint(scene, ctx, t) for t in moments(scene, ctx)]
    n = len(parts)
    x0, y0, x1, y1 = USED.box
    if x0 >= x1 or y0 >= y1:
        return None
    parts = [a[y0:y1, x0:x1] for a in parts]
    canvas = sum(parts) / np.float32(n) if n > 1 else parts[0]
    out = to_bytes(canvas)
    whole = (x1 - x0, y1 - y0) == (ctx.w, ctx.h)
    if whole and cv.minMaxLoc(cv.extractChannel(canvas, 3))[0] >= 0.999:
        cv.insertChannel(np.full(out.shape[:2], 255, np.uint8), out, 3)
        return out
    return Tile(out, x0, y0, flat=True)  # Colour is multiplied by alpha already


@lru_cache(16)
def state(scene, t):
    """Everything that shapes the picture at one moment, or None where that is hard to say."""
    names = scene.names(t)

    def now(v):
        if isinstance(v, dict):
            if any(k in v for k in KINDS):
                return value(v, t, names)
            return {k: now(x) for k, x in v.items()}
        return [now(x) for x in v] if isinstance(v, list) else v

    out = [scene.camera(t, names), value_back(scene.doc, t, names)]
    for name in scene.order:
        row = scene.layers[name]
        kind = row["type"]
        if kind in ("particles", "trail", "figure", "rig", "scene"):
            return None
        part = [row.get("in", 0) <= t < row.get("out", math.inf)]
        part += [[k, now(v)] for k, v in row.items() if k not in ("children", "keys", "mask", "parts")]
        if "write" in row:
            spec = {"time": row["write"]} if isinstance(row["write"], (int, float)) else row["write"]
            long, now_ = spec.get("time", 1.2), t - spec.get("at", row.get("in", 0))
            part.append([min(max(0, now_), long), min(max(0, t - spec["back"]), spec.get("over", long)) if spec.get("back") else 0])
        if "mask" in row:
            part.append(now({k: v for k, v in row["mask"].items() if k != "keys"}))
        if "keys" in row:  # A shape that changes into others
            part.append(min(max(t, row["keys"][0][0]), row["keys"][-1][0]))
        if any(k in row for k in ("enter", "leave", "attach")):
            part.append([v if isinstance(v, float) else v.tolist() for v in scene.world(name, t, names)[:2]])
        if row.get("repeat", {}).get("delay") or "keys" in row.get("mask", {}):
            part.append(t)  # Depends on several moments, so every one is drawn
        if kind == "text":
            face = typeface(scene, row, t, names)
            part.append(text_clock(*face))
            if "count" in row:
                part.append(face[0]["text"])
            if "letters" in row:
                spec = row["letters"]
                done = spec.get("at", 0) + spec.get("each", 0.04) * len(str(row["text"])) + spec.get("time", 0.45)
                part.append(min(max(0, t - row.get("in", 0)), done))
        out.append(part)
    return json.dumps(out, default=float)


def identity(ctx):
    """Equal answers mean equal pictures, so a scene that holds still is drawn once."""
    scene = load(ctx.project, ctx.clip["scene"])
    end = scene.doc.get("duration")
    if end and not scene.doc.get("loop") and not scene.doc.get("hits") and ctx.t >= end:
        return "end"
    t, *more = moments(scene, ctx)
    key = state(scene, t)
    # Every moment that the shutter averages must be the same
    return None if key and any(state(scene, u) != key for u in more) else key


# ---------------------------------------------------------------- validation


def validate(doc):
    """Check a scene completely before it is stored."""
    if not isinstance(doc, dict) or not isinstance(doc.get("layers"), list):
        raise ValueError("A scene is an object with a layers list")
    extra = set(doc) - set(TOP)
    if extra:
        raise ValueError(f"Unknown scene fields {sorted(extra)}. Allowed: {TOP}")
    size = doc.get("size", [1920, 1080])
    if len(size) != 2 or not all(2 <= v <= 8192 for v in size):
        raise ValueError("Scene size must be 2..8192")
    if not 1 <= doc.get("samples", 1) <= LIMITS["samples"]:
        raise ValueError(f"samples must be 1..{LIMITS['samples']}")
    scene = Scene(json.loads(json.dumps(doc, allow_nan=False)))
    names = scene.names(0.37)
    back = doc.get("background")
    for c in back["gradient"] if isinstance(back, dict) else [back] if back else []:
        color(c)
    for k, v in doc.get("camera", {}).items():
        if k not in ("x", "y", "z", "zoom", "rotation", "impacts"):
            raise ValueError(f"Unknown camera field '{k}'")
        if k != "impacts":
            check(v, names, "camera." + k)
    for name in scene.order:
        row = scene.layers[name]
        kind = row.get("type")
        if kind not in TYPES:
            raise ValueError(f"Layer '{name}' needs a type from {TYPES}")
        unknown = set(row) - set(COMMON) - set(FIELDS[kind])
        if unknown:
            raise ValueError(f"Layer '{name}' has unknown fields {sorted(unknown)}")
        for k in "x y z rotation scale sx sy skew opacity width blur w h radius rx ry".split():
            if k in row:
                check(row[k], names, f"{name}.{k}")
        if "trim" in row:
            keys = row["trim"].get("keys", []) if isinstance(row["trim"], dict) else []
            if len({isinstance(k[1], list) for k in keys if len(k) > 1}) > 1:
                raise ValueError(f"{name}.trim: the keys are all single numbers, or all [from, to]")
            check(row["trim"], names, f"{name}.trim")
            try:
                for v in [value(row["trim"], 0.37, names), *(k[1] for k in keys)]:
                    share(v)
            except ValueError as exc:
                raise ValueError(f"{name}.trim: {exc}") from None
        if row.get("blend", "normal") not in MULTIPLY:
            raise ValueError(f"{name}.blend is normal, add or screen")
        for k in ("fill", "stroke"):
            v = row.get(k)
            for c in (
                v["gradient"]
                if isinstance(v, dict) and "gradient" in v
                else [v]
                if isinstance(v, str)
                else []
            ):
                color(c)
        if kind == "formula":
            if not isinstance(row.get("tex"), str) or not isinstance(row.get("parts"), list) or not row["parts"]:
                raise ValueError(f"Formula '{name}' needs tex, for example \"e^{{i\\\\pi}} + 1 = 0\"")
            spec = row.get("write", 1)
            if isinstance(spec, dict) and (set(spec) - {"at", "time", "back", "over"} or not all(isinstance(v, (int, float)) for v in spec.values())) or not isinstance(spec, (int, float, dict)):
                raise ValueError(f"{name}.write is a number of seconds, or has at, time, back (when it vanishes) and over (how long that takes)")
            flatten(row["parts"][0])
        if kind == "path" and not ("d" in row or "keys" in row):
            raise ValueError(f"Path '{name}' needs d or keys")
        if kind == "path":
            [flatten(k[1]) for k in row["keys"]] if "keys" in row else flatten(row["d"])
        if (
            kind in ("text", "image")
            and {"text": "text", "image": "asset"}[kind] not in row
        ):
            raise ValueError(f"Layer '{name}' is incomplete")
        if kind == "trail" and row.get("of") not in scene.layers:
            raise ValueError(f"Trail '{name}' follows an unknown layer")
        if kind == "particles":
            most = row.get("life", 1)
            most = max(most) if isinstance(most, list) else most
            burst = sum(int(b.get("count", 40)) for b in row.get("burst", []))
            if row.get("rate", 0) * most + burst > LIMITS["particles"]:
                raise ValueError(
                    f"Emitter '{name}' exceeds {LIMITS['particles']} live particles"
                )
        for key in ("enter", "leave"):
            if key in row:
                spec = row[key]
                if not isinstance(spec, dict) or set(spec) - {"how", "at", "time", "feel", "x", "y", "scale", "rotation"} or spec.get("how", "fade") not in HOW:
                    raise ValueError(f"{name}.{key} has how ({', '.join(HOW)}), at, time, feel, x, y, scale and rotation")
                rig.known(spec.get("feel"))
        if "repeat" in row:
            spec = row["repeat"]
            if not isinstance(spec, dict) or set(spec) - {"count", "x", "y", "rotation", "scale", "opacity", "delay", "circle", "upright"} or not 1 <= spec.get("count", 0) <= LIMITS["copies"]:
                raise ValueError(f"{name}.repeat has count up to {LIMITS['copies']}, x, y, rotation, scale, opacity, delay, circle and upright")
            if kind in ("group", "particles", "trail"):
                raise ValueError(f"{name}.repeat works on shapes, text, images, figures, rigs and scenes. Put a group into a scene of its own")
        if "matte" in row:
            spec = row["matte"]
            if not isinstance(spec, dict) or set(spec) - {"layer", "mode", "invert"} or spec.get("layer") not in scene.layers or spec.get("mode", "alpha") not in ("alpha", "luma"):
                raise ValueError(f"{name}.matte has the layer that cuts it out, mode alpha or luma, and invert")
            if name in scene.family(spec["layer"]) or spec["layer"] in scene.family(name):
                raise ValueError(f"{name}.matte cannot be part of the layer itself")
        if "mask" in row:
            spec = row["mask"]
            if not isinstance(spec, dict) or spec.get("type", "rect") not in SHAPES or set(spec) - {"type", "feather", "invert", "x", "y", "rotation", "scale", "sx", "sy", *FIELDS[spec.get("type", "rect")]}:
                raise ValueError(f"{name}.mask is a rect, ellipse, polygon or path with feather and invert")
            shape_lines(scene, {"type": "rect", **spec}, 0.37, names)
            check(spec.get("feather", 0), names, f"{name}.mask.feather")
        if "attach" in row:
            spec = row["attach"]
            if not isinstance(spec, dict) or set(spec) - {"to", "joint", "orient"} or not {"to", "joint"} <= set(spec):
                raise ValueError(f"{name}.attach has to, joint and orient")
            limb(scene, spec["to"], spec["joint"], 0.37, names)
        if "count" in row:
            spec = row["count"]
            keys = spec.get("keys") if isinstance(spec, dict) else None
            number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
            if not isinstance(spec, dict) or set(spec) - {"from", "to", "keys", *COUNT} or not (number(spec.get("to")) or keys):
                raise ValueError(f"{name}.count has from, to, at, time, feel, decimals, group and point, or keys [[second, value], ...]")
            if keys is not None and not (isinstance(keys, list) and all(isinstance(k, list) and len(k) == 2 and all(map(number, k)) for k in keys) and all(b[0] > a[0] for a, b in zip(keys, keys[1:]))):
                raise ValueError(f"{name}.count.keys is a list of [second, value] with rising seconds")
            if not all(number(spec.get(k, 0)) for k in ("from", "at", "time")) or not isinstance(spec.get("decimals", 0), int) or not 0 <= spec.get("decimals", 0) <= 6:
                raise ValueError(f"{name}.count: from, at and time are numbers, decimals goes from 0 to 6")
            ease(0.5, spec.get("feel", "linear"))
        if "letters" in row:
            spec = row["letters"]
            if not isinstance(spec, dict) or set(spec) - {"from", "each", "time", "at", "feel", "unit", "order", "seed"} or set(spec.get("from", {})) - {"x", "y", "scale", "rotation", "opacity"}:
                raise ValueError(f"{name}.letters has from (x, y, scale, rotation, opacity), each, time, at, feel, unit, order and seed")
            if spec.get("unit", "char") not in ("char", "word", "line") or spec.get("order", "forward") not in ("forward", "backward", "middle", "edges", "random"):
                raise ValueError(f"{name}.letters: unit is char, word or line. order is forward, backward, middle, edges or random")
            rig.known(spec.get("feel"))
        if kind == "scene" and (not isinstance(row.get("scene"), str) or not 0 < row.get("speed", 1) <= 100):
            raise ValueError(f"Layer '{name}' needs the name of a scene, and a speed above 0")
        if kind == "rig":
            try:
                rig.check(row)
                for spec in row.get("ik", []):
                    if spec["target"].get("layer", name) != name and spec["target"]["layer"] not in scene.layers:
                        raise ValueError(f"ik aims at an unknown layer '{spec['target']['layer']}'")
                skeleton(scene, row, 0.1)
            except RecursionError:
                raise ValueError(f"Rig '{name}' aims at something that hangs on the rig itself") from None
            except (KeyError, TypeError, IndexError) as exc:
                raise ValueError(f"Rig '{name}' is malformed: {type(exc).__name__} {exc}") from None
            except ValueError as exc:
                raise ValueError(f"Rig '{name}': {exc}") from None
        if kind == "figure":
            for step in row.get("motion", []):
                if len(step) > 2 and isinstance(step[2], dict):
                    rig.known(step[2].get("feel"))
            try:
                figure.solve(row, 0.1, rows_for(scene, row))
            except KeyError as exc:
                raise ValueError(
                    f"Figure '{name}' uses unknown pose or channel {exc}"
                ) from None
        scene.world(name, 0.37, names)
    for e in doc.get("events", []):
        if not isinstance(e.get("t"), (int, float)):
            raise ValueError("Events need a numeric t")
    for e in doc.get("hits", []):
        if not isinstance(e, dict) or set(e) - {"t", "hold", "catch"} or not all(isinstance(e.get(k, 0), (int, float)) and 0 <= e.get(k, 0) <= 1e4 for k in ("t", "hold", "catch")) or "t" not in e:
            raise ValueError("hits have t, hold and catch in seconds")
    return scene


def inside(p, name):
    """The names of a scene and of every scene that it shows."""
    out, todo = [], [name]
    while todo:
        k = todo.pop()
        if k in out or k not in p.get("scenes", {}):
            continue
        out.append(k)

        def walk(rows):
            for row in rows:
                if row.get("type") == "scene":
                    todo.append(row.get("scene"))
                walk(row.get("children", []))

        walk(p["scenes"][k].get("layers", []))
    return out


def nested(p, name, seen=()):
    """Refuse a scene that contains itself, or one that does not exist."""
    if name in seen:
        raise ValueError(f"Scene '{name}' contains itself")
    if len(seen) > LIMITS["nested"]:
        raise ValueError(f"Scenes can be nested {LIMITS['nested']} deep")
    if name not in p.get("scenes", {}):
        raise ValueError(f"Unknown scene '{name}'")

    def walk(rows):
        for row in rows:
            if row.get("type") == "scene":
                nested(p, row["scene"], (*seen, name))
            walk(row.get("children", []))

    walk(p["scenes"][name].get("layers", []))


def events(doc):
    """Authored events plus impacts and bursts, in time order."""
    out = [
        dict(t=e["t"], name=e.get("name", "event"), strength=e.get("strength", 1))
        for e in doc.get("events", [])
    ]
    scene = Scene(doc)
    for row in scene.layers.values():
        out += [
            dict(t=h["t"], name=row["id"] + "_impact", strength=h.get("power", 1))
            for h in row.get("impacts", [])
        ]
        out += [
            dict(t=b["t"], name=row["id"] + "_burst", strength=1)
            for b in row.get("burst", [])
        ]
    return sorted(out, key=lambda e: e["t"])
