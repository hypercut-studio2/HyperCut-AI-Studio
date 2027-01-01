"""Frozen 0.2 implementation kept only as a pixel reference for regression tests."""
import cv2 as cv, numpy as np, math
from functools import lru_cache
from PIL import ImageColor
from engine.model import safe

BLENDS = "normal multiply screen overlay softlight hardlight darken lighten dodge burn difference exclusion hue saturation color luminosity".split()
EFFECTS = "lens blur glow motion radial aberration vhs shake flash vignette pixelate halftone halation edges grid grain sharpen clarity".split()
SHAPES = "rectangle circle star heart linear mirror polygon arrow progress".split()
COLORS = dict(
    red=0, orange=30, yellow=60, green=120, aqua=180, blue=240, purple=270, magenta=310
)


def rgb(s):
    return ImageColor.getcolor(s, "RGB")


def sat(x):
    return np.clip(x, 0, 1)


def blur(x, r):
    return cv.GaussianBlur(x, (0, 0), max(0.01, float(r)))


def blend(a, b, m):
    if m == "normal":
        return b
    if m == "multiply":
        return a * b
    if m == "screen":
        return a + b - a * b
    if m == "difference":
        return abs(a - b)
    if m == "exclusion":
        return a + b - 2 * a * b
    if m == "darken":
        return np.minimum(a, b)
    if m == "lighten":
        return np.maximum(a, b)
    if m == "dodge":
        return sat(a / np.maximum(1 - b, 1e-6))
    if m == "burn":
        return 1 - sat((1 - a) / np.maximum(b, 1e-6))
    if m == "hardlight":
        return blend(b, a, "overlay")
    if m == "overlay":
        return np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
    if m == "softlight":
        return np.where(
            b < 0.5,
            a - (1 - 2 * b) * a * (1 - a),
            a
            + (2 * b - 1)
            * (np.where(a <= 0.25, ((16 * a - 12) * a + 4) * a, np.sqrt(a)) - a),
        )
    h = cv.cvtColor(a, cv.COLOR_RGB2HLS)
    k = cv.cvtColor(b, cv.COLOR_RGB2HLS)
    for i in {"hue": [0], "saturation": [2], "color": [0, 2], "luminosity": [1]}[m]:
        h[:, :, i] = k[:, :, i]
    return cv.cvtColor(h, cv.COLOR_HLS2RGB)


@lru_cache(8)
def lut(path):
    import shlex

    values = []
    n = 0
    bounds = {
        "DOMAIN_MIN": np.zeros(3, np.float32),
        "DOMAIN_MAX": np.ones(3, np.float32),
    }
    for line in path.read_text().splitlines():
        a = shlex.split(line, comments=True)
        if a and a[0] in bounds:
            bounds[a[0]] = np.float32(a[1:])
            continue
        if not a or a[0] == "TITLE":
            continue
        if a[0] == "LUT_3D_SIZE":
            n = int(a[1])
            continue
        values.append(list(map(float, a)))
    lo, hi = bounds.values()
    if n < 2 or np.any(hi <= lo):
        raise ValueError("Invalid LUT dimensions or domain")
    return np.array(values, np.float32).reshape(n, n, n, 3), lo, hi


def grade(x, c, t, root):
    h, w = x.shape[:2]
    if "exposure" in c:
        x = x * 2 ** c["exposure"]
    if "contrast" in c:
        x = (x - 0.5) * (1 + c["contrast"] / 100) + 0.5
    if "brightness" in c:
        x = x + c["brightness"] / 100
    if "temperature" in c or "tint" in c:
        q = c.get("temperature", 0)
        x = x + np.float32([q, -c.get("tint", 0), -q]) / 400
    if any(
        k in c
        for k in ("highlights", "shadows", "blacks", "whites", "saturation", "vibrance")
    ):
        y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)[:, :, None]
        x = y + (x - y) * (
            1
            + (
                c.get("saturation", 0)
                + c.get("vibrance", 0) * (1 - np.ptp(x, axis=2, keepdims=True))
            )
            / 100
        )
        for k, f in zip(
            ["highlights", "shadows", "whites", "blacks"],
            [y**2, (1 - y) ** 2, y**6, (1 - y) ** 6],
        ):
            if k in c:
                x += f * c[k] / 100
    if "fade" in c:
        x = x * (1 - c["fade"] / 100) + c["fade"] / 200
    if "wheels" in c:
        lift, gamma, gain = np.float32(c["wheels"])
        x = sat(x * gain + lift) ** (1 / np.maximum(0.01, gamma))
    for ch, points in c.get("curves", {}).items():
        if ch == "luma":
            y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
            x += (np.interp(y, *zip(*points)) - y)[:, :, None]
            continue
        z = x if ch == "rgb" else x[:, :, "rgb".index(ch)]
        z[:] = np.interp(z, *zip(*points))
    if "hsl" in c:
        z = cv.cvtColor(sat(x), cv.COLOR_RGB2HLS)
        hue = z[:, :, 0].copy()
        for name, (a, b, d) in c["hsl"].items():
            amt = sat(1 - abs((hue - COLORS[name] + 180) % 360 - 180) / 40)
            z[:, :, 0] = (z[:, :, 0] + a * amt) % 360
            z[:, :, 2] = sat(z[:, :, 2] * (1 + b * amt / 100))
            z[:, :, 1] = sat(z[:, :, 1] + d * amt / 100)
        x = cv.cvtColor(z, cv.COLOR_HLS2RGB)
    if "lut" in c:
        table, start, end = lut(safe(root / "luts", c["lut"]))
        n = len(table)
        pos = sat((x - start) / (end - start)) * (n - 1)
        low = np.minimum(pos.astype(int), n - 2)
        f = pos - low
        y = np.zeros_like(x)
        for i in np.ndindex(2, 2, 2):
            r, g, b = np.moveaxis(low + i, 2, 0)
            y += table[b, g, r] * np.prod(np.where(i, f, 1 - f), axis=2, keepdims=True)
        x += (y - x) * c.get("intensity", 1)
    for k in EFFECTS:
        v = c.get(k, 0)
        if not v:
            continue
        n = max(1, int(abs(v)))
        if k == "lens":
            kernel = cv.getStructuringElement(
                cv.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1)
            ).astype(np.float32)
            x = cv.filter2D(x, -1, kernel / kernel.sum())
        if k == "blur":
            x = blur(x, v)
        if k == "glow":
            x = x + blur(np.maximum(x - 0.5, 0), v)
        if k == "motion":
            x = cv.blur(x, (n, 1))
        if k == "radial":
            x = (
                sum(
                    cv.warpAffine(
                        x,
                        cv.getRotationMatrix2D((w / 2, h / 2), 0, 1 + v * j / 500),
                        (w, h),
                    )
                    for j in range(6)
                )
                / 6
            )
        if k == "aberration":
            x = np.stack([np.roll(x[:, :, i], (i - 1) * n, 1) for i in range(3)], 2)
        if k == "vhs":
            x[::2] *= 0.8
            x = np.roll(x, int(v * math.sin(t * 91)), 1)
        if k == "shake":
            x = np.roll(
                x, (int(v * math.sin(t * 64)), int(v * math.cos(t * 45))), (0, 1)
            )
        if k == "flash":
            x = x + v * max(0, math.cos(t * 16)) ** 10
        if k == "pixelate":
            x = cv.resize(
                cv.resize(x, (max(1, w // n), max(1, h // n))),
                (w, h),
                interpolation=cv.INTER_NEAREST,
            )
        if k == "grid":
            x = cv.resize(
                np.tile(cv.resize(x, (max(1, w // n), max(1, h // n))), (n, n, 1)),
                (w, h),
            )
        if k == "grain":
            x = (
                x
                + np.random.default_rng(abs(int(t * 10000))).standard_normal(
                    x.shape, dtype=np.float32
                )
                * v
            )
        if k in ("sharpen", "clarity"):
            x = x + (x - blur(x, 1 if k == "sharpen" else 7)) * v
        if k == "edges":
            x = x + abs(cv.Laplacian(x, cv.CV_32F)) * v
        if k == "halation":
            x[:, :, 0] += blur(np.maximum(x[:, :, 0] - 0.6, 0), n)
        if k in ("vignette", "halftone"):
            y, z = np.ogrid[:h, :w]
            if k == "vignette":
                x *= sat(1 - v * ((y / h - 0.5) ** 2 + (z / w - 0.5) ** 2) * 2)[
                    :, :, None
                ]
            else:
                x = (
                    x
                    > ((np.sin(y / n * 6.28) + np.cos(z / n * 6.28) + 2) / 4)[
                        :, :, None
                    ]
                ).astype(np.float32)
    return sat(x)


def matte(c, w, h):
    shape = c["mask"]
    a = np.zeros((h, w), np.uint8)
    x, y = int(c.get("mx", 0.5) * w), int(c.get("my", 0.5) * h)
    r = c.get("radius", 0.35)
    u, v = int(c.get("mw", r) * w), int(c.get("mh", r) * h)
    if shape == "circle":
        cv.circle(a, (x, y), int(r * min(w, h)), 255, -1, cv.LINE_AA)
    elif shape == "linear":
        cv.rectangle(a, (x, 0), (w, h), 255, -1)
    elif shape == "mirror":
        cv.rectangle(a, (x - u, 0), (x + u, h), 255, -1)
    elif shape == "polygon":
        cv.fillPoly(a, [np.int32(np.array(c["points"]) * [w, h])], 255)
    elif shape in ("heart", "star"):
        t = np.linspace(0, 2 * math.pi, 200 if shape == "heart" else 10, endpoint=False)
        if shape == "heart":
            X, Y = (
                np.sin(t) ** 3,
                (
                    -13 * np.cos(t)
                    + 5 * np.cos(2 * t)
                    + 2 * np.cos(3 * t)
                    + np.cos(4 * t)
                )
                / 17,
            )
        else:
            d = np.tile([1, 0.42], 5)
            X, Y = d * np.sin(t), -d * np.cos(t)
        cv.fillPoly(a, [np.int32(np.column_stack((x + u * X, y + v * Y)))], 255)
    elif shape == "arrow":
        cv.arrowedLine(a, (x - u, y), (x + u, y), 255, max(1, v // 3))
    else:
        cv.rectangle(
            a,
            (x - u, y - v),
            (x - u + int(2 * u * c.get("progress", 1)), y + v),
            255,
            -1,
        )
    if c.get("angle"):
        a = cv.warpAffine(a, cv.getRotationMatrix2D((x, y), c["angle"], 1), (w, h))
    if c.get("expand"):
        n = int(c["expand"])
        a = (cv.dilate if n > 0 else cv.erode)(
            a, np.ones((abs(n) * 2 + 1,) * 2, np.uint8)
        )
    if c.get("feather"):
        a = blur(a, c["feather"])
    return 255 - a if c.get("invert") else a
