import cv2 as cv, numpy as np, math, os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from PIL import ImageColor
from .model import safe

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


TONE = ("highlights", "shadows", "whites", "blacks")
POINTWISE = (
    "exposure contrast brightness temperature tint saturation vibrance fade "
    "wheels curves hsl lut"
).split() + list(TONE)
TIMED_EFFECTS = ("vhs", "shake", "flash", "grain")


def graded(c):
    """Whether grade() can change pixels beyond clipping to 0..1."""
    return any(k in c for k in POINTWISE) or any(c.get(k) for k in EFFECTS)


@lru_cache(8)
def atlas(path, stamp):
    """Blue slices stacked vertically so two bilinear reads give a trilinear one."""
    table, lo, hi = lut(path)
    n = len(table)
    return table.reshape(n * n, n, 3), lo, hi, n


def triple(plane):
    return cv.merge([plane] * 3)


def apply_lut(x, path):
    return through(x, *atlas(path, path.stat().st_mtime_ns))


def through(x, sheet, lo, hi, n):
    """Look colours up in a table of n x n x n."""
    # Operations avoid broadcasting over the short colour axis, which is slow.
    k = (n - 1) / (hi - lo)
    pos = cv.transform(x, np.float32(np.c_[np.diag(k), -lo * k]))
    r, g, b = [np.clip(p, 0, n - 1) for p in cv.split(pos)]
    low = np.minimum(np.floor(b), n - 2)
    part = b - low
    row = g + low * n
    near, far = [
        cv.remap(sheet, r, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        for y in (row, row + n)
    ]
    return cv.blendLinear(near, far, 1 - part, part)


@lru_cache(4)
def falloff(w, h, strength):
    y, x = np.ogrid[:h, :w]
    edge = ((y / h - 0.5) ** 2 + (x / w - 0.5) ** 2) * 2
    return triple(np.float32(sat(1 - strength * edge)))


@lru_cache(2)
def noise(w, h):
    return np.random.default_rng(238).standard_normal(
        (h + 97, w + 89, 3), dtype=np.float32
    )


def soft(x, r):
    """Gaussian blur. Wide kernels run on a reduced image."""
    k = shrinking(r)
    h, w = x.shape[:2]
    if k == 1 or min(h, w) < 16 * k:
        return blur(x, r)
    small = cv.resize(x, (w // k, h // k), interpolation=cv.INTER_AREA)
    return cv.resize(blur(small, r / k), (w, h), interpolation=cv.INTER_LINEAR)


def offset(x, dx=0, dy=0):
    """Displace a picture and extend its edge rather than wrapping around."""
    h, w = x.shape[:2]
    if dx:
        x = x[:, np.clip(np.arange(w) - dx, 0, w - 1)]
    return x[np.clip(np.arange(h) - dy, 0, h - 1)] if dy else x


GRAY = np.float32([0.299, 0.587, 0.114])


POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 4), "grade")
STRIP = 48


def strip(width, size=12):
    """Rows to work on at a time, so that one array of them stays under 400 kB.

    Larger ones leave the fast memory of the processor. Measured, 16 rows of 1080p colour
    take 17 ms for a whole picture and 48 rows take 47. size is the bytes of one pixel.
    """
    return max(4, min(64, 400_000 // max(1, width * size)))


def to_bytes(x):
    """0..1 to 0..255 with rounding and clipping. Five times as fast as convertScaleAbs."""
    return cv.addWeighted(x, 255, x, 0, 0, dtype=cv.CV_8U)


def grade(x, c, t, root):
    """Colour, then spatial effects. Input is float32 RGB and may be modified."""
    if any(k in c for k in POINTWISE):
        h, w = x.shape[:2]
        spatial = any(c.get(k) for k in EFFECTS)
        if h * w > 150_000:
            # Cache-sized strips avoid large temporaries and use every core.
            out, rows = np.empty_like(x), strip(w)

            def work(y):
                part = points(x[y : y + rows], c, root)
                out[y : y + rows] = part if spatial else sat(part)

            list(POOL.map(work, range(0, h, rows)))
            x = out
            if not spatial:
                return out
        else:
            x = points(x, c, root)
    if any(c.get(k) for k in EFFECTS):
        x = effects(np.ascontiguousarray(x, np.float32), c, t)
        return np.clip(x, 0, 1, out=x)
    return sat(x)


LOCAL = ("flash", "vignette", "grain")  # Need no neighbouring pixels
UNIT = np.float32(1 / 255)


def picture(a, c, t, root):
    """Grade an opaque 8-bit RGBA picture. The common paths never leave the cache."""
    h, w = a.shape[:2]
    busy = [k for k in EFFECTS if c.get(k)]
    colour = any(k in c for k in POINTWISE)
    reach = shrinking(c.get("glow", 0)) if "glow" in busy else 1
    soft_glow = reach > 1 and not (h % reach or w % reach) and min(h, w) >= 16 * reach
    easy = {*LOCAL, "glow"} if soft_glow else set(LOCAL)
    rows = strip(w)
    if set(busy) - easy or "luma" in c.get("curves", {}):
        x = np.empty((h, w, 3), np.float32)
        for y in range(0, h, rows):
            np.multiply(cv.cvtColor(a[y : y + rows], cv.COLOR_RGBA2RGB), UNIT, out=x[y : y + rows])
        x = grade(x, c, t, root)
        out = np.empty_like(a)
        for y in range(0, h, rows):
            cv.cvtColor(to_bytes(x[y : y + rows]), cv.COLOR_RGB2RGBA, dst=out[y : y + rows])
        return out
    out, high = np.empty_like(a), max(1, rows // reach) * reach
    kept = np.empty((h, w, 3), np.float32) if soft_glow and colour else None
    light = np.empty((h // reach, w // reach, 3), np.float32) if soft_glow else None

    def graded_rows(y):
        x = cv.cvtColor(a[y : y + high], cv.COLOR_RGBA2RGB) * UNIT
        return points(x, c, root) if colour else x

    def collect(y):
        """Bright parts of some rows, reduced. The blur needs all of them first."""
        x = graded_rows(y)
        if kept is not None:
            kept[y : y + high] = x
        part = np.maximum(x - np.float32(0.5), 0)
        size = (w // reach, len(part) // reach)
        light[y // reach : y // reach + size[1]] = cv.resize(part, size, interpolation=cv.INTER_AREA)

    if soft_glow:
        list(POOL.map(collect, range(0, h, high)))
        light = blur(light, c["glow"] / reach)

    def work(y):
        x = graded_rows(y) if kept is None else kept[y : y + high]
        if soft_glow:
            # One spare row on each side makes the enlargement equal to that of the whole.
            first, last = max(0, y // reach - 1), min(len(light), (y + len(x)) // reach + 1)
            part = light[first:last]
            part = cv.resize(part, (w, len(part) * reach), interpolation=cv.INTER_LINEAR)
            x = cv.add(x, part[y - first * reach :][: len(x)])
        if "flash" in busy:
            x = x + np.float32(c["flash"] * max(0, math.cos(t * 16)) ** 10)
        if "vignette" in busy:
            x = cv.multiply(x, falloff(w, h, c["vignette"])[y : y + high])
        if "grain" in busy:
            field, dy, dx = grain(w, h, t)
            x = cv.scaleAdd(field[dy + y : dy + y + len(x), dx : dx + w], c["grain"], x)
        cv.cvtColor(to_bytes(x), cv.COLOR_RGB2RGBA, dst=out[y : y + high])

    list(POOL.map(work, range(0, h, high)))
    return out


def shrinking(r):
    """How much smaller a picture may be for a blur of this radius."""
    k = 1
    while r / (2 * k) >= 4:
        k *= 2
    return k


def grain(w, h, t):
    j = abs(int(t * 10000)) * 2654435761 % 2**32
    return noise(w, h), j % 97, j // 97 % 89


def bright(x, level, r):
    """Blurred light above a level. Works on a reduced picture when the blur is wide."""
    k = shrinking(r)
    h, w = x.shape[:2]
    if k == 1 or min(h, w) < 16 * k or h % k or w % k:
        return soft(np.maximum(x - np.float32(level), 0), r)
    small = np.empty((h // k, w // k, x.shape[2]), np.float32)
    step = max(1, strip(w) // k) * k
    for y in range(0, h, step):
        part = cv.max(cv.subtract(x[y : y + step], (level,) * 4), 0)
        cv.resize(
            part, (w // k, len(part) // k), dst=small[y // k : (y + len(part)) // k],
            interpolation=cv.INTER_AREA,
        )  # fmt: skip
    return cv.resize(blur(small, r / k), (w, h), interpolation=cv.INTER_LINEAR)


@lru_cache(64)
def matrix(exposure, contrast, brightness, temperature, tint, saturation):
    """Consecutive affine colour operations as one matrix, or None if they change nothing."""
    m, bias = np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
    if exposure is not None:
        m = m * 2**exposure
    if contrast is not None:
        k = 1 + contrast / 100
        m, bias = m * k, bias * k + 0.5 - 0.5 * k
    if brightness is not None:
        bias = bias + brightness / 100
    if temperature is not None or tint is not None:
        q = temperature or 0
        bias = bias + np.float32([q, -(tint or 0), -q]) / 400
    if saturation is not None:
        k = 1 + saturation / 100
        mix = np.eye(3, dtype=np.float32) * k + (1 - k) * GRAY
        m, bias = mix @ m, mix @ bias
    if np.array_equal(m, np.eye(3)) and not bias.any():
        return None
    return np.float32(np.c_[m, bias])


AFFINE = "exposure contrast brightness temperature tint".split()


def points(x, c, root):
    """Per-pixel colour operations in fixed order."""
    tone = any(k in c for k in TONE)
    level = c.get("saturation") if "vibrance" not in c and not tone else None
    m = matrix(*(c.get(k) for k in AFFINE), level)
    if m is not None:
        x = cv.transform(x, m)
    if "vibrance" in c or tone:
        y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
        k = np.full_like(y, 1 + c.get("saturation", 0) / 100)
        if "vibrance" in c:
            r, g, b = cv.split(x)
            spread = cv.max(cv.max(r, g), b) - cv.min(cv.min(r, g), b)
            k += (1 - spread) * np.float32(c["vibrance"] / 100)
        add = y * (1 - k)
        inverse = 1 - y
        for name, value, power in (
            ("highlights", y, 2),
            ("shadows", inverse, 2),
            ("whites", y, 6),
            ("blacks", inverse, 6),
        ):
            if name in c:
                f = value * value
                f = f * f * f if power == 6 else f
                add += f * np.float32(c[name] / 100)
        x = cv.add(cv.multiply(x, triple(k)), triple(add))
    if "fade" in c:
        x = x * (1 - c["fade"] / 100) + c["fade"] / 200
    if "wheels" in c:
        lift, gamma, gain = np.float32(c["wheels"])
        x = sat(x * gain + lift) ** (1 / np.maximum(0.01, gamma))
    if c.get("curves"):
        x = x.copy()
    for ch, points in c.get("curves", {}).items():
        if ch == "luma":
            y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
            x += np.float32(np.interp(y, *zip(*points)) - y)[:, :, None]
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
        y = apply_lut(x, safe(root / "luts", c["lut"]))
        k = c.get("intensity", 1)
        x = y if k == 1 else cv.addWeighted(x, 1 - k, y, k, 0)
    return x


def effects(x, c, t):
    """Neighbourhood effects in fixed order."""
    h, w = x.shape[:2]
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
            x = soft(x, v)
        if k == "glow":
            x = cv.add(x, bright(x, 0.5, v))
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
            x = np.stack([offset(x[:, :, i], (i - 1) * n) for i in range(3)], 2)
        if k == "vhs":
            x[::2] *= 0.8
            x = offset(x, int(v * math.sin(t * 91)))
        if k == "shake":
            x = offset(x, int(v * math.cos(t * 45)), int(v * math.sin(t * 64)))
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
            field, dy, dx = grain(w, h, t)
            x = cv.scaleAdd(field[dy : dy + h, dx : dx + w], v, x, dst=x)
        if k in ("sharpen", "clarity"):
            x = x + (x - blur(x, 1 if k == "sharpen" else 7)) * np.float32(v)
        if k == "edges":
            x = x + abs(cv.Laplacian(x, cv.CV_32F)) * v
        if k == "halation":
            x[:, :, 0] += soft(np.maximum(x[:, :, 0] - 0.6, 0), n)
        if k in ("vignette", "halftone"):
            if k == "vignette":
                x = cv.multiply(x, falloff(w, h, v), dst=x)
            else:
                y, z = np.ogrid[:h, :w]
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
        a = soft(a, c["feather"])
    return 255 - a if c.get("invert") else a
