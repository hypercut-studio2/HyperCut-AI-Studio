from pathlib import Path
from functools import lru_cache
import ctypes, io, json, math, re, threading
from collections import OrderedDict
import cv2 as cv
import numpy as np
import freetype, uharfbuzz as hb
from fontTools.ttLib import TTFont
from PIL import Image, ImageColor, ImageFilter, ImageDraw
from .model import safe
from .shaping import visual_runs, fallback_fonts, path_point, animate
from .nodes import bezier
from PIL import ImageChops


DEFAULT_FONTS = ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
# FreeType allows sharing its library between threads only if faces are created
# and destroyed under a lock. Finished tiles are cached outside it.
FACES = threading.RLock()


@lru_cache(24)
def fontdata(root, name):
    for d in [
        root / "fonts",
        Path("C:/Windows/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/System/Library/Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/noto"),
        Path("/usr/share/fonts/opentype/noto"),
    ]:
        for f in (
            [name] if name else DEFAULT_FONTS
        ):
            p = safe(d.resolve(), Path(f).name)
            if p.is_file():
                if p.suffix.lower() in (".woff", ".woff2"):
                    font = TTFont(p)
                    font.flavor = None
                    b = io.BytesIO()
                    font.save(b)
                    return b.getvalue()
                return p.read_bytes()
    from .fonts import locate

    path = locate(root, Path(name).name) if name else None
    if path:
        return path.read_bytes()
    raise ValueError("Upload a font to fonts/ and pass FONT filename")


TEXT_KEYS = """text font size axes style cps tracking spacing wrap leading padding path arc
words span underline strike box radius shadow glows glowcolor strokes color texture gradient
radial inner highlight spans depth align origin stagger cycle fallback unit""".split()
TIMED = "slide pop bounce kinetic spin3d fade rise elastic".split()
ENTRANCE = {"elastic": 0.9}


class Tile:
    """Cropped straight-alpha pixels and their canvas position. Pixels are read-only."""

    __slots__ = ("img", "x", "y", "opaque", "fill", "flat")

    def __init__(self, img, x=0, y=0, opaque=False, fill=None, flat=False):
        self.img, self.x, self.y, self.opaque = img, x, y, opaque
        self.fill = fill  # RGB kept under transparent pixels when expanding
        self.flat = flat  # Colour is already multiplied by alpha, which blends faster

    @property
    def size(self):
        return self.img.shape[:2]

    def straight(self):
        """The same picture with its colour divided by alpha again."""
        if not self.flat:
            return self
        a = cv.max(cv.extractChannel(self.img, 3), 1)
        out = cv.divide(self.img, cv.merge([a, a, a, np.full_like(a, 255)]), scale=255)
        cv.insertChannel(cv.extractChannel(self.img, 3), out, 3)
        return Tile(out, self.x, self.y, self.opaque)

    def full(self, w, h):
        a = self.img
        if (self.x, self.y) == (0, 0) and a.shape[:2] == (h, w):
            return a
        out = np.zeros((h, w, 4), np.uint8)
        if self.fill:
            out[:, :, :3] = self.fill
        x0, y0 = max(0, self.x), max(0, self.y)
        x1, y1 = min(w, self.x + a.shape[1]), min(h, self.y + a.shape[0])
        if x0 < x1 and y0 < y1:
            out[y0:y1, x0:x1] = a[
                y0 - self.y : y1 - self.y, x0 - self.x : x1 - self.x
            ]
        return out


class Drawn(Tile):
    """Multiplied pixels made a few rows at a time, straight into the picture they belong to.

    rows(top, count, black) returns RGBA rows. With black they are finished rows on black.
    """

    __slots__ = ("rows", "step", "area", "made")

    def __init__(self, rows, x, y, w, h, step):
        self.rows, self.step, self.area, self.made = rows, step, (h, w), None
        self.x, self.y, self.opaque, self.fill, self.flat = x, y, False, None, True

    @property
    def size(self):
        return self.area

    @property
    def img(self):
        if self.made is None:
            h, w = self.area
            self.made = np.empty((h, w, 4), np.uint8)
            for top in range(0, h, self.step):
                n = min(self.step, h - top)
                self.made[top : top + n] = self.rows(top, n, False)
        return self.made


class TileCache:
    """Byte-bounded LRU shared by render workers."""

    def __init__(self, limit):
        self.limit, self.size = limit, 0
        self.items, self.lock = OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]

    def put(self, key, tile):
        with self.lock:
            if key not in self.items:
                self.items[key] = tile
                self.size += tile.img.nbytes
                while self.size > self.limit and len(self.items) > 1:
                    self.size -= self.items.popitem(last=False)[1].img.nbytes
        return tile


CACHE = TileCache(160_000_000)


def unit_index(text, i, unit):
    """Position of character i counted in characters, words or lines."""
    if unit == "word":
        return max(0, len(re.findall(r"\S+", text[: i + 1])) - 1)
    if unit == "line":
        return text.count("\n", 0, i + 1)
    return i


def active_word(c, t):
    count = len(c["text"].split())
    if c.get("words"):
        return tuple(k for k, (a, b) in enumerate(c["words"]) if a <= t < b)
    return (int(t * count / c["span"]),)


def text_clock(c, t):
    """The part of time that changes the pixels. Equal clocks mean equal text."""
    style, clock = c.get("style"), 0
    if style == "typewriter":
        clock = min(len(c["text"]), int(t * c.get("cps", 16)))
    elif style in ("wave", "glitch"):
        clock = t
    elif style in TIMED:
        last = unit_index(c["text"], len(c["text"]) - 1, c.get("unit"))
        settled = last * c.get("stagger", 0.045) + ENTRANCE.get(style, 0.28)
        clock = t if c.get("cycle", 0) > 0 or t < settled + 1e-6 else "end"
    return clock, active_word(c, t) if "highlight" in c else 0


def text_key(root, c, t, w, h):
    state = json.dumps(
        [c[k] if k in c else None for k in TEXT_KEYS], default=str, separators=(",", ":")
    )
    return str(root), w, h, state, text_clock(c, t)


def typography_tile(root, c, t, w, h):
    key = text_key(root, c, t, w, h)
    tile = CACHE.get(key)
    if tile is None:
        with FACES:
            tile = CACHE.get(key) or CACHE.put(key, _typography(root, c, t, w, h))
    return tile


def typography(root, c, t, w, h):
    """Full-canvas text layer."""
    return typography_tile(root, c, t, w, h).full(w, h).copy()


def grey(bitmap):
    """Grey picture of a glyph. The library's own accessor copies it number by number."""
    raw = bitmap._FT_Bitmap
    data = ctypes.string_at(raw.buffer, raw.rows * raw.pitch)
    return Image.frombytes("L", (raw.width, raw.rows), data, "raw", "L", raw.pitch)


def letter_mask(root, c):
    """Coverage of plain text at twice SIZE. For effects that paint the letters themselves."""
    with FACES:
        return _typography(root, c, 0, 16, 16, bare=True)


def _typography(root, c, t, w, h, bare=False):
    data = fontdata(root, c.get("font", ""))
    size = max(2, int(c.get("size", 54) * 2))
    face = freetype.Face(io.BytesIO(data))
    face.set_pixel_sizes(0, size)
    font = hb.Font(hb.Face(data))
    font.scale = (size * 64, size * 64)
    if "axes" in c:
        font.set_variations(c["axes"])
        face.set_var_design_coords(
            [
                c["axes"].get(axis.tag, axis.default)
                for axis in face.get_variation_info().axes
            ]
        )
    text = c["text"]
    if c.get("style") == "typewriter":
        text = text[: int(t * c.get("cps", 16))]
    if not text:
        return Tile(np.zeros((1, 1, 4), np.uint8))

    fonts = (
        fallback_fonts(root, c, (face, font), size, fontdata)
        if any(not face.get_char_index(ord(ch)) for ch in text if not ch.isspace())
        else [(face, font)]
    )

    def layout(line):
        if not line:
            return [], 0

        x = 0
        run = []
        for face, glyph, cluster, p in visual_runs(line, fonts):
            run.append((face, glyph, cluster, x + p.x_offset / 64, -p.y_offset / 64))
            x += (
                p.x_advance / 64
                + 2 * c.get("tracking", 0)
                + (2 * c.get("spacing", 0) if line[cluster].isspace() else 0)
            )
        return run, x

    lines = []
    for para in text.split("\n"):
        s = ""
        for word in para.split(" "):
            trial = s + " " + word if s else word
            if s and layout(trial)[1] > 2 * c.get("wrap", w * 0.94):
                lines.append(s)
                s = word
            else:
                s = trial
        lines.append(s)
    # Layout strips the separators, so map glyphs back to the authored string.
    offsets, cursor = [], 0
    for line in lines:
        cursor = max(cursor, text.find(line, cursor))
        offsets.append(cursor)
        cursor += len(line)
    step = int(size * c.get("leading", 1.22))
    pad = int(2 * c.get("padding", 10) + size * 0.5)
    runs = list(map(layout, lines))
    W = max(2, math.ceil(max(r[1] for r in runs)) + 2 * pad)
    H = step * len(lines) + 2 * pad
    if W * H > 120_000_000:
        raise ValueError("Text raster is too large. Reduce SIZE or set WRAP")
    path = None
    if "path" in c:
        W, H = w * 2, h * 2
        path = bezier(c["path"]) * [W, H]
    mask = Image.new("L", (W, H))
    hot = mask.copy()
    spans = [(s, mask.copy()) for s in c.get("spans", [])]
    wordno = 0
    for j, (run, width) in enumerate(runs):
        start = (
            pad
            + (W - 2 * pad - width)
            * {"left": 0, "right": 1, "center": 0.5}[c.get("align", "center")]
        )
        base = int(pad + j * step + size * 0.88)
        words = list(re.finditer(r"\S+", lines[j]))
        for face, glyph, idx, x, y in run:
            face.load_glyph(glyph, freetype.FT_LOAD_RENDER)
            slot = face.glyph
            bm = slot.bitmap
            if not bm.width:
                continue
            a = grey(bm)
            if c.get("style") == "wave":
                y += size * 0.16 * math.sin(7 * t + idx * 0.6)
            y += c.get("arc", 0) * 2 * ((x - width / 2) / max(width / 2, 1)) ** 2
            xy = (
                round(start + x + slot.bitmap_left),
                round(base + y - slot.bitmap_top),
            )
            source = offsets[j] + idx
            # Without UNIT, 0.2 timing applies: the stagger restarts on every line.
            unit = c.get("unit")
            order = unit_index(text, source, unit) if unit else idx
            a, dx, dy = animate(a, c, t, order, size)
            if a is None:
                continue
            if path is not None:
                px, py, angle = path_point(path, x + slot.bitmap_left + a.width / 2)
                a = a.rotate(angle, expand=True, resample=2)
                xy = (round(px - a.width / 2 + dx), round(py - a.height / 2 + dy))
            else:
                xy = (round(xy[0] + dx), round(xy[1] + dy))
            mask.paste(255, xy, a)
            k = wordno + next(
                (i for i, m in enumerate(words) if m.start() <= idx < m.end()), 0
            )
            times = c.get("words")
            active = (
                times[k][0] <= t < times[k][1]
                if times and k < len(times)
                else k == int(t * len(text.split()) / c["span"])
            )
            if active:
                hot.paste(255, xy, a)
            for span, ink in spans:
                if span["from"] <= source < span["to"]:
                    ink.paste(255, xy, a)
        wordno += len(words)
        for key, y in [
            ("underline", base + size * 0.09),
            ("strike", base - size * 0.3),
        ]:
            if c.get(key):
                ImageDraw.Draw(mask).line(
                    (start, y, start + width, y), 255, max(1, size // 18)
                )
    if bare:
        box = mask.getbbox()
        return np.asarray(mask.crop(box)) if box else np.zeros((1, 1), np.uint8)
    out = Image.new("RGBA", (W, H))
    if "box" in c:
        ImageDraw.Draw(out).rounded_rectangle(
            (0, 0, W - 1, H - 1), int(2 * c.get("radius", 12)), fill=c["box"]
        )

    def layer(color, m, x=0, y=0):
        im = Image.new("RGBA", out.size, color)
        im.putalpha(m.point(lambda n: n * ImageColor.getcolor(color, "RGBA")[3] / 255))
        out.alpha_composite(im, (int(2 * x), int(2 * y)))

    for shadow in [*c.get("glows", []), *([c["shadow"]] if "shadow" in c else [])]:
        x, y, r, col = shadow.split(",")
        layer(
            col, mask.filter(ImageFilter.GaussianBlur(2 * float(r))), float(x), float(y)
        )
    if "glowcolor" in c:
        layer(c["glowcolor"], mask.filter(ImageFilter.GaussianBlur(size * 0.09)))
    for col, r in c.get("strokes", []):
        import cv2

        n = int(r * 2) * 2 + 1
        layer(
            col,
            Image.fromarray(
                cv2.dilate(
                    np.asarray(mask),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)),
                )
            ),
        )
    color = c.get("color", "#ffffff")
    if "texture" in c:
        with Image.open(safe(root / "assets", c["texture"])) as texture:
            fill = texture.convert("RGBA").resize((W, H))
            fill.putalpha(ImageChops.multiply(mask, fill.getchannel("A")))
            out.alpha_composite(fill)
    elif "gradient" in c:
        fill = Image.new("RGBA", (W, H), color)
        ramp = (
            Image.radial_gradient("L")
            if c.get("radial")
            else Image.linear_gradient("L")
        )
        fill.paste(c["gradient"], (0, 0, W, H), ramp.resize((W, H)))
        fill.putalpha(mask)
        out.alpha_composite(fill)
    else:
        layer(color, mask)
    if "inner" in c:
        rim = ImageChops.subtract(
            mask, mask.filter(ImageFilter.GaussianBlur(size * 0.065))
        )
        layer(c["inner"], rim)
    for span, ink in spans:
        layer(span["color"], ink)
    if "highlight" in c:
        layer(c["highlight"], hot)
    out = out.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    xy = ((w - out.width) // 2, (h - out.height) // 2)
    side = c.get("origin", "center")
    if side != "center" and path is None:
        # The block edge, excluding raster padding, sits on the clip position.
        edge = pad // 2 - (int(c.get("padding", 10)) if "box" in c else 0)
        xy = (w // 2 - edge if side == "left" else w // 2 - out.width + edge, xy[1])
    if c.get("depth"):
        depth = min(128, round(c["depth"]))
        block = Image.new("RGBA", (out.width + depth // 2, out.height + depth))
        back = Image.new("RGBA", out.size, "#212638")
        back.putalpha(out.getchannel("A"))
        for z in range(depth, 0, -1):
            block.alpha_composite(back, (z // 2, z))
        block.alpha_composite(out, (0, 0))
        out = block
    box = out.getchannel("A").getbbox()
    if not box:
        return Tile(np.zeros((1, 1, 4), np.uint8))
    pixels = np.asarray(out.crop(box)).copy()
    pixels.setflags(write=False)
    return Tile(pixels, xy[0] + box[0], xy[1] + box[1])
