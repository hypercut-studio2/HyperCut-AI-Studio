"""Frozen 0.2 implementation kept only as a pixel reference for regression tests."""
from pathlib import Path
from functools import lru_cache
import io, math, re
import numpy as np
import freetype, uharfbuzz as hb
from fontTools.ttLib import TTFont
from PIL import Image, ImageColor, ImageFilter, ImageDraw
from engine.model import safe
from engine.shaping import visual_runs, fallback_fonts, path_point, animate
from engine.nodes import bezier
from PIL import ImageChops


@lru_cache(24)
def fontdata(root, name):
    for d in [
        root / "fonts",
        Path("C:/Windows/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/usr/share/fonts/truetype/dejavu"),
    ]:
        for f in (
            [name] if name else ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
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
    raise ValueError("Upload a font to fonts/ and pass FONT filename")


def typography(root, c, t, w, h):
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
        return np.zeros((h, w, 4), np.uint8)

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
    step = int(size * c.get("leading", 1.22))
    pad = int(2 * c.get("padding", 10) + size * 0.5)
    runs = list(map(layout, lines))
    W = max(2, math.ceil(max(r[1] for r in runs)) + 2 * pad)
    H = step * len(lines) + 2 * pad
    path = None
    if "path" in c:
        W, H = w * 2, h * 2
        path = bezier(c["path"]) * [W, H]
    mask = Image.new("L", (W, H))
    hot = mask.copy()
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
            a = Image.frombytes("L", (bm.width, bm.rows), bytes(bm.buffer))
            if c.get("style") == "wave":
                y += size * 0.16 * math.sin(7 * t + idx * 0.6)
            y += c.get("arc", 0) * 2 * ((x - width / 2) / max(width / 2, 1)) ** 2
            xy = (
                round(start + x + slot.bitmap_left),
                round(base + y - slot.bitmap_top),
            )
            a, dx, dy = animate(a, c, t, idx, size)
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
        wordno += len(words)
        for key, y in [
            ("underline", base + size * 0.09),
            ("strike", base - size * 0.3),
        ]:
            if c.get(key):
                ImageDraw.Draw(mask).line(
                    (start, y, start + width, y), 255, max(1, size // 18)
                )
    out = Image.new("RGBA", (W, H))
    if "box" in c:
        ImageDraw.Draw(out).rounded_rectangle(
            (0, 0, W - 1, H - 1), int(2 * c.get("radius", 12)), fill=c["box"]
        )

    def layer(color, m, x=0, y=0):
        im = Image.new("RGBA", out.size, color)
        im.putalpha(m.point(lambda n: n * ImageColor.getcolor(color, "RGBA")[3] / 255))
        out.alpha_composite(im, (int(2 * x), int(2 * y)))

    if "shadow" in c:
        x, y, r, col = c["shadow"].split(",")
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
    if "highlight" in c:
        layer(c["highlight"], hot)
    canvas = Image.new("RGBA", (w, h))
    out = out.resize((W // 2, H // 2), Image.Resampling.LANCZOS)
    xy = ((w - out.width) // 2, (h - out.height) // 2)
    if c.get("depth"):
        back = Image.new("RGBA", out.size, "#212638")
        back.putalpha(out.getchannel("A"))
        for z in range(min(128, round(c["depth"])), 0, -1):
            canvas.alpha_composite(back, (xy[0] + z // 2, xy[1] + z))
    canvas.alpha_composite(out, xy)
    return np.asarray(canvas).copy()
