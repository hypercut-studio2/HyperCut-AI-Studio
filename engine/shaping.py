"""Resolve visual runs without reversing codepoints inside Arabic/Indic shaping runs."""

from bidi import algorithm as bidi
from fontTools.unicodedata import script
from functools import lru_cache
from itertools import groupby
from unicodedata import category
import freetype, uharfbuzz as hb, io, math
import numpy as np


def visual_runs(text, fonts):
    storage = bidi.get_empty_storage()
    level = bidi.get_base_level(text)
    storage.update(base_level=level, base_dir="RL"[1 - level])
    bidi.get_embedding_levels(text, storage, False, False)
    prev = 0
    language = "Zyyy"
    for i, entry in enumerate(storage["chars"]):
        ch = entry["ch"]
        lang = script(ch)
        if lang not in ("Zyyy", "Zinh", "Zzzz"):
            language = lang
        if lang != "Zinh" and not ch.isspace():
            prev = next(
                (
                    j
                    for j, (face, _) in enumerate(fonts)
                    if face.get_char_index(ord(ch))
                ),
                0,
            )
        entry.update(index=i, face=prev, script=language)
        if not entry["type"]:  # Unassigned characters have no direction of their own
            entry.update(type="L", orig="L")
    for resolve in (
        bidi.explicit_embed_and_overrides,
        bidi.resolve_weak_types,
        bidi.resolve_neutral_types,
        bidi.resolve_implicit_levels,
        bidi.reorder_resolved_levels,
    ):
        resolve(storage, False)
    for (depth, which, lang), items in groupby(
        storage["chars"], lambda v: (v["level"], v["face"], v["script"])
    ):
        group = sorted(items, key=lambda item: item["index"])
        b = hb.Buffer()
        b.add_str("".join(item["ch"] for item in group))
        b.direction = "rtl" if depth % 2 else "ltr"
        b.script = lang
        b.guess_segment_properties()
        face, font = fonts[which]
        hb.shape(font, b, {"kern": True, "liga": True})
        for glyph, pos in zip(b.glyph_infos, b.glyph_positions):
            yield face, glyph.codepoint, group[glyph.cluster]["index"], pos


GENERAL = ["seguiemj.ttf", "Nirmala.ttf", "Nirmala.ttc", "arial.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf"]
CJK = ["NotoSansCJK-Regular.ttc", "NotoSansCJKjp-Regular.otf"]
BY_SCRIPT = dict(
    Hira=["YuGothM.ttc", "msgothic.ttc", "Hiragino Sans GB.ttc", *CJK],
    Hang=["malgun.ttf", "AppleSDGothicNeo.ttc", *CJK],
    Hani=["msyh.ttc", "simsun.ttc", "PingFang.ttc", *CJK],
    Thai=["LeelawUI.ttf", "tahoma.ttf", "Thonburi.ttc", "NotoSansThai-Regular.ttf"],
)
BY_SCRIPT["Kana"] = BY_SCRIPT["Hira"]
BY_SCRIPT["Laoo"] = BY_SCRIPT["Khmr"] = BY_SCRIPT["Thai"]


@lru_cache(64)
def covered(root, name, load):
    """Characters a font can draw. Empty when the font is not installed."""
    try:
        return frozenset(hb.Face(load(root, name)).unicodes)
    except ValueError:
        return frozenset()


def candidates(c, missing):
    """Font names to try, most specific first."""
    scripts = [script(ch) for ch in missing]
    # Kanji beside kana should come from a Japanese font.
    order = sorted(set(scripts), key=lambda s: (s not in ("Hira", "Kana"), s))
    names = [n for n in c.get("fallback", "").split(",") if n] + GENERAL
    names += [n for s in order for n in BY_SCRIPT.get(s, [])] + ["segoeui.ttf", "seguisym.ttf"]
    return [n for n in dict.fromkeys(names) if n != c.get("font")]


def drawable(ch):
    """Characters that need a visible glyph."""
    return not ch.isspace() and category(ch) not in ("Cf", "Cc") and not "\ufe00" <= ch <= "\ufe0f"


def fallback_plan(root, c, text, load):
    """Fallback names that add coverage, and characters no font can draw."""
    from .type import DEFAULT_FONTS

    first = [c["font"]] if c.get("font") else DEFAULT_FONTS
    have = next((s for n in first if (s := covered(root, n, load))), frozenset())
    missing = {ch for ch in text if drawable(ch) and ord(ch) not in have}
    use = []
    for name in candidates(c, missing) if missing else []:
        found = {ch for ch in missing if ord(ch) in covered(root, name, load)}
        if found:
            use.append(name)
            missing -= found
        if not missing:
            break
    return use, missing


def fallback_fonts(root, c, primary, size, load):
    fonts = [primary]
    for name in fallback_plan(root, c, c["text"], load)[0]:
        data = load(root, name)
        face = freetype.Face(io.BytesIO(data))
        if not face.is_scalable:
            continue
        face.set_pixel_sizes(0, size)
        font = hb.Font(hb.Face(data))
        font.scale = (size * 64, size * 64)
        fonts.append((face, font))
    return fonts


def path_point(track, distance):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    k = min(len(track) - 1, max(1, np.searchsorted(arc, distance)))
    dx, dy = track[k] - track[k - 1]
    return (
        np.interp(distance, arc, track[:, 0]),
        np.interp(distance, arc, track[:, 1]),
        -math.degrees(math.atan2(dy, dx)),
    )


def animate(im, c, t, idx, size):
    style = c.get("style")
    phase = t - idx * c.get("stagger", 0.045)
    if c.get("cycle", 0) > 0:
        phase %= c["cycle"]
    f = min(1, max(0, phase / 0.28))
    x = y = 0
    if style in ("slide", "pop", "bounce", "kinetic", "spin3d", "fade", "rise", "elastic"):
        if phase < 0:
            return None, 0, 0
        if style in ("fade", "rise"):
            smooth = f * f * (3 - 2 * f)
            im = im.point(lambda v: round(v * smooth))
            if style == "rise":
                y = size * 0.6 * (1 - f) ** 3
        if style == "elastic":
            q = min(1, phase / 0.9)
            y = -size * 0.7 * math.exp(-6 * q) * math.cos(16 * q) * (1 - q)
        if style == "slide":
            x = -size * (1 - f) ** 2
        if style == "bounce":
            y = -size * 0.48 * abs(math.sin(f * math.pi * 2)) * (1 - f)
        if style == "kinetic":
            y = size * (1 - f) ** 2
            im = im.rotate(30 * (1 - f), expand=True, resample=2)
        if style in ("pop", "spin3d"):
            scale = 0.25 + 0.75 * f + 0.22 * math.sin(f * math.pi)
            sx = (
                scale
                if style == "pop"
                else max(0.01, abs(math.cos((1 - f) * math.pi * 1.5)))
            )
            new = (max(1, round(im.width * sx)), max(1, round(im.height * scale)))
            x += (im.width - new[0]) / 2
            y += (im.height - new[1]) / 2
            im = im.resize(new, 3)
    elif style == "glitch":
        a = np.asarray(im).copy()
        a[1::4] = np.roll(a[1::4], int(math.sin(43 * t + idx) * size / 10), axis=1)
        from PIL import Image

        im = Image.fromarray(a)
    return im, x, y
