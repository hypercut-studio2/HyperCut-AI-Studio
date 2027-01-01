"""The page of READ: up to 50 pictures in the order of the film, and under each what happens until the next one.

The places depend only on the shape of the film, so the page before an edit and the page after it can be laid over each
other. The page is 1540 pixels wide, because most AI models make larger pictures smaller before they look."""

import math

import cv2 as cv, numpy as np
from PIL import Image, ImageDraw

from .board import LANE, LOW, MID, TOP, font, opened
from .detail import AMBER, FAINT, GROUND, INK, MINT, RED
from .read import COUNT, EVERY, SOUNDS

WIDE, HIGH, EDGE, GAP, GUTTER = 1540, 1540, 14, 8, 12
HEAD, FOOT, NOTE = 50, 128, 34  # Heights of the title, of the sound and of the two lines under a picture
PLACES = 54  # 50 pictures and at least four places for added ones
LARGE = 1.66
SKY = (120, 196, 255)


def layout(shape):
    """The grid in which a picture of this shape becomes largest."""
    best = None
    for columns in range(3, 19):
        rows = math.ceil(PLACES / columns)
        w = (WIDE - 2 * EDGE - (columns - 1) * GUTTER) / columns
        h = min(w / shape, (HIGH - HEAD - FOOT) / rows - NOTE - GAP)
        w = min(w, h * shape)
        if h > 0 and (best is None or w * h > best[0]):
            best = (w * h, columns, rows, w, h)
    _, columns, rows, w, h = best
    return dict(columns=columns, rows=rows, w=round(w), h=round(h), spare=columns * rows - COUNT)


def plain(name):
    """The font has only simple letters. A box in place of a letter helps nobody."""
    return name.encode("ascii", "replace").decode()


def tone(kind):
    return RED if kind in ("black", "corner", "odd") else SKY if kind in SOUNDS else AMBER


def written(d, x, y, bits, room, size):
    """Short words in their colours, as many as fit, and then how many are missing."""
    f, at = font(size), x
    for i, (word, colour) in enumerate(bits):
        wide, rest = d.textlength(word, font=f), len(bits) - i - 1
        if at + wide + (d.textlength(f" +{rest}", font=f) if rest else 0) > x + room:
            if at == x:  # Not even the first one fits
                while word and d.textlength(word, font=f) > room - 14:
                    word = word[:-1]
                d.text((at, y), word, fill=colour, font=f)
                at, rest = at + d.textlength(word, font=f), rest - 1
            if rest >= 0:
                d.text((at + 1, y), f"+{rest + 1}", fill=FAINT, font=f)
            return
        d.text((at, y), word, fill=colour, font=f)
        at += wide + 7 * size / 13


def tags(row):
    """What stands under a picture: first what is sudden in the picture, then the sound, then gentle movement."""
    seen = [e for e in row["sudden"] if e["kind"] not in SOUNDS]
    beats = {e["f"]: e["kind"] for e in row["sudden"] if e["kind"] in ("BEAT", "BAR")}
    hits = [e for e in row["sudden"] if e["kind"] in ("HIT", "hit")]
    out = [(e["tag"], tone(e["kind"])) for e in [*seen, *hits]]
    out += [(f"{k} {f}", tone(k)) for f, k in beats.items()]
    short = [g.replace("moves ", "").replace(" degrees", "").replace("action", "act") for g in row["gentle"] if g != "still"]
    return out + [(g, FAINT) for g in short]


def strip(page, w, k):
    """Five seconds of sound as a picture: deep, middle and bright tones, hits and beats over the numbers of the pictures."""
    h = round((FOOT - 14) * k)
    im = Image.new("RGB", (w, h), GROUND)
    d, small = ImageDraw.Draw(im), font(12 * k)
    left, right = 66 * k, w
    whole = max(EVERY * COUNT, page["end"] - page["start"])
    at = lambda t: left + (t - page["start"]) / whole * (right - left)  # noqa: E731
    top, bottom = 18 * k, h - 16 * k
    d.rectangle((left, top, right, bottom), fill=LANE)
    for x in page["pictures"]:
        u = at(x["t"])
        d.line((u, top - 3 * k, u, top), fill=FAINT)
        d.text((u, 0), str(x["n"]), fill=INK if x["n"] % 5 == 0 or x["n"] == 1 else FAINT, font=small)
    s = page["sound"]
    d.text((0, 0), "Picture", fill=FAINT, font=small)
    if s:
        for i, (word, colour) in enumerate((("deep", LOW), ("middle", MID), ("bright", TOP))):
            d.text((0, top + (6 + 17 * i) * k), word, fill=colour, font=small)
        for v in s["beats"]:
            d.line((at(v), top, at(v), bottom), fill=(86, 104, 122) if v in s["bars"] else (48, 58, 70), width=round(k))
        n = s["bands"].shape[1]
        wide = int(at(page["start"] + n / 100) - left)
        cut = np.linspace(0, n, wide + 1).astype(int)
        size = np.stack([[band[u : max(u + 1, v)].max(initial=0) for u, v in zip(cut, cut[1:])] for band in s["bands"]])
        size = np.sqrt(size / max(1e-4, float(np.percentile(size.sum(axis=0), 99.7))))  # Quiet parts stay visible
        full = np.minimum(1, np.sqrt((size**2).sum(axis=0)))
        part = size**2 / np.maximum(1e-9, (size**2).sum(axis=0))
        middle, half = (top + bottom) / 2, (bottom - top) / 2 - 2
        for x in range(wide):
            for colour, edge in ((TOP, 1.0), (MID, part[0, x] + part[1, x]), (LOW, part[0, x])):
                d.line((left + x, middle - full[x] * half * edge, left + x, middle + full[x] * half * edge), fill=colour)
        for t, strength, _ in s["hits"]:
            if strength >= 0.25:
                d.line((at(t), bottom, at(t), bottom - (bottom - top) * 0.45 * strength), fill=INK, width=round(2 * k))
    else:
        d.text((left + 8 * k, (top + bottom) / 2 - 7 * k), "no sound", fill=FAINT, font=small)
    d.text((0, h - 15 * k), "Seconds", fill=FAINT, font=small)
    for i in range(int(whole * 2) + 1):
        t = page["start"] + i / 2
        d.text((min(at(t), w - 34 * k), h - 15 * k), f"{t:.1f}", fill=FAINT, font=small)
    events = [*page["opening"], *(e for r in page["rows"] for e in r["sudden"])]
    for e in events:
        if e["kind"] not in SOUNDS:
            d.line((at(e["at"]), top - 4 * k, at(e["at"]), bottom), fill=tone(e["kind"]), width=round(2 * k))
    return im


def draw(page, name, grid, changed=None, large=False):
    """The whole page. changed holds the numbers of the pictures that an edit has changed, or is None before an edit."""
    k = LARGE if large else 1.0
    px = lambda v: round(v * k)  # noqa: E731
    w, h, columns = px(grid["w"]), px(grid["h"]), grid["columns"]
    cells = [*page["pictures"], *page["extra"]]
    rows = math.ceil(len(cells) / columns)
    wide, step_x, step_y = px(WIDE), px(grid["w"] + GUTTER), px(grid["h"] + NOTE + GAP)
    left = max(px(EDGE), (wide - columns * step_x + px(GUTTER)) // 2)
    im = Image.new("RGB", (wide, px(HEAD) + rows * step_y + px(FOOT)), GROUND)
    d = ImageDraw.Draw(im)
    title = f"{plain(name)}   {page['start']:.2f} to {page['end']:.2f} s   frames {page['first']} to {page['last']}   {page['fps']:g} frames a second" + ("   AFTER THE EDIT" if changed is not None else "")
    d.text((left, px(8)), title, fill=INK, font=font(px(18)))
    note = "Under each picture: number, second, frame, then what happens until the next picture. Yellow bar: cut. +: added picture." + (" Green outline: changed by the edit." if changed is not None else "")
    d.text((left, px(30)), note, fill=FAINT, font=font(px(13)))
    cuts = {r["n"] + 1 for r in page["rows"] if any(e["kind"] == "cut" for e in r["sudden"])}
    if any(e["kind"] == "cut" for e in page["opening"]):
        cuts.add(1)
    for i, cell in enumerate(cells):
        x, y = left + (i % columns) * step_x, px(HEAD) + (i // columns) * step_y
        shot = opened(cell["code"])
        scale = min(w / shot.shape[1], h / shot.shape[0])
        size = (max(1, round(shot.shape[1] * scale)), max(1, round(shot.shape[0] * scale)))
        shot = cv.resize(shot, size, interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC)
        im.paste(Image.fromarray(shot), (x + (w - size[0]) // 2, y + (h - size[1]) // 2))
        n = cell.get("n")
        if n in cuts:
            d.rectangle((x - px(8), y, x - px(4), y + h - 1), fill=AMBER)
        if changed is not None and n in changed:
            d.rectangle((x - 2, y - 2, x + w + 1, y + h + 1), outline=MINT, width=px(2))
        if n is None:
            d.rectangle((x - 2, y - 2, x + w + 1, y + h + 1), outline=SKY, width=px(2))
            written(d, x, y + h + px(2), [(f"+ {cell['t']:.2f}s f{cell['f']}", SKY)], w, px(13))
            written(d, x, y + h + px(17), [(f"between {cell['after']} and {cell['after'] + 1}", FAINT)], w, px(13))
            continue
        written(d, x, y + h + px(2), [(str(n), INK), (f"{cell['t']:.2f}s", FAINT), (f"f{cell['f']}", FAINT)], w, px(13))
        if n <= len(page["rows"]):
            row = page["rows"][n - 1]
            written(d, x, y + h + px(17), tags(row), w, px(13))
    im.paste(strip(page, wide - 2 * left, k), (left, px(HEAD) + rows * step_y + px(6)))
    return im
