"""The pictures of WATCH. They are made for eyes that see one still picture at a time: people and AI models.

score   the whole film on one time line: pictures, shots, movement, light, sound in three colours, hits, beats, words
shots   from every shot its first picture, its last one and what lies between, each with its time
moments the strongest moments, picture by picture, so that a zoom, a shake or a flash can be seen as movement

No page is wider than 1540 pixels, because most AI models make larger pictures smaller before they look."""

import math
from bisect import bisect_left

import cv2 as cv, numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detail import AMBER, FAINT, GROUND, INK, MINT, RED

WIDE, HIGH, EDGE = 1540, 1120, 16
LOW, MID, TOP = (255, 176, 72), (92, 214, 168), (112, 170, 255)
LANE, RULE = (24, 30, 37), (52, 62, 74)
SHORT = dict(flash="flash", shake="shake", zoom="zoom", slide="whip", turn="spin", freeze="freeze", black="black", blend="blend", dip="dark", corner="corner!", odd="odd!")


def font(size):
    return ImageFont.load_default(size=size)


def opened(code):
    return cv.cvtColor(cv.imdecode(code, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)


def called(e):
    """The short name of something that happens, or nothing when it is too gentle to be named."""
    if e["kind"] in ("zoom", "slide", "turn") and not e.get("quick"):
        return dict(zoom="slow zoom", slide="moves", turn="tilt")[e["kind"]]
    return SHORT.get(e["kind"], "")


def index_at(t, v):
    """The picture that is on the screen at a time."""
    return max(0, min(len(t) - 1, bisect_left(t, v + 1e-4) - 1))


def fit(im, w, h):
    return Image.fromarray(cv.resize(im, (int(w), int(h)), interpolation=cv.INTER_AREA))


def ruler(d, at, a, b, y, tone=FAINT):
    pixel = (at(b) - at(a)) / (b - a)
    big = next((s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if s * pixel >= 62), 1200)
    for i in range(math.ceil(a / big - 1e-6), math.floor(b / big + 1e-6) + 1):
        t = i * big
        d.line((at(t), y, at(t), y + 7), fill=tone)
        d.text((min(at(t) + 3, WIDE - 44), y - 2), f"{t:g}" if t < 60 else f"{int(t // 60)}:{t % 60:04.1f}".replace(".0", ""), fill=tone, font=font(14))


def score(r, name, only=None):
    """The whole stretch on one page. only leaves out the strip of pictures and the words, for comparisons."""
    f, seen, heard = r["facts"], r["seen"], r["heard"]
    a, b, m = f["start"], f["end"], seen["m"]
    left, right = 92, WIDE - EDGE
    at = lambda t: left + (t - a) / max(1e-6, b - a) * (right - left)  # noqa: E731
    first = opened(seen["thumbs"][0])
    shape = first.shape[1] / first.shape[0]
    tall = 96 if shape > 1 else 170
    count = max(4, int((right - left) // (tall * shape + 4)))
    words = [w for w in r["words"]] if not only else []
    rows = dict(strip=tall + 8, shots=30, move=92, light=44, sound=150, hits=40, words=44 if words else 0, marks=0)
    lines = []  # Rows of labels, so that no two lie on each other
    small = font(14)
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    marks = [e for e in r["events"] if e["kind"] in SHORT and (e["kind"] not in ("zoom", "slide", "turn") or e.get("quick"))]
    placed = []
    for e in marks:
        x, text = at(e.get("peak", e["start"])), SHORT[e["kind"]]
        w = d.textlength(text, font=small) + 8
        x = min(x, right - w)
        row = next((i for i, end in enumerate(lines) if end <= x), None)
        if row is None:
            if len(lines) == 5:
                continue
            lines.append(0)
            row = len(lines) - 1
        lines[row] = x + w
        placed.append((x, row, text, e["kind"]))
    rows["marks"] = 18 * max(1, len(lines)) + 6
    top = 46
    page = Image.new("RGB", (WIDE, top + sum(rows.values()) + 34), GROUND)
    d = ImageDraw.Draw(page)
    s = f.get("sound")
    beat = f", {s['bpm']:g} beats a minute" if s and s["bpm"] else ""
    d.text((EDGE, 12), f"{name}   {a:.2f} to {b:.2f} s   {f['shots']} shots, {f['cuts_per_minute']:g} cuts a minute{beat}", fill=INK, font=font(19))
    y = top
    cell = (right - left) / count
    for i in range(count):
        t = a + (i + 0.5) * (b - a) / count
        im = opened(seen["thumbs"][index_at(m["t"], t)])
        page.paste(fit(im, min(cell - 3, tall * shape), min(tall, (cell - 3) / shape)), (int(left + i * cell), y))
    d.text((EDGE, y + 6), "Picture", fill=FAINT, font=small)
    y += rows["strip"]
    d.text((EDGE, y + 5), "Shots", fill=FAINT, font=small)
    for x in r["shots"]:
        u, v = at(x["start"]), at(x["end"])
        d.rectangle((u + 1, y, max(u + 2, v - 1), y + 22), fill=(48, 62, 76) if x["shot"] % 2 else (66, 82, 98))
        if v - u > 9 * len(str(x["shot"])) + 4:
            d.text((u + 4, y + 3), str(x["shot"]), fill=INK, font=small)
    y += rows["shots"]
    d.text((EDGE, y + 2), "What", fill=FAINT, font=small)
    for x, row, text, kind in placed:
        tone = RED if kind in ("black", "corner", "odd") else AMBER
        d.line((x, y + 18 * row, x, y + rows["marks"] + rows["move"] - 6), fill=tuple(c // 3 for c in tone))
        d.text((x + 3, y + 18 * row), text, fill=tone, font=small)
    y += rows["marks"]
    moving = m["change"] / 2.55
    limit = max(1.0, float(np.percentile(moving, 98)))
    d.rectangle((left, y, right, y + rows["move"] - 6), fill=LANE)
    d.text((EDGE, y + 4), "Movement", fill=FAINT, font=small)
    base = y + rows["move"] - 6
    columns = int(right - left)
    spot = np.clip(((m["t"] - a) / max(1e-6, b - a) * columns).astype(int), 0, columns - 1)
    height = np.zeros(columns)
    np.maximum.at(height, spot, np.minimum(1, moving / limit))
    if len(m["t"]) < columns:  # Fewer pictures than columns: a step for every picture
        height = np.minimum(1, moving / limit)[np.clip(np.searchsorted(spot, np.arange(columns), "right") - 1, 0, len(spot) - 1)]
    for x, v in enumerate(height):
        d.line((left + x, base, left + x, base - v * (rows["move"] - 10)), fill=MINT)
    y += rows["move"]
    d.rectangle((left, y, right, y + rows["light"] - 6), fill=LANE)
    d.text((EDGE, y + 10), "Light", fill=FAINT, font=small)
    points = [(at(t), y + rows["light"] - 8 - v / 255 * (rows["light"] - 12)) for t, v in zip(m["t"], m["light"])]
    if len(points) > 1:
        d.line(points, fill=INK, width=2)
    y += rows["light"]
    bottom = y + rows["sound"] + rows["hits"]
    d.rectangle((left, y, right, y + rows["sound"] - 6), fill=LANE)
    d.text((EDGE, y + 4), "Sound", fill=FAINT, font=small)
    if heard:
        for v in heard["beats"]:
            d.line((at(v), y, at(v), bottom - 22), fill=(70, 84, 98) if v in heard["bars"] else (42, 51, 61))
        middle, half = y + rows["sound"] / 2 - 3, rows["sound"] / 2 - 6
        bands = heard["bands"]
        n = bands.shape[1]
        cut = np.linspace(0, n, columns + 1).astype(int)
        size = np.stack([[band[u : max(u + 1, v)].max(initial=0) for u, v in zip(cut, cut[1:])] for band in bands])
        size = np.sqrt(size / max(1e-4, float(np.percentile(size.sum(axis=0), 99.7))))  # Quiet parts stay visible
        whole = np.minimum(1, np.sqrt((size**2).sum(axis=0)))
        part = size**2 / np.maximum(1e-9, (size**2).sum(axis=0))
        for x in range(columns):
            h = whole[x] * half
            for tone, edge in ((TOP, 1.0), (MID, part[0, x] + part[1, x]), (LOW, part[0, x])):
                d.line((left + x, middle - h * edge, left + x, middle + h * edge), fill=tone)
        x = EDGE
        for text, tone, dy in (("deep", LOW, 40), ("middle", MID, 58), ("bright", TOP, 76)):
            d.text((x, y + dy), text, fill=tone, font=small)
        y += rows["sound"]
        d.text((EDGE, y + 4), "Hits", fill=FAINT, font=small)
        for t, strength, _ in heard["hits"]:
            d.line((at(t), y + 28, at(t), y + 28 - 26 * strength), fill=AMBER if strength >= 0.45 else (120, 96, 52), width=2)
        y += rows["hits"]
    else:
        d.text((left + 8, y + 58), "no sound", fill=FAINT, font=small)
        y += rows["sound"] + rows["hits"]
    for c in seen["cuts"]:
        d.line((at(c), bottom - 12, at(c), bottom - 4), fill=INK, width=2)
    d.text((EDGE, bottom - 16), "Cuts", fill=FAINT, font=small)
    if words:
        ends = [0, 0]
        d.text((EDGE, y + 4), "Words", fill=FAINT, font=small)
        for u, _, w in words:
            w = w.strip()
            row = next((i for i in (0, 1) if ends[i] <= at(u)), None)
            if row is None:
                continue
            d.text((at(u), y + 4 + 19 * row), w, fill=INK, font=small)
            ends[row] = at(u) + d.textlength(w, font=small) + 6
        y += rows["words"]
    ruler(d, at, a, b, y + 4, INK)
    return page


def chosen(r, room):
    """Indices of the pictures that tell most: the edges of every shot first, then the largest gaps."""
    m = r["seen"]["m"]
    t, n = m["t"], len(m["t"])
    if n <= room:
        return list(range(n)), 0
    spans = []
    for x in r["shots"]:
        i, j = bisect_left(t, x["start"] - 1e-6), bisect_left(t, x["end"] - 1e-6) - 1
        if j >= i:
            spans.append((i, max(i, j)))
    left_out = 0
    if len(spans) > room:  # More shots than places: the longest ones
        keep = sorted(sorted(spans, key=lambda s: s[0] - s[1])[:room])
        left_out, spans = len(spans) - len(keep), keep
    pick = {(i + j) // 2 for i, j in spans} if len(spans) * 2 > room else {v for i, j in spans for v in (min(i + 1, j), max(i, j - 1))}
    weight = np.r_[0, np.cumsum(0.35 * max(1e-3, float(np.median(m["change"]))) + np.minimum(m["change"], 4 * float(np.median(m["change"])) + 1))]
    while len(pick) < room:  # Time counts, and movement counts more
        best = None
        for i, j in spans:
            inside = sorted(v for v in pick if i <= v <= j)
            for u, v in zip([i, *inside], [*inside, j]):
                if v - u > 1:
                    size = weight[v] - weight[u]
                    if best is None or size > best[0]:
                        best = (size, (u + v) // 2 if (u + v) // 2 not in pick else u + 1)
        if best is None or best[1] in pick:
            break
        pick.add(best[1])
    return sorted(pick), left_out


def grid(shape, least=0):
    """Columns, and width and height of a picture, for a page that is easy to read."""
    columns = 4 if shape > 1.2 else 6 if shape > 0.8 else 7
    w = (WIDE - 2 * EDGE) / columns - 8
    return columns, w, w / shape


def boards(r, name, pages=4):
    """The storyboard: up to so many pages. Returns (pages, pictures shown, shots left out)."""
    seen, m = r["seen"], r["seen"]["m"]
    im = opened(seen["thumbs"][0])
    columns, w, h = grid(im.shape[1] / im.shape[0])
    lines = max(1, int((HIGH - 50) // (h + 26)))
    picked, left_out = chosen(r, pages * columns * lines)
    edges, out = [x["start"] for x in r["shots"]], []
    loud = [e for e in r["events"] if e["kind"] in SHORT]
    small, last = font(15), 0
    for p in range(0, len(picked), columns * lines):
        part = picked[p : p + columns * lines]
        rows = math.ceil(len(part) / columns)
        page = Image.new("RGB", (WIDE, int(46 + rows * (h + 26))), GROUND)
        d = ImageDraw.Draw(page)
        d.text((EDGE, 12), f"{name}   shots, page {len(out) + 1} of {math.ceil(len(picked) / (columns * lines))}   an orange frame begins a new shot", fill=INK, font=font(18))
        for i, k in enumerate(part):
            x, y = EDGE + (i % columns) * (w + 8), 44 + (i // columns) * (h + 26)
            t = float(m["t"][k])
            shot = max(1, int(np.searchsorted(edges, t + 1e-6, "right")))
            page.paste(fit(opened(seen["thumbs"][k]), w, h), (int(x), int(y)))
            new = shot != last
            if new:
                d.rectangle((x - 2, y - 2, x + w + 1, y + h + 1), outline=AMBER, width=3)
            last = shot
            what = next((called(e) for e in loud if e["start"] - 1e-6 <= t < e["end"] + 1e-6), "")
            d.text((x, y + h + 3), f"#{shot}  {t:.2f} s  {what}", fill=AMBER if new else FAINT, font=small)
        out.append(page)
    return out, len(picked), left_out


def moments(r, name):
    """A row of pictures for each of the strongest moments."""
    seen, m, rows = r["seen"], r["seen"]["m"], r["moments"]
    if not rows:
        return None
    im = opened(seen["thumbs"][0])
    shape = im.shape[1] / im.shape[0]
    count = 8 if shape > 1.2 else 12
    w = (WIDE - 2 * EDGE) / count - 5
    h = w / shape
    fits = max(1, int((WIDE - 46) // (h + 50)))
    rows = sorted(sorted(rows, key=lambda x: -x["power"])[:fits], key=lambda x: x["at"])
    page = Image.new("RGB", (WIDE, int(46 + len(rows) * (h + 50))), GROUND)
    d = ImageDraw.Draw(page)
    d.text((EDGE, 12), f"{name}   the strongest moments, picture by picture", fill=INK, font=font(18))
    step = max(1, round(seen["fps"] / 30))
    small = font(14)
    for n, x in enumerate(rows):
        y = 46 + n * (h + 50)
        d.text((EDGE, y), f"{x['at']:.2f} s   {', '.join(x['what'])}"[:150], fill=AMBER, font=font(16))
        middle = index_at(m["t"], x["at"])
        start = max(0, min(len(m["t"]) - 1 - (count - 1) * step, middle - (count // 2 - 1) * step))
        for i in range(count):
            k = start + i * step
            if k >= len(m["t"]):
                break
            u = EDGE + i * (w + 5)
            page.paste(fit(opened(seen["thumbs"][k]), w, h), (int(u), int(y + 22)))
            if abs(k - middle) < step / 2 + 0.01:
                d.rectangle((u - 1, y + 21, u + w, y + 22 + h), outline=AMBER, width=2)
            d.text((u, y + 23 + h), f"{m['t'][k]:.3f}", fill=FAINT, font=small)
    return page


def beside(x, y, first, second):
    """The scores of two films under each other."""
    p, q = score(x, first, only=True), score(y, second, only=True)
    page = Image.new("RGB", (WIDE, p.height + q.height + 8), RULE)
    page.paste(p, (0, 0))
    page.paste(q, (0, p.height + 8))
    return page


def draw(r, name, pages=4):
    """[(suffix, page, what it shows)] of everything that belongs to one answer."""
    out = [("score", score(r, name), "the whole film on one time line: pictures, shots, movement, light, sound, hits, beats and words. Read it first")]
    big = moments(r, name)
    sheets, shown, missing = boards(r, name, pages)
    every = shown == len(r["seen"]["thumbs"])
    for i, page in enumerate(sheets, 1):
        out.append((f"shots{i}", page, ("every picture" if every else "the shots") + f", page {i} of {len(sheets)}" + (f". {missing} short shots are left out" if missing and i == len(sheets) else "")))
    if big and not every:
        out.append(("moments", big, "the strongest moments, picture by picture"))
    return out
