"""INSPECT scopes: the measuring screens of a grading room for one picture, and the same as plain numbers.

Waveform: brightness from left to right. Parade: the same for red, green and blue. Vectorscope: which colours there are
and how strong they are, with the line on which skin of every tone lies. Histogram: how often each brightness occurs."""

import base64

import cv2 as cv
import numpy as np

W, H, GAP, TOP = 460, 250, 10, 24
INK, PAPER, RULE = (232, 236, 240), (18, 22, 27), (52, 60, 68)
SKIN = np.array([-0.5446, 0.8387])  # Direction of skin in Cb and Cr, 123 degrees. It is nearly the same for light and for dark skin


def panel(name):
    out = np.full((H + TOP, W, 3), PAPER, np.uint8)
    cv.putText(out, name, (8, 17), cv.FONT_HERSHEY_SIMPLEX, 0.48, INK, 1, cv.LINE_AA)
    return out


def rules(out, left=0, right=W):
    for i in range(5):
        y = TOP + 6 + round((H - 13) * i / 4)
        cv.line(out, (left, y), (right - 1, y), RULE, 1)


def traces(channel, w):
    """How often each level occurs in each column: levels from top (bright) to bottom (dark)."""
    h, n = channel.shape
    x = np.repeat((np.arange(n) * w // n)[None], h, 0)
    y = 255 - channel.astype(int)
    count = np.bincount((y * w + x).ravel(), minlength=256 * w).reshape(256, w).astype(np.float32)
    lit = np.clip((count / max(1.0, h * n / w * 0.05)) ** 0.5, 0, 1)
    return cv.resize(lit, (w, H - 12), interpolation=cv.INTER_LINEAR)


def glow(out, lit, left, ink):
    view = out[TOP + 6 : TOP + 6 + lit.shape[0], left : left + lit.shape[1]]
    view[:] = np.maximum(view, np.uint8(np.clip(lit[..., None] * np.float32(ink), 0, 255)))


def drawn(rgb):
    """The sheet with the picture and its four scopes, RGB."""
    small = cv.resize(rgb, (320, max(2, round(320 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv.INTER_AREA)
    ycc = cv.cvtColor(small, cv.COLOR_RGB2YCrCb)
    wave = panel("Waveform: brightness from left to right")
    rules(wave)
    glow(wave, traces(ycc[:, :, 0], W), 0, (170, 255, 200))
    parade = panel("Parade: red, green, blue")
    rules(parade)
    third = W // 3
    for i, ink in enumerate(((255, 90, 90), (90, 255, 110), (100, 150, 255))):
        glow(parade, traces(small[:, :, i], third - 6), i * third + 3, ink)
    vector = panel("Vectorscope: colours, and the line of skin")
    cx, cy, r = W // 2, TOP + H // 2, H // 2 - 8
    for k in (0.5, 1.0):
        cv.circle(vector, (cx, cy), round(k * r), RULE, 1, cv.LINE_AA)
    cv.line(vector, (cx, cy), tuple(int(v) for v in (cx + r * SKIN[0] / np.hypot(*SKIN), cy - r * SKIN[1] / np.hypot(*SKIN))), (205, 160, 130), 1, cv.LINE_AA)
    cb, cr = (ycc[:, :, i].astype(np.float32).ravel() / 127.5 - 1.004 for i in (2, 1))
    x, y = np.clip(cx + cb * r * 1.6, 0, W - 1).astype(int), np.clip(cy - cr * r * 1.6, TOP, TOP + H - 1).astype(int)
    count = np.bincount(y * W + x, minlength=(H + TOP) * W).reshape(H + TOP, W).astype(np.float32)
    lit = np.clip((cv.GaussianBlur(count, (0, 0), 0.7) / 3) ** 0.5, 0, 1)[..., None]
    hue = np.zeros_like(vector)
    yy, xx = np.mgrid[0 : H + TOP, 0:W]
    wheel = np.dstack([np.full((H + TOP, W), 150), np.clip(128 - (yy - cy) * 100 / r, 0, 255), np.clip(128 + (xx - cx) * 100 / r, 0, 255)]).astype(np.uint8)
    hue[:] = cv.cvtColor(wheel, cv.COLOR_YCrCb2RGB)
    vector = np.uint8(vector * (1 - lit) + np.maximum(hue, 90) * lit)
    for name, c in (("R", (255, 0, 0)), ("Y", (255, 255, 0)), ("G", (0, 255, 0)), ("C", (0, 255, 255)), ("B", (0, 0, 255)), ("M", (255, 0, 255))):
        v = cv.cvtColor(np.uint8([[c]]), cv.COLOR_RGB2YCrCb)[0, 0].astype(float) / 127.5 - 1.004
        n = np.hypot(v[2], v[1])
        ink = tuple(max(90, x) for x in c)
        cv.putText(vector, name, (int(cx + v[2] / n * (r + 1)) - 4, int(cy - v[1] / n * (r + 1)) + 5), cv.FONT_HERSHEY_SIMPLEX, 0.4, ink, 1, cv.LINE_AA)
    bars = panel("Histogram: dark on the left, bright on the right")
    for i, ink in ((0, (235, 80, 80)), (1, (80, 225, 100)), (2, (90, 140, 255)), (3, (205, 212, 220))):
        channel = small[:, :, i] if i < 3 else ycc[:, :, 0]
        n = cv.GaussianBlur(np.bincount(channel.ravel(), minlength=256).astype(np.float32)[None], (0, 0), 1.2)[0]
        n = np.minimum(1, n / max(1e-6, np.sort(n)[-6]))
        line = np.stack([np.linspace(4, W - 5, 256), TOP + H - 6 - n * (H - 18)], 1)
        cv.polylines(bars, [np.int32(line * 8)], False, ink, 1 if i < 3 else 2, cv.LINE_AA, 3)
    view = panel("Picture")
    k = min(W / rgb.shape[1], H / rgb.shape[0])
    pic = cv.resize(rgb, (max(1, round(rgb.shape[1] * k)), max(1, round(rgb.shape[0] * k))), interpolation=cv.INTER_AREA)
    y, x = TOP + (H - pic.shape[0]) // 2, (W - pic.shape[1]) // 2
    view[y : y + pic.shape[0], x : x + pic.shape[1]] = pic
    space = np.full((H + TOP, GAP, 3), 8, np.uint8)
    rows = [np.hstack([view, space, wave, space, parade]), np.hstack([vector, space, bars, space, words(rgb)])]
    return np.vstack([rows[0], np.full((GAP, rows[0].shape[1], 3), 8, np.uint8), rows[1]])


def numbers(rgb):
    """The same as plain numbers, in percent of the full range."""
    x = cv.resize(rgb, (320, max(2, round(320 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv.INTER_AREA)
    y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
    share = lambda v: round(100 * float(v), 1)  # noqa: E731
    level = lambda q: round(float(np.percentile(y, q)) / 2.55, 1)  # noqa: E731
    lab = cv.cvtColor(x.astype(np.float32) / 255, cv.COLOR_RGB2LAB)
    strong = np.hypot(lab[:, :, 1], lab[:, :, 2])
    body = (lab[:, :, 0] > 15) & (lab[:, :, 0] < 95)
    calm = body & (strong <= np.percentile(strong[body], 30)) if body.any() else body
    a, b = (float(np.median(lab[:, :, i][calm])) if calm.any() else 0.0 for i in (1, 2))
    out = dict(
        black_point=level(1),
        middle=level(50),
        white_point=level(99),
        crushed_percent=share((y <= 2).mean()),
        blown_percent=share((x.min(2) >= 253).mean()),
        colourfulness=round(float(strong.mean()), 1),
        cast=dict(green_to_magenta=round(a, 1), blue_to_yellow=round(b, 1)),
    )
    ycc = cv.cvtColor(x, cv.COLOR_RGB2YCrCb).astype(np.float32)
    cb, cr = ycc[:, :, 2] - 128, ycc[:, :, 1] - 128
    size, way = np.hypot(cb, cr), np.degrees(np.arctan2(cr, cb))
    line = float(np.degrees(np.arctan2(SKIN[1], SKIN[0])))
    skin = (size > 9) & (size < 70) & (np.abs(way - line) < 24) & (ycc[:, :, 0] > 25)
    if skin.mean() > 0.01:
        out["skin_like"] = dict(percent=share(skin.mean()), degrees_from_the_line=round(float(np.median(way[skin]) - line), 1))
    return out


def remarks(n):
    """What stands out, in words."""
    out = []
    if n["blown_percent"] > 2:
        out.append(f"{n['blown_percent']:g}% of the picture is pure white without any detail")
    if n["crushed_percent"] > 6:
        out.append(f"{n['crushed_percent']:g}% of the picture is pure black without any detail")
    if n["black_point"] > 12:
        out.append("There is no real black, so the picture looks flat")
    if n["white_point"] < 72:
        out.append("There is no real white, so the picture looks dull")
    a, b = n["cast"]["green_to_magenta"], n["cast"]["blue_to_yellow"]
    if max(abs(a), abs(b)) > 6:
        out.append("What should be grey leans towards " + (("magenta" if a > 0 else "green") if abs(a) > abs(b) else ("yellow" if b > 0 else "blue")))
    if abs(n.get("skin_like", {}).get("degrees_from_the_line", 0)) > 9:
        out.append("Skin lies beside its line: " + ("too yellow or green" if n["skin_like"]["degrees_from_the_line"] > 0 else "too red or pink"))
    return out


def words(rgb):
    out, n = panel("In numbers"), numbers(rgb)
    rows = [f"Black {n['black_point']:g}   middle {n['middle']:g}   white {n['white_point']:g}", f"Pure black {n['crushed_percent']:g}%   pure white {n['blown_percent']:g}%", f"Colourfulness {n['colourfulness']:g}"]
    rows += [f"Cast: green-magenta {n['cast']['green_to_magenta']:+g}, blue-yellow {n['cast']['blue_to_yellow']:+g}"]
    for text in remarks(n):
        while text:
            cut = text if len(text) <= 52 else text[: text.rfind(" ", 0, 52)]
            rows.append(("- " if text in remarks(n) else "  ") + cut)
            text = text[len(cut) :].strip()
    for i, text in enumerate(rows[:10]):
        cv.putText(out, text, (8, TOP + 24 + 23 * i), cv.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, cv.LINE_AA)
    return out


def look(p, root, time, only=None):
    """INSPECT scopes T [CLIP]."""
    from engine.render import Renderer

    q = p if only is None else {**p, "clips": {only: p["clips"][only]}}
    r = Renderer(q, root)
    try:
        rgb = np.ascontiguousarray(r.frame(time)[:, :, :3])
    finally:
        r.close()
    n = numbers(rgb)
    code = cv.imencode(".jpg", drawn(rgb)[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 90])[1]
    return dict(time=time, **({"clip": only} if only else {}), **n, remarks=remarks(n), sheet="data:image/jpeg;base64," + base64.b64encode(code).decode())


def balance(p, root, k, x, y, time):
    """The temperature and tint that make one place of a clip grey: (settings, colour that was there)."""
    from engine.draft import possible, shrink
    from engine.render import Renderer
    from engine.visual import matrix

    c = p["clips"][k]
    plain = {f: v for f, v in c.items() if f not in ("temperature", "tint", "saturation", "vibrance", "wheels", "curves", "lut", "hsl", "fx", "fade", "exposure", "contrast", "brightness", "highlights", "shadows", "whites", "blacks", "shadow", "strokes", "glows")}
    q = {**p, "clips": {k: plain}, "background": "#000000"}
    q.pop("backdrop", None)
    if p["width"] > 960 and possible(q):
        q = shrink(q, 960 / p["width"])
    r = Renderer(q, root, 2)
    try:
        tile = r.frame(time)
    finally:
        r.close()
    h, w = tile.shape[:2]
    n = max(2, round(0.008 * w))
    px, py = min(w - 1, int(x * w)), min(h - 1, int(y * h))
    spot = tile[max(0, py - n) : py + n + 1, max(0, px - n) : px + n + 1, :3].reshape(-1, 3).astype(np.float32) / 255
    colour = np.median(spot, 0)
    m = matrix(*(c.get(f) for f in ("exposure", "contrast", "brightness")), None, None, None)
    red, green, blue = colour if m is None else m[:, :3] @ colour + m[:, 3]
    warm, pink = 200 * (blue - red), 400 * (green - (red + blue) / 2)
    return dict(temperature=round(float(np.clip(warm, -100, 100)), 1), tint=round(float(np.clip(pink, -100, 100)), 1)), colour
