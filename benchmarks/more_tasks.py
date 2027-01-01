"""Fifty more tasks. They cover understanding, tracking, type, graphics, sound repair and delivery.

Every task names a near miss: an edit that looks right at first sight and is wrong. A scorer
that lets it pass would be worthless, so `run.py validate` demands that every one fails."""

import cv2 as cv
import numpy as np
from tasks import CODE, COLORS, FPS, H, RATE, W, TASKS, Film, beeps, changed, disc_at, follows, frame, near, order, sequence, tone, write  # noqa: F401

SHAKE = np.random.default_rng(11)
GREEN, YELLOW, ORANGE, PINK = (0, 200, 0), (255, 230, 0), (255, 140, 0), (255, 0, 255)


# ---------------------------------------------------------------- more source media


def rows(name, numbers):
    return (frame(name, n) for n in numbers)


def with_triangle():
    for n in range(210):
        im = frame("C", n)
        if 96 <= n < 132:
            cv.fillConvexPoly(im, np.array([[420, 260], [520, 260], [470, 160]]), YELLOW, cv.LINE_AA)
        if 180 <= n < 195:
            im[180:240, 100:160] = 250
        yield im


def with_stray():
    for n in range(120):
        yield frame("D", 5) if n == 67 else frame("A", n)


def on_green():
    for n in range(90):
        im = np.empty((H, W, 3), np.uint8)
        im[:] = GREEN
        cv.circle(im, (200 + 2 * n, 230), 45, PINK, -1, cv.LINE_AA)
        yield im


def field(shift=(0, 0), angle=0.0, line=False):
    """A scene without a barcode that can be moved and turned."""
    y, x = np.mgrid[0 : H + 160, 0 : W + 160]
    im = np.clip(np.array([90, 140, 110]) + (24 * np.sin(x / 31) * np.cos(y / 27))[..., None], 0, 255).astype(np.uint8)
    middle = (W // 2 + 80, H // 2 + 80)
    if line:
        im[middle[1] - 3 : middle[1] + 3] = 250
    else:
        cv.drawMarker(im, middle, (250, 250, 250), cv.MARKER_CROSS, 60, 8)
    m = cv.getRotationMatrix2D(middle, angle, 1)
    m[:, 2] += np.array(shift) - 80
    return cv.warpAffine(im, m, (W, H), flags=cv.INTER_LINEAR)


def shaking():
    t = np.arange(120) / FPS
    x, y = (sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in SHAKE.uniform([2, 1.5, 0], [5, 6, 6.28], (4, 3))) for _ in range(2))
    return (field((float(a), float(b))) for a, b in zip(x, y))


def flat():
    im = np.empty((H, W, 3), np.uint8)
    im[:] = 125
    im[100:260, 60:220], im[100:260, 420:580] = 80, 170
    for _ in range(90):
        yield im


SHARED = np.random.default_rng(23).normal(0, 0.12, 9 * RATE)
LEAD = round(0.8 * RATE)  # The recorder was started this much earlier than the camera
LONG = []  # (start, end, tone) of the long recording
_t, _r = 0.4, np.random.default_rng(8)
while _t < 170:
    _d = float(_r.uniform(1.5, 6))
    LONG.append((_t, _t + _d, float(_r.choice([300, 420, 560, 700]))))
    _t += _d + float(_r.choice([0.3, 0.35, 1.2, 2.5, 4.0]))
LASTS = round(LONG[-1][1] + 0.4, 1)


def bursts(seconds, spans, *partials):
    out = np.zeros(round(seconds * RATE))
    for a, b in spans:
        i, j = round(a * RATE), round(b * RATE)
        out[i:j] = sum(tone(hz, b - a + 0.01, level)[: j - i] for hz, level in partials)
    return out


SAID = [(0.5, 1.6), (2.4, 3.4), (4.2, 5.5)]


def one_ear(path):
    import wave

    left = np.int16(32000 * bursts(4, [(0.3, 3.7)], (400, 0.4)))
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", ""))
        f.writeframes(np.stack([left, np.zeros_like(left)], 1).tobytes())


def long_talk():
    out = np.zeros(round(LASTS * RATE))
    for a, b, hz in LONG:
        i, j = round(a * RATE), round(b * RATE)
        out[i:j] = tone(hz, b - a + 0.01)[: j - i]
    return out


def logo(path):
    im = np.zeros((60, 120, 4), np.uint8)
    cv.circle(im, (30, 30), 29, (*ORANGE[::-1], 255), -1)
    im[15:45, 60:120] = (*ORANGE[::-1], 255)
    cv.imencode(".png", im)[1].tofile(str(path))


BURST = 5.5
MADE = {
    "scenes.mp4": lambda f: write(f, with_triangle(), beeps(500, 7)),
    "flaw.mp4": lambda f: write(f, with_stray()),
    "gap.mp4": lambda f: write(f, (im for part in (rows("A", range(60)), (np.zeros((H, W, 3), np.uint8) for _ in range(12)), rows("A", range(60, 120))) for im in part)),
    "stuck.mp4": lambda f: write(f, rows("A", [*range(60), *[59] * 24, *range(60, 120)])),
    "peak.mp4": lambda f: write(f, rows("D", range(240)), 0.02 * tone(150, 8, 1) + bursts(8, [(1.0, 1.1), (6.8, 6.9)], (800, 0.15)) + bursts(8, [(BURST - 0.05, BURST + 0.05)], (800, 0.8))),
    "green.mp4": lambda f: write(f, on_green()),
    "shaky.mp4": lambda f: write(f, shaking()),
    "tilted.mp4": lambda f: write(f, (field(angle=6, line=True) for _ in range(90))),
    "flat.mp4": lambda f: write(f, flat()),
    "camera.mp4": lambda f: write(f, rows("A", range(240)), 0.4 * SHARED[: 8 * RATE] + tone(2000, 8, 0.1)),
    "recorder.wav": lambda f: write(f, sound=np.r_[np.random.default_rng(3).normal(0, 0.12, LEAD), SHARED]),
    "reference.mp4": lambda f: write(f, (im for k, a, b in (("A", 0, 45), ("B", 60, 90), ("A", 120, 180), ("B", 0, 15)) for im in rows(k, range(a, b)))),
    "noisy.wav": lambda f: write(f, sound=bursts(6, SAID, (300, 0.2), (600, 0.12), (1200, 0.06)) + np.random.default_rng(4).normal(0, 0.02, 6 * RATE)),
    "hum.wav": lambda f: write(f, sound=bursts(6, SAID, (600, 0.3)) + tone(50, 6, 0.2)),
    "left.wav": one_ear,
    "long.wav": lambda f: write(f, sound=long_talk()),
    "beep.wav": lambda f: write(f, sound=tone(1000, 0.6, 0.3)),
    "logo.png": logo,
    "subs.srt": lambda f: f.write_text("1\n00:00:00,500 --> 00:00:01,700\nFIRST LINE\n\n2\n00:00:02,200 --> 00:00:03,600\nSECOND LINE\n", encoding="utf8"),
}


# ------------------------------------------------------------------ measuring


def small(im):
    return cv.resize(im, (320, 180), interpolation=cv.INTER_AREA)


def clock(f):
    return np.arange(f.n) / max(f.fps, 1)


def alike(f, want, tol=9.0, y=(0, 180)):
    """Share of frames that look like the expected picture."""
    good = count = 0
    for i in range(0, f.n, 3):
        w = want(i / f.fps)
        if w is None:
            continue
        count += 1
        d = np.abs(w.astype(int) - f.small[i]).max(axis=2)[y[0] : y[1]]
        good += d.mean() < tol and np.percentile(d, 95) < 6 * tol
    return good / max(1, count)


def spot(im, color, tol=70):
    """(x, y, width, height, pixels) of what has a colour, in pixels of the 640 wide picture."""
    hit = np.abs(im.astype(int) - color).max(axis=2) < tol
    if hit.sum() < 4:
        return None
    y, x = np.nonzero(hit)
    return 2 * x.mean() + 1, 2 * y.mean() + 1, 2 * np.ptp(x) + 2, 2 * np.ptp(y) + 2, 4 * len(x)


def lettering(f, i, y=(24, 180), least=40):
    """Bounds of what was laid over a source frame, (x0, y0, x1, y1) in the small picture."""
    if i >= f.n or not f.codes[i]:
        return None
    d = np.abs(small(frame(*f.codes[i])).astype(int) - f.small[i]).max(axis=2)
    d[: y[0]] = d[y[1] :] = 0
    hit = cv.morphologyEx((d > least).astype(np.uint8), cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if hit.sum() < 12:
        return None
    ys, xs = np.nonzero(hit)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def level(x):
    return float(20 * np.log10(max(1e-6, np.sqrt(np.mean(np.square(x)))))) if len(x) else -120.0


def part(f, a, b):
    return f.sound[round(a * RATE) : round(b * RATE)]


def sides(f):
    """Left and right channel of the finished film."""
    import av

    with av.open(str(f.path)) as file:
        a = next(iter(file.streams.audio), None)
        rs, out = av.AudioResampler("fltp", "stereo", RATE), []
        for x in file.decode(a) if a else ():
            out += [y.to_ndarray() for y in rs.resample(x)]
    return np.concatenate(out, 1) if out else np.zeros((2, 1))


KINDS = {
    "trim": "basic", "assemble": "basic", "remove-middle": "basic", "double-speed": "basic", "slow-motion": "basic",
    "reverse": "basic", "vertical": "social", "cut-on-hits": "sound and picture", "tighten-speech": "sound repair",
    "duck-music": "mixing", "loudness": "mixing", "fades": "basic", "title": "type", "captions": "type",
    "crossfade": "advanced", "fix-colour": "colour", "picture-in-picture": "advanced", "two-cameras": "several cameras",
    "replace-sound": "mixing", "delivery": "delivery",
}  # fmt: skip
for _row in TASKS:
    _row.setdefault("kind", KINDS[_row["id"]])
    _row.setdefault("miss", None)


def task(kind, id, prompt, files, solution, miss, export="EXPORT {out}"):
    def keep(score):
        TASKS.append(dict(id=id, kind=kind, prompt=prompt, files=files.split(), solution=solution.strip(), miss=miss.strip(), export=export, score=score))
        return score

    return keep


# ---------------------------------------------------------------- basic

task(
    "basic", "three-parts", "From a.mp4 use 7 s to 8 s, then 1 s to 2 s, then 4 s to 5 s, in this order.", "a.mp4",
    "CLIP add a ON V1 AT 0 IN 7 OUT 8 AS x\nCLIP add a ON V1 AT 1 IN 1 OUT 2 AS y\nCLIP add a ON V1 AT 2 IN 4 OUT 5 AS z",
    "CLIP add a ON V1 AT 0 IN 1 OUT 2 AS x\nCLIP add a ON V1 AT 1 IN 4 OUT 5 AS y\nCLIP add a ON V1 AT 2 IN 7 OUT 8 AS z",
)(order("three", 3, ("A", 7, 8), ("A", 1, 2), ("A", 4, 5)))  # fmt: skip

task(
    "basic", "loop-three", "Play the first second of b.mp4 three times in a row.", "b.mp4",
    "CLIP add b ON V1 AT 0 OUT 1 AS x\nCLIP duplicate x AS y\nCLIP duplicate y AS z", "CLIP add b ON V1 AT 0 OUT 3 AS x",
)(order("loop", 3, *[("B", 0, 1)] * 3, hz=700))  # fmt: skip


@task(
    "basic", "there-and-back", "Play the first 2 s of c.mp4 forwards and then the same 2 s backwards.", "c.mp4",
    "CLIP add c ON V1 AT 0 OUT 2 AS x\nCLIP boomerang x AS y", "CLIP add c ON V1 AT 0 OUT 2 AS x\nCLIP duplicate x AS y",
)  # fmt: skip
def _(f):
    yield "length", near(f.seconds, 4), f.seconds
    yield "right frames", (s := follows(f, lambda t: ("C", int(t * FPS + 1e-6)) if t < 2 - 1e-6 else ("C", 59 - int((t - 2) * FPS + 1e-6)))) > 0.96, s


@task(
    "basic", "hold-the-picture", "Play a.mp4 from the start to 2 s, hold that picture for one second, then go on until 4 s of a.mp4.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 3 AS h\nCLIP freeze h AT 2\nCLIP add a ON V1 AT 3 IN 2 OUT 4 AS y",
    "CLIP add a ON V1 AT 0 OUT 5 AS x",
)  # fmt: skip
def _(f):
    yield "length", near(f.seconds, 5), f.seconds
    yield "right frames", (s := follows(f, lambda t: ("A", int((t if t < 2 else 2 if t < 3 - 1e-6 else t - 1) * FPS + 1e-6)))) > 0.96, s


@task(
    "basic", "closer", "Show the first 4 s of a.mp4. From 2 s on, enlarge the picture to 150 % around its middle.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 4 AS y SCALE 1.5",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 4 AS y SCALE 1.2",
)  # fmt: skip
def _(f):
    def want(t):
        im = frame("A", int(t * FPS + 1e-6))
        return small(im) if t < 2 - 1e-6 else small(im[60:300, 107:533])

    yield "length", near(f.seconds, 4), f.seconds
    yield "right picture", (s := alike(f, want)) > 0.96, s


# ---------------------------------------------------------------- advanced


@task(
    "advanced", "split-screen", "Show a.mp4 and b.mp4 at the same time for 4 s: the left half of the picture is the left half of a.mp4, the right half is the right half of b.mp4.", "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\nTRACK add video V2\nCLIP add b ON V2 AT 0 OUT 4 AS y\nMASK add y SHAPE rectangle CENTER 75%,50% MW .25 MH .5",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\nTRACK add video V2\nCLIP add b ON V2 AT 0 OUT 4 AS y\nMASK add y SHAPE rectangle CENTER 25%,50% MW .25 MH .5",
)  # fmt: skip
def _(f):
    def want(t):
        a, b = (small(frame(k, int(t * FPS + 1e-6))) for k in "AB")
        return np.hstack([a[:, :160], b[:, 160:]])

    yield "length", near(f.seconds, 4), f.seconds
    yield "both halves", (s := alike(f, want)) > 0.96, s


@task(
    "advanced", "round-window", "Play the first 4 s of a.mp4 and show b.mp4 inside a circle in the middle of the picture. The circle is half as high as the picture.", "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\nTRACK add video V2\nCLIP add b ON V2 AT 0 OUT 4 AS y\nMASK add y SHAPE circle RADIUS 25%",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\nTRACK add video V2\nCLIP add b ON V2 AT 0 OUT 4 AS y\nMASK add y SHAPE circle RADIUS 45%",
)  # fmt: skip
def _(f):
    y, x = np.mgrid[0:180, 0:320]
    far = np.hypot(x - 160, y - 90)

    def share(im, code, where):
        return float((np.abs(small(frame(*code)).astype(int) - im).max(axis=2)[where] < 40).mean())

    ins, out = [], []
    for i in range(0, f.n, 5):
        n = int(i / f.fps * FPS + 1e-6)
        ins.append(share(f.small[i], ("B", n), far < 41))
        out.append(share(f.small[i], ("A", n), far > 49))
    yield "length", near(f.seconds, 4), f.seconds
    yield "b.mp4 inside", len(ins) and min(ins) > 0.95, min(ins, default=0)
    yield "a.mp4 outside", len(out) and min(out) > 0.95, min(out, default=0)


@task(
    "advanced", "green-screen", "Put the pink ball of green.mp4 in front of the first 3 s of a.mp4. No green may be left.", "a.mp4 green.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nTRACK add video V2\nCLIP add green ON V2 AT 0 OUT 3 AS y CHROMA #00c800 SIMILARITY .3 SMOOTH .1",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nTRACK add video V2\nCLIP add green ON V2 AT 0 OUT 3 AS y OPACITY 50%",
)  # fmt: skip
def _(f):
    greens = max((float(((im[..., 1].astype(int) - im[..., [0, 2]].max(axis=2)) > 60).mean()) for im in f.small[::3]), default=1)
    balls = [spot(im, PINK) for im in f.small[::3]]
    want = [200 + 2 * int(i / f.fps * FPS) for i in range(0, f.n, 3)] if f.n else []
    yield "a.mp4 behind", (s := follows(f, sequence(("A", 0, 3)))) > 0.97 and near(f.seconds, 3), s
    yield "ball in its place", bool(balls) and all(b and abs(b[0] - x) < 10 and 70 < b[2] < 100 for b, x in zip(balls, want)), None
    yield "no green", greens < 0.002, greens


@task(
    "advanced", "wipe", "Play the first 3 s of a.mp4. Between 2 s and 3 s, b.mp4 replaces it with a wipe from left to right at an even speed. b.mp4 starts from its beginning at 2 s and goes on until the film is 5 s long.", "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nCLIP add b ON V1 AT 2 OUT 3 AS y\nTRANSITION y in wipe 1 linear",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nCLIP add b ON V1 AT 2 OUT 3 AS y\nTRANSITION y in fade 1 linear",
)  # fmt: skip
def _(f):
    def edge(t):
        i = min(f.n - 1, round(t * f.fps))
        im = f.small[i][30:].astype(int)
        n = int(t * FPS + 1e-6)
        a, b = (np.abs(small(frame(k, m))[30:].astype(int) - im).max(axis=2).mean(axis=0) for k, m in (("A", n), ("B", n - 60)))
        new = (b < a) & (b < 25)
        clean = (np.minimum(a, b) < 25).mean()
        return new[: max(1, int(320 * (t - 2) - 10))].mean() if t > 2.05 else 0, new.mean(), clean

    seen = {t: edge(t) for t in (1.8, 2.25, 2.5, 2.75, 3.2)} if f.n > 100 else {}
    yield "length", near(f.seconds, 5), f.seconds
    yield "from left to right", bool(seen) and all(seen[t][0] > 0.95 for t in (2.25, 2.5, 2.75, 3.2)), None
    yield "evenly", bool(seen) and all(abs(seen[t][1] - min(1, max(0, t - 2))) < 0.07 for t in seen), {t: round(v[1], 2) for t, v in seen.items()}
    yield "a hard edge", bool(seen) and min(v[2] for v in seen.values()) > 0.95, None


@task(
    "advanced", "skip-ahead", "Play a.mp4 from the start to 2 s normally, from 2 s to 6 s at four times the speed, and from 6 s to 8 s normally again.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 6 AS y\nSPEED set y 4\nCLIP add a ON V1 AT 3 IN 6 OUT 8 AS z",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 6 AS y\nSPEED set y 2\nCLIP add a ON V1 AT 4 IN 6 OUT 8 AS z",
)  # fmt: skip
def _(f):
    yield "length", near(f.seconds, 5), f.seconds
    yield "right frames", (s := follows(f, lambda t: ("A", int((t if t < 2 else 2 + 4 * (t - 2) if t < 3 - 1e-6 else t + 3) * FPS + 1e-6)), 4)) > 0.96, s


@task(
    "advanced", "sound-first", "Play the first 3 s of a.mp4, then b.mp4 from 1 s to 4 s. The sound of b.mp4 begins one second before its picture and stays in sync with it. The sound of a.mp4 ends when the sound of b.mp4 begins.", "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x VOLUME 0\nCLIP add a ON A1 AT 0 OUT 2 AS xs\nCLIP add b ON V1 AT 3 IN 1 OUT 4 AS y VOLUME 0\nCLIP add b ON A1 AT 2 IN 0 OUT 4 AS ys",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nCLIP add b ON V1 AT 3 IN 1 OUT 4 AS y",
)  # fmt: skip
def _(f):
    yield "right frames", (s := follows(f, sequence(("A", 0, 3), ("B", 1, 4)))) > 0.97 and near(f.seconds, 6), s
    b, a = f.onsets(700), f.onsets(500)
    yield "sound of b.mp4 early and in sync", len(b) == 4 and np.abs(b - [2, 3, 4, 5]).max() < 0.045, list(b)
    yield "sound of a.mp4 until then", f.band(500, 0, 0.06) > -20 and f.band(500, 1, 1.06) > -20 and max(f.band(500, t, t + 0.06) for t in (2, 3, 4, 5)) < -40, list(a)


def cross(im):
    """Middle of the white cross, in pixels of the 640 wide picture."""
    m = cv.moments((im.min(axis=2) > 215).astype(np.uint8))
    return (2 * m["m10"] / m["m00"], 2 * m["m01"] / m["m00"]) if m["m00"] > 30 else None


@task(
    "advanced", "steady", "shaky.mp4 was filmed by a shaking hand. Make the picture calm, without black edges. Keep the whole length.", "shaky.mp4",
    "CLIP add shaky ON V1 AT 0 AS x\nSTABILIZE x", "CLIP add shaky ON V1 AT 0 AS x SCALE 1.1",
)  # fmt: skip
def _(f):
    at = [cross(im) for im in f.small]
    ok = len(at) > 100 and all(at)
    move = float(np.abs(np.diff(np.array(at), axis=0)).mean()) if ok else 99.0
    raw = [cross(small(im)) for im in _shaken()]
    before = float(np.abs(np.diff(np.array(raw), axis=0)).mean())
    yield "length", near(f.seconds, 4), f.seconds
    yield "calm", ok and move < 0.4 * before, [round(move, 2), round(before, 2)]
    yield "no black edges", f.n and min(min(im[0].mean(), im[-1].mean(), im[:, 0].mean(), im[:, -1].mean()) for im in f.small) > 40, None


def _shaken():
    global SHAKE
    SHAKE = np.random.default_rng(11)
    return list(shaking())


@task(
    "advanced", "straighten", "The camera in tilted.mp4 was not held level. Turn the picture so that the white line is horizontal, without empty corners.", "tilted.mp4",
    "CLIP add tilted ON V1 AT 0 AS x ROTATION -6 SCALE 1.3", "CLIP add tilted ON V1 AT 0 AS x ROTATION -3 SCALE 1.3",
)  # fmt: skip
def _(f):
    def slope(im):
        y, x = np.nonzero(im.min(axis=2) > 200)
        return abs(float(np.degrees(np.arctan(np.polyfit(x, y, 1)[0])))) if len(x) > 100 else 90.0

    s = [slope(im) for im in f.small[::10]]
    corners = min((float(im[r, c].mean()) for im in f.small[::10] for r in (slice(0, 5), slice(-5, None)) for c in (slice(0, 5), slice(-5, None))), default=0)
    yield "length", near(f.seconds, 3), f.seconds
    yield "level", bool(s) and max(s) < 0.7, max(s, default=90)
    yield "full corners", corners > 40, corners


# ---------------------------------------------------------------- understanding and repair

task(
    "understanding", "find-the-triangle", "Somewhere in scenes.mp4 a yellow triangle appears. Make a film of 1.5 s that begins exactly when it appears.", "scenes.mp4",
    "CLIP add scenes ON V1 AT 0 IN 3.2 OUT 4.7 AS x", "CLIP add scenes ON V1 AT 0 IN 3 OUT 4.5 AS x",
)(order("find", 1.5, ("C", 3.2, 4.7)))  # fmt: skip


@task(
    "understanding", "loudest-moment", "Make a film of 2 s from peak.mp4 with its loudest moment exactly in the middle.", "peak.mp4",
    "CLIP add peak ON V1 AT 0 IN 4.5 OUT 6.5 AS x", "CLIP add peak ON V1 AT 0 IN 5.8 OUT 7.8 AS x",
)  # fmt: skip
def _(f):
    yield "right frames", (s := follows(f, sequence(("D", BURST - 1, BURST + 1)), 3)) > 0.97 and near(f.seconds, 2), s
    top = np.abs(f.sound).argmax() / RATE if len(f.sound) else -1
    yield "loudest in the middle", abs(top - 1) < 0.12, top


@task(
    "repair", "stray-frame", "One single frame in flaw.mp4 belongs to another film. Take it out and close the gap. Change nothing else.", "flaw.mp4",
    "CLIP add flaw ON V1 AT 0 OUT f:67 AS x\nCLIP add flaw ON V1 AT f:67 IN f:68 OUT 4 AS y",
    "CLIP add flaw ON V1 AT 0 OUT f:64 AS x\nCLIP add flaw ON V1 AT f:64 IN f:70 OUT 4 AS y",
)  # fmt: skip
def _(f):
    seen = [c for c in f.codes if c]
    yield "wrong frame gone", len(seen) == f.n and all(c[0] == "A" for c in seen), None
    yield "all others kept", len({c[1] for c in seen} - {67}) >= 118 and abs(f.n - 119) <= 1, [len(seen), f.n]


for _id, _file, _what, _in, _bad in (
    ("black-gap", "gap.mp4", "a short black gap", 2.4, 2.3),
    ("frozen-part", "stuck.mp4", "a moment where the picture stands still", 2.8, 2.5),
):
    task(
        "repair", _id, f"There is {_what} in {_file}. Cut exactly that part out, so that the film goes on without a jump.", _file,
        f"CLIP add {_file[:-4]} ON V1 AT 0 OUT 2 AS x\nCLIP add {_file[:-4]} ON V1 AT 2 IN {_in} AS y",
        f"CLIP add {_file[:-4]} ON V1 AT 0 OUT 2 AS x\nCLIP add {_file[:-4]} ON V1 AT 2 IN {_bad} AS y",
    )(lambda f: iter([("length", near(f.seconds, 4), f.seconds), ("right frames", (s := follows(f, sequence(("A", 0, 4)))) > 0.98, s)]))  # fmt: skip

# ---------------------------------------------------------------- tracking

_path = " -> ".join(f"AT {t:g} VALUE {disc_at(t):.4f}" for t in np.arange(0, 6.01, 0.25))


@task(
    "tracking", "label-the-ball", "Play subject.mp4 and add a small green square (#00ff00, about 24 pixels wide). For the whole film its middle stays 90 pixels above the middle of the pink ball.", "subject.mp4",
    f"CLIP add subject ON V1 AT 0 AS x\nSHAPE add rectangle ON T1 AT 0 DUR 6 AS sq MW .01875 MH .0333 COLOR #00ff00 POS .5,{110 / 360:.4f}\nKEYFRAME set sq.x {_path}",
    f"CLIP add subject ON V1 AT 0 AS x\nSHAPE add rectangle ON T1 AT 0 DUR 6 AS sq MW .01875 MH .0333 COLOR #00ff00 POS .5,{110 / 360:.4f}",
)  # fmt: skip
def _(f):
    pairs = [(spot(im, (0, 255, 0)), spot(im, PINK)) for im in f.small]
    ok = [bool(g and b and abs(g[0] - b[0]) < 9 and abs(b[1] - g[1] - 90) < 12 and 12 < g[2] < 40) for g, b in pairs]
    yield "length", near(f.seconds, 6), f.seconds
    yield "stays above the ball", np.mean(ok) > 0.97 if ok else False, float(np.mean(ok)) if ok else 0


@task(
    "tracking", "hide-the-ball", "Play subject.mp4 and cover the pink ball with a black disc that moves with it. No pink may be seen, and the disc is at most 120 pixels wide.", "subject.mp4",
    f"CLIP add subject ON V1 AT 0 AS x\nSHAPE add circle ON T1 AT 0 DUR 6 AS cover RADIUS .125 COLOR #000000 POS .5,{200 / 360:.4f}\nKEYFRAME set cover.x {_path}",
    f"CLIP add subject ON V1 AT 0 AS x\nSHAPE add circle ON T1 AT 0 DUR 6 AS cover RADIUS .125 COLOR #000000 POS .5,{200 / 360:.4f}",
)  # fmt: skip
def _(f):
    pink = max((int(((im[..., 0] > 170) & (im[..., 2] > 170) & (im[..., 1] < 90)).sum()) for im in f.small), default=999)
    dark = [spot(im[24:], (0, 0, 0), 22) for im in f.small]
    yield "length", near(f.seconds, 6), f.seconds
    yield "no pink", pink <= 2, pink
    yield "disc not too large", bool(dark) and all(d and d[2] <= 122 for d in dark), None


# ---------------------------------------------------------------- type


@task(
    "type", "word-by-word", "Play the first 4 s of a.mp4. The words ONE TWO THREE FOUR appear side by side, one after the other at 0.5 s, 1 s, 1.5 s and 2 s, and all stay until the end.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\n" + "\n".join(f'TEXT add "{w}" ON T1 AT {0.5 + i / 2} DUR {3.5 - i / 2} AS w{i} SIZE 40 POS {x},.6' for i, (w, x) in enumerate(zip("ONE TWO THREE FOUR".split(), (0.17, 0.37, 0.6, 0.84)))),
    'CLIP add a ON V1 AT 0 OUT 4 AS x\nTEXT add "ONE TWO THREE FOUR" ON T1 AT .5 DUR 3.5 AS w SIZE 40 POS .5,.6',
)  # fmt: skip
def _(f):
    c, t = changed(f), clock(f)
    at = [float(np.median(c[np.abs(t - q) < 0.12])) if (np.abs(t - q) < 0.12).any() else 0 for q in (0.25, 0.8, 1.3, 1.8, 2.4, 3.8)]
    yield "length", near(f.seconds, 4), f.seconds
    yield "nothing before", at[0] < 0.002, at[0]
    yield "one more each time", at[1] > 0.006 and all(b - a > 0.006 for a, b in zip(at[1:4], at[2:5])), [round(v, 4) for v in at]
    yield "all stay", abs(at[5] - at[4]) < 0.004, None


def shown(f, spans, y=(24, 180)):
    """Lettering is there inside the spans and nowhere else, to within a tenth of a second."""
    c, t = changed(f, y=y), clock(f)
    on = c > 0.003
    want = np.zeros(f.n, bool)
    edge = np.zeros(f.n, bool)
    for a, b in spans:
        want |= (t >= a - 1e-6) & (t < b - 1e-6)
        edge |= (np.abs(t - a) < 0.11) | (np.abs(t - b) < 0.11)
    return bool(f.n) and bool((on == want)[~edge].all())


@task(
    "type", "burn-subtitles", "Play the first 4 s of a.mp4 with the subtitles of subs.srt in the lower part of the picture, at their times.", "a.mp4 subs.srt",
    "CLIP add a ON V1 AT 0 OUT 4 AS x\nCAPTIONS import subs.srt ON T1 PREFIX s SIZE 30 POS .5,.86",
    'CLIP add a ON V1 AT 0 OUT 4 AS x\nTEXT add "FIRST LINE" ON T1 AT 1 DUR 1.2 AS s SIZE 30 POS .5,.86\nTEXT add "SECOND LINE" ON T1 AT 2.7 DUR 1.3 AS u SIZE 30 POS .5,.86',
)  # fmt: skip
def _(f):
    yield "length", near(f.seconds, 4), f.seconds
    yield "at their times", shown(f, [(0.5, 1.7), (2.2, 3.6)]), None
    yield "in the lower part", f.n and changed(f, y=(24, 118)).max() < 0.003, None


@task(
    "type", "name-bar", "Play the first 5 s of a.mp4. From 1 s to 4 s show the name ASHA RAO in white on a black bar in the lower left. The bar begins in the left fifth of the picture, lies in the lower third and is at most a quarter of the picture high.", "a.mp4",
    'CLIP add a ON V1 AT 0 OUT 5 AS x\nTEXT add "ASHA RAO" ON T1 AT 1 DUR 3 AS n SIZE 28 COLOR #ffffff BOX #000000 PADDING 8 ORIGIN left POS 8%,83%',
    'CLIP add a ON V1 AT 0 OUT 5 AS x\nTEXT add "ASHA RAO" ON T1 AT 1 DUR 3 AS n SIZE 28 COLOR #ffffff BOX #000000 PADDING 8 POS 50%,83%',
)  # fmt: skip
def _(f):
    i = round(2.5 * f.fps)
    im = f.small[i] if f.n > i else np.full((180, 320, 3), 99, np.uint8)
    dark = im[24:].max(axis=2) < 40
    ys, xs = np.nonzero(dark)
    box = (xs.min(), ys.min() + 24, xs.max() + 1, ys.max() + 25) if len(xs) > 200 else None
    yield "length", near(f.seconds, 5), f.seconds
    yield "only from 1 s to 4 s", shown(f, [(1, 4)]), None
    yield "bar in the lower left", bool(box) and box[0] < 64 and box[1] > 118 and box[3] - box[1] <= 45, box
    white = float((im[box[1] : box[3], box[0] : box[2]].min(axis=2) > 200).mean()) if box else 0
    yield "white letters on it", 0.03 < white < 0.5, white


@task(
    "type", "same-style", "Play the first 5 s of a.mp4 with three titles, one second each: HELLO at 0.5 s, WIDE at 2 s, MIX at 3.5 s. All have the same letter height, and all begin at the same place on the left.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 5 AS x\n" + "\n".join(f'TEXT add "{w}" ON T1 AT {t} DUR 1 AS t{i} SIZE 60 ORIGIN left POS 20%,55%' for i, (w, t) in enumerate((("HELLO", 0.5), ("WIDE", 2), ("MIX", 3.5)))),
    "CLIP add a ON V1 AT 0 OUT 5 AS x\n" + "\n".join(f'TEXT add "{w}" ON T1 AT {t} DUR 1 AS t{i} SIZE 60 POS 50%,55%' for i, (w, t) in enumerate((("HELLO", 0.5), ("WIDE", 2), ("MIX", 3.5)))),
)  # fmt: skip
def _(f):
    b = [lettering(f, round(t * f.fps)) for t in (1, 2.5, 4)]
    yield "length", near(f.seconds, 5), f.seconds
    yield "at their times", shown(f, [(0.5, 1.5), (2, 3), (3.5, 4.5)]), None
    yield "same place on the left", all(b) and np.ptp([x[0] for x in b]) <= 4, [x and int(x[0]) for x in b]
    yield "same height", all(b) and np.ptp([x[3] - x[1] for x in b]) <= 3 and min(x[3] - x[1] for x in b) >= 8, [x and int(x[3] - x[1]) for x in b]


@task(
    "type", "rising-title", "On black, the words THE END rise from below the picture to its middle between 1 s and 2 s and then stay there until 4 s.", "a.mp4",
    'PROJECT background #000000\nTEXT add "THE END" ON T1 AT 1 DUR 3 AS t SIZE 70 POS .5,.5\nKEYFRAME set t.y AT 0 VALUE 1.15 -> AT 1 VALUE .5\nSHAPE add rectangle ON V1 AT 0 DUR 4 AS bg COLOR #000000',
    'PROJECT background #000000\nTEXT add "THE END" ON T1 AT 1 DUR 3 AS t SIZE 70 POS .5,.5\nSHAPE add rectangle ON V1 AT 0 DUR 4 AS bg COLOR #000000',
)  # fmt: skip
def _(f):
    y = [(lambda s: s and s[1])(spot(im, (255, 255, 255), 130)) for im in f.small]
    at = lambda t: y[round(t * f.fps)] if len(y) > round(t * f.fps) else None  # noqa: E731
    way = [at(t) for t in (1.25, 1.5, 1.75, 2.1)]
    yield "length", near(f.seconds, 4), f.seconds
    yield "empty before", at(0.5) is None and at(0.9) is None, None
    yield "rises", all(way[1:]) and all((a or 400) > b + 5 for a, b in zip(way, way[1:])), way
    yield "stays in the middle", all(at(t) and abs(at(t) - 180) < 12 for t in (2.2, 3, 3.9)), at(3)


# ---------------------------------------------------------------- graphics

_black = "PROJECT background #000000\n"


def ball(f):
    return np.array([(s[0] if s else np.nan) for s in (spot(im, (255, 0, 0), 90) for im in f.small)] or [np.nan])


for _id, _how, _ease, _wrong in (("even-speed", "at an even speed", "linear", "ease-in-out"), ("gentle-start-and-stop", "that starts gently, is fastest halfway and stops gently", "soft", "linear")):

    def _score(f, even=_id == "even-speed"):
        x, t = ball(f), clock(f)
        yield "length", near(f.seconds, 4), f.seconds
        there = f.n > 100 and not np.isnan(x).any()
        yield "from 100 to 540", there and abs(x[0] - 100) < 12 and abs(x[-1] - 540) < 12, [float(x[0]), float(x[-1])]
        if even:
            off = float(np.abs(x - (100 + 440 * t / 4)).max()) if there else 999
            yield "even speed", off < 9, off
        else:
            v = np.abs(np.gradient(np.convolve(np.pad(x, 4, "edge"), np.ones(9) / 9, "valid"), t)) if there else np.ones(9)
            yield "gentle ends", there and v[len(v) // 2 - 5 : len(v) // 2 + 5].mean() > 2.5 * max(v[: f.n // 10].mean(), v[-(f.n // 10) :].mean()), None

    task(
        "graphics", _id, f"On a black background a red ball (#ff0000, 60 pixels wide) moves for 4 s from 100 pixels to 540 pixels from the left, at half height, with a movement {_how}. The picture is 640x360.", "a.mp4",
        _black + f"SHAPE add circle ON V1 AT 0 DUR 4 AS b RADIUS .08333 COLOR #ff0000 POS .15625,.5\nKEYFRAME set b.x AT 0 VALUE .15625 -> AT 4 VALUE .84375 EASE {_ease}",
        _black + f"SHAPE add circle ON V1 AT 0 DUR 4 AS b RADIUS .08333 COLOR #ff0000 POS .15625,.5\nKEYFRAME set b.x AT 0 VALUE .15625 -> AT 4 VALUE .84375 EASE {_wrong}",
    )(_score)  # fmt: skip


@task(
    "graphics", "progress-bar", "Play the first 5 s of a.mp4. A white bar along the bottom edge, about 20 pixels high, grows evenly from nothing at the left to the full width at the end.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 5 AS x\nSHAPE add rectangle ON T1 AT 0 DUR 5 AS bar MW .5 MH .0278 POS -.5,.9722 COLOR #ffffff\nKEYFRAME set bar.x AT 0 VALUE -.5 -> AT 5 VALUE .5",
    "CLIP add a ON V1 AT 0 OUT 5 AS x\nSHAPE add rectangle ON T1 AT 0 DUR 5 AS bar MW .5 MH .0278 POS .5,.9722 COLOR #ffffff",
)  # fmt: skip
def _(f):
    wide = np.array([(im[173:178].min(axis=(0, 2)) > 200).mean() for im in f.small] or [0])
    t = clock(f) / 5 if f.n else np.zeros(1)
    off = float(np.abs(wide - t).max())
    left = all((im[173:178, : max(1, int(320 * u) - 6)].min() > 180) for im, u in zip(f.small[30::20], t[30::20]))
    yield "length and film", near(f.seconds, 5) and follows(f, sequence(("A", 0, 5))) > 0.97, f.seconds
    yield "grows evenly", off < 0.05, off
    yield "from the left", bool(f.n) and left, None
    yield "a bar, not a sheet", bool(f.n) and changed(f, y=(24, 165)).max() < 0.004, None


@task(
    "graphics", "heartbeat", "On black, a white circle in the middle pulses for 4 s, once a second. It is smallest on every full second and at least 1.4 times as wide halfway between them.", "a.mp4",
    _black + "SHAPE add circle ON V1 AT 0 DUR 4 AS b RADIUS .15 COLOR #ffffff\nKEYFRAME set b.scale " + " -> ".join(f"AT {t / 2:g} VALUE {1.6 if t % 2 else 1} EASE ease-in-out" for t in range(9)),
    _black + "SHAPE add circle ON V1 AT 0 DUR 4 AS b RADIUS .15 COLOR #ffffff\nKEYFRAME set b.scale " + " -> ".join(f"AT {t:g} VALUE {1.6 if t % 2 else 1} EASE ease-in-out" for t in range(5)),
)  # fmt: skip
def _(f):
    w = np.array([(s[2] if s else 0) for s in (spot(im, (255, 255, 255), 120) for im in f.small)] or [0])
    at = lambda t: float(w[min(len(w) - 1, round(t * f.fps))])  # noqa: E731
    yield "length", near(f.seconds, 4), f.seconds
    yield "four pulses", f.n > 100 and all(at(k + 0.5) > 1.4 * at(k) > 0 and at(k + 0.5) > 1.4 * at(k + 1 - 1 / f.fps) for k in range(4)), [at(q / 2) for q in range(8)]


@task(
    "graphics", "quarter-turn", "On black, a yellow bar (about 260 pixels long and 20 high) lies in the middle. It turns clockwise by a quarter at an even speed until 3 s and then stands upright until 4 s.", "a.mp4",
    _black + "SHAPE add rectangle ON V1 AT 0 DUR 4 AS b MW .2 MH .0278 COLOR #ffe600\nKEYFRAME set b.rotation AT 0 VALUE 0 -> AT 3 VALUE -90",
    _black + "SHAPE add rectangle ON V1 AT 0 DUR 4 AS b MW .2 MH .0278 COLOR #ffe600\nKEYFRAME set b.rotation AT 0 VALUE 0 -> AT 3 VALUE 90",
)  # fmt: skip
def _(f):
    def angle(t):
        i = round(t * f.fps)
        if i >= f.n:
            return None
        y, x = np.nonzero(f.small[i].max(axis=2) > 120)
        if len(x) < 50:
            return None
        v = np.linalg.eigh(np.cov(np.stack([x, y])))[1][:, 1]
        return float(np.degrees(np.arctan2(v[1], v[0])) % 180)  # Clockwise, as y points down

    got = {t: angle(t) for t in (0, 0.75, 1.5, 2.25, 3.2, 3.9)}
    want = {0: 0, 0.75: 22.5, 1.5: 45, 2.25: 67.5, 3.2: 90, 3.9: 90}
    yield "length", near(f.seconds, 4), f.seconds
    yield "turns clockwise and evenly", all(got[t] is not None and abs((got[t] - want[t] + 90) % 180 - 90) < 4 for t in want), got


@task(
    "graphics", "countdown", "On black, count down with large white digits in the middle: 3, 2, 1, one second each. Then one second of black.", "a.mp4",
    _black + "SHAPE add rectangle ON V1 AT 0 DUR 4 AS bg COLOR #000000\n" + "\n".join(f'TEXT add "{3 - i}" ON T1 AT {i} DUR 1 AS d{i} SIZE 200' for i in range(3)),
    _black + "SHAPE add rectangle ON V1 AT 0 DUR 4 AS bg COLOR #000000\n" + "\n".join(f'TEXT add "{w}" ON T1 AT {t} DUR {d} AS d{t} SIZE 200' for w, t, d in ((3, 0, 1), (1, 1, 2))),
)  # fmt: skip
def _(f):
    at = lambda t: f.small[round(t * f.fps)].max(axis=2) > 128 if f.n > round(t * f.fps) else np.zeros((180, 320), bool)  # noqa: E731
    a = [at(t) for t in (0.5, 1.5, 2.5)]
    yield "length", near(f.seconds, 4), f.seconds
    yield "large and in the middle", all(d.any() and np.ptp(np.nonzero(d)[0]) > 40 and abs(np.nonzero(d)[1].mean() - 160) < 14 for d in a), None
    yield "three different digits", all((a[i] ^ a[j]).mean() > 0.01 for i, j in ((0, 1), (1, 2), (0, 2))), None
    yield "change on the second", all((at(k + 0.1) ^ at(k + 0.9)).mean() < 0.001 for k in range(3)), None
    yield "black at the end", not at(3.1).any() and not at(3.9).any() and f.n > 110, None


@task(
    "graphics", "logo-in-the-corner", "Play the first 3 s of a.mp4 with logo.png in its own size (120x60 pixels) in the lower right corner, 20 pixels away from both edges. Its transparent parts stay transparent.", "a.mp4 logo.png",
    f"CLIP add a ON V1 AT 0 OUT 3 AS x\nTRACK add video V2\nCLIP add logo ON V2 AT 0 DUR 3 AS l SCALE .1875 POS {560 / 640:.5f},{310 / 360:.5f}",
    f"CLIP add a ON V1 AT 0 OUT 3 AS x\nTRACK add video V2\nCLIP add logo ON V2 AT 0 DUR 3 AS l SCALE .3 POS {544 / 640:.5f},{304 / 360:.5f}",
)  # fmt: skip
def _(f):
    s = [spot(im, ORANGE, 60) for im in f.small[::9]]
    ok = bool(s) and all(q and abs(q[2] - 120) <= 6 and abs(q[3] - 60) <= 6 for q in s)
    edge = [lettering(f, i) for i in range(0, f.n, 9)]
    yield "length and film", near(f.seconds, 3) and follows(f, sequence(("A", 0, 3))) > 0.97, f.seconds
    yield "own size", ok, s[:1]
    yield "20 pixels from the edges", bool(edge) and all(b and abs(b[2] - 310) <= 2 and abs(b[3] - 170) <= 2 for b in edge), edge[:1]
    hole = max((np.abs(small(frame(*c)).astype(int) - im)[141:144, 251:254].max() for c, im in zip(f.codes[::9], f.small[::9]) if c), default=255)
    yield "transparent parts", hole < 45, int(hole)


# ---------------------------------------------------------------- colour


def luma(im):
    return im[24:].astype(float) @ [0.299, 0.587, 0.114]


def grey(f, i):
    return float(np.ptp(f.small[i][24:].astype(int), axis=2).max())


@task(
    "colour", "black-and-white", "Play the first 3 s of a.mp4 without any colour. The brightness stays as it is.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x SATURATION -100", "CLIP add a ON V1 AT 0 OUT 3 AS x SATURATION -50",
)  # fmt: skip
def _(f):
    colour = max((grey(f, i) for i in range(0, f.n, 9)), default=255)
    off = max((abs(float(luma(f.small[i]).mean() - luma(small(frame("A", int(i / f.fps * FPS)))).mean())) for i in range(0, f.n, 9)), default=99)
    yield "right frames", (s := follows(f, sequence(("A", 0, 3)))) > 0.97 and near(f.seconds, 3), s
    yield "no colour", colour < 12, colour
    yield "same brightness", off < 14, off


@task(
    "colour", "colour-goes-away", "Play the first 4 s of a.mp4. In the first 2 s it has its colours, from 2 s on it is black and white.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 4 AS y SATURATION -100", "CLIP add a ON V1 AT 0 OUT 4 AS x SATURATION -100",
)  # fmt: skip
def _(f):
    yield "right frames", (s := follows(f, sequence(("A", 0, 4)))) > 0.97 and near(f.seconds, 4), s
    yield "colour first", f.n > 110 and all(np.abs(f.small[i].astype(int) - small(frame("A", i))).mean() < 8 for i in (3, 30, 57)), None
    yield "then none", f.n > 110 and all(grey(f, i) < 12 for i in (62, 90, 117)), None


@task(
    "colour", "more-contrast", "flat.mp4 looks dull. Make its dark square almost black (at most 30 of 255) and its light square almost white (at least 225), while the grey around them stays between 95 and 160.", "flat.mp4",
    """CLIP add flat ON V1 AT 0 AS x CURVES '{"rgb":[[0,0],[0.31,0.06],[0.49,0.5],[0.67,0.94],[1,1]]}'""", "CLIP add flat ON V1 AT 0 AS x CONTRAST 20",
)  # fmt: skip
def _(f):
    im = np.median(f.small[::9], axis=0) if f.n else np.zeros((180, 320, 3))
    dark, light, mid = (float(im[60:120, c].mean()) for c in (slice(40, 100), slice(220, 280), slice(130, 190)))
    yield "length", near(f.seconds, 3), f.seconds
    yield "dark square", dark <= 30, dark
    yield "light square", light >= 225, light
    yield "grey", 95 <= mid <= 160, mid


# ---------------------------------------------------------------- sound


def quiet_parts(f):
    return np.concatenate([part(f, 0.05, 0.4), part(f, 1.75, 2.3), part(f, 3.55, 4.1)])


@task(
    "sound repair", "less-noise", "The voice in noisy.wav lies in a hiss. Lower the hiss in the pauses by at least 10 dB. The voice itself keeps its loudness within 3 dB. Deliver a video with a plain background.", "noisy.wav",
    "CLIP add noisy ON A1 AT 0 AS x\nAUDIO dsp x denoise 20", "CLIP add noisy ON A1 AT 0 AS x VOLUME .3",
)  # fmt: skip
def _(f):
    raw = bursts(6, SAID, (300, 0.2), (600, 0.12), (1200, 0.06)) + np.random.default_rng(4).normal(0, 0.02, 6 * RATE)
    hiss = level(raw[: round(0.4 * RATE)]) - level(quiet_parts(f))
    voice = [f.band(hz, a + 0.1, b - 0.1) - 20 * np.log10(v) for a, b in SAID for hz, v in ((300, 0.2), (600, 0.12))]
    yield "length", near(f.seconds, 6, 0.1), f.seconds
    yield "hiss lower", hiss >= 10, hiss
    yield "voice kept", max(map(abs, voice)) < 3, [round(v, 1) for v in voice]


@task(
    "sound repair", "remove-hum", "There is a mains hum of 50 Hz under the voice in hum.wav. Lower it by at least 20 dB and leave the voice as it is. Deliver a video with a plain background.", "hum.wav",
    "CLIP add hum ON A1 AT 0 AS x\nAUDIO dsp x highpass 250", "CLIP add hum ON A1 AT 0 AS x VOLUME .1",
)  # fmt: skip
def _(f):
    drop = 20 * np.log10(0.2) - f.band(50, 0.02, 0.42)
    voice = [f.band(600, a + 0.1, b - 0.1) - 20 * np.log10(0.3) for a, b in SAID]
    yield "length", near(f.seconds, 6, 0.1), f.seconds
    yield "hum lower", drop >= 20, drop
    yield "voice kept", max(map(abs, voice)) < 2.5, [round(v, 1) for v in voice]


@task(
    "sound repair", "voice-in-one-ear", "The voice in left.wav is only heard in the left ear. Make it equally loud on both sides. Deliver a video with a plain background.", "left.wav",
    "CLIP add left ON A1 AT 0 AS x\nAUDIO dsp x mono left", "CLIP add left ON A1 AT 0 AS x PAN 0.5",
)  # fmt: skip
def _(f):
    x = sides(f)[:, RATE : 3 * RATE]
    a, b = (level(c) for c in x) if x.shape[1] else (-120, -120)
    yield "both sides equal", abs(a - b) < 0.5, [round(a, 1), round(b, 1)]
    yield "loud enough", min(a, b) > -20, None


@task(
    "sound repair", "beep-over", "Play the first 5 s of a.mp4. From 2.0 s to 2.6 s its own sound is silent and beep.wav is heard instead.", "a.mp4 beep.wav",
    "CLIP add a ON V1 AT 0 OUT 2 AS x\nCLIP add a ON V1 AT 2 IN 2 OUT 2.6 AS y VOLUME 0\nCLIP add a ON V1 AT 2.6 IN 2.6 OUT 5 AS z\nCLIP add beep ON A1 AT 2 AS b",
    "CLIP add a ON V1 AT 0 OUT 5 AS x\nCLIP add beep ON A1 AT 2 AS b",
)  # fmt: skip
def _(f):
    yield "right frames", (s := follows(f, sequence(("A", 0, 5)))) > 0.97 and near(f.seconds, 5), s
    yield "own sound silent", f.band(500, 2, 2.06) < -40, f.band(500, 2, 2.06)
    yield "beep there", f.band(1000, 2.1, 2.5) > -20 and f.band(1000, 1.5, 1.95) < -45 and f.band(1000, 2.7, 3) < -45, None
    yield "the rest untouched", all(f.band(500, t, t + 0.06) > -14 for t in (0, 1, 3, 4)), None


@task(
    "sound repair", "long-recording", f"long.wav is a talk of {LASTS:.0f} seconds. Shorten every pause of more than half a second to at most half a second. Keep all of the speech. Deliver a video with a plain background.", "long.wav",
    "PROJECT resize 320x180\nCLIP add long ON A1 AT 0 AS x\nDESILENCE x 0.15", "PROJECT resize 320x180\nCLIP add long ON A1 AT 0 AS x",
)  # fmt: skip
def _(f):
    x = np.convolve(np.abs(f.sound), np.ones(480) / 480, "same") > 0.02
    edge = np.flatnonzero(np.diff(np.r_[0, (~x).astype(int), 0]))
    gap = max(((b - a) / RATE for a, b in edge.reshape(-1, 2)), default=99)
    spoke, want = float(x.sum() / RATE), sum(b - a for a, b, _ in LONG)
    yield "longest pause", gap <= 0.52, gap
    yield "speech kept", abs(spoke - want) < 0.6, [spoke, want]


def lag(f, against):
    """Seconds that the sound of a film lies behind another sound."""
    from scipy.signal import correlate

    a, b = f.sound[: 5 * RATE : 4], against[: 5 * RATE : 4]
    n = min(len(a), len(b))
    if n < 1000:
        return 99.0
    c = correlate(a[:n] - a[:n].mean(), b[:n] - b[:n].mean(), "full", "fft")
    return float((np.abs(c).argmax() - n + 1) * 4 / RATE)


@task(
    "sound and picture", "outside-recorder", "camera.mp4 has a bad sound. recorder.wav recorded the same event, but was switched on earlier. Use the first 6 s of camera.mp4 with the sound of recorder.wav instead of its own, in sync.", "camera.mp4 recorder.wav",
    "CLIP add camera ON V1 AT 0 OUT 6 AS x VOLUME 0\nCLIP add recorder ON A1 AT 0 IN .8 OUT 6.8 AS r",
    "CLIP add camera ON V1 AT 0 OUT 6 AS x VOLUME 0\nCLIP add recorder ON A1 AT 0 IN 0 OUT 6 AS r",
)  # fmt: skip
def _(f):
    yield "right frames", (s := follows(f, sequence(("A", 0, 6)))) > 0.97 and near(f.seconds, 6), s
    yield "own sound gone", f.band(2000, 1, 5) < -50, f.band(2000, 1, 5)
    yield "in sync", abs(got := lag(f, SHARED)) < 0.02, got


@task(
    "mixing", "music-ends-softly", "Play 6 s of music.wav. During the last 2 s it fades evenly to silence. Deliver a video with a plain background.", "music.wav",
    "CLIP add music ON A1 AT 0 OUT 6 AS m FADEOUT 2", "CLIP add music ON A1 AT 0 OUT 6 AS m FADEOUT .3",
)  # fmt: skip
def _(f):
    full = f.band(220, 1, 3.8)
    yield "length", near(f.seconds, 6, 0.1), f.seconds
    yield "steady before", abs(f.band(220, 0.2, 1) - full) < 1 and abs(f.band(220, 3, 3.9) - full) < 1, None
    yield "half as loud halfway", -9 < f.band(220, 4.95, 5.05) - full < -4, f.band(220, 4.95, 5.05) - full
    yield "silent at the end", f.band(220, 5.95, 6) - full < -24, f.band(220, 5.95, 6) - full


@task(
    "mixing", "music-under-voice", "Mix the first 8 s of music.wav under voice.wav. While the voice sounds, the music is between 18 and 22 dB quieter than the voice. The voice keeps its level. Deliver a video with a plain background.", "music.wav voice.wav",
    "CLIP add music ON A1 AT 0 OUT 8 AS m VOLUME .1333\nTRACK add audio A2\nCLIP add voice ON A2 AT 0 AS v", "CLIP add music ON A1 AT 0 OUT 8 AS m VOLUME .4\nTRACK add audio A2\nCLIP add voice ON A2 AT 0 AS v",
)  # fmt: skip
def _(f):
    voice, music = f.band(1000, 2.2, 3.8), f.band(220, 2.2, 3.8)
    yield "length", near(f.seconds, 8, 0.1), f.seconds
    yield "voice at its level", abs(voice - 20 * np.log10(0.4)) < 1.5, voice
    yield "music well below", 18 <= voice - music <= 22, voice - music


# ---------------------------------------------------------------- social media


@task(
    "social", "whole-picture-upright", "Make a 1080x1920 version of the first 3 s of a.mp4. The whole picture is visible in the middle, across the full width. Above and below it there is a strongly blurred copy of the film, not black.", "a.mp4",
    "PROJECT resize 1080x1920\nPROJECT background blur 40\nCLIP add a ON V1 AT 0 OUT 3 AS x", "PROJECT resize 1080x1920\nPROJECT background #000000\nCLIP add a ON V1 AT 0 OUT 3 AS x",
)  # fmt: skip
def _(f):
    band = slice(63, 117)  # Rows of the small picture that the film fills
    good, dark, sharp = [], [], []
    for i in range(0, f.n, 9):
        im = f.small[i].astype(int)
        w = cv.resize(frame("A", int(i / f.fps * FPS + 1e-6)), (320, 57), interpolation=cv.INTER_AREA).astype(int)[1:55]
        good.append(np.abs(w - im[band]).mean())
        rest = np.concatenate([im[30:56], im[124:176]])  # The film's own black strip lies above
        dark.append(rest.mean(axis=(1, 2)).min())
        sharp.append(np.abs(np.diff(rest.mean(axis=2), axis=1)).max())
    yield "size", f.size == (1080, 1920) and near(f.seconds, 3), f.size
    yield "whole picture in the middle", bool(good) and max(good) < 16, max(good, default=99)
    yield "not black", bool(dark) and min(dark) > 30, min(dark, default=0)
    yield "blurred", bool(sharp) and max(sharp) < 14, max(sharp, default=99)


@task(
    "social", "square", "Make a 1080x1080 version of the first 3 s of a.mp4 from the middle of the picture. It fills the square and is not stretched.", "a.mp4",
    "PROJECT resize 1080x1080\nCLIP add a ON V1 AT 0 OUT 3 AS x COVER on", "PROJECT resize 1080x1080\nCLIP add a ON V1 AT 0 OUT 3 AS x SY 1.7778",
)  # fmt: skip
def _(f):
    yield "size", f.size == (1080, 1080) and near(f.seconds, 3), f.size
    yield "right part", (s := alike(f, lambda t: small(frame("A", int(t * FPS + 1e-6))[:, 140:500]))) > 0.96, s


# ---------------------------------------------------------------- several cameras, instructions, references, delivery


@task(
    "several cameras", "back-and-forth", "cam1.mp4 and cam2.mp4 recorded the same moment but started at different times. Show cam1 for 2 s, then cam2 until 4 s, then cam1 until 6 s, always in sync. The sound is that of cam1 throughout.", "cam1.mp4 cam2.mp4",
    "CLIP add cam1 ON V1 AT 0 OUT 6 AS x\nMULTICAM x cam2 AT 2 SYNC\nMULTICAM x cam1 AT 4", "CLIP add cam1 ON V1 AT 0 OUT 6 AS x\nMULTICAM x cam2 AT 2\nMULTICAM x cam1 AT 4",
)  # fmt: skip
def _(f):
    want = lambda t: ("B", int((t - 1.4) * FPS + 1e-6)) if 2 - 1e-6 <= t < 4 - 1e-6 else ("A", int(t * FPS + 1e-6))  # noqa: E731
    yield "right frames", (s := follows(f, want)) > 0.97 and near(f.seconds, 6), s
    x = f.sound[: 6 * RATE]
    yield "one sound throughout", len(x) > 5 * RATE and max(level(part(f, t, t + 0.5)) for t in (0.5, 2.5, 5)) - min(level(part(f, t, t + 0.5)) for t in (0.5, 2.5, 5)) < 1.5, None


@task(
    "instructions", "teaser", "Make a 6 second teaser. Start with the orange film, then the blue one, three seconds each, both from their beginning. Put the music under everything, clearly quieter than the beeps of the films. The word TEASER stands large in the middle during the first two seconds.", "a.mp4 b.mp4 c.mp4 music.wav",
    'CLIP add b ON V1 AT 0 OUT 3 AS x\nCLIP add a ON V1 AT 3 OUT 3 AS y\nCLIP add music ON A1 AT 0 OUT 6 AS m VOLUME .25\nTEXT add "TEASER" ON T1 AT 0 DUR 2 AS t SIZE 90',
    "CLIP add b ON V1 AT 0 OUT 3 AS x\nCLIP add a ON V1 AT 3 OUT 3 AS y\nCLIP add music ON A1 AT 0 OUT 6 AS m VOLUME .25",
)  # fmt: skip
def _(f):
    yield "right films", (s := follows(f, sequence(("B", 0, 3), ("A", 0, 3)))) > 0.97 and near(f.seconds, 6), s
    c, t = changed(f, x=(60, 260), y=(55, 125)), clock(f)
    yield "word in the first two seconds", bool(f.n) and c[(t > 0.4) & (t < 1.9)].min(initial=1) > 0.06 and c[t > 2.1].max(initial=0) < 0.02, None
    music = [f.band(220, a, a + 0.8) for a in (0.1, 2.1, 5.1)]
    beep = min(f.band(700, 1, 1.06), f.band(500, 4, 4.06))
    yield "music under everything", min(music) > -45 and np.ptp(music) < 2, [round(v, 1) for v in music]
    yield "quieter than the beeps", beep - max(music) > 6, beep - max(music)


task(
    "references", "same-cuts", "reference.mp4 was cut from a.mp4 and b.mp4. Make the same film again with c.mp4 in the place of b.mp4: the same cuts and the same moments of the films.", "reference.mp4 a.mp4 c.mp4",
    "CLIP add a ON V1 AT 0 OUT 1.5 AS p\nCLIP add c ON V1 AT 1.5 IN 2 OUT 3 AS q\nCLIP add a ON V1 AT 2.5 IN 4 OUT 6 AS r\nCLIP add c ON V1 AT 4.5 OUT .5 AS s",
    "CLIP add a ON V1 AT 0 OUT 1.5 AS p\nCLIP add c ON V1 AT 1.5 IN 0 OUT 1 AS q\nCLIP add a ON V1 AT 2.5 IN 1.5 OUT 3.5 AS r\nCLIP add c ON V1 AT 4.5 IN 1 OUT 1.5 AS s",
)(order("same", 5, ("A", 0, 1.5), ("C", 2, 3), ("A", 4, 6), ("C", 0, 0.5)))  # fmt: skip


@task(
    "delivery", "small-file", "Deliver the first 6 s of a.mp4 in 640x360 as a file of less than 60 kB. The black and white squares at the top must stay readable.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 6 AS x", "CLIP add a ON V1 AT 0 OUT 6 AS x", "EXPORT {out} CRF 34",
)  # fmt: skip
def _(f):
    size = f.path.stat().st_size / 1e3
    yield "size", size < 60, size
    yield "picture", f.size == (640, 360) and near(f.seconds, 6), [f.size, f.seconds]
    yield "readable", (s := follows(f, sequence(("A", 0, 6)))) > 0.97, s


@task(
    "delivery", "h265-at-25", "Deliver the first 4 s of a.mp4 in H.265 with 25 pictures per second. The speed of the film stays the same.", "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 4 AS x", "CLIP add a ON V1 AT 0 OUT 4 AS x", "EXPORT {out} 25fps H265",
)  # fmt: skip
def _(f):
    yield "format", f.codec == "hevc" and near(f.fps, 25, 0.01), [f.codec, f.fps]
    yield "right frames", (s := follows(f, sequence(("A", 0, 4)))) > 0.97 and near(f.seconds, 4), s


for _row in TASKS:  # A near miss of a delivery task is the right film in the wrong file
    if _row["id"] in ("small-file", "h265-at-25"):
        _row["miss_export"] = "EXPORT {out} HIGH"
