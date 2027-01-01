"""Twenty editing tasks scored from the finished video file only.

Source footage carries a barcode with its clip number and frame number, so the scorer
knows which source frame is on screen without trusting the editor that made the file.
"""

from pathlib import Path
import av
import cv2 as cv
import numpy as np

W, H, FPS, RATE = 640, 360, 30, 48000
COLORS = dict(A=(40, 90, 200), B=(220, 120, 40), C=(40, 170, 90), D=(150, 60, 190))
CODE = {k: i + 1 for i, k in enumerate(COLORS)}
BITS = 16  # 4 clip bits, 10 frame bits, 2 check bits
HITS = (1.3, 2.9, 4.1)
SPEECH = [(0, 2, 300), (3.5, 5, 420), (5.3, 7, 560), (9, 10, 700)]


# ---------------------------------------------------------------- source media


def barcode(name, n):
    v = CODE[name] << 10 | n
    ones = bin(v).count("1")
    return [v >> i & 1 for i in range(13, -1, -1)] + [ones & 1, ~ones & 1]


def frame(name, n, disc=None, plate=False):
    y, x = np.mgrid[0:H, 0:W]
    wave = 22 * np.sin((x + 2 * y + 6 * n) / 23)
    im = np.clip(np.array(COLORS[name]) + wave[..., None], 0, 255).astype(np.uint8)
    if plate:  # A neutral card for the colour task
        im[230:330, 60:200] = 118
    if disc is not None:
        cv.circle(im, (int(disc * W), 200), 34, (255, 0, 255), -1, cv.LINE_AA)
    for i, bit in enumerate(barcode(name, n)):
        im[:40, i * 40 : i * 40 + 40] = 255 * bit
    return im


def disc_at(t):
    return 0.5 + 0.28 * np.sin(1.1 * t)


def write(path, pictures=None, sound=None):
    with av.open(str(path), "w") as f:
        if pictures is not None:
            v = f.add_stream(
                "libx264", rate=FPS, options=dict(crf="12", preset="veryfast")
            )
            v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        if sound is not None:
            wav = path.suffix == ".wav"
            a = f.add_stream("pcm_s16le" if wav else "aac", rate=RATE, layout="stereo")
        for im in pictures if pictures is not None else ():
            f.mux(v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
        if pictures is not None:
            f.mux(v.encode())
        if sound is not None:
            pcm = np.int16(np.clip(np.stack([sound] * 2), -1, 1) * 32000)
            for i in range(0, pcm.shape[1], 1024):
                part = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(pcm[:, i : i + 1024].T.reshape(1, -1)),
                    format="s16",
                    layout="stereo",
                )
                part.sample_rate, part.pts = RATE, i
                f.mux(a.encode(part))
            f.mux(a.encode())


def tone(hz, seconds, level=0.4):
    return level * np.sin(2 * np.pi * hz * np.arange(round(seconds * RATE)) / RATE)


def beeps(hz, seconds):
    """A 60 ms beep on every whole second of the source."""
    t = np.arange(round(seconds * RATE)) / RATE
    return tone(hz, seconds) * (t % 1 < 0.06)


def talk():
    out = np.zeros(10 * RATE)
    for a, b, hz in SPEECH:
        out[round(a * RATE) : round(b * RATE)] = tone(hz, b - a)[
            : round(b * RATE) - round(a * RATE)
        ]
    return out


def hits():
    t = np.arange(6 * RATE) / RATE
    out = 0.01 * np.sin(2 * np.pi * 110 * t)
    for h in HITS:
        q = t - h
        out += np.where(
            q >= 0,
            0.8 * np.exp(-30 * np.maximum(q, 0)) * np.sin(2 * np.pi * 180 * q),
            0,
        )
    return out


def media(folder):
    folder.mkdir(parents=True, exist_ok=True)
    clip = lambda k, s, **o: (frame(k, n, **o) for n in range(int(s * FPS)))
    write(folder / "a.mp4", clip("A", 10), beeps(500, 10))
    write(folder / "b.mp4", clip("B", 6), beeps(700, 6))
    write(folder / "c.mp4", clip("C", 6), beeps(900, 6))
    write(
        folder / "subject.mp4",
        (frame("A", n, disc=disc_at(n / FPS)) for n in range(180)),
        beeps(500, 6),
    )
    # A blue, dark recording of a scene with a neutral card.
    cast = np.array([0.42, 0.5, 0.68])
    write(
        folder / "dark.mp4",
        ((frame("D", n, plate=True) * cast).astype(np.uint8) for n in range(90)),
        beeps(500, 3),
    )
    shared = np.random.default_rng(5).normal(0, 0.12, 12 * RATE)
    write(folder / "cam1.mp4", clip("A", 8), shared[: 8 * RATE])
    lead = round(1.4 * RATE)  # Camera two started 1.4 s later
    write(folder / "cam2.mp4", clip("B", 8), shared[lead : lead + 8 * RATE] * 0.6)
    write(folder / "talk.wav", sound=talk())
    write(folder / "hits.wav", sound=hits())
    write(folder / "music.wav", sound=tone(220, 10, 0.3))
    write(
        folder / "voice.wav",
        sound=np.r_[np.zeros(2 * RATE), tone(1000, 2, 0.4), np.zeros(4 * RATE)],
    )
    write(
        folder / "quiet.wav", sound=np.random.default_rng(2).normal(0, 0.01, 6 * RATE)
    )


# ------------------------------------------------------------------ measuring


class Film:
    def __init__(self, path):
        self.path, self.small, self.codes = Path(path), [], []
        with av.open(str(path)) as f:
            v = next(iter(f.streams.video), None)
            self.fps = float(v.average_rate) if v else 0
            self.size = (v.codec_context.width, v.codec_context.height) if v else (0, 0)
            self.codec = v.codec_context.name if v else None
            for fr in f.decode(v) if v else ():
                self.small.append(fr.reformat(320, 180, "rgb24").to_ndarray())
        with av.open(str(path)) as f:
            a = next(iter(f.streams.audio), None)
            rs, rows = av.AudioResampler("fltp", "stereo", RATE), []
            for fr in f.decode(a) if a else ():
                rows += [x.to_ndarray() for x in rs.resample(fr)]
            rows += [x.to_ndarray() for x in rs.resample(None)] if a else []
        self.sound = np.concatenate(rows, 1).mean(0) if rows else np.zeros(0)
        self.n = len(self.small)
        self.seconds = self.n / self.fps if self.fps else len(self.sound) / RATE
        self.codes = [self.read(im) for im in self.small]

    @staticmethod
    def read(im):
        """(clip letter, frame number) or None."""
        cells = (
            im[5:15, 5:320:20].mean(axis=(0, 2)),
            im[5:15, 14:320:20].mean(axis=(0, 2)),
        )
        cells = (cells[0] + cells[1]) / 2
        if np.any(np.abs(cells - 128) < 50):
            return None
        bits = (cells > 128).astype(int)
        v = int("".join(map(str, bits[:14])), 2)
        ones = int(bits[:14].sum())
        name = {i: k for k, i in CODE.items()}.get(v >> 10)
        good = bits[14] == ones & 1 and bits[15] == 1 - (ones & 1)
        return (name, v & 1023) if good and name else None

    def band(self, hz, a, b):
        """Level of one tone in dB between two times."""
        x = self.sound[round(a * RATE) : round(b * RATE)]
        if len(x) < 480:
            return -120.0
        s = (
            np.abs(np.dot(x, np.exp(-2j * np.pi * hz * np.arange(len(x)) / RATE)))
            * 2
            / len(x)
        )
        return float(20 * np.log10(max(s, 1e-6)))

    def onsets(self, hz):
        """Times at which short beeps of one tone begin."""
        x = self.sound
        z = np.abs(
            np.convolve(
                x * np.exp(-2j * np.pi * hz * np.arange(len(x)) / RATE),
                np.ones(480) / 480,
                "same",
            )
        )
        on = z > 0.35 * max(z.max(), 0.05) if len(z) else np.zeros(0, bool)
        return np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) == 1) / RATE


def follows(film, want, slack=1):
    """Share of output frames that show the wanted source frame."""
    good = 0
    for i, code in enumerate(film.codes):
        w = want(i / film.fps)
        good += bool(w and code and code[0] == w[0] and abs(code[1] - w[1]) <= slack)
    return good / max(1, film.n)


def sequence(*parts):
    """Expected source frame for a list of (clip, in, out)."""

    def want(t):
        at = 0
        for k, a, b in parts:
            if t < at + b - a - 1e-6:
                return k, int((a + t - at) * FPS + 1e-6)
            at += b - a

    return want


def changed(film, code=None, y=(24, 180), x=(0, 320), least=30):
    """Share of pixels that differ from the untouched source, per frame."""
    out = []
    for im, c in zip(film.small, film.codes):
        if not c:
            out.append(1.0)
            continue
        src = cv.resize(frame(*c), (320, 180), interpolation=cv.INTER_AREA)
        d = np.abs(src.astype(int) - im).max(axis=2)[y[0] : y[1], x[0] : x[1]]
        out.append(float((d > least).mean()))
    return np.array(out)


def synced(film, hz, want):
    """Beeps sit where the matching picture shows a whole source second."""
    ideal = [
        i / film.fps
        for i in range(film.n)
        if (w := want(i / film.fps)) and w[1] % FPS == 0
    ]
    got = film.onsets(hz)
    return (
        len(got)
        and len(ideal)
        and max(min(abs(g - t) for g in got) for t in ideal) < 0.045
    )


def near(a, b, tol=0.05):
    return abs(a - b) <= tol


def order(name, seconds, *parts, hz=500):
    def score(f):
        want = sequence(*parts)
        yield "length", near(f.seconds, seconds), f.seconds
        yield "right frames", (s := follows(f, want)) > 0.97, s
        if len({p[0] for p in parts}) == 1:
            yield "sound in sync", synced(f, hz, want), list(f.onsets(hz))

    return score


# ---------------------------------------------------------------------- tasks

TASKS = []


def task(id, prompt, files, solution, exports="EXPORT {out}"):
    def keep(score):
        TASKS.append(
            dict(
                id=id,
                prompt=prompt,
                files=files.split(),
                solution=solution.strip(),
                export=exports,
                score=score,
            )
        )
        return score

    return keep


task(
    "trim",
    "Keep only the part of a.mp4 from 2.0 s to 5.0 s.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 IN 2 OUT 5 AS x",
)(order("trim", 3, ("A", 2, 5)))

task(
    "assemble",
    "Play the first 2 s of b.mp4, then the first 2 s of c.mp4, then a.mp4 from 1 s to 3 s, with no gaps.",
    "a.mp4 b.mp4 c.mp4",
    "CLIP add b ON V1 AT 0 OUT 2 AS x\nCLIP add c ON V1 AT 2 OUT 2 AS y\nCLIP add a ON V1 AT 4 IN 1 OUT 3 AS z",
)(order("assemble", 6, ("B", 0, 2), ("C", 0, 2), ("A", 1, 3)))

task(
    "remove-middle",
    "Remove the part of a.mp4 between 3 s and 5 s and close the gap. Stop at 8 s of the source. Keep the sound in sync.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nCLIP add a ON V1 AT 3 IN 5 OUT 8 AS y",
)(order("remove", 6, ("A", 0, 3), ("A", 5, 8)))


@task(
    "double-speed",
    "Play the first 6 s of a.mp4 at double speed.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 6 AS x\nSPEED set x 2",
)
def _(f):
    yield "length", near(f.seconds, 3), f.seconds
    yield (
        "right frames",
        (s := follows(f, lambda t: ("A", int(2 * t * FPS + 1e-6)), 2)) > 0.97,
        s,
    )


@task(
    "slow-motion",
    "Play a.mp4 from 1 s to 2 s at half speed.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 IN 1 OUT 2 AS x\nSPEED set x 0.5",
)
def _(f):
    yield "length", near(f.seconds, 2), f.seconds
    yield (
        "right frames",
        (s := follows(f, lambda t: ("A", int((1 + t / 2) * FPS + 1e-6)))) > 0.95,
        s,
    )


@task(
    "reverse",
    "Play the first 3 s of b.mp4 backwards.",
    "b.mp4",
    "CLIP add b ON V1 AT 0 OUT 3 AS x\nCLIP reverse x",
)
def _(f):
    yield "length", near(f.seconds, 3), f.seconds
    yield (
        "right frames",
        (s := follows(f, lambda t: ("B", int(89 - t * FPS + 1e-6)))) > 0.95,
        s,
    )


@task(
    "vertical",
    "Make a 1080x1920 version of subject.mp4 without black bars. The pink ball must stay fully in the picture.",
    "subject.mp4",
    "PROJECT resize 1080x1920\nCLIP add subject ON V1 AT 0 AS x SCALE 3.1605\n{follow}",
)
def _(f):
    yield "size", f.size == (1080, 1920), f.size
    yield "length", near(f.seconds, 6, 0.1), f.seconds
    seen, bars = 0, 0
    for im in f.small:
        r, g, b = im.astype(int).transpose(2, 0, 1)
        ball = (r > 190) & (b > 190) & (g < 90)
        cols = np.flatnonzero(ball.any(axis=0))
        seen += ball.mean() > 0.005 and len(cols) and cols[0] > 1 and cols[-1] < 318
        # The barcode along the top is black in places, so look below it.
        edges = im[-3].mean(), im[24:, 2].mean(), im[24:, -3].mean()
        bars += min(edges) < 24
    yield "ball in picture", seen / max(1, f.n) > 0.98, seen / max(1, f.n)
    yield "no bars", bars / max(1, f.n) < 0.02, bars / max(1, f.n)


@task(
    "cut-on-hits",
    "Use hits.wav as the music for a 6 s video. Start with a.mp4 and change the shot exactly on each of the three loud hits: b.mp4, c.mp4, then a.mp4 again.",
    "a.mp4 b.mp4 c.mp4 hits.wav",
    "BEATS hits\nCLIP add hits ON A1 AT 0 AS m\n"
    + "\n".join(
        f"CLIP add {k} ON V1 AT {t} OUT {d} AS s{i} VOLUME 0"
        for i, (k, t, d) in enumerate(
            [
                ("a", "0", 1.3),
                ("b", "beat:1", 1.6),
                ("c", "beat:2", 1.2),
                ("a", "beat:3", 1.9),
            ]
        )
    ),
)
def _(f):
    names = [c and c[0] for c in f.codes]
    cuts = [i / f.fps for i in range(1, f.n) if names[i] != names[i - 1]]
    yield "length", near(f.seconds, 6, 0.07), f.seconds
    yield (
        "shot order",
        list(dict.fromkeys(names))[:3] == ["A", "B", "C"]
        and names[-1:] == ["A"]
        and len(cuts) == 3,
        cuts,
    )
    yield (
        "cuts on hits",
        len(cuts) == 3 and all(near(a, b, 0.045) for a, b in zip(cuts, HITS)),
        cuts,
    )
    yield "music present", all(f.band(180, h, h + 0.05) > -20 for h in HITS), None


@task(
    "tighten-speech",
    "Shorten every pause in talk.wav that is longer than half a second to at most half a second. Keep all of the speech. Deliver a video with a plain background.",
    "talk.wav",
    "CLIP add talk ON A1 AT 0 AS x\nDESILENCE x 0.1",
)
def _(f):
    x = np.convolve(np.abs(f.sound), np.ones(480) / 480, "same") > 0.02
    edge = np.flatnonzero(np.diff(np.r_[0, (~x).astype(int), 0]))
    gap = max(((b - a) / RATE for a, b in edge.reshape(-1, 2)), default=0)
    yield "longest pause", gap <= 0.52, gap
    yield (
        "speech kept",
        near(x.sum() / RATE, sum(b - a for a, b, _ in SPEECH), 0.12),
        x.sum() / RATE,
    )
    first = [f.onsets(hz)[:1] for _, _, hz in SPEECH]
    yield (
        "in order",
        all(len(v) for v in first)
        and list(np.concatenate(first)) == sorted(np.concatenate(first)),
        None,
    )


@task(
    "duck-music",
    "Play music.wav for 6 s with voice.wav over it. Lower the music by at least 8 dB while the voice sounds, and bring it back afterwards.",
    "music.wav voice.wav",
    "CLIP add music ON A1 AT 0 OUT 6 AS bed\nTRACK add audio A2\nCLIP add voice ON A2 AT 0 OUT 6 AS talk\nAUDIO duck bed UNDER talk -14dB",
)
def _(f):
    before, during, after = (
        f.band(220, 0.5, 1.5),
        f.band(220, 2.6, 3.8),
        f.band(220, 5, 5.9),
    )
    yield "music lower", before - during >= 8, before - during
    yield "music returns", abs(before - after) < 1.5, before - after
    yield (
        "voice clear",
        f.band(1000, 2.4, 3.8) - during > 6,
        f.band(1000, 2.4, 3.8) - during,
    )
    yield "length", abs(f.seconds - 6) < 0.1, f.seconds


@task(
    "loudness",
    "Deliver quiet.wav at -16 LUFS, within 1 LU, without distortion.",
    "quiet.wav",
    """BRIEF set '{"loudness":-16}'\nCLIP add quiet ON A1 AT 0 AS x\nCHECK fix""",
)
def _(f):
    from engine.audio import loudness

    level = loudness(np.stack([f.sound] * 2, 1).astype("f"))
    yield "loudness", level is not None and abs(level + 16) <= 1, level
    yield (
        "no clipping",
        len(f.sound) and np.abs(f.sound).max() < 0.999,
        float(np.abs(f.sound).max()) if len(f.sound) else None,
    )


@task(
    "fades",
    "Use the first 5 s of a.mp4. Fade in from black over the first second and fade out to black over the last second.",
    "a.mp4",
    "PROJECT background #000000\nCLIP add a ON V1 AT 0 OUT 5 AS x\nTRANSITION x in fade 1s linear\nTRANSITION x out fade 1s linear",
)
def _(f):
    light = np.array([im[24:].mean() for im in f.small]) if f.n else np.zeros(1)
    at = lambda t: light[min(len(light) - 1, round(t * f.fps))]
    full = np.median(light)
    yield "length", near(f.seconds, 5), f.seconds
    yield (
        "starts and ends black",
        light[0] < 0.12 * full and light[-1] < 0.12 * full,
        [light[0], light[-1]],
    )
    yield (
        "halfway",
        all(0.3 < at(t) / full < 0.7 for t in (0.5, 4.5)),
        [at(0.5), at(4.5)],
    )
    yield "full in the middle", all(at(t) > 0.93 * full for t in (1.1, 2.5, 3.8)), full


@task(
    "title",
    "Use the first 4 s of a.mp4. Show the words LAUNCH DAY, large and centred, only from 1 s to 3 s.",
    "a.mp4",
    'CLIP add a ON V1 AT 0 OUT 4 AS x\nTEXT add "LAUNCH DAY" ON T1 AT 1 DUR 2 AS t SIZE 80',
)
def _(f):
    c, t = changed(f, x=(60, 260), y=(60, 120)), np.arange(f.n) / max(f.fps, 1)
    on, off = c[(t > 1.4) & (t < 2.6)], c[(t < 0.95) | (t > 3.05)]
    yield "length", near(f.seconds, 4), f.seconds
    yield (
        "title visible",
        len(on) and on.min() > 0.08,
        float(on.min()) if len(on) else None,
    )
    yield (
        "gone outside",
        len(off) and off.max() < 0.02,
        float(off.max()) if len(off) else None,
    )


@task(
    "captions",
    "Use the first 6 s of a.mp4 with three captions near the bottom: ONE from 0.5 to 1.5 s, TWO from 2.5 to 3.5 s, THREE from 4.5 to 5.5 s.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 6 AS x\n"
    + "\n".join(
        f'TEXT add "{w}" ON T1 AT {t} DUR 1 AS c{i} SIZE 34 POS .5,.88'
        for i, (w, t) in enumerate([("ONE", 0.5), ("TWO", 2.5), ("THREE", 4.5)])
    ),
)
def _(f):
    c, t = changed(f, y=(130, 180)), np.arange(f.n) / max(f.fps, 1)
    yield "length", near(f.seconds, 6), f.seconds
    for a in (0.5, 2.5, 4.5):
        yield (
            f"caption at {a}",
            (v := c[(t > a + 0.3) & (t < a + 0.7)]).size and v.min() > 0.008,
            None,
        )
    yield (
        "clear between",
        c[(np.abs(t - 2) < 0.4) | (np.abs(t - 4) < 0.4)].max(initial=0) < 0.004,
        None,
    )


@task(
    "crossfade",
    "Join the first 3 s of a.mp4 and the first 3 s of b.mp4 with a one-second crossfade, 5 s in total.",
    "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 3 AS x\nCLIP add b ON V1 AT 2 OUT 3 AS y\nJOIN x y dissolve AS mix",
)
def _(f):
    A, B = (np.array(COLORS[k], float) for k in "AB")
    mix = np.array(
        [
            np.dot(im[60:].mean(axis=(0, 1)) - A, B - A) / np.dot(B - A, B - A)
            for im in f.small
        ]
    )
    t = np.arange(f.n) / max(f.fps, 1)
    at = lambda q: float(np.interp(q, t, mix)) if f.n else -1
    yield "length", near(f.seconds, 5), f.seconds
    yield (
        "clean ends",
        abs(at(1.8)) < 0.06 and abs(at(3.2) - 1) < 0.06,
        [at(1.8), at(3.2)],
    )
    yield (
        "gradual",
        all(abs(at(2 + u) - u) < 0.12 for u in (0.25, 0.5, 0.75)),
        [at(2.25), at(2.5), at(2.75)],
    )


@task(
    "fix-colour",
    "dark.mp4 is too dark and too blue. Correct it so the plain card in the lower left looks neutral mid-grey (about 118 of 255).",
    "dark.mp4",
    "CLIP add dark ON V1 AT 0 AS x WHEELS {wheels}",
)
def _(f):
    card = (
        np.median([im[125:155, 40:90].mean(axis=(0, 1)) for im in f.small], axis=0)
        if f.n
        else np.zeros(3)
    )
    yield "neutral", np.ptp(card) < 8, card.round(1).tolist()
    yield "right brightness", abs(card.mean() - 118) < 12, float(card.mean())


@task(
    "picture-in-picture",
    "Play the first 5 s of a.mp4 full screen. From 1 s to 4 s show b.mp4 small in the lower right corner, about a third of the width.",
    "a.mp4 b.mp4",
    "CLIP add a ON V1 AT 0 OUT 5 AS x\nTRACK add video V2\nCLIP add b ON V2 AT 1 OUT 3 AS y SCALE 0.33 POS .81,.8 VOLUME 0",
)
def _(f):
    want = sequence(("A", 0, 5))
    spot = np.array(
        [
            np.linalg.norm(im[140:165, 240:290].mean(axis=(0, 1)) - COLORS["B"]) < 45
            for im in f.small
        ]
    )
    t = np.arange(f.n) / max(f.fps, 1)
    yield "length", near(f.seconds, 5), f.seconds
    yield "main picture", (s := follows(f, want)) > 0.97, s
    yield (
        "small picture on time",
        f.n
        and spot[(t > 1.1) & (t < 3.9)].all()
        and not spot[(t < 0.9) | (t > 4.1)].any(),
        None,
    )


@task(
    "two-cameras",
    "cam1.mp4 and cam2.mp4 recorded the same moment but started at different times. Use cam1 for the first 3 s, then switch to cam2 until 6 s, perfectly in sync. Keep cam1's sound.",
    "cam1.mp4 cam2.mp4",
    "CLIP add cam1 ON V1 AT 0 OUT 6 AS x\nMULTICAM x cam2 AT 3 SYNC",
)
def _(f):
    want = lambda t: (
        ("A", int(t * FPS + 1e-6))
        if t < 3 - 1e-6
        else ("B", int((t - 1.4) * FPS + 1e-6))
    )
    yield "length", near(f.seconds, 6), f.seconds
    yield "right frames", (s := follows(f, want)) > 0.97, s


@task(
    "replace-sound",
    "Use the first 4 s of a.mp4. Remove its own sound and play music.wav instead.",
    "a.mp4 music.wav",
    "CLIP add a ON V1 AT 0 OUT 4 AS x VOLUME 0\nCLIP add music ON A1 AT 0 OUT 4 AS m",
)
def _(f):
    yield (
        "right frames",
        (s := follows(f, sequence(("A", 0, 4)))) > 0.97 and near(f.seconds, 4),
        s,
    )
    old = max(f.band(500, t, t + 0.06) for t in (0, 1, 2, 3))
    yield "old sound gone", old < -45, old
    yield "music present", f.band(220, 0.5, 3.5) > -20, f.band(220, 0.5, 3.5)


@task(
    "delivery",
    "Deliver the first 4 s of a.mp4 as 1920x1080 at 60 frames per second in H.264, under 6 MB.",
    "a.mp4",
    "CLIP add a ON V1 AT 0 OUT 4 AS x",
    "EXPORT {out} 1080p 60fps BITRATE 6M",
)
def _(f):
    size = f.path.stat().st_size / 1e6
    yield (
        "format",
        f.size == (1920, 1080) and near(f.fps, 60, 0.01) and f.codec == "h264",
        [f.size, f.fps, f.codec],
    )
    yield "size", size < 6, size
    yield "length", near(f.seconds, 4), f.seconds
    yield "right frames", (s := follows(f, sequence(("A", 0, 4)))) > 0.97, s
