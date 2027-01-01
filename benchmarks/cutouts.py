"""How exact cut-outs are, measured on shapes and made-up faces whose true outline is known.

python -m benchmarks.cutouts [quick]

Prints the mean distance between the measured and the true edge in pixels of the footage, for single pictures, for
films that were really compressed, and for eyes of six skin tones. Nothing is written outside the temporary folder."""

import math, sys, tempfile, time
from pathlib import Path

import av
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from footage import save, texture  # noqa: E402
from known import Face, compose, score, shape, skin, unsharp  # noqa: E402
from perception import cutting, eyes, follow  # noqa: E402

KINDS = "circle ellipse star blob hair".split()
BENDING = ["amoeba", "limb"]  # Something that changes its form all the time, and a body that swings an arm


def line(name, values, unit="px"):
    v = np.array(values, float)
    print(f"{name:34s} median {np.median(v):5.2f} {unit}   nine of ten under {np.percentile(v, 90):5.2f}   worst {v.max():5.2f}   ({len(v)})", flush=True)


def single(count, w=960, h=540):
    print("One picture, starting from an outline that is wrong by some pixels")
    for kind in KINDS:
        got = []
        for s in range(count):
            im, real = compose(shape(kind, w, h, s), skin(0.35, w, h, s), cv.resize(texture(s + 60, 900, 560, 24), (w, h)), seed=s)
            q = np.random.default_rng(s)
            m = np.float32([[1 + q.uniform(-0.02, 0.02), 0, 0], [0, 1 + q.uniform(-0.02, 0.02), 0]])
            m[:, 2] = np.array([w / 2, h / 2]) - m[:, :2] @ [w / 2, h / 2] + q.uniform(-3, 3, 2)
            rough = cv.warpAffine(np.uint8(real > 0.5), m, (w, h)) > 0
            got.append(score(cutting.refine(im, rough, 7), real)["edge"])
        line("  " + kind, got)


def unclear(count, w=640, h=360):
    print("One picture, edges that are out of focus or that move while the picture is taken")
    for name, how in (("6 pixels wide", dict(blur=1.5)), ("12 pixels wide", dict(blur=3.0)), ("19 pixels wide", dict(blur=5.0)), ("moves by 9 pixels", dict(move=9)), ("moves by 17 pixels", dict(move=17))):
        got = []
        for s in range(count):
            im, real = unsharp(("circle", "star", "blob")[s % 3], w, h, s, **how)
            got.append(score(cutting.refine(im, real > 0.5, 5), real)["edge"])
        line("  " + name, got)


def film(kind, s, n, w=640, h=360):
    wall, fore = cv.resize(texture(s + 5, 900, 560, 30), (int(w * 1.3), int(h * 1.3))), skin(0.35, 2 * w, 2 * h, s)
    im, al = [], []
    for i in range(n):
        t = i / 30
        cx, cy = w * (0.5 + 0.16 * math.sin(2.2 * t + s)), h * (0.5 + 0.10 * math.sin(2.9 * t + 2 * s))
        big = 0.24 * h if kind in BENDING else 0.25 * h * (1 + 0.12 * math.sin(3 * t))
        a = shape(kind, w, h, s, cx, cy, big, 0.7 * math.sin(1.7 * t), t)
        back = wall[int(20 + 12 * math.sin(t)) :, 10 + 2 * i % 90 :][:h, :w]
        x, real = compose(a, fore[int(h - cy) :][:h, int(w - cx) :][:, :w], back, seed=i)
        im.append(x), al.append(real)
    return im, al


def decoded(folder, pictures):
    path = save(Path(folder) / f"{time.time_ns()}.mp4", pictures)
    with av.open(str(path)) as f:
        return [x.to_ndarray(format="rgb24") for x in f.decode(video=0)]


def films(folder, count, n):
    print(f"Followed through a compressed film of {n} pictures, 640x360")
    clock, pictures = 0.0, 0
    for kind in KINDS + BENDING:
        got = []
        for s in range(count):
            im, al = film(kind, s, n)
            seen, t = decoded(folder, im), time.perf_counter()
            got += [score(m, real)["edge"] for m, real in zip(follow.shape(seen, al[0] > 0.5), al)]
            clock, pictures = clock + time.perf_counter() - t, pictures + n
        line("  " + kind, got)
    print(f"  {clock / pictures:.2f} s for each picture")


def looks(folder, count, n):
    print(f"Eyes in compressed films of {n} pictures, 640x360, 60 pixels wide")
    missed = total = 0
    for tone, name in enumerate(("very light", "light", "tan", "brown", "dark", "rosy")):
        rows = {k: [] for k in ("white", "iris", "opening")}
        for s in range(count):
            f = Face(40 + s, 640, 360, 60.0, tone)
            drawn = [f.draw(0.5 + i / 30) for i in range(n)]
            pics = decoded(folder, [d[0][:, :, ::-1] for d in drawn])
            found = follow.eyepath(pics, earlier=lambda k, first: ((m, pics[m]) for m in range(k - 1, first - 1, -1)))
            total, missed = total + 1, missed + (len(found) < 2)
            for i, (_, real, facts) in enumerate(drawn):
                here = [e for e in found if e.first <= i < e.first + len(e.rows)]
                if len(here) < 2 or facts[0]["open"] < 0.5:
                    continue
                for k, got in rows.items():
                    sheet = np.zeros((360, 640), np.float32)
                    for e in here:
                        m, top, left = follow.eyemasks(e.pieces[i - e.first], e.rows[i - e.first], e.usual)[k]
                        view = sheet[top : top + m.shape[0], left : left + m.shape[1]]
                        np.maximum(view, m, out=view)
                    got.append(score(sheet, real[k])["edge"])
        for k, got in rows.items():
            if got:
                line(f"  {name}: {k}", got)
    print(f"  Not found in {missed} of {total} films")


def rough(count):
    hits = tries = 0
    for s in range(count):
        f = Face(s, 960, 540, (36.0, 48.0, 60.0, 80.0)[s % 4])
        for t in (0.4, 0.9, 1.5):
            im, _, facts = f.draw(t + 0.37 * s)
            if len(facts) == 2 and facts[0]["open"] > 0.5:
                tries += 1
                hits += any(all(np.hypot(p[i][0] - facts[i]["x"], p[i][1] - facts[i]["y"]) < 0.8 * facts[i]["half"] for i in (0, 1)) for p in eyes.pairs(im))
    print(f"Both eyes found in a single picture: {hits} of {tries}")


if __name__ == "__main__":
    quick = "quick" in sys.argv
    with tempfile.TemporaryDirectory() as folder:
        single(2 if quick else 12)
        unclear(3 if quick else 12)
        films(folder, 1 if quick else 4, 8 if quick else 45)
        rough(4 if quick else 48)
        looks(folder, 1 if quick else 2, 8 if quick else 45)
