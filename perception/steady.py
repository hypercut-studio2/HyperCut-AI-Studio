"""STABILIZE: measure how a camera shakes and work out how to hold the picture still.

The way of the camera is measured from hundreds of small details from picture to picture. What most of them do is the
camera, and what a few of them do is somebody who walks through the picture. Then a calm way is looked for that stays
so close to the real one that only a thin edge has to be cut off."""

import hashlib, json, math

import cv2 as cv
import numpy as np
from scipy.linalg import solveh_banded

from engine.model import safe
from engine.steady import needed

VERSION, SIDE = 1, 960
KINDS = ("smooth", "still")


def between(old, new):
    """Movement of the whole picture between two gray pictures: (x, y, turn, log zoom, share of details that agree)."""
    points = cv.goodFeaturesToTrack(old, 420, 0.008, 9)
    if points is None or len(points) < 10:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    size = dict(winSize=(21, 21), maxLevel=4, criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01))
    there, ok, _ = cv.calcOpticalFlowPyrLK(old, new, points, None, **size)
    back, fine, _ = cv.calcOpticalFlowPyrLK(new, old, there, None, **size)
    good = (ok.ravel() == 1) & (fine.ravel() == 1) & (np.abs(points - back).reshape(-1, 2).max(1) < 0.6)
    if good.sum() < 10:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    m, used = cv.estimateAffinePartial2D(points[good], there[good], method=cv.RANSAC, ransacReprojThreshold=0.9, maxIters=3000, confidence=0.995, refineIters=20)
    if m is None or used.mean() < 0.2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    h, w = old.shape
    middle = np.array([(w - 1) / 2, (h - 1) / 2])
    x, y = m[:, :2] @ middle + m[:, 2] - middle
    return float(x) / w, float(y) / w, math.atan2(m[1, 0], m[0, 0]), math.log(max(0.2, math.hypot(m[0, 0], m[1, 0]))), float(used.mean())


def measured(root, info, first, last, progress=None, stop=None):
    """How the camera moves in a stretch of a file: {times, steps, cuts}. Kept in cache/, because it takes a while."""
    from .cutout import pictures
    from .follow import newshot, tiny

    path = safe(root, info["path"])
    state = path.stat()
    key = hashlib.sha256(json.dumps([VERSION, path.name, state.st_size, state.st_mtime_ns, round(first, 3), round(last, 3)]).encode()).hexdigest()[:20]
    kept = root / "cache" / f"steady-{key}.json"
    if kept.is_file():
        return json.loads(kept.read_text(encoding="utf-8"))
    times, steps, cuts, old, small = [], [], [], None, None
    total = max(1, round((last - first) * (info.get("fps") or 30)))
    for t, rgb in pictures(path, first, last, SIDE):
        gray, before, small = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), small, tiny(rgb)
        fresh = before is not None and newshot(before, small)
        times.append(round(t, 5))
        steps.append((0.0,) * 5 if old is None or fresh else tuple(round(v, 7) for v in between(old, gray)))
        if fresh:
            cuts.append(len(times) - 1)
        old = gray
        if stop and stop():
            from engine.export import Cancelled

            raise Cancelled("Stabilising cancelled")
        if progress:
            progress(min(total, len(times)), total)
    out = dict(times=times, steps=steps, cuts=cuts, size=[info["width"], info["height"]])
    kept.parent.mkdir(exist_ok=True)
    kept.write_text(json.dumps(out), encoding="utf-8")
    return out


def eased(path, pull, order):
    """The calmest line near a path. pull says how strongly each point holds on to it, order 1 likes to stand still and
    order 2 to go straight on."""
    n = len(path)
    if n < 4:
        return np.repeat(np.average(path, 0, pull if pull.any() else None)[None], n, 0)
    d = np.array([-1.0, 1.0]) if order == 1 else np.array([1.0, -2.0, 1.0])
    k = len(d)
    band = np.zeros((k, n))
    for i in range(k):
        for j in range(i, k):
            row = np.zeros(n)
            row[j : j + n - k + 1] = d[i] * d[j]
            band[k - 1 - (j - i)] += row
    band[k - 1] += pull
    return solveh_banded(band, path * pull[:, None])


def calmed(path, fps, amount, kind, crop, w, h):
    """The way that the camera should have taken: [x, y, turn] for each picture, never further from the real way than the
    edge that may be cut off allows."""
    order = 1 if kind == "still" else 2
    slow = 0.03 if kind == "still" else 0.13 * 10 ** (1.25 * (1 - amount))  # Everything that is faster goes, in 1/s
    base = (2 * math.pi * slow / fps) ** (2 * order)
    pull = np.full(len(path), base)
    room = 1 + crop
    size = np.array([w, w, 1.0])
    calm = path
    for _ in range(60):
        calm = eased(path / size, pull, order) * size
        off = calm - path
        z = needed(off[:, 0], off[:, 1], off[:, 2], w, h)
        far = z > room
        if not far.any():
            break
        # Hold on more tightly where too much would be cut off, and around it as well so that nothing jerks
        more = np.where(far, 1 + 2.5 * np.clip((z - 1) / crop - 1, 0.15, 2), 1.0)
        reach = max(1, int(0.25 * fps))
        more = cv.GaussianBlur(cv.dilate(more[None].astype(np.float32), np.ones((1, 2 * reach + 1), np.uint8)), (0, 0), 0.4 * reach + 0.5)[0]
        pull = pull * np.maximum(1.0, more)
    return calm


def shake(path, fps, w):
    """How much a path trembles, in pixels of a picture that is 1920 wide: what is left when slow movements are gone."""
    if len(path) < 5:
        return 0.0
    base = (2 * math.pi * 0.8 / fps) ** 4
    rest = path - eased(path, np.full(len(path), base), 2)
    turned = rest[:, 2] * 0.35 * w  # What a turn moves at some distance from the middle
    return float(np.sqrt((rest[:, 0] ** 2 + rest[:, 1] ** 2 + turned**2).mean())) * 1920 / w


def solve(found, fps, amount=0.6, kind="smooth", crop=0.12):
    """The rows for a clip and what was reached: (rows, facts)."""
    w, h = found["size"]
    steps, n = np.array(found["steps"], float).reshape(-1, 5), len(found["times"])
    ends = [0, *found["cuts"], n]
    x, y, turn, zooms, before, after, seen = np.zeros(n), np.zeros(n), np.zeros(n), [], [], [], []
    for a, b in zip(ends, ends[1:]):
        path = np.cumsum(steps[a:b, :3] * [w, w, 1], 0)
        calm = calmed(path, fps, amount, kind, crop, w, h) if b - a > 2 else path
        off = calm - path
        z = float(needed(off[:, 0], off[:, 1], off[:, 2], w, h).max())
        zooms.append([found["times"][a], round(min(z, 1 + 1.6 * crop) * 1.0015, 5)])
        x[a:b], y[a:b], turn[a:b] = off.T
        before.append((shake(path, fps, w), b - a))
        after.append((shake(calm, fps, w), b - a))
        seen += steps[a + 1 : b, 4].tolist()
    mean = lambda rows: round(math.sqrt(sum(v * v * k for v, k in rows) / max(1, sum(k for _, k in rows))), 2)  # noqa: E731
    rows = dict(
        times=found["times"],
        x=[round(v / w, 6) for v in x],
        y=[round(v / w, 6) for v in y],
        turn=[round(math.degrees(v), 5) for v in turn],
        zooms=zooms,
        amount=amount,
        mode=kind,
        crop=crop,
    )
    facts = dict(shake_before=mean(before), shake_after=mean(after), zoom=round(max(z for _, z in zooms), 4), sure=round(float(np.median(seen)), 2) if seen else 0.0, pictures=n)
    return rows, facts


def command(p, k, c, words, root, notes=None, progress=None, stop=None):
    """STABILIZE CLIP [AMOUNT A] [MODE smooth|still] [CROP P] or STABILIZE CLIP off."""
    from dsl.cutouts import shown
    from dsl.parser import number, options
    from dsl.schema import EditError

    form = "STABILIZE CLIP [AMOUNT 0..1] [MODE smooth|still] [CROP 2%..30%], or STABILIZE CLIP off"
    if [w.lower() for w in words] == ["off"]:
        if "steady" not in c:
            raise EditError(f"'{k}' is not stabilised", "invalid")
        del c["steady"]
        return None
    d = options(words)
    amount, kind = number(d.pop("amount", "0.6")), d.pop("mode", "smooth").lower()
    crop = d.pop("crop", "12%")
    crop = float(crop[:-1]) / 100 if crop.endswith("%") else number(crop)
    if d or kind not in KINDS or not 0 <= amount <= 1 or not 0.02 <= crop <= 0.3:
        raise EditError("STABILIZE has no such setting", "syntax", form)
    if c["kind"] != "clip" or not p["assets"][c["asset"]]["width"] or p["assets"][c["asset"]]["still"]:
        raise EditError(f"'{k}' is no film, so nothing shakes in it", "invalid")
    info = p["assets"][c["asset"]]
    first, last = shown(p, c)
    found = measured(root, info, first, last, progress, stop)
    if len(found["times"]) < 3:
        raise EditError(f"'{k}' is too short to be stabilised", "invalid")
    c["steady"], facts = solve(found, info.get("fps") or 30, amount, kind, crop)
    say = lambda code, text: notes is not None and notes.append(dict(code=code, clip=k, message=text, **facts))  # noqa: E731
    if facts["sure"] < 0.35:
        say("unsure", "Most of the picture moves on its own, so the movement of the camera is hard to measure. Look at the result")
    say("steadied", f"The picture trembled by {facts['shake_before']:.1f} pixels and now by {facts['shake_after']:.1f}. {100 * (facts['zoom'] - 1):.0f}% of it is cut off at the edges")
    return facts
