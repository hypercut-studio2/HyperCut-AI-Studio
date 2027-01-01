"""Facts about movement and picture quality that need more than one frame.

Everything here is measured from pixels: no model, no guess about what a thing is. A moving
region is a part of the picture that moves differently from the rest. It is not recognised.
"""

import math
from collections import deque
import cv2 as cv
import numpy as np

W, H = 256, 144  # Size of the pictures that are measured
GRID = (32, 18)
SMALL = (64, 36)
_y, _x = np.mgrid[: GRID[1], : GRID[0]].astype(np.float32)
_x = (_x.ravel() + 0.5) * W / GRID[0] - W / 2
_y = (_y.ravel() + 0.5) * H / GRID[1] - H / 2
# u = tx + zoom * x - roll * y    v = ty + zoom * y + roll * x
MODEL = np.vstack(
    [
        np.column_stack([np.ones_like(_x), np.zeros_like(_x), _x, -_y]),
        np.column_stack([np.zeros_like(_x), np.ones_like(_x), _y, _x]),
    ]
)
MODEL = MODEL.astype(np.float32)
STEADY = np.eye(4, dtype=np.float32) * 1e-3
_X = (np.arange(W, dtype=np.float32) + 0.5 - W / 2)[None, :]
_Y = (np.arange(H, dtype=np.float32) + 0.5 - H / 2)[:, None]
WAYS = "right down-right down down-left left up-left up up-right".split()


def slope(gray):
    """How steeply brightness changes, in levels per pixel."""
    return cv.magnitude(*(cv.Sobel(gray, cv.CV_32F, *d, scale=1 / 8) for d in ((1, 0), (0, 1))))


def whole(flow, steep):
    """(tx, ty, zoom, roll) in pixels that most of the picture follows in one frame.

    steep is slope() of the picture. Flow is too small where nothing can be followed, so
    parts with detail count more."""
    g = cv.resize(flow, GRID, interpolation=cv.INTER_AREA).reshape(-1, 2)
    v = np.concatenate([g[:, 0], g[:, 1]])
    detail = cv.resize(steep * steep, GRID, interpolation=cv.INTER_AREA).ravel()
    detail = detail / (detail + 2 * float(detail.mean()) + 1e-3)
    weight = detail
    fit = np.zeros(4, np.float32)
    for _ in range(3):
        heavy = MODEL.T * np.concatenate([weight, weight])
        fit = np.linalg.solve(heavy @ MODEL + STEADY, heavy @ v)
        off = v - MODEL @ fit
        off = np.hypot(off[: len(g)], off[len(g) :])
        weight = detail / (1 + (off / max(0.15, 1.5 * float(np.median(off)))) ** 2)
    return fit


def left_over(flow, fit):
    """The movement of every pixel without the movement of the whole picture."""
    tx, ty, zoom, roll = map(np.float32, fit)
    out = flow.copy()
    out[:, :, 0] -= (tx + zoom * _X) - roll * _Y
    out[:, :, 1] -= (ty + zoom * _Y) + roll * _X
    return out


def length(flow):
    return cv.magnitude(*cv.split(flow))


def way(dx, dy):
    """A word for a direction on the screen."""
    return WAYS[round(math.degrees(math.atan2(dy, dx)) / 45) % 8]


def sharpness(gray):
    """Share of all edges that is fine, 0..1. Crisp pictures reach about a half, soft ones a tenth."""
    x = gray.astype(np.float32)
    fine, coarse = (float((slope(cv.GaussianBlur(x, (0, 0), r)) ** 2).mean()) for r in (0.7, 2.0))
    if fine < 0.3:  # Hardly any edge. Either there is nothing to see, or it is all soft
        return 0.0 if x.std() > 10 else None
    return round(max(0.0, 1 - coarse / fine), 3)


def exposure(gray):
    """Mean level and the shares that are pure black and pure white."""
    n = gray.size
    return dict(
        level=round(float(gray.mean()), 1),
        dark=round(float((gray <= 4).sum() / n), 3),
        blown=round(float((gray >= 251).sum() / n), 3),
    )


def fingerprint(gray):
    """64 bits of brightness layout. Similar pictures differ in few of them."""
    a = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA).astype(int)
    bits = (a[:, 1:] > a[:, :-1] + 1).ravel()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def differing(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


class Regions:
    """Follows parts of the picture that move on their own."""

    def __init__(self):
        self.last, self.count = {}, 0
        self.start()

    def add(self, before, gray, flow):
        """One frame and its optical flow. Returns whether the whole picture is on the move."""
        fit = whole(flow, slope(before))
        rest = left_over(flow, fit)
        cv.accumulate(rest, self.drift)
        self.frames += 1
        if self.first is None:
            self.first = before
        tx, ty, zoom, roll = map(float, fit)
        cx, cy = W / 2 - 0.5, H / 2 - 0.5
        self.path = np.array(
            [[1 + zoom, -roll, tx - zoom * cx + roll * cy], [roll, 1 + zoom, ty - zoom * cy - roll * cx], [0, 0, 1]]
        ) @ self.path
        self.now = gray
        self.camera = self.camera + fit
        size, left = (cv.mean(length(a))[0] for a in (flow, rest))
        share = 1 - min(1, left / size) if size > 0.05 else 0.0
        if size > 0.05:
            self.explained.append(share)
        self.total += cv.mean(flow)[:2]
        self.size += size
        return size > 1.2 and share > 0.6

    def cut(self):
        self.last = {}
        self.start()

    def start(self):
        self.drift = np.zeros((H, W, 2), np.float32)
        self.first, self.now, self.path = None, None, np.eye(3)
        self.frames, self.camera, self.explained = 0, np.zeros(4), []
        self.total, self.size = np.zeros(2), 0.0

    def window(self, t, seconds):
        """(facts of the window, moving regions) since the last call."""
        n, out = self.frames, []
        facts = dict(coherence=0.0, explained=None, heading=None)
        if n:
            push = np.hypot(*self.total)
            facts["coherence"] = round(float(push / max(1e-6, self.size)), 3)
            if self.size / n > 0.12 and facts["coherence"] > 0.25:
                facts["heading"] = way(*self.total)
            if self.explained:
                facts["explained"] = round(float(np.mean(self.explained)), 3)
            out = self.find(t, max(seconds, 1e-3))
        self.start()
        return facts, out

    def proof(self, busy):
        """Pixels that changed more than the movement of the whole picture can explain.

        Flow is unsure in smooth areas, so flow alone would report regions that do not exist.
        busy marks what seems to move on its own. The pictures are laid over each other with
        and without it, and only what differs both times is believed."""
        back = np.linalg.inv(self.path)[:2].astype(np.float32)
        if np.abs(back - np.eye(3)[:2]).max() <= 0.2:
            return self.differs(back)
        calm = 1 - cv.dilate(busy, np.ones((15, 15), np.uint8))
        return self.differs(self.aligned(back, None)) & self.differs(self.aligned(back, calm))

    def aligned(self, back, mask):
        """Small errors of every frame add up. Lays the first picture exactly over the last."""
        stop = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 12, 1e-3)
        a, b = (cv.resize(x, (W // 2, H // 2), interpolation=cv.INTER_AREA) for x in (self.now, self.first))
        if mask is not None:
            mask = cv.resize(mask, (W // 2, H // 2), interpolation=cv.INTER_NEAREST)
            if mask.mean() < 0.3:
                return back
        half = np.float32([[1, 1, 0.5], [1, 1, 0.5]])
        m = back.copy()
        m[:, 2] += 0.5 * (m[:, :2].sum(axis=1) - 1)  # Pixel centres of the two sizes differ
        try:
            _, m = cv.findTransformECC(a, b, m * half, cv.MOTION_AFFINE, stop, mask, 3)
        except cv.error:
            return back  # Too different. The sum of the frames stays the best answer
        m /= half
        m[:, 2] -= 0.5 * (m[:, :2].sum(axis=1) - 1)
        return m

    def differs(self, back):
        how = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        moved = cv.warpAffine(self.first, back, (W, H), flags=how, borderMode=cv.BORDER_REPLICATE)
        inside = cv.warpAffine(np.ones((H, W), np.uint8), back, (W, H), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
        steep = cv.max(slope(moved), slope(self.now))
        off = cv.absdiff(self.now, moved).astype(np.float32)
        # Less than a pixel is no proof, and neither is what came in from outside the picture.
        return (off - 0.7 * cv.dilate(steep, np.ones((3, 3), np.uint8)) > 4) & (cv.erode(inside, np.ones((5, 5), np.uint8)) > 0)

    def find(self, t, seconds):
        size, rows, proof = length(self.drift), [], None
        if float(size.max()) < 0.8:
            return self.follow(t, rows)
        for _ in range(3):  # What moves fast is found first, then what moves slowly beside it
            limit = max(0.8, 0.35 * float(np.percentile(size, 99.7)))
            mask = cv.morphologyEx((size > limit).astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if not mask.any():
                break
            proof = self.proof(mask) if proof is None else proof
            rows += self.parts(mask, size, proof, seconds)
            # Flow spreads around whatever moves. That rim is not another thing.
            size = np.where(cv.dilate(mask, np.ones((31, 31), np.uint8)) > 0, 0, size)
        rows.sort(key=lambda r: -r.pop("force"))
        return self.follow(t, rows[:6])

    def parts(self, mask, size, proof, seconds):
        """The connected areas of a mask that are proven to move on their own."""
        count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        rows = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < 0.0015 * W * H or area > 0.7 * W * H:
                continue
            part = labels[y : y + h, x : x + w] == i
            if proof[y : y + h, x : x + w][part].mean() < 0.08:
                continue
            dx, dy = self.drift[y : y + h, x : x + w][part].mean(axis=0)
            # The region covers the way it went in this time. What is left is the thing itself.
            tight = [max(0.35 * w, w - abs(dx)), max(0.35 * h, h - abs(dy))]
            cx, cy = x + w / 2, y + h / 2
            rows.append(
                dict(
                    box=[
                        round(float((cx - tight[0] / 2) / W), 4),
                        round(float((cy - tight[1] / 2) / H), 4),
                        round(float(tight[0] / W), 4),
                        round(float(tight[1] / H), 4),
                    ],
                    velocity=[round(float(dx / W / seconds), 4), round(float(dy / H / seconds), 4)],
                    area=round(float(area / (W * H)), 4),
                    force=float(size[y : y + h, x : x + w][part].sum()),
                )
            )
        return rows

    def follow(self, t, rows):
        """Give a region the number of the one that was expected here."""
        free = {k: v for k, v in self.last.items() if t - v["t"] <= 0.8}
        now = {}
        for r in rows:
            cx, cy = r["box"][0] + r["box"][2] / 2, r["box"][1] + r["box"][3] / 2
            best, k = 0.16, None
            for key, old in free.items():
                gone = t - old["t"]
                ox = old["box"][0] + old["box"][2] / 2 + old["velocity"][0] * gone
                oy = old["box"][1] + old["box"][3] / 2 + old["velocity"][1] * gone
                far = math.hypot(cx - ox, cy - oy) + 0.2 * abs(r["area"] - old["area"]) ** 0.5
                if far < best:
                    best, k = far, key
            if k is None:
                self.count += 1
                k = self.count
            else:
                old = free.pop(k)
                gone = max(1e-3, t - old["t"])
                # Two positions tell the speed better than flow, which is weaker at the rim.
                r["velocity"] = [
                    round((cx - old["box"][0] - old["box"][2] / 2) / gone, 4),
                    round((cy - old["box"][1] - old["box"][3] / 2) / gone, 4),
                ]
            now[k] = dict(r, id=k, t=t)
        self.last = {**free, **now}
        return list(now.values())


class Blends:
    """Finds dissolves and fades, where one picture turns into another over many frames."""

    def __init__(self, fps):
        self.size = max(6, min(45, round(1.2 * fps)))
        self.steps = sorted({max(5, round(k * fps)) for k in (0.25, 0.4, 0.6, 0.85, 1.15)})
        self.steps = [n for n in self.steps if n < self.size] or [self.size - 1]
        self.rows, self.found, self.count = deque(maxlen=self.size), [], 0

    def cut(self):
        self.rows.clear()

    def add(self, t, gray, moving=False):
        """moving says that the whole picture slides or zooms, which is not a dissolve."""
        small = cv.resize(gray, SMALL, interpolation=cv.INTER_AREA).astype(np.float32).ravel()
        self.rows.append((t, small, moving, float(small.std())))
        self.count += 1
        if self.count % 2:
            return
        best = None
        for n in self.steps:
            if len(self.rows) > n:
                hit = self.test(n)
                if hit and (best is None or worth(hit) > worth(best)):
                    best = hit
        if not best:
            return
        old = self.found[-1] if self.found else None
        if old and best["start"] < old["end"] + 0.05:  # The same one, seen again
            if worth(best) > 1.02 * worth(old):
                self.found[-1] = best
        else:
            self.found.append(best)

    def test(self, n):
        rows = list(self.rows)[-n - 1 :]
        A, D = rows[0][1], rows[-1][1] - rows[0][1]
        power = float(D @ D)
        change = math.sqrt(power / D.size)
        deep = np.array([r[3] for r in rows])
        a, b = deep[0], deep[-1]
        # Most stretches are ruled out here, before the pictures between are looked at.
        if change < 12 or max(a, b) < 8 or (min(a, b) >= 5 and deep.min() > 0.88 * min(a, b)):
            return None
        F = np.array([r[1] for r in rows])
        u = (F - A) @ D / power  # How far each picture is on the way from the first to the last
        step = np.diff(u)
        if step.min() < -0.08 or step.max() > 0.45 or ((u > 0.12) & (u < 0.88)).sum() < 3:
            return None
        alike = float(((A - A.mean()) * (F[-1] - F[-1].mean())).mean() / max(1e-6, a * b))
        if min(a, b) >= 5 and sum(r[2] for r in rows) > n / 2:
            return None
        if min(a, b) < 5:
            kind = "fade_out" if b < a else "fade_in"
        elif alike > 0.6:
            return None  # The same picture became brighter or darker
        else:
            kind = "dissolve"
        # Two pictures laid over each other have less contrast than either, by an amount that
        # follows from the mix. Things that move keep their contrast, so a pan does not fit.
        mixed = np.sqrt(np.maximum(0, ((1 - u) * a) ** 2 + (u * b) ** 2 + 2 * u * (1 - u) * alike * a * b))
        off = float(np.abs(deep - mixed).max() / max(a, b))
        if off > 0.13:
            return None
        # Where the change really begins and ends inside the window
        ts = [r[0] for r in rows]
        first = max(0, int(np.argmax(u > 0.05)) - 1)
        last = min(len(u) - 1, len(u) - int(np.argmax(u[::-1] < 0.95)))
        if ts[last] - ts[first] < 0.12:
            return None
        return dict(kind=kind, start=ts[first], end=ts[last], fit=round(1 - off, 3), change=round(change, 1))


def worth(hit):
    """A window that holds the whole change beats one that fits a part of it closely."""
    return hit["change"] * hit["fit"]


class Odd:
    """Single frames that differ from both neighbours, such as a gap of one frame."""

    def __init__(self):
        self.rows, self.found = deque(maxlen=3), []

    def add(self, t, gray):
        self.rows.append((t, cv.resize(gray, SMALL, interpolation=cv.INTER_AREA).astype(np.int16)))
        if len(self.rows) == 3:
            (_, a), (at, b), (_, c) = self.rows
            sides = float(np.abs(a - c).mean())
            alone = min(float(np.abs(a - b).mean()), float(np.abs(b - c).mean()))
            if alone > 12 and alone > 5 * sides + 4:
                self.found.append(round(at, 6))


def repeated(windows, shots, limit=6):
    """Pairs of shots that show nearly the same picture."""
    keys = []
    for s in shots:
        inside = [w for w in windows if s["start"] <= w["t"] < s["end"] and w.get("print")]
        keys.append(inside[len(inside) // 2] if inside else None)
    out = []
    for i, a in enumerate(keys):
        for j in range(i + 1, len(keys)):
            b = keys[j]
            if not a or not b or min(a["print"].count("0"), b["print"].count("0")) > 13:
                continue  # A plain picture resembles every plain picture
            bits = differing(a["print"], b["print"])
            colour = float(np.sum(np.sqrt(np.multiply(a["histogram"], b["histogram"]))))
            if bits <= limit and colour > 0.85:
                out.append(dict(shots=[i + 1, j + 1], times=[a["t"], b["t"]], likeness=round((1 - bits / 64) * colour, 3)))
    return out
