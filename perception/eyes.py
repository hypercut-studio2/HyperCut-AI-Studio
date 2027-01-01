"""Eyes as exact curves: both lids, the iris and the pupil, finer than the picture.

An eye is described by a few numbers: where it is, how wide and how open, how its lids bend, and where the
iris stands. For any such numbers it is known which colour a pixel should have, once the colours of the
skin, the white, the iris and the lashes are known, and these follow from the picture itself. The numbers
whose drawing comes closest to the picture are the answer. Because thousands of pixels decide together,
the curves lie where they should within a small part of a pixel.

The detector for faces and eyes comes with OpenCV. It knows upright faces that look towards the camera."""

from functools import lru_cache

import cv2 as cv
import numpy as np

# x, y, half: pixels. turn: radians. The rest counts in half widths of the eye
NAMES = "x y half turn up low lean sag ix iy r".split()
X, Y, HALF, TURN, UP, LOW, LEAN, SAG, IX, IY, R = range(11)
USUAL = np.float64([0, 0, 1, 0, 0.44, 0.25, 0.0, 0.0, 0.0, -0.05, 0.44])
LOOSE = np.float64([0.40, 0.28, 0.16, 0.10, 0.18, 0.09, 0.16, 0.16, 0.30, 0.08, 0.04])  # x, y and half count in half widths here
LEAST = np.float64([-np.inf, -np.inf, 3.0, -np.inf, -0.6, 0.06, -0.45, -0.45, -0.75, -0.35, 0.32])
MOST = np.float64([np.inf, np.inf, np.inf, np.inf, 0.95, 0.62, 0.45, 0.45, 0.75, 0.25, 0.56])
STEP = np.float64([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.04, 0.04, 0.02, 0.02, 0.015])
LASH = 0.10  # Thickness of the dark line on the upper lid
RIM = 0.09  # Thickness of the edge of the lower lid, which can be darker or lighter than the skin
WIDE = 72  # Pixels of a half eye at most that the fit looks at


@lru_cache(8)
def cascade(name):
    return cv.CascadeClassifier(cv.data.haarcascades + name + ".xml")


# ---------------------------------------------------------------- where eyes are


def turned(gray, angle):
    if not angle:
        return gray, None
    h, w = gray.shape
    m = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv.warpAffine(gray, m, (w, h), borderMode=cv.BORDER_REPLICATE), cv.invertAffineTransform(m)


def back(point, m):
    return point if m is None else tuple(m @ np.array([*point, 1.0]))


def faces(gray, least=0.05):
    """[(x, y, w, h, angle, points)] of upright and slightly turned faces, the largest first."""
    h, w = gray.shape
    k = min(1.0, 900 / max(h, w))
    small = cv.resize(gray, None, fx=k, fy=k, interpolation=cv.INTER_AREA) if k < 1 else gray
    size = max(22, int(least * min(small.shape)))
    for angle in (0, 14, -14, 28, -28):
        look, m = turned(small, angle)
        out = []
        for name in ("haarcascade_frontalface_alt2", "haarcascade_frontalface_default"):
            found, _, sure = cascade(name).detectMultiScale3(look, 1.08, 4, minSize=(size, size), outputRejectLevels=True)
            out += [(*(float(v) / k for v in f), angle, float(np.ravel(s)[0])) for f, s in zip(found, sure)]
            if out:
                break
        if out:
            return sorted(out, key=lambda f: -f[2] * f[3])[:6]
    return []


def prepared(gray):
    """The picture as it is, and three more views of it. The ready-made detector looks for eyes that are darker than the
    cheeks, and it was mostly shown light skin. In a dark face the white of the eyes is the brightest part. The second
    and the third view take small bright spots away, so that eyes are dark again and every skin tone is found."""
    yield gray
    level = cv.createCLAHE(4.0, (6, 6))
    for size in (0.0142, 0.023):
        yield level.apply(dimmed(gray, max(3, round(size * max(gray.shape)))))
    yield cv.equalizeHist(gray)


def dimmed(gray, k):
    """Without bright spots that are smaller than k pixels."""
    return cv.morphologyEx(gray, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k | 1, k | 1)))


def pairs(rgb):
    """Rough places of eyes: [((x, y, half), (x, y, half), turn)], left one in the picture first."""
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    k = min(1.0, 900 / max(gray.shape))  # Eyes of 12 pixels are the smallest that can be cut out
    small = cv.resize(gray, None, fx=k, fy=k, interpolation=cv.INTER_AREA) if k < 1 else gray
    places = []  # [votes, pair]. Something in the background may look like a face in one view, but hardly in several
    for view in prepared(small):
        found = faces(view)
        for vote, pair in [*((1.0, p) for p in shown(small, found)), *((0.4, p) for p in shown(small, found, guess=True))]:
            gap = np.hypot(pair[1][0] - pair[0][0], pair[1][1] - pair[0][1])
            near = lambda q: max(np.hypot(q[i][0] - pair[i][0], q[i][1] - pair[i][1]) for i in (0, 1)) < 0.35 * gap  # noqa: E731
            old = next((row for row in places if near(row[1])), None)
            if old is None:
                places.append([vote, pair, vote])
            else:
                old[0] += vote
                if vote > old[2]:
                    old[1:] = pair, vote
    size = lambda p: np.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1])  # noqa: E731
    places.sort(key=lambda row: -row[0] * size(row[1]) ** 0.5)
    return [tuple((x / k, y / k, half / k) for x, y, half in p[:2]) + (p[2],) for _, p, _ in places[:3]]


def shown(gray, found_faces, guess=False):
    """The eyes of some faces: [(eye, eye, turn)]. guess takes the places where eyes usually are. Whether there really
    are eyes is decided later by an exact look."""
    found = []
    for x, y, w, h, angle, _ in found_faces:
        H, W = gray.shape
        # Straightened and at a size that the detector for eyes likes
        k, side = 260 / w, 260
        middle = back((x + w / 2, y + h / 2), None if not angle else cv.invertAffineTransform(cv.getRotationMatrix2D((W / 2, H / 2), angle, 1)))
        m = cv.getRotationMatrix2D(middle, angle, k)
        m[:, 2] += side / 2 - middle[0], side / 2 - middle[1]
        face = cv.warpAffine(gray, m, (side, side), flags=cv.INTER_LINEAR if k > 1 else cv.INTER_AREA, borderMode=cv.BORDER_REPLICATE)
        undo = cv.invertAffineTransform(m)
        halves = []
        for a, b, wish in () if guess else ((18, 135, 0.315), (125, 242, 0.685)):
            part = face[44:150, a:b]
            best = None
            for view in (part, dimmed(part, 13), dimmed(part, 21)):
                view = cv.equalizeHist(view)
                for name in ("haarcascade_eye", "haarcascade_eye_tree_eyeglasses"):
                    for ex, ey, ew, eh in cascade(name).detectMultiScale(view, 1.06, 3, minSize=(26, 26), maxSize=(78, 78)):
                        cx, cy = a + ex + ew / 2, 44 + ey + eh / 2 + 0.02 * eh
                        far = abs(cx / side - wish) * 2.2 + abs(cy / side - 0.385) * 2.0 + abs(ew / side - 0.2) * 0.8
                        if best is None or far < best[0]:
                            best = far, cx, cy
                if best and best[0] < 0.3:
                    break
            halves.append(best[1:] if best and best[0] < 0.42 else None)
        if guess:
            halves = [(0.32 * side, 0.39 * side), (0.68 * side, 0.39 * side)]
        elif halves[0] is None and halves[1] is None:
            continue
        a, b = halves
        a = a or (side - b[0], b[1])  # The other half of a face looks much the same
        b = b or (side - a[0], a[1])
        gap = np.hypot(b[0] - a[0], b[1] - a[1])
        if not 0.24 * side < gap < 0.62 * side or abs(b[1] - a[1]) > 0.3 * gap:
            continue
        p, q = back(a, undo), back(b, undo)
        half = 0.235 * np.hypot(q[0] - p[0], q[1] - p[1])
        turn = float(np.arctan2(q[1] - p[1], q[0] - p[0]))
        found.append(((*p, half), (*q, half), turn))
    return found


# ---------------------------------------------------------------- drawing an eye from its numbers


def ramp(d, soft):
    """Share of a pixel that lies on the positive side of an edge at distance d, blurred like the picture."""
    return np.clip(0.5 + d / soft, 0, 1)


def distances(p, x, y):
    """Signed distances in pixels from the opening, the iris and the line of the upper lid. Positive is inside."""
    c, s, h = np.cos(p[TURN]), np.sin(p[TURN]), p[HALF]
    dx, dy = (x - p[X]) / h, (y - p[Y]) / h
    u, v = c * dx + s * dy, c * dy - s * dx
    arch = 1 - u * u
    low = p[LOW] * arch * (1 + p[SAG] * u)
    up = -p[UP] * arch * (1 + p[LEAN] * u)
    up = np.where(arch > 0, np.minimum(up, low), up)  # A closed eye has no opening, not a negative one
    steep = lambda q, k: q * (-2 * u * (1 + k * u) + arch * k)  # noqa: E731
    over = (v - up) / np.sqrt(1 + steep(p[UP], p[LEAN]) ** 2)
    under = (low - v) / np.sqrt(1 + steep(p[LOW], p[SAG]) ** 2)
    ring = p[R] - np.hypot(u - p[IX], v - p[IY])
    return np.minimum(over, under) * h, ring * h, over * h, u, v, under * h


def parts(p, x, y, soft=1.6):
    """Shares of opening and iris in each pixel."""
    hole, ring = distances(p, x, y)[:2]
    opening = ramp(hole, soft)
    return opening, opening * ramp(ring, soft)


# ---------------------------------------------------------------- finding the numbers


class Look:
    """A small piece of a picture around one eye, and how well some numbers explain it."""

    def __init__(self, rgb, x, y, half, turn, level=1.0, room=(1.62, 1.02)):
        k = min(1.0, level * WIDE / half)
        k = max(k, min(2.0, 14 / half))  # A tiny eye is looked at enlarged
        w, h = max(12, round(2 * room[0] * half * k)), max(10, round(2 * room[1] * half * k))
        c, s = np.cos(turn), np.sin(turn)
        # The piece is not turned, only the box that is looked at. Turning would blur it once more
        big = int(np.ceil(np.hypot(w, h))) | 1
        m = np.float64([[k, 0, big / 2 - 0.5 - k * x], [0, k, big / 2 - 0.5 - k * y]])
        piece = cv.warpAffine(rgb, m, (big, big), flags=cv.INTER_AREA if k < 1 else cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        if k < 0.75:  # warpAffine does not average, so make it smooth before
            r = 0.45 / k
            t, l = max(0, int(y - big / k)), max(0, int(x - big / k))
            part = cv.GaussianBlur(rgb[t : int(y + big / k) + 2, l : int(x + big / k) + 2], (0, 0), r)
            m2 = m.copy()
            m2[:, 2] += k * l, k * t
            piece = cv.warpAffine(part, m2, (big, big), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        yy, xx = np.mgrid[0:big, 0:big].astype(np.float64)
        px, py = (xx - m[0, 2]) / k, (yy - m[1, 2]) / k
        u, v = (c * (px - x) + s * (py - y)) / half, (c * (py - y) - s * (px - x)) / half
        near = (np.abs(u) < room[0]) & (v > -room[1] * 0.92) & (v < room[1] * 0.75)
        self.x, self.y, self.k, self.half = px[near], py[near], k, half
        self.soft = (1.7 if k >= 1 else 1.35) / k
        self.colour = piece[near].astype(np.float64)
        self.weight = np.exp(-0.5 * ((u[near] / (0.78 * room[0])) ** 4 + (np.abs(v[near]) / (0.83 * room[1])) ** 4))
        self.base = self.weight.copy()
        self.noise, self.many = 60.0, max(1.0, float(self.weight.sum()) * k * k / k**2)
        self.usual = expected(self.colour, u[near], v[near])

    def basis(self, p):
        """One column for every free colour: skin above and below, lashes, the white, the iris and the pupil."""
        hole, ring, over, u, v, under = distances(p, self.x, self.y)
        opening = ramp(hole, self.soft)
        iris = opening * ramp(ring, self.soft)
        white = opening - iris
        thick = LASH * p[HALF]
        lash = (1 - opening) * ramp(np.minimum(over + thick, 0.35 * thick - over), self.soft) * (np.abs(u) < 1.08)
        rim = (1 - opening) * ramp(np.minimum(under + RIM * p[HALF], -under), self.soft) * (np.abs(u) < 1.0)
        rim = np.minimum(rim, 1 - opening - lash)
        rest = 1 - opening - lash - rim
        above = rest * ramp(-(v + 0.02) * p[HALF], 3 * self.soft)
        below = rest - above
        far = np.clip(1 - ring / (p[R] * p[HALF]), 0, 1.3) ** 2  # 0 in the middle of the iris, 1 at its rim
        shade = np.clip(over / p[HALF], 0, 1)
        return np.stack([above, above * u, above * v, below, below * u, below * v, lash, white, white * u, white * shade, iris, iris * far, iris * shade, rim], 1)

    def rest(self, p):
        """What the numbers do not explain, for each pixel and colour, and the colours themselves."""
        A = self.basis(p)
        w = np.sqrt(self.weight)[:, None]
        Aw, yw = A * w, self.colour * w
        G = Aw.T @ Aw
        trust = PRIOR * 0.012 * self.many
        G[np.diag_indices_from(G)] += trust
        ink = np.linalg.solve(G, Aw.T @ yw + trust[:, None] * self.usual)
        return yw - Aw @ ink, ink

    def value(self, r, ink):
        """How bad an explanation is: what is left, and colours that no eye has."""
        return float((r * r).sum()) + 0.012 * self.many * float((PRIOR[:, None] * (ink - self.usual) ** 2).sum())

    def cost(self, p, middle, loose=LOOSE, hold=1.0):
        r, ink = self.rest(p)
        return self.value(r, ink) / self.noise + float((((p - middle) / self.scaled(loose)) ** 2).sum()) * hold

    def settle(self, p):
        """How much the best explanation so far leaves over is the yardstick for everything else."""
        r, ink = self.rest(p)
        self.noise = 9 * max(6.0, self.value(r, ink) / self.many)

    def scaled(self, loose):
        s = np.array(loose, float)
        s[[X, Y, HALF]] *= self.half
        return s


# How firmly each colour is expected: skin above and below (with two slopes each), lashes, white, iris, lower rim
PRIOR = np.float64([0.6, 0.5, 0.5, 0.6, 0.5, 0.5, 1.2, 2.5, 8.0, 6.0, 0.25, 0.35, 0.8, 1.5])


def expected(colour, u, v):
    """What colours skin, lashes, white and iris most likely have here, before anything is measured."""
    light = colour.sum(1) / 3
    skin = np.median(colour[(np.abs(v) > 0.62) | (np.abs(u) > 1.3)], 0) if ((np.abs(v) > 0.62) | (np.abs(u) > 1.3)).sum() > 9 else np.median(colour, 0)
    middle = (np.abs(v) < 0.6) & (np.abs(u) < 1.35)
    c, l = (colour[middle], light[middle]) if middle.sum() > 20 else (colour, light)
    grey = c.max(1) - c.min(1)
    tone = float(skin.max() - skin.min()) / max(1.0, float(skin.max()))  # How coloured the skin is
    white = l - 1.1 * np.maximum(0, grey - 0.35 * tone * l)  # Bright and pale
    best = white >= np.quantile(white, 0.93)
    W = np.median(c[best], 0)
    dark = np.median(c[l <= np.quantile(l, 0.05)], 0)
    out = np.zeros((len(PRIOR), 3))
    out[0], out[3], out[6], out[7], out[10], out[13] = skin * 0.92, skin, dark, W * 0.97, 0.45 * W * 0.6 + 0.55 * dark, skin * 0.9
    return out


def limited(q, middle, half):
    q = np.clip(q, LEAST, MOST)
    q[UP] = max(q[UP], -q[LOW])
    q[TURN] = np.clip(q[TURN], middle[TURN] - 0.3, middle[TURN] + 0.3)
    q[HALF] = np.clip(q[HALF], 0.62 * half, 1.5 * half)
    return q


def fit(look, p, middle, loose=LOOSE, rounds=10, fixed=(), hold=1.0, calm=True):
    """The best numbers near p. middle and loose say what is usual, and how strongly to believe in it."""
    p, middle = np.array(p, float), np.array(middle, float)
    free = np.array([i for i in range(len(p)) if i not in fixed])
    step, sigma = look.scaled(STEP)[free], look.scaled(loose)[free]
    total = lambda q, r, ink: look.value(r, ink) / look.noise + hold * float((((q[free] - middle[free]) / sigma) ** 2).sum())  # noqa: E731
    force = 1e-2
    look.settle(p)
    r, ink = look.rest(p)
    best = total(p, r, ink)
    for turn in range(rounds):
        root = np.sqrt(look.noise)
        J = np.empty((r.size, len(free)))
        for n, i in enumerate(free):
            q = p.copy()
            q[i] += step[n]
            J[:, n] = (look.rest(q)[0] - r).ravel() / step[n] / root
        G = J.T @ J + hold * np.diag(1 / sigma**2)
        g = J.T @ (r.ravel() / root) + hold * (p[free] - middle[free]) / sigma**2
        moved = False
        for _ in range(5):
            q = p.copy()
            q[free] += np.clip(-np.linalg.solve(G + force * np.diag(np.diag(G)), g), -12 * step, 12 * step)
            q = limited(q, middle, look.half)
            r2, ink2 = look.rest(q)
            value = total(q, r2, ink2)
            if value < best:
                moved = True
                break
            force *= 6
        if not moved:
            break
        small = np.all(np.abs(q[free] - p[free]) < 0.03 * step)
        gain, p, best, r, ink, force = best - value, q, value, r2, ink2, max(1e-6, force / 6)
        if calm and turn in (1, 3, 6):  # Highlights and single lashes should not pull at the curves
            size = np.sqrt((r * r).sum(1) / np.maximum(look.weight, 1e-6))
            usual = 1.4826 * np.median(size[look.base > 0.3]) + 1.0
            look.weight = look.base / (1 + (size / (3 * usual)) ** 2)
            look.settle(p)
            r, ink = look.rest(p)
            best = total(p, r, ink)
            continue
        if small or gain < 1e-5 * best:
            break
    return p, best


def start(x, y, half, turn):
    p = USUAL.copy()
    p[[X, Y, HALF, TURN]] = x, y, half, turn
    return p


def believable(look, p):
    """How well the colours fit an eye, 0..1: a white that is brighter than the iris and paler than the skin."""
    _, ink = look.rest(p)
    skin, white, iris = (ink[0] + ink[3]) / 2, ink[7] + 0.4 * ink[9], ink[10] + 0.4 * ink[12] + 0.3 * ink[11]
    pale = lambda c: float(c.max() - c.min()) / max(20.0, float(c.max()))  # noqa: E731
    dark = np.clip((white.mean() - iris.mean()) / 45, 0, 1)
    plain = np.clip((pale(skin) - pale(white)) / 0.12 + 0.35, 0, 1)
    light = np.clip((white.mean() - 0.55 * skin.mean()) / 40, 0, 1)
    return float(dark * plain * light)


def shaken(look, p, middle, loose=LOOSE):
    """A better place near p, in directions in which the fit is easily content too early: the corners go up or down
    while the lids stay, one corner goes out, or the whole eye turns a little."""
    h, c, s, best = p[HALF], np.cos(p[TURN]), np.sin(p[TURN]), (look.cost(p, middle, loose), p)
    for lift in (-0.16, -0.08, 0, 0.08, 0.16):
        for left, right in ((0, 0), (-0.12, 0), (0.12, 0), (0, -0.12), (0, 0.12), (0.1, -0.1), (-0.1, 0.1)):
            for turn in (-0.07, 0, 0.07):
                q = p.copy()
                size, move = 1 + (right - left) / 2, (left + right) / 2
                q[X] += h * (move * c - lift * s)
                q[Y] += h * (move * s + lift * c)
                q[HALF] = h * size
                q[UP], q[LOW] = (p[UP] + lift) / size, (p[LOW] - lift) / size
                q[IX], q[IY], q[R] = (p[IX] - move) / size, (p[IY] - lift) / size, p[R] / size
                q[TURN] += turn
                if np.any(q < LEAST) or np.any(q > MOST) or q[UP] < -q[LOW]:
                    continue
                value = look.cost(q, middle, loose)
                if value < best[0]:
                    best = value, q
    return best[1]


SHAPES = [(size, ix, up, low) for size in (0.92, 1.18) for ix in (-0.3, 0.0, 0.3) for up, low in ((0.44, 0.25), (0.28, 0.17))]


def agree(p, q):
    """How much two eyes look like a pair, 0..1: as large, as open, turned alike and looking the same way."""
    d = [np.log(p[HALF] / q[HALF]) / 0.1, (p[TURN] - q[TURN]) / 0.12, (p[IX] - q[IX]) / 0.2, (p[UP] - q[UP]) / 0.1, (p[LOW] - q[LOW]) / 0.1, (p[R] - q[R]) / 0.05]
    return float(np.exp(-0.5 * np.mean(np.square(d))))


def helped(rgb, p, q, x, y):
    """One eye once more, beginning with the shape of the other one, q, near its rough place x, y. Returns the numbers
    and how believable they are, and whether they explain the picture better than p does."""
    half, turn = q[HALF], q[TURN]
    here = start(x, y, half, turn)
    here[[UP, LOW, IX, IY, R]] = q[[UP, LOW, IX, IY, R]]
    look, tries, (c, s) = Look(rgb, x, y, half, turn, 0.3, (2.1, 1.35)), [], (np.cos(turn), np.sin(turn))
    look.settle(here)
    for dy in np.arange(-0.45, 0.46, 0.15):
        for dx in np.arange(-0.6, 0.61, 0.15):
            for ix in (-0.15, 0.0, 0.15):
                v = here.copy()
                v[X] += half * (dx * c - dy * s)
                v[Y] += half * (dx * s + dy * c)
                v[IX] = np.clip(v[IX] + ix, LEAST[IX], MOST[IX])
                tries.append((look.cost(v, here, hold=0.1), tuple(v)))
    v = np.array(min(tries)[1])
    middle = v.copy()
    for level, rounds in ((0.55, 6), (1.0, 8)):
        v, _ = fit(Look(rgb, v[X], v[Y], v[HALF], v[TURN], level), v, middle, rounds=rounds)
    judge = Look(rgb, (v[X] + p[X]) / 2, (v[Y] + p[Y]) / 2, max(v[HALF], p[HALF]), (v[TURN] + p[TURN]) / 2, 0.55, (1.9, 1.25))
    judge.settle(v)
    usual = start(v[X], v[Y], half, turn)
    new, old = judge.cost(v, usual, hold=0.25), judge.cost(p, usual, hold=0.25)
    return v, believable(Look(rgb, v[X], v[Y], v[HALF], v[TURN], 1.0), v), new < old


def closer(rgb, x, y, half, turn):
    """The exact numbers of an eye from its rough place, with how believable they are."""
    look = Look(rgb, x, y, half, turn, 0.17, (2.3, 1.45))
    middle, tries = start(x, y, half, turn), []
    c, s = np.cos(turn), np.sin(turn)
    look.settle(middle)
    for dy in np.arange(-0.6, 0.61, 0.15):
        for dx in np.arange(-0.75, 0.76, 0.25):
            for size, ix, up, low in SHAPES:
                p = middle.copy()
                p[X] += half * (dx * c - dy * s)
                p[Y] += half * (dx * s + dy * c)
                p[HALF] *= size
                p[IX], p[UP], p[LOW] = ix, up, low
                tries.append((look.cost(p, middle), tuple(p)))
    tries.sort()
    seen = []
    for _, p in tries:  # Different answers, not five times the same
        if all(np.hypot(p[X] - q[X], p[Y] - q[Y]) > 0.17 * half or abs(p[IX] - q[IX]) > 0.2 or abs(p[HALF] - q[HALF]) > 0.1 * half for q in seen):
            seen.append(p)
        if len(seen) == 3:
            break
    first = seen[0]
    judge = Look(rgb, first[X], first[Y], first[HALF], turn, 0.3, (1.9, 1.25))  # The same measure for all
    here = start(first[X], first[Y], first[HALF], turn)
    judge.settle(here)
    best = None
    for p in seen:
        judge.weight = judge.base.copy()
        q, _ = fit(judge, p, here, rounds=5, calm=False)
        q, _ = fit(judge, shaken(judge, q, here), here, rounds=5, calm=False)
        judge.noise = 9 * 40.0
        value = judge.cost(q, here)
        if best is None or value < best[1]:
            best = q, value
    p = best[0]
    if believable(judge, p) < 0.06:  # Nothing here looks like an eye, so the slow part can be left out
        return p, 0.0
    usual = start(p[X], p[Y], p[HALF], turn)
    for level, rounds in ((0.55, 6), (1.0, 9)):
        look = Look(rgb, p[X], p[Y], p[HALF], p[TURN], level)
        if level < 1:
            look.settle(p)
            p = shaken(look, p, usual)
        p, _ = fit(look, p, usual, rounds=rounds)
    return p, believable(look, p)
