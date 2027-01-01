"""Follow a cut-out through a film, picture by picture.

What was exact in one picture is moved along with the pixels to the next one, which gives a rough outline
there, wrong by a pixel or two. The edge is then measured again in the new picture itself. So nothing
drifts away: each picture has its own exact edge, and the film only says where to look for it.

For a thing, three more helpers keep this true when it looks almost like what is behind it: Local compares each pixel
with the colours that lay right there a moment ago, Solid remembers the outline over the whole film, and hair must
stay hair until the picture says otherwise. For a person a model helps instead, see Votes."""

import cv2 as cv
import numpy as np

from . import cutting, eyes

SMALL = 512  # Longer side of the pictures in which movement is measured


class Flow:
    """How pixels move from one picture to the next."""

    def __init__(self, shape):
        h, w = shape[:2]
        self.k = min(1.0, SMALL / max(h, w))
        self.size = max(16, round(w * self.k)), max(16, round(h * self.k))
        self.dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setFinestScale(1)
        self.last = self.new = None

    def gray(self, rgb):
        g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        return cv.resize(g, self.size, interpolation=cv.INTER_AREA) if self.k < 1 else g

    def move(self, g, shape, both=False):
        """For each pixel of the new picture: where it was in the last one. None for the first picture.

        With both, self.new says 0..1 for the small picture where something shows that was hidden before: the way there
        and the way back do not meet, so nobody knows whether it belongs to the thing."""
        old, self.last = self.last, g
        if old is None:
            return None
        back = self.dis.calc(g, old, None)
        if both:
            there = self.dis.calc(old, g, None)
            y, x = np.mgrid[0 : g.shape[0], 0 : g.shape[1]].astype(np.float32)
            there = cv.remap(there, x + back[:, :, 0], y + back[:, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            miss, way = np.hypot(*cv.split(back + there)), np.hypot(*cv.split(back)) + np.hypot(*cv.split(there))
            outside = (x + back[:, :, 0] < 0) | (x + back[:, :, 0] > g.shape[1] - 1) | (y + back[:, :, 1] < 0) | (y + back[:, :, 1] > g.shape[0] - 1)
            self.new = cv.GaussianBlur(np.float32((miss > 0.8 + 0.07 * way) | outside), (0, 0), 1.0)
        h, w = shape[:2]
        if self.k < 1:
            back = cv.resize(back, (w, h), interpolation=cv.INTER_LINEAR)
            back[:, :, 0] *= w / self.size[0]
            back[:, :, 1] *= h / self.size[1]
        return back


def moved(mask, back):
    h, w = mask.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv.remap(np.float32(mask), x + back[:, :, 0], y + back[:, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def spread(shape):
    return np.meshgrid(np.arange(shape[1], dtype=np.float32), np.arange(shape[0], dtype=np.float32))


def as_one(back, there, least=0.35):
    """The movement of a part of the picture as something solid: shifted, turned and scaled as a whole. Leads from the
    pixels of the new picture to those of the last one."""
    ys, xs = np.nonzero(there)
    if len(ys) < 8:
        return None
    pick = np.random.default_rng(5).permutation(len(ys))[:900]
    ys, xs = ys[pick], xs[pick]
    new = np.stack([xs, ys], 1).astype(np.float32)
    old, m = new + back[ys, xs], None
    if len(ys) >= 40:
        m, used = cv.estimateAffine2D(new, old, ransacReprojThreshold=max(0.8, 0.01 * float(np.sqrt(there.sum()))), refineIters=12)
    if m is None or used.mean() < least or not 0.7 < np.linalg.det(m[:, :2]) < 1.4:
        m = np.float64([[1, 0, 0], [0, 1, 0]])
        m[:, 2] = np.median(old - new, 0)
    return m


def in_one_piece(mask, back):
    """The movement of the middle of a mask. Movement that is measured for each pixel drags the background along at the
    edges. A ball or a car does not do that."""
    x, y = spread(mask.shape)
    core = np.uint8(cutting.inside(mask > 0.5, 3))
    came = cv.remap(core, x + back[:, :, 0], y + back[:, :, 1], cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=0) > 0
    return as_one(back, came)


class Solid:
    """The outline of a solid thing, remembered over the whole film in a small picture of its own.

    Compared with the last picture only, a mistake can creep in that grows by half a pixel at a time, until a piece of the
    background of the same colour sticks to the thing for good. This outline moves with the thing, and it only learns
    where the edge can really be seen."""

    MOST = 11.0  # How far, in pixels, an outline may be off and still be compared

    def __init__(self):
        self.form = None

    def begin(self, mask):
        place = cutting.box(mask > 0.5)
        if place is None:
            self.form = None
            return
        t, b, l, r = place
        pad = 16 + min(400, int(0.4 * max(b - t, r - l)))  # Room for an arm that unfolds
        h, w = b - t + 2 * pad, r - l + 2 * pad
        put = np.float32([[1, 0, pad - l], [0, 1, pad - t]])
        self.form = cv.warpAffine(np.float32(mask), put, (w, h), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
        self.known = cv.warpAffine(np.ones(mask.shape, np.float32), put, (w, h), flags=cv.INTER_NEAREST)  # 0 where the picture was over
        self.way = np.float64([[1, 0, pad - l], [0, 1, pad - t], [0, 0, 1]])  # From the pixels of the picture into this one
        self.age = 0

    def move(self, m):
        if self.form is not None and m is not None:
            self.way = self.way @ np.vstack([m, [0, 0, 1]])

    def drawn(self, shape):
        """The outline where it is now."""
        look = lambda a, how, v: cv.warpAffine(a, self.way[:2], (shape[1], shape[0]), flags=how | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_CONSTANT, borderValue=v)  # noqa: E731
        return np.clip(look(self.form, cv.INTER_CUBIC, 0), 0, 1), look(self.known, cv.INTER_LINEAR, 0)

    def settle(self, rgb, now, odds=None, hair=None):
        """The measured mask, freed from what cannot be: a piece of the background that sticks to it, or a tip that got
        lost. Every point of the remembered outline is compared with the new one. Most of them agree on one movement.
        Where some do not, the remembered outline is used, unless the colours that lay there before (odds, above 0 for the
        thing) say that the thing has really changed. When too few agree it bends, and the measured mask stays."""
        if self.form is None or not now.any():
            return now
        h, w = self.form.shape
        corners = np.linalg.solve(self.way, np.float64([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]]))[:2]
        (l, t), (r, b) = np.floor(corners.min(1)).astype(int), np.ceil(corners.max(1)).astype(int)
        top, low, left, right = cutting.box(now > 0.02, int(self.MOST) + 8) or (0, *now.shape[:1], 0, now.shape[1])
        t, b, l, r = max(0, min(t, top)), min(now.shape[0], max(b, low)), max(0, min(l, left)), min(now.shape[1], max(r, right))
        put, part = np.float64([[1, 0, l], [0, 1, t], [0, 0, 1]]), (slice(t, b), slice(l, r))
        self.way = self.way @ put  # Only the part of the picture around the thing
        out = np.zeros_like(now)
        out[part] = self.settled(rgb[part], now[part], None if odds is None else odds[part], None if hair is None else hair[part])
        self.way = self.way @ np.linalg.inv(put)
        return out

    def settled(self, rgb, now, odds, hair):
        h, w = now.shape
        fit = self.compared(rgb, now)
        if fit is None:
            before = self.drawn(now.shape)[0]
            a, b = (cv.moments(np.float32(m > 0.5)) for m in (now, before))
            if b["m00"] > 0 and 0.6 < a["m00"] / b["m00"] < 1.6:  # It was hidden, or moved too quickly to be measured
                kept = self.way
                self.move(np.float64([[1, 0, b["m10"] / b["m00"] - a["m10"] / a["m00"]], [0, 1, b["m01"] / b["m00"] - a["m01"] / a["m00"]]]))
                fit = self.compared(rgb, now)
                self.way = self.way if fit else kept
        if fit is None:
            self.begin(now)
            return now
        points, good, seen, p, c, s = fit
        u, v = ((points - c) / s).T
        P = np.float64([[p[0] / s, p[1] / s, p[2] - (p[0] * c[0] + p[1] * c[1]) / s], [p[3] / s, p[4] / s, p[5] - (p[3] * c[0] + p[4] * c[1]) / s], [0, 0, 0]])
        self.way = self.way @ (np.eye(3) - P)
        solid, known = self.drawn(now.shape)
        at = np.clip(np.rint(points + np.stack([p[0] * u + p[1] * v + p[2], p[3] * u + p[4] * v + p[5]], 1)).astype(int), 0, [w - 1, h - 1])
        distance, near = nearest(at, (h, w))
        trust = cv.GaussianBlur(np.float32(good * np.clip(seen / 0.3, 0, 1))[near], (0, 0), 1.5)
        trust[distance > self.MOST] = 0
        trust = np.maximum(trust, 1 - known)
        proof = 1 - known
        if odds is not None:
            proof = np.maximum(proof, self.proven(rgb, now, solid, odds))
            trust = np.maximum(trust, proof)
        if hair is not None:
            trust = np.maximum(trust, cv.GaussianBlur(np.float32(hair), (0, 0), 1.0))
        out = np.float32(now * trust + solid * (1 - trust))
        count, part, stats, _ = cv.connectedComponentsWithStats(np.uint8(out > 0.05), connectivity=8)
        if count > 2:  # No specks where a piece of the background was taken off, and no shadow of what was there before
            total = lambda a: np.bincount(part.ravel(), a.ravel(), count)  # noqa: E731
            much, real = total(out), total(now)
            crumb = (stats[:, cv.CC_STAT_AREA] < 0.01 * stats[1:, cv.CC_STAT_AREA].max()) & (hair is None) | (real < 0.5 * much) & (much < 0.05 * much[1:].max())
            crumb[0] = False
            out[crumb[part]] = 0
        self.learn(out, np.maximum(trust * (0.04 + 0.5 * cv.GaussianBlur(np.float32(seen)[near], (0, 0), 1.5)), proof))
        return out

    def compared(self, rgb, now):
        """(points of the remembered outline, which of them agree with the measured one, how well the edge can be seen
        there, their common movement as six numbers around c in steps of s, c, s), or None when too few agree."""
        before, known = self.drawn(now.shape)
        got = outlines(now, before, rgb, known, self.MOST)
        if got is None:
            return None
        points, n, d, seen = got
        c, s = points.mean(0), max(8.0, float(np.ptp(points, 0).max()) / 2)
        u, v = ((points - c) / s).T
        A = np.stack([n[:, 0] * u, n[:, 0] * v, n[:, 0], n[:, 1] * u, n[:, 1] * v, n[:, 1]], 1).astype(np.float64)
        hold = np.diag([0.6, 0.6, 0.02, 0.6, 0.6, 0.02])  # Little by little it may also change its size
        solve = lambda k: np.linalg.solve((A * k[:, None]).T @ A + hold, (A * k[:, None]).T @ d)  # noqa: E731
        weight = 0.1 + 0.9 * seen
        dice, best = np.random.default_rng(1), None
        for _ in range(70):  # A start that some wrong places cannot spoil
            k = np.zeros(len(d))
            k[dice.choice(len(d), 12, p=weight / weight.sum())] = 8.0
            p = solve(k)
            left = np.percentile(np.abs(A @ p - d), 62)
            if best is None or left < best[0]:
                best = left, p
        p = best[1]
        for _ in range(8):
            r = np.abs(A @ p - d)
            loose = 1.4826 * float(np.median(r)) + 0.12
            p = solve(weight * np.clip(1 - (r / (4.5 * loose)) ** 2, 0, None) ** 2)
        r = np.abs(A @ p - d)
        loose = 1.4826 * float(np.median(r)) + 0.12
        good = r < max(0.9, 4 * loose) * (0.45 + 0.55 * seen)
        return None if good.mean() < 0.5 or loose > 1.2 else (points, good, seen, p, c, s)

    @staticmethod
    def proven(rgb, now, solid, odds, least=1.2):
        """Places where the measured mask differs from the remembered one, and is right all the same: because of what lay
        there before, or because its edge can be seen and the remembered one cannot, and nothing speaks against it."""
        a, b = now > 0.5, solid > 0.5
        count, part, stats, _ = cv.connectedComponentsWithStats(np.uint8(np.abs(now - solid) > 0.5), connectivity=4)
        if count < 2:
            return np.zeros(now.shape, np.float32)
        usual = np.bincount(part.ravel(), (odds * np.sign(now - solid)).ravel(), count) / np.maximum(1, stats[:, cv.CC_STAT_AREA])
        x = cutting.tones(cv.GaussianBlur(rgb, (0, 0), 1.2))
        steep = np.sqrt(sum(cv.Sobel(x, cv.CV_32F, *k, scale=0.25) ** 2 for k in ((1, 0), (0, 1))).sum(2))
        rim = lambda m: cv.morphologyEx(np.uint8(m), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0  # noqa: E731
        ra, rb = rim(a), rim(b)
        whose = cv.dilate(np.float32(part), np.ones((3, 3), np.uint8)).astype(int)
        mean = lambda m: np.bincount(whose[m], steep[m], count) / np.maximum(1, np.bincount(whose[m], minlength=count))  # noqa: E731
        here, there = mean(ra & ~rb), mean(rb & ~ra)
        right = ((usual > least) | (usual > -0.5) & (here > 2.5) & (here > 1.8 * there)) & (stats[:, cv.CC_STAT_AREA] > 6)
        right[0] = False
        if not right.any():
            return np.zeros(now.shape, np.float32)
        return cv.GaussianBlur(np.float32(cutting.around(right[part], 2)), (0, 0), 1.0)

    def learn(self, out, much):
        size, there = self.form.shape[::-1], self.way[:2]
        seen = cv.warpAffine(np.ones(out.shape, np.float32), there, size, flags=cv.INTER_NEAREST)
        k = cv.warpAffine(np.float32(much), there, size, flags=cv.INTER_LINEAR) * seen
        self.form += k * (cv.warpAffine(out, there, size, flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE) - self.form)
        self.known = np.maximum(self.known, seen)
        self.age += 1
        scale = np.sqrt(abs(np.linalg.det(self.way[:2, :2])))
        rim = max(self.form[:4].max(), self.form[-4:].max(), self.form[:, :4].max(), self.form[:, -4:].max())
        place = cutting.box(out > 0.5)
        if (self.age > 40 or rim > 0.5 or not 0.8 < scale < 1.25) and place:  # Draw it anew in its present size, if all of it can be seen
            t, b, l, r = place
            if t > 1 and l > 1 and b < out.shape[0] - 1 and r < out.shape[1] - 1:
                form, known = self.drawn(out.shape)
                self.begin(np.where(known > 0.99, form, out))


def nearest(at, shape):
    """For each pixel how far the closest of some points is, and its number."""
    marks = np.full(shape, 255, np.uint8)
    marks[at[:, 1], at[:, 0]] = 0
    distance, label = cv.distanceTransformWithLabels(marks, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    number = np.zeros(label.max() + 1, int)
    number[label[at[:, 1], at[:, 0]]] = np.arange(len(at))
    return distance, number[label]


def outlines(now, before, rgb, known, most):
    """(points of the outline before, their direction outwards, how far the outline now lies outside of them, how well the
    edge can be seen there, 0..1), or None when there is hardly an outline."""
    h, w = now.shape
    calm = cv.GaussianBlur(np.float32(before), (0, 0), 1.2)
    lines, _ = cv.findContours(np.uint8(before > 0.5), cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    points = np.concatenate([c[:, 0] for c in lines if len(c) > 12] or [np.zeros((0, 2), int)]).astype(np.float32)
    edge = 3
    points = points[(points[:, 0] > edge) & (points[:, 1] > edge) & (points[:, 0] < w - 1 - edge) & (points[:, 1] < h - 1 - edge)]
    if len(points):
        points = points[known[points[:, 1].astype(int), points[:, 0].astype(int)] > 0.99]
    if len(points) < 40:
        return None
    points = points[np.unique(np.linspace(0, len(points) - 1, 700).astype(int))]
    gx, gy = cv.Sobel(calm, cv.CV_32F, 1, 0), cv.Sobel(calm, cv.CV_32F, 0, 1)
    x, y = points.astype(int).T
    n = -np.stack([gx[y, x], gy[y, x]], 1)
    n /= np.maximum(np.hypot(*n.T), 1e-6)[:, None]
    far = np.arange(-most, most + 0.01, 0.5, dtype=np.float32)
    line = lambda a: cv.remap(np.float32(a), np.float32(points[:, :1] + n[:, :1] * far), np.float32(points[:, 1:] + n[:, 1:] * far), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)  # noqa: E731
    reach = lambda v: np.minimum.accumulate(v, 1).sum(1) * 0.5 - 0.25 - most  # noqa: E731
    d = reach(line(now)) - reach(line(before))
    return points, n, d, visible(rgb, points + n * np.clip(d, -most + 5, most - 5)[:, None], n)


def visible(rgb, points, n):
    """0..1 for points of an edge: how much the colours change there, compared with how much they change beside it."""
    x = cutting.tones(cv.GaussianBlur(rgb, (0, 0), 0.8))
    at = lambda far: cv.remap(x, np.float32(points[:, None] + n[:, None] * np.float32(far)[None, :, None]), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)  # noqa: E731
    v = at([-5, -3.5, -2, 2, 3.5, 5])
    across = np.linalg.norm(v[:, 1:3].mean(1) - v[:, 3:5].mean(1), axis=1)
    beside = 0.5 * (np.linalg.norm(v[:, 0] - v[:, 2], axis=1) + np.linalg.norm(v[:, 3] - v[:, 5], axis=1))
    c = np.clip((across - 1.3 * beside - 5) / 14, 0, 1)
    k = min(9, len(c) // 8 * 2 + 1)
    return np.convolve(np.pad(c, k // 2, mode="wrap"), np.ones(k) / k, "valid")


class Local:
    """What lay here in the last picture, the thing or something else, by colour and place.

    The thing and what is behind it move differently. So the last picture is moved twice, once like the thing and once
    like the background, and also pixel by pixel. Each pixel then looks for its own colour in the neighbourhood, among
    what belonged to the thing and among what did not. This tells even colours apart that look alike."""

    SIDE = 400
    STEPS = sorted({(x, y) for x in range(-9, 10, 3) for y in range(-9, 10, 3) if x * x + y * y < 90} | {(x, y) for x in range(-2, 3) for y in range(-2, 3) if x * x + y * y < 6}, key=lambda q: q[0] ** 2 + q[1] ** 2)
    MOST = 8.0

    def __init__(self):
        self.old = self.mask = None

    def note(self, rgb, mask, sure=None):
        """sure says 0..1 how safe the decision was. What was doubtful must not prove itself in the next picture."""
        self.old, self.mask = rgb, np.float32(mask) if sure is None else np.float32(0.5 + (mask - 0.5) * sure)

    def odds(self, rgb, back, thing, rest, near, pad):
        """(log of the odds that a pixel belongs to the thing, the part of the picture that they are for, its scale)."""
        t, b, l, r = cutting.box(near, pad)
        k = min(1.0, self.SIDE / max(b - t, r - l))
        size = max(8, round((r - l) * k)), max(8, round((b - t) * k))
        soft = lambda a: cutting.tones(cv.GaussianBlur(a, (0, 0), 0.7))  # noqa: E731
        whole = lambda a, how=cv.INTER_AREA: cv.resize(a, (max(8, round(a.shape[1] * k)), max(8, round(a.shape[0] * k))), interpolation=how) if k < 1 else a  # noqa: E731
        new = soft(cv.resize(rgb[t:b, l:r], size, interpolation=cv.INTER_AREA) if k < 1 else rgb[t:b, l:r].copy())
        old, mask = soft(whole(self.old)), whole(self.mask)
        kx, ky = old.shape[1] / rgb.shape[1], old.shape[0] / rgb.shape[0]
        x, y = spread((size[1], size[0]))
        x, y = (x + 0.5) * (r - l) / size[0] + l - 0.5, (y + 0.5) * (b - t) / size[1] + t - 0.5
        cost, noise = [None, None], None
        for side, ways in enumerate(((thing, back), (rest, back))):
            for way in ways:
                if way is None:
                    continue
                if way is back:
                    d = cv.resize(back[t:b, l:r], size, interpolation=cv.INTER_AREA) if k < 1 else back[t:b, l:r]
                    X, Y = x + d[:, :, 0], y + d[:, :, 1]
                else:
                    X, Y = np.float32(way[0, 0] * x + way[0, 1] * y + way[0, 2]), np.float32(way[1, 0] * x + way[1, 1] * y + way[1, 2])
                X, Y = np.float32((X + 0.5) * kx - 0.5), np.float32((Y + 0.5) * ky - 0.5)
                was = cv.remap(old, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(-400, -400, -400))
                own = cv.remap(mask, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
                own = -np.log(np.clip(own if side == 0 else 1 - own, 0.01, 1))
                if noise is None:
                    core = cutting.inside(own < 0.1, 3)
                    left = np.abs(new - was)[core] if core.sum() > 50 else np.float32([[2.0]])
                    noise = float(np.clip(1.4826 * np.median(left), 1.2, 6.0))
                best = self.search(new, was, own, 1 / (1.5 * noise + 1.0) ** 2)
                cost[side] = best if cost[side] is None else np.minimum(cost[side], best)
        return np.clip(cost[1] - cost[0], -self.MOST, self.MOST), (slice(t, b), slice(l, r)), k

    def search(self, new, was, own, sharp):
        """For each pixel the least cost among its neighbours in the picture before: another colour, another place, and
        a place that belonged to the other side."""
        h, w = own.shape
        m = max(max(abs(x), abs(y)) for x, y in self.STEPS)
        was = cv.copyMakeBorder(was, m, m, m, m, cv.BORDER_CONSTANT, value=(-400, -400, -400))
        own = cv.copyMakeBorder(own, m, m, m, m, cv.BORDER_CONSTANT, value=99)
        best, off, q, weigh = np.full((h, w), 99, np.float32), np.empty((h, w, 3), np.float32), np.empty((h, w), np.float32), np.float32([[sharp] * 3])
        for dx, dy in self.STEPS:
            to = slice(m + dy, m + dy + h), slice(m + dx, m + dx + w)
            np.subtract(new, was[to], out=off)
            np.multiply(off, off, out=off)
            cv.transform(off, weigh, dst=q)
            q += 1
            cv.sqrt(q, dst=q)
            q *= 2
            q += own[to]
            q += (dx * dx + dy * dy) / 60
            np.minimum(best, q, out=best)
        return best


def tiny(rgb):
    """A small gray picture, to tell one shot from the next."""
    return cv.cvtColor(cv.resize(rgb, (128, 72), interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)


def alike(a, b):
    """How much two tiny pictures have in common, whatever their brightness: 1 for the same, about 0 for others."""
    a, b = (cv.GaussianBlur(x, (0, 0), 2).astype(np.float32) for x in (a, b))
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1))


def newshot(a, b):
    """Whether two pictures in a row belong to different shots: they look different, and no movement explains it."""
    far = lambda x, y: float(np.abs(cv.GaussianBlur(np.float32(x), (0, 0), 2) - cv.GaussianBlur(np.float32(y), (0, 0), 2))[6:-6, 6:-6].mean())  # noqa: E731
    d = far(a, b)
    if d < 10 or alike(a, b) > 0.6:
        return False
    back = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(b, a, None)
    return far(moved(a, back), b) > 0.45 * d


# ---------------------------------------------------------------- shapes of any kind


class Memory:
    """The colours that a thing has shown so far. What comes into view at its edge and looks like none of them is
    background that was hidden until now."""

    def __init__(self, most=4000):
        self.most, self.points, self.usual, self.turn = most, None, [], 0
        self.dice = np.random.default_rng(3)

    def learn(self, rgb, mask):
        core = cutting.inside(mask > 0.5, 4)
        points = rgb[core].astype(np.float32)
        if len(points) < 60:
            return
        self.turn += 1
        if self.points is None:
            self.points = points[self.dice.integers(0, len(points), self.most)]
        else:
            points = points[self.dice.integers(0, len(points), self.most // 12)]
            points = points[cutting.strangeness(points, self.usual) < 30]  # Slow changes of light, no sudden ones
            if len(points):
                self.points[self.dice.integers(0, self.most, len(points))] = points
        if self.turn % 4 == 1 or not self.usual:
            self.usual = cutting.groups(self.points, 8)

    def foreign(self, rgb, mask, reach):
        """Places near the edge that look like nothing the thing has shown."""
        out = np.zeros(mask.shape, bool)
        if not self.usual:
            return out
        at = np.nonzero(cutting.around(mask, reach) & ~cutting.inside(mask, 3 * reach))
        if not len(at[0]):
            return out
        odd = cutting.strangeness(rgb[at].astype(np.float32), self.usual) > 20
        out[at[0][odd], at[1][odd]] = True
        # Mixed pixels at the edge look strange as well. What counts is a place that is wider than an edge
        k = 3 if max(mask.shape) < 1000 else 4
        return cv.erode(np.uint8(out), cutting.disk(k)) > 0


class Votes:
    """Which side a pixel is on, when a model, the movement and the colours do not agree.

    The model knows what stands out, but not whom somebody meant. The movement knows whom, but loses an arm that
    swings quickly. The colours that this person has shown so far know neither, but see a leg wherever it is."""

    SIDE = 448
    MODEL, MOVE, INK = 0.5, 1.0, 0.8
    NO = 0.45  # The model leaves out a leg more often than it takes in something that does not belong to the person
    NEW = 0.0  # What to think of a place that was hidden before, as long as nothing else is known
    KEEP = 0.6  # How much of what the model has said so far still counts one picture later

    def __init__(self):
        self.thing = self.rest = self.said = self.hope = None

    @staticmethod
    def bins(rgb):
        lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
        l, a, b = cv.split(lab)
        narrow = lambda v: np.clip((v.astype(np.int32) - 64) >> 3, 0, 15)  # noqa: E731
        return ((l.astype(np.int32) >> 4) << 8) | (narrow(a) << 4) | narrow(b)

    @staticmethod
    def book(index, use):
        n = np.bincount(index[use], minlength=4096).astype(np.float32).reshape(16, 16, 16)
        for axis in range(3):  # Neighbouring colours count as well
            n = 0.5 * n + 0.25 * (np.roll(n, 1, axis) + np.roll(n, -1, axis))
        return n.ravel() / max(1.0, float(n.sum()))

    def learn(self, rgb, mask, much=0.2):
        index = self.bins(rgb)
        core, out = cutting.inside(mask, 2), ~cutting.around(mask, 4)
        place = cutting.box(mask)
        if place:  # Only what lies around the person can be mistaken for a part of it
            t, b, l, r = place
            pad = int(0.35 * max(b - t, r - l)) + 6
            near = np.zeros_like(out)
            near[max(0, t - pad) : b + pad, max(0, l - pad) : r + pad] = True
            out &= near
        if core.sum() < 60 or out.sum() < 60:
            return
        new = self.book(index, core), self.book(index, out)
        if self.thing is None:
            self.thing, self.rest = new
        else:
            self.thing = (1 - much) * self.thing + much * new[0]
            self.rest = (1 - much) * self.rest + much * new[1]

    def ink(self, rgb):
        if self.thing is None:
            return np.zeros(rgb.shape[:2], np.float32)
        odds = np.log(self.thing + 1e-4) - np.log(self.rest + 2e-5)  # The thing may have colours that nobody has seen yet
        return np.float32(np.clip(odds, -3, 4))[self.bins(rgb)]

    def decide(self, rgb, before, fresh, speed, back=None, unknown=None, place=(0, 0, 1.0, 1.0)):
        """before is the mask that moved along with the pixels, fresh what the model says now, both 0..1. back leads
        from the pixels of this picture to those of the last one, and unknown is 1 where nothing was to be seen there.
        place says where this part of the picture lies: top, left, and its scale in height and width."""
        odds = lambda p, least: np.log(np.clip(p, least, 1 - least) / (1 - np.clip(p, least, 1 - least)))  # noqa: E731
        soft = cv.GaussianBlur(np.float32(before), (0, 0), 1.0 + 0.45 * speed)
        ink = self.ink(rgb)
        known = 1.0 if unknown is None else 1 - np.clip(1.25 * unknown, 0, 1)
        prior = self.MOVE * odds(soft, 0.03)
        if self.hope is not None and back is not None:  # A place that was nearly taken in last time needs less to get in now
            prior = np.maximum(prior, np.minimum(0, self.carried(self.hope, back, place, -3.5)))
        total = prior * known + self.NEW * (1 - known) + self.INK * ink
        if fresh is not None:  # One wrong answer changes little. What the model says three times in a row counts fully
            new = np.float32(self.MODEL * self.trust(fresh, soft) * odds(fresh, 0.04))
            new = np.where(new < 0, self.NO * new, new)
            new = self.recalled(new, back, known, place)
            self.said = new, place
            total = total + new
        elif self.said is not None:
            new = self.recalled(None, back, known, place)
            self.said = new, place
            total = total + new
        self.hope = np.float32(np.clip(total, -3.5, 3.5)), place
        p = 1 / (1 + np.exp(-np.clip(total, -8, 8)))
        for r in (6, 3):  # Along the edges of the picture and not across them
            p = guided(rgb, np.float32(p), r)
        return self.closed(p > 0.5, ink)

    def recalled(self, new, back, known, place):
        """What the model says now, together with what it said before about the same pixels."""
        if self.said is None or back is None:
            return new
        old = self.carried(self.said, back, place, -2.0)
        if new is None:  # Not asked this time
            return np.float32(old * (0.4 + 0.6 * known))
        keep = self.KEEP * known
        return np.float32((1 - keep) * new + keep * old)

    @staticmethod
    def carried(kept, back, place, other):
        """Something that was noted for the pixels of the last picture, for those of this one."""
        (old, (T, L, KY, KX)), (t, l, ky, kx) = kept, place
        h, w = back.shape[:2]
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x = ((x + 0.5) / kx + l + back[:, :, 0] - L) * KX - 0.5
        y = ((y + 0.5) / ky + t + back[:, :, 1] - T) * KY - 0.5
        return cv.remap(old, np.float32(x), np.float32(y), cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=other)

    @staticmethod
    def trust(fresh, soft):
        """How far the model can be relied on in this picture: 1 as usual, up to 3 when its answer is clear and lies where
        the thing was. A wrong answer is mostly gray, or lies somewhere else."""
        there = np.maximum(fresh, soft) > 0.15
        if there.sum() < 40:
            return 1.0
        clear = float(np.abs(2 * fresh[there] - 1).mean())
        same = float(np.minimum(fresh, soft).sum() / max(1.0, float(soft.sum())))  # How much of the thing it has found again
        more = float(np.maximum(0, fresh - cv.dilate(np.float32(soft), np.ones((31, 31), np.uint8))).sum() / max(1.0, float(soft.sum())))
        return 1 + 2 * np.clip((clear - 0.6) / 0.3, 0, 1) * np.clip((same - 0.35) / 0.35, 0, 1) * np.clip(1.6 - more, 0, 1)

    @staticmethod
    def closed(mask, ink):
        """Fill what is enclosed and does not look like the background, such as a white stripe on a shirt. The gap between
        an arm and the body shows the background and stays open."""
        n, label, stats, _ = cv.connectedComponentsWithStats(np.uint8(~mask), connectivity=4)
        if n < 3:
            return mask
        H, W = mask.shape
        x, y, w, h, area = stats.T
        inner = (x > 0) & (y > 0) & (x + w < W) & (y + h < H) & (area < 0.05 * mask.sum())
        usual = np.bincount(label.ravel(), ink.ravel(), n) / np.maximum(1, area)
        fill = inner & ((usual > -1.2) | (area < 0.0006 * mask.sum()))
        fill[0] = False
        return mask | fill[label]


class Sight(Votes):
    """The colours and the outline of one thing. They bring back a tip that was lost, and find the thing again after it
    was hidden, or after it moved further than a movement can be measured."""

    LOOK = 360  # Longer side of the picture in which it is searched

    def __init__(self):
        super().__init__()
        self.form, self.k, self.usual, self.sizes = None, 1.0, [], []

    def small(self, rgb):
        h, w = rgb.shape[:2]
        return cv.resize(rgb, (max(8, round(w * self.k)), max(8, round(h * self.k))), interpolation=cv.INTER_AREA) if self.k < 1 else rgb

    def note(self, rgb, mask):
        """Learn from a picture whose outline is known."""
        m = mask > 0.5
        place = cutting.box(m)
        if place is None:
            return
        h, w = m.shape
        t, b, l, r = place
        pad = int(0.6 * max(b - t, r - l)) + 10
        part = slice(max(0, t - pad), b + pad), slice(max(0, l - pad), r + pad)
        k = min(1.0, self.SIDE / max(m[part].shape))
        size = max(8, round(m[part].shape[1] * k)), max(8, round(m[part].shape[0] * k))
        rgb_, m_ = cv.resize(rgb[part], size, interpolation=cv.INTER_AREA), cv.resize(np.float32(m[part]), size, interpolation=cv.INTER_AREA) > 0.5
        if self.thing is None:
            self.learn(rgb_, m_)
        else:  # Only what looks as it did before. Otherwise a mistake would teach the next one
            ink = self.ink(rgb_)
            self.learn(rgb_, m_ & (ink > 0.7), 0.08)
        whole = t > 0 and l > 0 and b < h and r < w
        self.sizes = [*self.sizes[-40:], float(m.sum())]
        if self.thing is None or not whole or self.sizes[-1] < 0.75 * np.median(self.sizes):
            return
        self.k = min(1.0, max(self.LOOK / max(h, w), min(40 / min(b - t, r - l), 960 / max(h, w))))
        little = self.small(np.float32(m[max(0, t - pad) : b + pad, max(0, l - pad) : r + pad]))
        inner = little > 0.5
        ring = cutting.around(inner, max(3, int(0.12 * max(inner.shape)))) & ~cutting.around(inner, 1)
        if inner.sum() < 12 or ring.sum() < 12:
            return
        kernel = np.float32(inner / inner.sum() - ring / ring.sum())
        ink = self.sharp(self.small(rgb[part]))
        self.form = kernel, inner, ((t + b) / 2 - max(0, t - pad)) * self.k, ((l + r) / 2 - max(0, l - pad)) * self.k
        self.usual = [*self.usual[-30:], float((ink[: kernel.shape[0], : kernel.shape[1]] * kernel[: ink.shape[0], : ink.shape[1]]).sum())]

    def sharp(self, rgb):
        return np.clip(self.ink(rgb) / 1.5, -1, 1)

    def find(self, rgb, near=None):
        """(rough mask, how well it fits, how well it fits at near), or None when its colours cannot tell it from the rest.

        near is the middle of its box as far as anybody knows.
        1 would be a place where all colours of the thing lie inside the outline and none around it."""
        if self.form is None or np.median(self.usual) < 0.9:  # It runs from -2 to 2
            return None
        kernel, inner, cy, cx = self.form
        pic = self.sharp(self.small(rgb))
        ph, pw = kernel.shape[0] // 2 + 1, kernel.shape[1] // 2 + 1
        pic = cv.copyMakeBorder(pic, ph, ph, pw, pw, cv.BORDER_CONSTANT, value=0)
        if pic.shape[0] < kernel.shape[0] or pic.shape[1] < kernel.shape[1]:
            return None
        score = cv.matchTemplate(pic, kernel, cv.TM_CCORR)
        _, best, _, (x, y) = cv.minMaxLoc(score)
        here = None
        if near is not None:  # The place where the movement has taken it
            ny, nx = (int(np.clip(round(v * self.k - c + p), 0, m - 1)) for v, c, p, m in ((near[0], cy, ph, score.shape[0]), (near[1], cx, pw, score.shape[1])))
            here = float(score[max(0, ny - 2) : ny + 3, max(0, nx - 2) : nx + 3].max())
        h, w = rgb.shape[:2]
        m = np.float32([[1 / self.k, 0, (x - pw + 0.5) / self.k - 0.5], [0, 1 / self.k, (y - ph + 0.5) / self.k - 0.5]])
        rough = cv.warpAffine(np.float32(inner), m, (w, h), flags=cv.INTER_LINEAR) > 0.5
        return rough, float(best) / float(np.median(self.usual)), None if here is None else here / float(np.median(self.usual))


def guided(rgb, p, r, eps=1.5e-3):
    """p made smooth without crossing an edge of the picture."""
    size = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv.blur(x, size)  # noqa: E731
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB).astype(np.float32) / 255
    base, out = mean(p), 0
    for i, share in ((0, 0.5), (1, 0.25), (2, 0.25)):
        x = lab[:, :, i]
        mx = mean(x)
        a = (mean(x * p) - mx * base) / (mean(x * x) - mx * mx + eps * (1 if i == 0 else 0.25))
        out = out + share * (mean(a) * x + mean(base - a * mx))
    return out


def shape(pictures, first, reach=None, again=None, hair=True, sight=None):
    """Yields the exact mask for every picture, starting with a rough one for the first.

    again(number, picture) may return a fresh rough mask now and then, for example from a model that finds
    people. It brings back what was hidden, such as an arm that comes out from behind the back. A mask of true and
    false instead of 0..1 is taken as it is: somebody has come back, or is gone. sight is what is known about a thing
    that was followed before."""
    flow, mask, odds, n, memory, votes, solid, local = None, None, None, 0, Memory(), Votes(), Solid(), Local()
    sight, told = sight or Sight(), {}
    for rgb in pictures:
        h, w = rgb.shape[:2]
        flow = flow or Flow(rgb.shape)
        back = flow.move(flow.gray(rgb), rgb.shape, both=True)
        wide = reach or max(5, round(max(h, w) / 130))
        if mask is None:
            mask = cutting.refine(rgb, first, wide, hair=hair, told=told)
        else:
            way = None if again else in_one_piece(mask, back)
            soft = moved(mask, back) if way is None else cv.warpAffine(mask, way, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)
            rough = soft > 0.5
            solid.move(way)
            foreign = memory.foreign(rgb, rough, wide)
            if foreign.any() and not again and sight.usual and np.median(sight.usual) > 1.6:  # New, but does it look like the background?
                foreign &= sight.ink(rgb) < -0.3
            if foreign.any():
                rough = cutting.clean(rough & ~cutting.around(foreign, 2))
                foreign &= ~cutting.around(rough, 3)
            fresh = again(n, rgb) if again else None  # 0..1, how sure the model is
            if fresh is not None and fresh.dtype == bool:
                mask = cutting.refine(rgb, fresh, wide, hair=hair) if fresh.any() else np.zeros((h, w), np.float32)
            elif again:  # A living thing: it bends, and its parts move faster than it does
                seen = rough if fresh is None else rough | (fresh > 0.4)
                place = cutting.box(seen, 3 * wide)
                if place:
                    t, b, l, r = place
                    k = min(1.0, Votes.SIDE / max(b - t, r - l))
                    size = max(8, round((r - l) * k)), max(8, round((b - t) * k))
                    part = slice(t, b), slice(l, r)
                    little = lambda x: cv.resize(x[part], size, interpolation=cv.INTER_AREA)  # noqa: E731
                    near = cutting.around(rough[part], 3 * wide)
                    speed = float(np.percentile(np.hypot(back[part][:, :, 0], back[part][:, :, 1])[near], 92)) if near.any() else 0.0
                    unknown = cv.resize(flow.new, (w, h), interpolation=cv.INTER_LINEAR)
                    found = votes.decide(little(rgb), little(soft), None if fresh is None else little(fresh), min(12.0, speed * k), little(back), little(unknown), (t, l, size[1] / (b - t), size[0] / (r - l)))
                    rough = np.zeros((h, w), bool)
                    rough[part] = cv.resize(np.float32(found), (r - l, b - t), interpolation=cv.INTER_LINEAR) > 0.5
                    rough = cutting.clean(rough, 0.01)
                    mask = cutting.refine(rgb, rough, max(4, round(2.5 / k)), hair=hair)
                else:
                    mask = np.zeros((h, w), np.float32)
            else:
                loose = told.pop("hair", None)
                if way is None:
                    loose = None
                if loose is not None:
                    loose = cutting.around(cv.warpAffine(np.uint8(loose), way, (w, h), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP) > 0, 5)
                mask, odds = thing(rgb, rough, soft, back, way, foreign, sight, local, wide, hair, loose, told)
                mask = solid.settle(rgb, mask, odds, told.get("hair"))
        n += 1
        if again and mask.any():
            t, b, l, r = cutting.box(mask > 0.5, 0) or (0, h, 0, w)
            pad = int(0.4 * max(b - t, r - l)) + 8
            part = slice(max(0, t - pad), b + pad), slice(max(0, l - pad), r + pad)
            k = min(1.0, Votes.SIDE / max(rgb[part].shape[:2]))
            size = max(8, round(rgb[part].shape[1] * k)), max(8, round(rgb[part].shape[0] * k))
            votes.learn(cv.resize(rgb[part], size, interpolation=cv.INTER_AREA), cv.resize(mask[part], size, interpolation=cv.INTER_AREA) > 0.5)
        elif not again:
            memory.learn(rgb, mask)
            sight.note(rgb, mask)
            local.note(rgb, mask, None if odds is None else sureness(mask, odds))
            if solid.form is None:
                solid.begin(mask)
        yield mask


def sureness(mask, odds):
    """0..1 for each pixel: whether what was seen speaks for the mask that was chosen in the end."""
    return np.clip(0.25 + np.where(mask > 0.5, odds, -odds) / 3, 0.15, 1)


def ridges(rgb, total, least=2.5):
    """Where the odds are not clear, the border runs along the strongest edge between what is clear on both sides."""
    marks = np.where(total > least, 1, np.where(total < -least, 2, 0)).astype(np.int32)
    if not (marks == 1).any() or not (marks == 2).any():
        return total > 0
    cv.watershed(np.ascontiguousarray(cv.GaussianBlur(rgb, (0, 0), 1.0)), marks)
    wall, now = marks == -1, marks == 1
    now[wall] = cutting.around(now, 1)[wall]
    now[[0, -1]], now[:, [0, -1]] = total[[0, -1]] > 0, total[:, [0, -1]] > 0
    return now


def thing(rgb, rough, soft, back, way, foreign, sight, local, wide, hair, loose, told):
    """(the exact mask of something that is no person in the next picture, the odds for each pixel or None).

    loose marks where its edge was made of hair. What lies between the hairs belongs to both, so colours decide nothing
    there, and the last outline is moved along."""
    h, w = rough.shape
    usual = float(np.median(sight.sizes)) if sight.sizes else 0.0
    place = cutting.box(rough)
    found = sight.find(rgb, ((place[0] + place[1]) / 2, (place[2] + place[3]) / 2) if place else None)
    if found:
        there, fits, here = found
        if fits > 0.62 and (here is None or here < fits - 0.3) or fits > 0.45 and rough.sum() < 0.35 * usual and there.sum() < 3 * usual:
            turned = cutting.refine(rgb, there, max(wide, round(0.05 * usual**0.5)), hair=hair, told=told)  # It may have turned a little meanwhile
            if turned.sum() > 0.4 * there.sum():
                return turned, None
        if here is not None and here < 0.2 and rough.sum() < 0.35 * usual:
            return np.zeros((h, w), np.float32), None  # Hidden: what is left has none of its colours
    if not rough.any():
        return np.zeros((h, w), np.float32), None
    speed = float(np.percentile(np.hypot(back[:, :, 0], back[:, :, 1])[cutting.around(rough, 3)], 90))
    ring = cutting.around(rough, 14 * wide) & ~cutting.around(rough, 2 * wide)
    odds, part, k = local.odds(rgb, back, way, as_one(back, ring, 0.5), rough, 4 * wide)
    small = lambda a: cv.resize(np.float32(a[part]), odds.shape[::-1], interpolation=cv.INTER_AREA)  # noqa: E731
    prior = np.clip(cv.GaussianBlur(small(soft), (0, 0), 1.0 + 0.45 * min(12.0, speed * k)), 0.03, 0.97)
    odds = odds - 3 * small(foreign)
    total, look = odds + np.log(prior / (1 - prior)), cv.resize(rgb[part], odds.shape[::-1], interpolation=cv.INTER_AREA)
    p = 1 / (1 + np.exp(-np.clip(total, -8, 8)))
    for r in (4, 2):  # Along the edges of the picture and not across them
        p = guided(look, np.float32(p), r)
    p = np.clip(p, 0.001, 0.999)
    now, full, sheet = Votes.closed(ridges(look, np.log(p / (1 - p))), odds), np.zeros((h, w), bool), np.zeros((h, w), np.float32)
    size = part[1].stop - part[1].start, part[0].stop - part[0].start
    full[part] = cv.resize(np.float32(now), size, interpolation=cv.INTER_LINEAR) > 0.5
    sheet[part] = cv.resize(odds, size, interpolation=cv.INTER_LINEAR)
    full &= ~foreign
    always = None
    if loose is not None:  # Only the body without its hair: what the hair looks like is measured anew in each picture
        full = np.where(loose, cv.morphologyEx(np.uint8(rough), cv.MORPH_OPEN, cutting.disk(3)) > 0, full)
        always, foreign = loose & (sheet > 4), foreign | loose & (sheet < -2.5)
        full &= ~foreign
    full = cutting.clean(full, 0.05)
    if not full.any():
        return np.zeros((h, w), np.float32), sheet
    out = cutting.edge(rgb, full, max(2.0, 1.6 / k), hair, foreign, told, loose, always)
    if told.get("hair") is not None:  # Between hairs colours are guessed from far away. What lay there before sets a limit
        most = 1 / (1 + np.exp(-1.5 * (sheet + 1.5)))
        out = np.where(told["hair"], np.minimum(out, most), out)
    return out, sheet


# ---------------------------------------------------------------- eyes

# How far the numbers may be from what the movement of the face says. Lids and iris move freely, the corners do not
NEAR = np.float64([0.035, 0.035, 0.02, 0.02, 0.16, 0.03, 0.03, 0.03, 0.30, 0.06, 0.012])
SAME = (eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R)  # What stays as it is while a person looks around and blinks


def carried(p, m):
    """The numbers of an eye after the face has moved by a similarity."""
    q = p.copy()
    q[eyes.X], q[eyes.Y] = m[:, :2] @ p[[eyes.X, eyes.Y]] + m[:, 2]
    q[eyes.HALF] *= np.hypot(m[0, 0], m[1, 0])
    q[eyes.TURN] += np.arctan2(m[1, 0], m[0, 0])
    return q


def motion(old, new, p):
    """How the skin around an eye has moved between two gray pictures."""
    r = int(2.6 * p[eyes.HALF]) + 6
    x, y = int(p[eyes.X]), int(p[eyes.Y])
    h, w = old.shape
    t, b, l, z = max(0, y - r), min(h, y + r), max(0, x - r), min(w, x + r)
    if b - t < 12 or z - l < 12:
        return None
    k = max(1.0, r / 90)  # A large face is measured in a smaller picture
    size = max(12, round((z - l) / k)), max(12, round((b - t) / k))
    pad = int(0.6 * r)
    T, B, L, Z = max(0, t - pad), min(h, b + pad), max(0, l - pad), min(w, z + pad)
    size = max(12, round((Z - L) / k)), max(12, round((B - T) / k))
    a, c = (cv.resize(g[T:B, L:Z], size, interpolation=cv.INTER_AREA) for g in (old, new))
    points = cv.goodFeaturesToTrack(a, 90, 0.008, 4)
    if points is None or len(points) < 8:
        return None
    after, ok, _ = cv.calcOpticalFlowPyrLK(a, c, points, None, winSize=(15, 15), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return None
    m, used = cv.estimateAffinePartial2D(points[ok], after[ok], ransacReprojThreshold=1.2)
    if m is None or used.sum() < 7:
        return None
    s = np.array([(Z - L) / size[0], (B - T) / size[1]])
    origin = np.array([L, T], float) + s / 2 - 0.5
    m = m.astype(float)
    m[:, 2] = m[:, 2] * s + origin - m[:, :2] @ origin
    return m if 0.75 < np.hypot(m[0, 0], m[1, 0]) < 1.33 else None


def step(rgb, anchor, last, usual):
    """The numbers of an eye in the next picture. anchor says where the face has taken it, last how it looked before,
    usual how it looks when it is open."""
    middle = anchor.copy()
    middle[[eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R, eyes.UP, eyes.IY]] = usual[[eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R, eyes.UP, eyes.IY]]
    look = eyes.Look(rgb, anchor[eyes.X], anchor[eyes.Y], anchor[eyes.HALF], anchor[eyes.TURN], 0.5)
    look.settle(middle)
    tries, shut = [], 0.05 - float(usual[eyes.LOW])
    for up in {round(float(last[eyes.UP]), 3), round(float(usual[eyes.UP]), 3), round(shut, 3), round(0.5 * shut + 0.5 * float(usual[eyes.UP]), 3)}:
        for ix in {round(float(np.clip(last[eyes.IX] + d, -0.62, 0.62)), 3) for d in (0, -0.2, 0.2, -0.42, 0.42)}:
            q = middle.copy()
            q[eyes.UP], q[eyes.IX] = up, ix
            here = middle.copy()  # A shut eye is as usual as an open one
            here[eyes.UP], here[eyes.IX] = up, 0.7 * ix
            tries.append((look.cost(q, here, NEAR, 0.5), tuple(q)))
    q = np.array(min(tries)[1])
    middle[eyes.UP], middle[eyes.IX] = q[eyes.UP], q[eyes.IX]
    for level, rounds in ((0.5, 3), (1.0, 3)):
        look = eyes.Look(rgb, q[eyes.X], q[eyes.Y], q[eyes.HALF], q[eyes.TURN], level)
        q, _ = eyes.fit(look, q, middle, NEAR, rounds=rounds, fixed=SAME)
    return q, eyes.believable(look, q)


class Piece:
    """A part of a picture that is kept, with the place where it lies."""

    def __init__(self, rgb, p, room=2.3):
        r = int(room * p[eyes.HALF]) + 8
        h, w = rgb.shape[:2]
        self.top, self.left = max(0, int(p[eyes.Y]) - r), max(0, int(p[eyes.X]) - r)
        self.rgb = rgb[self.top : max(self.top + 1, min(h, int(p[eyes.Y]) + r)), self.left : max(self.left + 1, min(w, int(p[eyes.X]) + r))].copy()

    def here(self, p):
        q = p.copy()
        q[eyes.X] -= self.left
        q[eyes.Y] -= self.top
        return q

    def back(self, p):
        q = p.copy()
        q[eyes.X] += self.left
        q[eyes.Y] += self.top
        return q


class Eye:
    """One eye through a film: its numbers, how believable they are, and the small pictures around it."""

    def __init__(self, n, p, good):
        self.first, self.rows, self.good, self.pieces = n, [p], [good], []
        self.usual, self.poor, self.anchor = p.copy(), 0, p.copy()

    def open(self, p):
        return (p[eyes.UP] + p[eyes.LOW]) > 0.4 * (self.usual[eyes.UP] + self.usual[eyes.LOW])

    def learn(self, p, good):
        """Slowly take over what this eye looks like, and where the corners are."""
        if good < 0.6 or not self.open(p):
            return
        k = 1 / min(14, len(self.rows) + 2)
        if abs(p[eyes.UP] - self.usual[eyes.UP]) < 0.2:
            for i in (eyes.UP, eyes.IY):
                self.usual[i] += 0.5 * k * (p[i] - self.usual[i])
            for i in (eyes.X, eyes.Y, eyes.HALF, eyes.TURN):
                self.anchor[i] += 0.12 * (p[i] - self.anchor[i])


def both(rgb, pair):
    """The exact numbers of two eyes that belong together. When the rough places were far off, everything is measured
    once more from what was found."""
    a, b, turn = pair
    found = together(rgb, a, b, turn)
    for _ in range(2):
        p, q = found[0][0], found[1][0]
        half = float(np.sqrt(p[eyes.HALF] * q[eyes.HALF]))
        off = max(np.hypot(e[eyes.X] - r[0], e[eyes.Y] - r[1]) / half for e, r in ((p, a), (q, b))) + abs(np.log(half / a[2]))
        if off < 0.45 or min(good for _, good in found) < 0.2:
            break
        a, b = (p[eyes.X], p[eyes.Y], half), (q[eyes.X], q[eyes.Y], half)
        turn = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        again = together(rgb, a, b, turn)
        if min(good for _, good in again) < 0.7 * min(good for _, good in found):
            break
        found = again
    return found


def together(rgb, a, b, turn):
    """Two eyes from two rough places. The better one helps the other."""
    found = []
    for x, y, half in (a, b):
        found.append(eyes.closer(rgb, x, y, half, turn))
    if max(good for _, good in found) < 0.2:
        return found
    (p, good), (q, fine) = found
    odd = abs(np.log(p[eyes.HALF] / q[eyes.HALF])) > 0.2 or abs(p[eyes.TURN] - q[eyes.TURN]) > 0.25
    if odd or min(good, fine) < 0.4 < max(good, fine):
        model, side = (p, 1) if good >= fine else (q, 0)
        x, y = (b if side else a)[:2]
        again, sure = eyes.closer(rgb, x, y, model[eyes.HALF], model[eyes.TURN])
        if sure > found[side][1]:
            found[side] = again, sure
    doubt = [abs(q[eyes.IX]) + abs(q[eyes.LEAN]) - g for q, g in found]
    order = (0, 1) if doubt[0] > doubt[1] else (1, 0)
    for side in (*order, *order):  # Two eyes that do not look alike: one of them was measured wrongly
        if eyes.agree(found[0][0], found[1][0]) > 0.93:
            break
        q = found[1 - side][0]
        far = (4.25 if side else -4.25) * q[eyes.HALF]  # As far apart as eyes are, measured by their size
        for x, y in ((q[eyes.X] + far * np.cos(q[eyes.TURN]), q[eyes.Y] + far * np.sin(q[eyes.TURN])), (b if side else a)[:2]):
            p, good = found[side]
            again, sure, better = eyes.helped(rgb, p, q, x, y)
            if better and sure > 0.5 * good:
                found[side] = again, sure
                if eyes.agree(again, q) > 0.93:
                    break
    return found


def onward(pair, rgb, gray, old):
    """Both eyes one picture further. True when they have left the picture or were not seen for long."""
    ends = 0
    for e in pair:
        m = motion(old, gray, e.anchor)
        if m is not None:
            e.anchor = carried(e.anchor, m)
        q, good = step(rgb, e.anchor, e.rows[-1], e.usual)
        e.poor = 0 if good > 0.25 else e.poor + 1
        e.rows.append(q)
        e.good.append(good)
        e.pieces.append(Piece(rgb, q))
        e.learn(q, good)
        out = not (0 <= q[eyes.X] < rgb.shape[1] and 0 <= q[eyes.Y] < rgb.shape[0])
        ends += out or e.poor > 20
    return ends == 2 or any(e.poor > 45 for e in pair)


def shortened(pair):
    """Without the end, after the last picture in which the eyes were really seen."""
    for e in pair:
        keep = max(1, len(e.rows) - e.poor)
        e.rows, e.good, e.pieces = e.rows[:keep], e.good[:keep], e.pieces[:keep]
    return pair


def behind(pair, gray, pictures, others):
    """The same eyes in the pictures before the one in which they were found, one after the other."""
    n, old = pair[0].first, gray
    twins = [Eye(n, e.rows[0].copy(), e.good[0]) for e in pair]
    for e in twins:
        e.pieces.append(None)
    for m, rgb in pictures:
        near = lambda e, o: np.hypot(*(o.rows[m - o.first][:2] - e.rows[-1][:2])) < 1.6 * e.rows[-1][eyes.HALF]  # noqa: E731
        if any(o.first <= m < o.first + len(o.rows) and near(e, o) for o in others for e in twins):
            break  # Those pictures are known already
        now = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        if onward(twins, rgb, now, old) or min(e.poor for e in twins) > 4:
            break
        old = now
    for e, b in zip(pair, shortened(twins)):
        e.rows, e.good, e.pieces = b.rows[:0:-1] + e.rows, b.good[:0:-1] + e.good, b.pieces[:0:-1] + e.pieces
        e.first, e.usual = n - len(b.rows) + 1, b.usual


def eyepath(pictures, progress=None, most=4, earlier=None):
    """Follow all eyes through a film. Returns [Eye], each from its first picture on.

    earlier(n, first) gives (number, picture) for the pictures n - 1, n - 2, ... first. With it, eyes that were found late, because
    they were shut or turned away, are followed back to where they can be seen for the first time."""
    alive, done, old, small, since = [], [], None, None, 0
    for n, rgb in enumerate(pictures):
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        before, small = small, tiny(rgb)
        if before is not None and newshot(before, small):
            for pair in alive:
                done += shortened(pair)
            alive, since = [], n
        for pair in list(alive):
            if onward(pair, rgb, gray, old):
                done += shortened(pair)
                alive.remove(pair)
        if len(alive) < most and (n - since) % (30 if alive else 6 if n - since < 36 else 18) == 0:
            for found in eyes.pairs(rgb):
                a, b, _ = found
                if any(np.hypot(e.rows[-1][eyes.X] - c[0], e.rows[-1][eyes.Y] - c[1]) < 1.6 * c[2] for pair in alive for e in pair for c in (a, b)):
                    continue
                two = both(rgb, found)
                if max(g for _, g in two) < 0.5 or min(g for _, g in two) < 0.15 or min(p[eyes.HALF] for p, _ in two) < 3.5:
                    continue
                pair = [Eye(n, p, g) for p, g in two]
                for e in pair:
                    e.pieces.append(Piece(rgb, e.rows[0]))
                if earlier and n > since:
                    behind(pair, gray, earlier(n, since), done + [e for other in alive for e in other])
                alive.append(pair)
                if len(alive) == most:
                    break
        old = gray
        if progress:
            progress(n)
    done += [e for pair in alive for e in pair]
    return [settled(e) for e in done if len(e.rows) >= 2]


FIXED = (eyes.X, eyes.Y, eyes.HALF, eyes.TURN, eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R)


def common(e, P, usable):
    """What several pictures say together about the things that stay the same: the corners, the lower lid and the size
    of the iris. When the iris moves, it shows what it has covered before. Returns the change of every number."""
    order = np.nonzero(usable)[0]
    if len(order) < 3:
        return np.zeros(P.shape[1])
    order = order[np.argsort(P[order, eyes.IX])]  # From the leftmost glance to the rightmost
    chosen = order[np.unique(np.linspace(0, len(order) - 1, 7).round().astype(int))]
    looks, each = [], []
    for i in chosen:
        q = e.pieces[i].here(P[i])
        look = eyes.Look(e.pieces[i].rgb, q[eyes.X], q[eyes.Y], q[eyes.HALF], q[eyes.TURN], 0.7)
        looks.append(look)
        each.append(q)
    free, delta = np.array(FIXED), np.zeros(P.shape[1])
    half = float(np.median(P[order, eyes.HALF]))
    unit = np.ones(P.shape[1])
    unit[[eyes.X, eyes.Y, eyes.HALF]] = half
    sigma = np.float64([0.12, 0.10, 0.08, 0.06, 0.1, 0.06, 0.1, 0.1, 0.1, 0.1, 0.035])[free] * unit[free]
    step_ = eyes.STEP[free] * unit[free]
    for _ in range(4):
        G, g = np.diag(1 / sigma**2), delta[free] / sigma**2
        for look, q in zip(looks, each):
            p = q + delta
            p, _ = eyes.fit(look, p, p.copy(), NEAR * 2, rounds=2, fixed=FIXED, calm=False)
            q[[eyes.UP, eyes.IX, eyes.IY]] = p[[eyes.UP, eyes.IX, eyes.IY]]
            look.settle(p)
            root = np.sqrt(look.noise)
            r = look.rest(p)[0]
            J = np.empty((r.size, len(free)))
            for n, i in enumerate(free):
                s = p.copy()
                s[i] += step_[n]
                J[:, n] = (look.rest(s)[0] - r).ravel() / step_[n] / root
            G += J.T @ J
            g += J.T @ (r.ravel() / root)
        change = -np.linalg.solve(G + 0.02 * np.diag(np.diag(G)), g)
        delta[free] += np.clip(change, -6 * step_, 6 * step_)
        delta[free] = np.clip(delta[free], -2.5 * sigma, 2.5 * sigma)
        if np.all(np.abs(change) < 0.1 * step_):
            break
    return delta


def settled(e):
    """A second look at every picture, now that it is known what this eye looks like."""
    P, good = np.array(e.rows), np.array(e.good)
    wide = P[:, eyes.UP] + P[:, eyes.LOW]
    usable = (good > 0.6) & (wide > 0.7 * np.median(wide[good > 0.5]) if (good > 0.5).any() else True)
    if usable.sum() >= 3:
        for i in (eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R):
            e.usual[i] = np.median(P[usable, i])
        e.usual[eyes.UP] = np.median(P[usable, eyes.UP])
        P[:, SAME] = e.usual[list(SAME)]
        delta = common(e, P, usable)
        delta[[eyes.X, eyes.Y, eyes.HALF]] /= np.median(P[usable, eyes.HALF])  # The face can come closer
        P = P + delta * np.where(np.isin(np.arange(P.shape[1]), (eyes.X, eyes.Y, eyes.HALF)), P[:, [eyes.HALF]], 1)
        P = np.clip(P, eyes.LEAST, eyes.MOST)
        for i in SAME:
            e.usual[i] = np.median(P[usable, i])
    smooth = calm(P, good)
    out = []
    for p, piece in zip(smooth, e.pieces):
        p = p.copy()
        p[[eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R]] = e.usual[[eyes.LOW, eyes.LEAN, eyes.SAG, eyes.R]]
        p[eyes.UP] = max(p[eyes.UP], -p[eyes.LOW])
        q = piece.here(p)
        look = eyes.Look(piece.rgb, q[eyes.X], q[eyes.Y], q[eyes.HALF], q[eyes.TURN], 1.0)
        q, _ = eyes.fit(look, q, q.copy(), NEAR * 0.7, rounds=3, fixed=SAME)
        out.append(piece.back(q))
    e.rows = list(calm(np.array(out), good))
    return e


def calm(P, good, reach=2.0):
    """Take out the trembling of single pictures. Quick glances and blinks stay as quick as they are."""
    n = len(P)
    out = P.copy()
    half = np.median(P[:, eyes.HALF])
    scale = np.ones(P.shape[1])
    scale[[eyes.X, eyes.Y, eyes.HALF]] = half
    jump = np.full(P.shape[1], 0.035)
    jump[[eyes.UP, eyes.IX, eyes.IY]] = 0.05
    slow = np.zeros_like(P)  # Movement that goes on is no trembling
    if n >= 5:
        for i in range(n):
            a, b = max(0, i - 2), min(n, i + 3)
            t = np.arange(a, b) - i
            w = np.exp(-0.5 * (t / 1.5) ** 2)
            slow[i] = ((t - (w * t).sum() / w.sum())[:, None] * w[:, None] * P[a:b]).sum(0) / max(1e-9, (w * (t - (w * t).sum() / w.sum()) ** 2).sum())
    for i in range(n):
        a, b = max(0, i - 5), min(n, i + 6)
        t = (np.arange(a, b) - i)[:, None]
        steady = P[a:b] - slow[i] * t
        w = np.exp(-0.5 * (t / reach) ** 2) * np.exp(-0.5 * ((steady - P[i]) / (scale * jump)) ** 2) * (0.1 + good[a:b, None])
        out[i] = (w * steady).sum(0) / w.sum(0)
    return out


LAYERS = ("white", "iris", "pupil", "opening")
PUPIL = 0.42  # Share of the iris, when it cannot be measured


def eyemasks(piece, p, usual):
    """The exact masks of one eye in one picture: {layer: (mask, top, left)}."""
    q = piece.here(p)
    h, w = piece.rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    opening, iris = eyes.parts(q, x, y, 1.6)
    shown = float(np.clip((q[eyes.UP] + q[eyes.LOW] - 0.15) / 0.13, 0, 1))  # Nothing burns in an eye that is shut
    opening, iris = np.float32(opening * shown), np.float32(iris * shown)
    out = dict(opening=opening, iris=iris)
    core = q.copy()
    core[eyes.R] = q[eyes.R] * PUPIL
    out["pupil"] = np.float32(eyes.parts(core, x, y, 1.4)[1])
    white = opening - iris
    if q[eyes.HALF] >= 9:  # Large enough to see the lashes in front of the white
        white = seen(piece.rgb, white, opening, iris)
    out["white"] = white
    return {k: (v, piece.top, piece.left) for k, v in out.items()}


def seen(rgb, white, opening, iris):
    """How much of the white is really visible in each pixel. Lashes stay in front of it. The shadow of the upper lid
    makes it darker but does not hide it."""
    core = cutting.inside(white > 0.5, 1)
    if core.sum() < 5:
        return white
    light = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    usual = float(np.percentile(light[core], 60))
    clear = np.clip((light / max(usual, 1.0) - 0.34) / 0.28, 0, 1)
    return np.float32(white * clear)
