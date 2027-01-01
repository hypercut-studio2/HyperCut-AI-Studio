"""Exact cut-outs from single pictures: which side a pixel belongs to, and how much of it.

A rough outline comes from a small model, from a hand, or from the picture before. Three steps make an
exact one of it:

1. sides: every pixel near the rough outline goes to one side, by the colours of both sides and by the
   strongest line between them.
2. known: a colour that neither side has shown yet, such as the sun behind a shoulder, goes to the side
   from which it is reached without a jump.
3. share: a pixel on the edge shows a mixture of both sides. How much of each is in it says where the
   edge runs inside that pixel. This is what makes a cut finer than the picture.

No network is involved here, only the colours of this one picture. benchmarks/cutouts.py measures the
result against shapes whose outline is known exactly."""

import cv2 as cv
import numpy as np

PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
ENOUGH = 0.04  # Share of a neighbourhood that has to be known before its colours count
WORK = 420  # Pixels of the longer side at which sides() looks at a thing
HAIR = 26  # Pixels that an open edge such as hair may reach beyond the outline
OPEN = 10  # How different both sides must look before an open edge is believed
SHARP = 2.4  # Pixels from one side of a sharp edge to the other
WIDTHS = SHARP, 3.4, 4.6, 6.2, 8.5, 11.5, 15.5, 21.0  # and of softer ones
QUICK = 12  # Beyond so many pixels it is quicker to measure distances than to go around with a disk
COLOUR = 0.7  # Films store colour at half the size, so next to an edge it says less than brightness


def disk(r):
    r = max(0, int(r))
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def inside(mask, r):
    """What stays when r pixels are taken off all around. The edge of the picture is no edge of the thing."""
    if r > QUICK:
        m = np.uint8(mask)
        return m > 0 if m.all() else cv.distanceTransform(m, cv.DIST_L2, cv.DIST_MASK_PRECISE) > r + 0.3
    m = cv.copyMakeBorder(np.uint8(mask), 1, 1, 1, 1, cv.BORDER_REPLICATE)
    return cv.erode(m, disk(r), borderType=cv.BORDER_REPLICATE)[1:-1, 1:-1] > 0


def around(mask, r):
    m = np.uint8(mask)
    if r > QUICK and m.any():
        return cv.distanceTransform(1 - np.minimum(m, 1), cv.DIST_L2, cv.DIST_MASK_PRECISE) <= r + 0.3
    return cv.dilate(m, disk(r)) > 0


def box(mask, margin=0):
    """(top, bottom, left, right) of what is set, with room around it, or None."""
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    if not w:
        return None
    H, W = mask.shape
    return max(0, y - margin), min(H, y + h + margin), max(0, x - margin), min(W, x + w + margin)


# ---------------------------------------------------------------- how much of the thing is in a pixel


def colours(x, sure, at, levels=6):
    """Mean and spread of the colours of one side near each of some pixels, from the closest place that shows enough.

    at holds rows and columns. Far places are looked up in ever smaller pictures, which costs next to nothing."""
    n = len(at[0])
    mean, spread, left = np.zeros((n, 3), np.float32), np.zeros((n, 6), np.float32), np.ones(n, bool)
    w = sure.astype(np.float32)
    first = cv.merge([w, *cv.split(x * w[:, :, None])])
    second = cv.merge([x[:, :, i] * x[:, :, j] * w for i, j in PAIRS[:4]])
    third = cv.merge([x[:, :, i] * x[:, :, j] * w for i, j in PAIRS[4:]])
    rows, columns = (np.float32(a) for a in at)
    for k in range(levels):
        size, s = (7, 7), 1.6
        look = [cv.GaussianBlur(p, size, s, borderType=cv.BORDER_REPLICATE) for p in (first, second, third)]
        who = np.nonzero(left)[0]
        a, b, c = (pick(p, columns[who] / 2**k, rows[who] / 2**k) for p in look)
        good = a[:, 0] > ENOUGH
        if good.any():
            amount, here = a[good, :1], who[good]
            m = a[good, 1:] / amount
            q = np.concatenate([b[good], c[good]], 1) / amount
            for t, (i, j) in enumerate(PAIRS):
                q[:, t] -= m[:, i] * m[:, j]
            mean[here], spread[here], left[here] = m, q, False
        if not left.any() or min(first.shape[:2]) < 6:
            break
        first, second, third = (cv.pyrDown(p) for p in (first, second, third))
    return mean, spread, ~left


def pick(a, x, y):
    """Values of a picture at any places between its pixels, one row for each place."""
    n = len(x)
    wide = 1024  # OpenCV takes at most 32767 places in one row
    high = -(-n // wide)
    X, Y = (np.resize(np.float32(v), (high, wide)) for v in (x, y))
    out = cv.remap(a, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return out.reshape(high * wide, -1)[:n]


def full(spread, least):
    """Symmetric 3 x 3 matrices from their six numbers, never quite flat."""
    out = np.empty((len(spread), 3, 3), np.float32)
    for t, (i, j) in enumerate(PAIRS):
        out[:, i, j] = out[:, j, i] = spread[:, t]
    out[:, [0, 1, 2], [0, 1, 2]] = np.maximum(out[:, [0, 1, 2], [0, 1, 2]], 0) + least
    return out


def portion(C, F, B):
    d = F - B
    return np.clip(np.einsum("ni,ni->n", C - B, d) / np.maximum(np.einsum("ni,ni->n", d, d), 1e-3), 0, 1)


def tones(rgb):
    """Brightness and colour apart, each as strong as it can be trusted next to an edge."""
    y = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb).astype(np.float32)
    y[:, :, 1:] = (y[:, :, 1:] - 128) * COLOUR + 128
    return y


def share(x, thing, rest, noise=3.0, rounds=3, sure=False):
    """How much of the thing is in every pixel, 0..1, when both sure sides are given. x comes from tones(). With sure
    also how far the colours can be trusted, which is not at all where both sides look the same, and how different they are.

    For each pixel the most likely pair of colours is searched that could have been mixed to what is
    seen, where each side has the colours of its closest sure neighbours (Bayesian matting)."""
    out = thing.astype(np.float32)
    todo = ~(thing | rest)
    part = box(todo, 48)
    if part is None:
        return (out, np.ones(out.shape, np.float32), np.zeros(out.shape, np.float32)) if sure else out
    t, b, l, r = part
    x, at = x[t:b, l:r], np.nonzero(todo[t:b, l:r])
    F, spreadF, okF = colours(x, thing[t:b, l:r], at)
    B, spreadB, okB = colours(x, rest[t:b, l:r], at)
    C, muF, muB = x[at], F, B
    a = portion(C, F, B)
    iF, iB, one, s = np.linalg.inv(full(spreadF, 6)), np.linalg.inv(full(spreadB, 6)), np.eye(3, dtype=np.float32), 1 / noise**2
    baseF, baseB = np.einsum("nij,nj->ni", iF, muF), np.einsum("nij,nj->ni", iB, muB)
    M, v = np.empty((len(a), 6, 6), np.float32), np.empty((len(a), 6), np.float32)
    for _ in range(rounds):
        k = a[:, None, None]
        M[:, :3, :3], M[:, 3:, 3:] = iF + one * (k * k * s), iB + one * ((1 - k) ** 2 * s)
        M[:, :3, 3:] = M[:, 3:, :3] = one * (k * (1 - k) * s)
        v[:, :3], v[:, 3:] = baseF + C * (a[:, None] * s), baseB + C * ((1 - a[:, None]) * s)
        both = np.linalg.solve(M, v[:, :, None])[:, :, 0]
        F, B = both[:, :3], both[:, 3:]
        a = portion(C, F, B)
    a = np.where(okF & okB, a, np.where(okF, 1, 0)).astype(np.float32)
    out[at[0] + t, at[1] + l] = a
    if not sure:
        return out
    d = muF - muB  # How far apart both sides are, against how much each of them varies
    far = np.einsum("ni,ni->n", d, d) + 1e-3
    varied = np.einsum("ni,nij,nj->n", d, full(spreadF, 0) + full(spreadB, 0), d) / far + 2 * noise**2
    trust, gap = np.ones(out.shape, np.float32), np.zeros(out.shape, np.float32)
    here = np.zeros(todo.shape, np.float32)
    here[at[0] + t, at[1] + l] = np.clip((np.sqrt(far / varied) - 1.3) / 1.7, 0, 1) * (okF & okB)
    even = cv.GaussianBlur(here[t:b, l:r], (0, 0), 1.5)[at] / np.maximum(cv.GaussianBlur(np.float32(todo[t:b, l:r]), (0, 0), 1.5)[at], 1e-3)
    trust[at[0] + t, at[1] + l], gap[at[0] + t, at[1] + l] = np.minimum(1, even), np.sqrt(far)
    return out, trust, gap


# ---------------------------------------------------------------- which side a pixel belongs to


def groups(points, count=6, most=3000):
    """The usual colours of one side as [(mean, inverse spread)]."""
    if len(points) > most:
        points = points[np.random.default_rng(1).integers(0, len(points), most)]
    _, label, _ = cv.kmeans(points, min(count, len(points)), None, (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 12, 0.5), 1, cv.KMEANS_PP_CENTERS)
    out = []
    for k in range(int(label.max()) + 1):
        g = points[label.ravel() == k]
        if len(g) >= 8:
            out.append((g.mean(0), np.linalg.inv(np.cov(g.T) + 25 * np.eye(3)).astype(np.float32)))
    return out


def strangeness(c, known):
    """How far a colour is from the closest usual one, in standard deviations squared."""
    best = np.full(len(c), np.inf, np.float32)
    for mean, inverse in known:
        d = c - np.float32(mean)
        best = np.minimum(best, np.einsum("ni,ij,nj->n", d, inverse, d))
    return best


def known(rgb, mask, thing, rest, far=14.0):
    """Look again at pixels whose colour is unlike everything on the side that they were given to."""
    doubt = np.zeros(mask.shape, bool)
    for side, sure in ((mask, thing), (~mask, rest)):
        points = rgb[sure].astype(np.float32)
        if len(points) < 50:
            continue
        at = np.nonzero(side & ~sure)
        odd = strangeness(rgb[at].astype(np.float32), groups(points)) > far
        doubt[at[0][odd], at[1][odd]] = True
    if not doubt.any():
        return mask
    doubt = around(doubt, 1) & ~(thing | rest)
    marks = np.where(doubt, 0, np.where(mask, 1, 2)).astype(np.int32)
    if not (marks == 1).any() or not (marks == 2).any():
        return mask
    # Water rises from both sides and meets where the picture has its highest wall
    cv.watershed(np.ascontiguousarray(rgb), marks)
    reached = marks == 1
    line = marks == -1
    reached[line] = around(reached, 1)[line]
    return np.where(doubt, reached, mask)


def clean(mask, least=0.02):
    """No crumbs beside the thing and no pinholes in it."""
    m = np.uint8(mask)
    n, label, stats, _ = cv.connectedComponentsWithStats(m, connectivity=4)
    if n < 2:
        return mask
    keep = np.r_[False, stats[1:, cv.CC_STAT_AREA] > least * stats[1:, cv.CC_STAT_AREA].max()]
    m = np.uint8(keep[label])
    n, label, stats, _ = cv.connectedComponentsWithStats(1 - m, connectivity=4)
    small = np.r_[False, stats[1:, cv.CC_STAT_AREA] < 0.002 * m.sum()]
    m[small[label]] = 1
    return m > 0


def sides(rgb, rough, reach, yes=None, no=None):
    """The thing inside and around a rough outline that is wrong by up to reach pixels.

    yes and no are places that somebody has pointed at. They are never given to the other side."""
    H, W = rough.shape
    part = box(rough, int(3 * reach + 24))
    if part is None:
        return np.zeros((H, W), bool)
    t, b, l, r = part
    k = min(1.0, WORK / max(b - t, r - l))
    size = max(8, round((r - l) * k)), max(8, round((b - t) * k))
    small = cv.resize(rgb[t:b, l:r], size, interpolation=cv.INTER_AREA) if k < 1 else rgb[t:b, l:r].copy()
    mask = cv.resize(np.float32(rough[t:b, l:r]), size, interpolation=cv.INTER_AREA) > 0.5
    r_ = max(2, round(reach * k))
    thing, rest = inside(mask, r_), ~around(mask, r_)
    for point, one, other in ((yes, thing, rest), (no, rest, thing)):
        if point is not None:
            here = cv.resize(np.float32(point[t:b, l:r]), size, interpolation=cv.INTER_AREA) > 0.01
            one |= here
            other &= ~here
    if not thing.any():  # Too thin for that much doubt
        thing = inside(mask, max(1, r_ // 3)) if inside(mask, max(1, r_ // 3)).any() else mask.copy()
    if not rest.any():
        return rough.astype(bool)
    marks = np.full(mask.shape, cv.GC_PR_BGD, np.uint8)
    marks[mask], marks[thing], marks[rest] = cv.GC_PR_FGD, cv.GC_FGD, cv.GC_BGD
    a, z = np.zeros((1, 65)), np.zeros((1, 65))
    cv.setRNGSeed(7)  # The same picture always gives the same answer
    cv.grabCut(small, marks, None, a, z, 2, cv.GC_INIT_WITH_MASK)
    found = clean(known(small, (marks == cv.GC_FGD) | (marks == cv.GC_PR_FGD), thing, rest))
    out = np.zeros((H, W), bool)
    out[t:b, l:r] = found if k == 1 else cv.resize(cv.GaussianBlur(np.float32(found), (0, 0), 0.7), (r - l, b - t), interpolation=cv.INTER_CUBIC) > 0.5
    return out


# ---------------------------------------------------------------- the exact edge


def line(a, along=2.0, wide=SHARP):
    """The same edge without its noise: one smooth line that leaves as much on each side as was measured. wide is how
    many pixels it takes from one side to the other, one number or a map."""
    m, most = np.uint8(a > 0.5), float(np.max(wide))
    along = max(along, most / 5)
    d = cv.distanceTransform(m, cv.DIST_L2, 5) - cv.distanceTransform(1 - m, cv.DIST_L2, 5)
    d = cv.GaussianBlur(np.clip(d - 0.5 * np.sign(d), -7.8 - most / 2, 7.8 + most / 2), (0, 0), max(1.2, most / 7))
    for _ in range(3):
        off, far = a - np.clip(0.5 + d / wide, 0, 1), np.abs(d) - 0.5 * wide
        off[far > 2.8] = 0
        there = np.float32(far < 0) / wide
        move = cv.GaussianBlur(np.float32(off), (0, 0), along) / np.maximum(cv.GaussianBlur(np.float32(there), (0, 0), along), 0.05 / most)
        d += np.clip(move, -1, 1) * (far < 4.8)
    x = np.clip(0.5 + d / wide, 0, 1)
    return np.float32(x * x * (3 - 2 * x))


def softness(x, mask):
    """How many pixels the edge needs from one side to the other, for each pixel the number of its closest place, or None
    when it is sharp everywhere. An edge is wide when it is out of focus or moves quickly.

    Across each place of the outline the colours are compared with steps of different width. The one that explains them
    best wins, and a wide one only when it is clearly better."""
    reach, H, W = 18, *mask.shape
    lines, _ = cv.findContours(np.uint8(mask), cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    lines = [c[:, 0] for c in lines if len(c) > 12]
    if not lines:
        return None
    each = max(2, sum(len(c) for c in lines) // 500)
    points = np.concatenate([c[::each] for c in lines])
    points = points[(points[:, 0] > 2) & (points[:, 1] > 2) & (points[:, 0] < W - 3) & (points[:, 1] < H - 3)]
    if len(points) < 6:
        return None
    calm = cv.GaussianBlur(np.float32(mask), (0, 0), 2.5)
    gx, gy = cv.Sobel(calm, cv.CV_32F, 1, 0), cv.Sobel(calm, cv.CV_32F, 0, 1)
    n = -np.stack([gx[points[:, 1], points[:, 0]], gy[points[:, 1], points[:, 0]]], 1)
    n /= np.maximum(np.hypot(*n.T), 1e-6)[:, None]
    s = np.arange(-reach, reach + 1, dtype=np.float32)
    X, Y = np.float32(points[:, :1] + n[:, :1] * s), np.float32(points[:, 1:] + n[:, 1:] * s)
    seen = cv.remap(x, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    # Only as far as both sides are thick, or the other edge of an arm would count as well
    m = np.uint8(mask)
    deep = cv.distanceTransform(m, cv.DIST_L2, 5) - cv.distanceTransform(1 - m, cv.DIST_L2, 5)
    deep = cv.remap(np.float32(deep), X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
    inner, outer = np.maximum(3, deep[:, : reach + 1].max(1)), np.maximum(3, -deep[:, reach:].min(1))
    use = np.float32((s >= -1.4 * inner[:, None]) & (s <= 1.4 * outer[:, None]) & (X >= 0) & (Y >= 0) & (X <= W - 1) & (Y <= H - 1))
    steps, widths = [], []
    for w in WIDTHS:
        for c in range(-4, 5) if w < 8 else range(-6, 7, 2):
            q = np.clip(0.5 - (s - c) / w, 0, 1)
            steps.append(q * q * (3 - 2 * q)), widths.append(w)
    S, widths = np.float32(steps), np.float32(widths)
    total = use.sum(1)
    P = seen - ((seen * use[:, :, None]).sum(1) / total[:, None])[:, None]
    mean = use @ S.T / total[:, None]
    varied = use @ (S * S).T - total[:, None] * mean**2
    both = np.einsum("nsk,js,ns->njk", P, S, use)
    fit = np.where(varied > 0.6, (both**2).sum(2) / np.maximum(varied, 0.6), 0)
    fit[widths[None] > 1.6 * np.minimum(inner, outer)[:, None]] = 0
    best, whole = fit.max(1), ((P**2).sum(2) * use).sum(1)
    good = whole[:, None] - fit <= (1.04 * (whole - best) + 6)[:, None]
    wide = np.where(good, widths[None], 99).min(1)
    wide = np.interp(wide, [2.4, 4.6, 6.2, 8.5, 99], [2.4, 2.4, 5.8, 8.5, 99])  # Compression alone softens every edge a little
    strong = np.sqrt((both[np.arange(len(fit)), fit.argmax(1)] ** 2).sum(1)) / np.maximum(varied[np.arange(len(fit)), fit.argmax(1)], 0.6)
    clear = (strong > 14) & (best > 0.6 * whole)
    if clear.sum() < 6 or np.percentile(wide[clear], 75) < 5:
        return None
    # Neighbours have about the same. One place that disagrees is a pattern that touches the edge
    at = np.arange(len(wide))
    known = np.where(clear, wide, np.nan)
    around_ = np.stack([np.roll(known, k) for k in range(-6, 7)])
    ok = np.isfinite(around_).sum(0) > 2
    middle = np.full(len(wide), float(np.median(wide[clear])))
    middle[ok] = np.nanmedian(around_[:, ok], 0)
    marks = np.full((H, W), 255, np.uint8)
    marks[points[:, 1], points[:, 0]] = 0
    _, label = cv.distanceTransformWithLabels(marks, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    table = np.full(label.max() + 1, SHARP, np.float32)
    table[label[points[:, 1], points[:, 0]]] = middle[at]
    return cv.GaussianBlur(table[label], (0, 0), 4.0)


def edge(rgb, mask, doubt=2.0, hair=True, never=None, told=None, expect=None, always=None):
    """The share of the thing per pixel, 0..1, for a mask that is right within doubt pixels. never marks places that
    certainly belong to something else, always those that certainly belong to the thing. told may be a dictionary: hair
    then says where the edge is made of hair. expect marks where it was made of hair in the last picture."""
    part = box(mask, int(2 * HAIR + 8 * doubt))
    if part is None:
        return np.zeros(mask.shape, np.float32)
    t, b, l, r = part
    x, m = tones(np.ascontiguousarray(rgb[t:b, l:r])), mask[t:b, l:r]
    other = never[t:b, l:r] if never is not None and never.any() else None
    own = always[t:b, l:r] if always is not None and always.any() else None
    if doubt > 3:  # First where it is, then how it runs
        thing, rest = inside(m, doubt), ~around(m, doubt)
        a, trust, _ = share(x, thing if thing.any() else inside(m, 1), rest, rounds=2, sure=True)
        m, doubt = clean(a * trust + line(np.float32(m)) * (1 - trust) > 0.5), 2.0
    k = max(1, round(doubt))
    thing, rest = inside(m, k), ~around(m, k)
    wide = softness(x, m)
    if wide is None:
        wide = SHARP
    else:  # A soft edge needs more room
        flat, room = np.uint8(m), np.maximum(k, 0.55 * wide + 1.5)
        thing = thing & (cv.distanceTransform(flat, cv.DIST_L2, cv.DIST_MASK_PRECISE) > room) if not m.all() else thing
        rest = rest & (cv.distanceTransform(1 - flat, cv.DIST_L2, cv.DIST_MASK_PRECISE) > room)
    if not thing.any():
        thing = inside(m, 1) if inside(m, 1).any() else m.astype(bool)
    if own is not None:
        thing, rest = thing | own, rest & ~own
    if other is not None:  # Its colours belong to the other side, right beside the edge
        rest, thing = rest | other, thing & ~other
        if not thing.any():
            return np.zeros(mask.shape, np.float32)
    raw, trust, gap = share(x, thing, rest, sure=True)
    loose = frayed(raw, line(raw, wide=wide), m, thing, rest, gap, None if expect is None else expect[t:b, l:r]) if hair else None
    if told is not None:
        told["hair"] = None
    a = raw * trust + line(np.float32(m), wide=wide) * (1 - trust)
    smooth = line(a, wide=wide)
    out = np.zeros(mask.shape, np.float32)
    if loose is None:
        out[t:b, l:r] = blended(a, smooth)
        return out
    deep, far = thing & ~(loose & ~inside(m, HAIR // 2)), rest & ~(loose & around(m, HAIR))
    if own is not None:  # What is known between the hairs says more than what lies far away
        deep = deep | own
    if other is not None:
        far = far | other
    fuzzy = share(x, deep, far) if deep.any() and far.any() else a
    loose = strands(fuzzy, m, loose)
    if told is not None and loose.any():
        told["hair"] = np.zeros(mask.shape, bool)
        told["hair"][t:b, l:r] = loose
    out[t:b, l:r] = np.where(loose, fuzzy, blended(a, smooth))
    return out


def strands(a, mask, loose, least=0.5):
    """The part of loose in which there really is hair: something of the thing further out than an edge that is only
    soft. least is how many such pixels there are for each pixel of the outline."""
    side = 2 * (HAIR // 2) + 1
    many = lambda v: cv.boxFilter(np.float32(v), -1, (side, side), normalize=False)  # noqa: E731
    body = cv.morphologyEx(np.uint8(mask), cv.MORPH_OPEN, disk(3)) > 0
    rim = cv.morphologyEx(np.uint8(mask), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    real = many((a > 0.25) & ~around(body, 4) & loose) > least * np.maximum(many(rim) / 2, 1)
    return around(rim & real & loose, HAIR) & loose


def blended(a, smooth):
    """The smooth line where the edge is one, and what was measured where it is not."""
    band = np.float32((smooth > 0.02) & (smooth < 0.98))
    far = cv.GaussianBlur(np.abs(a - smooth), (0, 0), 3) / np.maximum(cv.GaussianBlur(band, (0, 0), 3), 0.05)
    k = np.clip((0.26 - far) / 0.1, 0, 1)
    return a + (smooth - a) * k


def frayed(a, smooth, mask, thing, rest, gap, expect=None):
    """Where the edge is made of hair, fur or leaves: it is no line, and it is not over at the borders of the band.
    gap is how different both sides look. Where they are alike, everything seems frayed. Where hair is expected, half the
    signs are enough, so that it does not come and go from picture to picture."""
    between = ~(thing | rest)
    open_ = around(rest, 1) & between & (a > 0.2) & (gap > OPEN)
    rim = cv.morphologyEx(np.uint8(mask), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    near = around(mask, 3) & ~inside(mask, 3)
    side = 2 * (HAIR // 2) + 1
    many = lambda v: cv.boxFilter(np.float32(v), -1, (side, side), normalize=False)  # noqa: E731
    long = np.maximum(many(rim) / 2, 1)
    beyond, wild = many(open_) / long, many(np.where(near & (gap > OPEN), np.abs(a - smooth), 0)) / long
    loose = (beyond > 0.10) & (wild > 0.42) & (rim > 0)
    side = 3 * HAIR | 1  # One wild corner is no hair, a stretch of them is
    count, whole = many(loose), np.maximum(many(rim), 1)
    loose &= (count > 40) & (count > 0.16 * whole)
    if expect is not None:
        loose |= (beyond > 0.05) & (wild > 0.21) & (rim > 0) & expect
    return around(loose, HAIR) if loose.any() else None


def refine(rgb, rough, reach=8, yes=None, no=None, hair=True, told=None):
    """The exact share of a thing per pixel, 0..1, from a rough outline of it."""
    mask = sides(rgb, rough, reach, yes, no)
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    long = max(np.ptp(np.nonzero(mask.any(0))[0]), np.ptp(np.nonzero(mask.any(1))[0])) + 6 * reach + 48
    return edge(rgb, mask, max(2.0, 1.6 * long / WORK), hair, told=told)
