"""Measure a cut-out for a whole stretch of film and keep it in a file: eyes, a person, a circle, or whatever
somebody points at.

QUALITY decides how much work goes into it. fast looks at a picture of 960 pixels and asks the model for every third
one. fine works at 1920 pixels and asks for every picture. ultra works at every pixel of the file, up to 8K, and takes
the stronger model when one lies in models/. The model runs on the graphics card when the installed onnxruntime can."""

import hashlib, itertools, json, os
from functools import lru_cache
from pathlib import Path

import av
import cv2 as cv
import numpy as np

from engine import cuts
from engine.hdr import rgba
from engine.model import safe

from . import cutting, eyes, follow
from .subject import model_path

VERSION = 2
EYES = dict(eyes=["opening"], whites=["white"], irises=["iris"], pupils=["pupil"])
LIVING = ("person", "subject")
KINDS = [*EYES, *LIVING, "object", "box", "circle"]
QUALITY = dict(fast=dict(side=960, again=3), fine=dict(side=1920, again=1), ultra=dict(side=8192, again=1))
STRONG = "cutout-hq.onnx"  # A stronger model for people and things. Nobody has to have it


def gpu():
    """Whether onnxruntime can use a graphics card here."""
    import onnxruntime as ort

    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "ROCMExecutionProvider") if p in ort.get_available_providers()]


# ---------------------------------------------------------------- pictures of a file


def pictures(path, first=0.0, last=None, side=8192):
    """(second, RGB picture) from one moment of a file to another, at most side pixels long."""
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        s = f.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        start, tick = s.start_time or 0, float(s.time_base)
        if first > 1:
            f.seek(start + int((first - 0.5) / tick), stream=s, backward=True)
        held = None
        for frame in f.decode(s):
            t = ((frame.pts or 0) - start) * tick
            if last is not None and t > last + 1e-3:
                break
            if t < first - 1e-3:  # The picture that is still shown when the stretch begins belongs to it
                held = t, frame
                continue
            if held:
                if t > first + 1e-3:
                    yield held[0], shrunk(rgba(held[1])[:, :, :3], side)
                held = None
            yield t, shrunk(rgba(frame)[:, :, :3], side)
        if held:
            yield held[0], shrunk(rgba(held[1])[:, :, :3], side)


def shrunk(rgb, side):
    h, w = rgb.shape[:2]
    k = side / max(h, w)
    return np.ascontiguousarray(rgb) if k >= 1 else cv.resize(rgb, (round(w * k), round(h * k)), interpolation=cv.INTER_AREA)


# ---------------------------------------------------------------- a rough outline to start with


class Model:
    """The model that tells things from their background, and how it wants to be asked."""

    def __init__(self, root, strong=False):
        import onnxruntime as ort

        self.path = (model_path(STRONG, root) if strong else None) or model_path("u2netp.onnx", root)
        if self.path is None:
            raise ValueError("The model that finds people is not there. The Windows program contains it. From source run python packaging/models.py")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2 + 1)
        try:
            self.net = ort.InferenceSession(str(self.path), options, providers=[*gpu(), "CPUExecutionProvider"])
        except Exception:  # A driver that is too old, or a card with too little memory
            self.net = ort.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
        self.where = self.net.get_providers()[0].removesuffix("ExecutionProvider")
        entry = self.net.get_inputs()[0]
        self.name = entry.name
        size = [v for v in entry.shape[2:] if isinstance(v, int) and v >= 64]
        self.side = size[0] if size else (320 if self.path.name == "u2netp.onnx" else 1024)
        self.half = "float16" in entry.type

    def ask(self, rgb):
        """0..1 for every pixel: how much it belongs to the main thing."""
        h, w = rgb.shape[:2]
        x = cv.resize(rgb, (self.side, self.side), interpolation=cv.INTER_AREA if max(h, w) > self.side else cv.INTER_LINEAR).astype(np.float32)
        x /= max(1.0, float(x.max())) if self.path.name == "u2netp.onnx" else 255.0
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        x = x.transpose(2, 0, 1)[None]
        x = x.astype(np.float16) if self.half else x
        try:
            out = self.net.run(None, {self.name: x})
        except Exception:
            if self.where == "CPU":
                raise
            import onnxruntime as ort  # The graphics card has given up in the middle, for example for lack of memory

            self.net, self.where = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"]), "CPU"
            out = self.net.run(None, {self.name: x})
        out = np.float32(out[0 if self.path.name == "u2netp.onnx" else -1]).squeeze()
        while out.ndim > 2:
            out = out[0]
        if out.min() < -0.01 or out.max() > 1.01:  # Some models answer before the last step
            out = 1 / (1 + np.exp(-out))
        return cv.resize(np.clip(out, 0, 1), (w, h), interpolation=cv.INTER_LINEAR)

    def closer(self, rgb, near=None, room=0.14):
        """First the whole picture, then only the place where the thing is, which shows it larger."""
        h, w = rgb.shape[:2]
        if near is None:
            whole = self.ask(rgb)
            spot = cutting.box(whole > 0.5)
            if spot is None:
                return whole
        else:
            whole, spot = None, near
        t, b, l, r = spot
        dy = dx = int(room * max(b - t, r - l)) + 8
        t, b, l, r = max(0, t - dy), min(h, b + dy), max(0, l - dx), min(w, r + dx)
        if whole is not None and (b - t) * (r - l) > 0.72 * h * w:
            return whole
        part = self.ask(rgb[t:b, l:r])
        out = np.zeros((h, w), np.float32)
        out[t:b, l:r] = part if whole is None else 0.3 * whole[t:b, l:r] + 0.7 * part
        return out


def in_box(rgb, model, near):
    """The person in a box: what the model sees there, corrected by the colours that also lie outside of the box."""
    h, w = rgb.shape[:2]
    t, b, l, r = near
    pad = int(0.35 * max(b - t, r - l))
    T, B, L, Z = max(0, t - pad), min(h, b + pad), max(0, l - pad), min(w, r + pad)
    k = min(1.0, follow.Votes.SIDE / max(B - T, Z - L))
    size = max(8, round((Z - L) * k)), max(8, round((B - T) * k))
    small = cv.resize(rgb[T:B, L:Z], size, interpolation=cv.INTER_AREA)
    sure = cv.resize(model[T:B, L:Z], size, interpolation=cv.INTER_AREA)
    y, x = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float32) / k
    u, v = (x + L - (l + r) / 2) / max(1, (r - l) / 2), (y + T - (t + b) / 2) / max(1, (b - t) / 2)
    inner = (np.abs(u) < 1) & (np.abs(v) < 1)
    outer = (np.abs(u) > 1.08) | (np.abs(v) > 1.05)
    votes = follow.Votes()
    index = votes.bins(small)
    middle = np.clip(1.15 - np.maximum(np.abs(u) ** 1.5, np.abs(v) ** 3), 0, 1)
    p = np.where(inner, 0.5 * sure + 0.35 * middle, 0.02).astype(np.float32)
    for _ in range(3):  # The colours of the person come from the picture that it gives, step by step
        use = inner & (p > 0.5)
        if use.sum() < 40 or outer.sum() < 40:
            break
        votes.thing, votes.rest = votes.book(index, use), votes.book(index, outer | (inner & (p < 0.2)))
        odds = 0.8 * np.log(np.clip(sure, 0.06, 0.94) / (1 - np.clip(sure, 0.06, 0.94))) + 0.75 * votes.ink(small) + 1.6 * (middle - 0.45)
        p = np.where(inner, 1 / (1 + np.exp(-odds)), 0).astype(np.float32)
        p = follow.guided(small, p, 5)
    out = np.zeros((h, w), bool)
    out[T:B, L:Z] = cv.resize(p, (Z - L, B - T), interpolation=cv.INTER_LINEAR) > 0.5
    return out if out.sum() > 30 else model > 0.5


def person(rgb, root, at=None, near=None):
    """The box of the largest person, of the one at a point, or of the one who was in the box near a moment ago. None when
    nobody is found or the model is not there."""
    from . import objects

    if model_path("yolox.onnx", root) is None:
        return None
    h, w = rgb.shape[:2]
    best = None
    for row in objects.detect(rgb, 0.35 if near is None else 0.2):
        if row["label"] != "person":
            continue
        x, y, u, v = row["box"]
        if at and not (x - 0.02 <= at[0] <= x + u + 0.02 and y - 0.02 <= at[1] <= y + v + 0.02):
            continue
        here, value = (int(y * h), int((y + v) * h), int(x * w), int((x + u) * w)), u * v
        if near is not None:
            value = common(here, near)
            if value < 0.25:
                continue
        if best is None or value > best[0]:
            best = value, here
    return best and best[1]


def common(a, b):
    """How much two boxes have in common, measured by the smaller one."""
    high, wide = min(a[1], b[1]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[2], b[2])
    least = min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2]))
    return max(0, high) * max(0, wide) / max(1, least)


SMALL = 640  # Longer side of the picture in which a thing is looked for. Its edge is measured later, in the whole picture


def smaller(rgb):
    k = min(1.0, SMALL / max(rgb.shape[:2]))
    return cv.resize(rgb, (round(rgb.shape[1] * k), round(rgb.shape[0] * k)), interpolation=cv.INTER_AREA) if k < 1 else np.ascontiguousarray(rgb)


def larger(mask, shape):
    return mask if mask.shape == shape[:2] else cv.resize(np.float32(mask), shape[1::-1], interpolation=cv.INTER_LINEAR) > 0.5


@lru_cache(2)
def asked(root, strong=False):
    """A model that is kept, because opening it takes longer than asking it."""
    return Model(root, strong)


def guesses(rgb, px, py, root):
    """Masks of what may be meant by a point: seen by the model in three sizes, and by colour in three circles."""
    h, w = rgb.shape[:2]
    out = []
    try:
        model = asked(root)
        for size in (1.0, 0.6, 0.35):
            r, c = int(size * h / 2), int(size * w / 2)
            t, l = min(max(0, py - r), h - 2 * r), min(max(0, px - c), w - 2 * c)
            m = np.zeros((h, w), np.float32)
            m[t : t + 2 * r, l : l + 2 * c] = model.ask(rgb[t : t + 2 * r, l : l + 2 * c])
            out.append(m > 0.5)
    except ValueError:
        pass
    for wide in (0.10, 0.22, 0.4):
        r = int(wide * min(h, w))
        marks = np.full((h, w), cv.GC_BGD, np.uint8)
        cv.circle(marks, (px, py), r, cv.GC_PR_BGD, -1)
        cv.circle(marks, (px, py), max(3, r // 3), cv.GC_PR_FGD, -1)
        cv.circle(marks, (px, py), max(2, r // 9), cv.GC_FGD, -1)
        cv.setRNGSeed(7)
        cv.grabCut(rgb, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv.GC_INIT_WITH_MASK)
        out.append((marks == cv.GC_FGD) | (marks == cv.GC_PR_FGD))
    return out


def around_point(rgb, x, y, root):
    """What somebody means who points at one place: the thing whose outline has the clearest edge all around."""
    pic = smaller(rgb)
    h, w = pic.shape[:2]
    px, py = min(w - 1, max(0, int(x * w))), min(h - 1, max(0, int(y * h)))
    rise, best = slopes(pic), None
    for m in guesses(pic, px, py, root):
        n, label, stats, _ = cv.connectedComponentsWithStats(np.uint8(m), connectivity=4)
        k = label[py, px]
        if not k or not 40 < stats[k, cv.CC_STAT_AREA] < 0.7 * h * w:
            continue
        m = cutting.clean(label == k)
        clear = clearness(m, rise)
        if clear and (best is None or clear > best[0]):
            best = clear, m
    if best is None:
        raise ValueError(f"Nothing with a clear edge lies at {x:g},{y:g}. Point at the middle of the thing, or give its box: box X,Y,W,H")
    return larger(best[1], rgb.shape)


def slopes(rgb):
    """How strongly the colours change at each pixel, as a multiple of what is usual in this picture."""
    lab = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.2)
    rise = np.sqrt(sum(cv.Sobel(lab[:, :, i], cv.CV_32F, 1, 0) ** 2 + cv.Sobel(lab[:, :, i], cv.CV_32F, 0, 1) ** 2 for i in range(3)))
    return np.minimum(rise / (float(np.percentile(rise, 70)) + 1e-3), 4)


def clearness(m, rise):
    """How clear the edge of a mask is all around. The edge of the picture is no edge of a thing."""
    rim = cv.morphologyEx(np.uint8(m), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    inner = rim[2:-2, 2:-2]
    return float(rise[2:-2, 2:-2][inner].mean()) * inner.sum() / rim.sum() if inner.sum() >= 20 else 0.0


def boxed(rgb, near, root):
    """What somebody means who draws a box around a thing: what has a clear edge and just fills the box."""
    full, rgb = rgb.shape, smaller(rgb)
    h, w = rgb.shape[:2]
    near = t, b, l, r = tuple(round(v * h / full[0]) for v in near[:2]) + tuple(round(v * w / full[1]) for v in near[2:])
    pad = int(0.5 * max(b - t, r - l)) + 6
    T, B, L, Z = max(0, t - pad), min(h, b + pad), max(0, l - pad), min(w, r + pad)
    part = np.ascontiguousarray(rgb[T:B, L:Z])
    y, x = np.mgrid[T:B, L:Z].astype(np.float32)
    u, v = np.abs(x - (l + r) / 2) / max(1, (r - l) / 2), np.abs(y - (t + b) / 2) / max(1, (b - t) / 2)
    inner, rise, tries = (u < 1) & (v < 1), slopes(part), []
    for core in (0.0, 0.25, 0.5):  # How much in the middle surely belongs to it
        marks = np.where(inner, cv.GC_PR_FGD, cv.GC_BGD).astype(np.uint8)
        marks[inner & (np.maximum(u, v) > 0.85)] = cv.GC_PR_BGD
        marks[np.hypot(u, v) < core] = cv.GC_FGD
        cv.setRNGSeed(7)
        try:
            cv.grabCut(part, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv.GC_INIT_WITH_MASK)
            tries.append((marks == cv.GC_FGD) | (marks == cv.GC_PR_FGD))
        except cv.error:  # Only one side was left
            pass
    try:
        tries.append((asked(root).ask(part) > 0.5) & inner)
    except ValueError:
        pass
    tries += [m[T:B, L:Z] & (np.maximum(u, v) < 1.1) for m in guesses(rgb, (l + r) // 2, (t + b) // 2, root)]
    best = None
    for m in tries:
        m = cutting.clean(m, 0.2)
        place = cutting.box(m)
        if place is None:
            continue
        high, wide = (place[1] - place[0]) / max(1, b - t), (place[3] - place[2]) / max(1, r - l)
        room = min(1.0, high / 0.72) * min(1.0, wide / 0.72)  # Nobody draws a box much larger than the thing
        value = clearness(m, rise) * room * (m & inner).sum() / m.sum()
        if best is None or value > best[0]:
            best = value, m
    if best is None:
        raise ValueError("Nothing in that box stands out from what is around it. Draw the box a little larger than the thing")
    out = np.zeros((h, w), bool)
    out[T:B, L:Z] = best[1]
    return larger(out, full)


def disc(rgb, x, y, r=None):
    """The rough circle at a point. Without a radius the strongest ring around the point is taken."""
    h, w = rgb.shape[:2]
    cx, cy = x * w, y * h
    if r is None:
        lab = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
        g = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        most = min(h, w) * 0.6
        radii = np.arange(4, most, max(1.0, most / 400), dtype=np.float32)
        best = (-1.0, 0, 0, 0)
        for dy in np.linspace(-0.25, 0.25, 5):
            for dx in np.linspace(-0.25, 0.25, 5):
                span = 0.12 * min(h, w)
                ox, oy = cx + dx * span, cy + dy * span
                X = np.float32(ox + np.outer(radii, np.cos(g)))
                Y = np.float32(oy + np.outer(radii, np.sin(g)))
                line = cv.remap(lab, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
                step = np.linalg.norm(line[3:] - line[:-3], axis=2)
                ring = np.median(step, 1) * (radii[1:-2] > 1.2 * np.hypot(ox - cx, oy - cy))
                k = int(np.argmax(ring))
                if ring[k] > best[0]:
                    best = float(ring[k]), ox, oy, float(radii[k] + 1.5 * (radii[1] - radii[0]))
        if best[0] < 6:
            raise ValueError(f"No circle was found around {x:g},{y:g}. Point at its middle, and give the radius as a third number, a share of the width")
        _, cx, cy, r = best
    else:
        r *= w
    out = np.zeros((h, w), np.uint8)
    cv.circle(out, (int(round(cx)), int(round(cy))), max(2, int(round(r))), 1, -1)
    return out > 0


def rounded(a):
    """The ellipse that leaves as much on each side of its line as was measured, as an exact mask. None if it is none."""
    h, w = a.shape
    m = cv.moments(np.float32(a))
    if m["m00"] < 20:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    r = np.sqrt(m["m00"] / np.pi)
    g = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    far = np.arange(0.4 * r, 1.7 * r + 4, 0.25, dtype=np.float32)
    keep = np.ones(len(g), bool)
    p = None
    for turn in range(4):
        X, Y = np.float32(cx + np.outer(np.cos(g), far)), np.float32(cy + np.outer(np.sin(g), far))
        line = cv.remap(np.float32(a), X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        reach = far[0] + np.minimum.accumulate(line, 1).sum(1) * 0.25 - 0.125  # How far it goes in every direction
        inside = (cx + reach * np.cos(g) > 1.5) & (cx + reach * np.cos(g) < w - 2.5) & (cy + reach * np.sin(g) > 1.5) & (cy + reach * np.sin(g) < h - 2.5)
        x, y = reach * np.cos(g), reach * np.sin(g)
        use = keep & inside
        if use.sum() < 40:
            return None
        A = np.stack([x * x, x * y, y * y, x, y], 1)
        p, *_ = np.linalg.lstsq(A[use] / r**2, np.ones(use.sum()), rcond=None)
        q = (A @ p) / r**2
        off = reach * (1 / np.sqrt(np.maximum(q, 1e-3)) - 1)
        spread = 1.4826 * np.median(np.abs(off[use])) + 0.05
        keep = np.abs(off) < 3 * spread
        M = np.array([[p[0], p[1] / 2], [p[1] / 2, p[2]]])
        if np.linalg.det(M) <= 0:
            return None
        c = -0.5 * np.linalg.solve(M, p[3:])
        cx, cy = cx + c[0], cy + c[1]
        if np.hypot(*c) < 0.01:
            break
    size = 1 + c @ M @ c * 1.0 if np.hypot(*c) >= 0.01 else 1.0
    val, vec = np.linalg.eigh(M / r**2)
    half = np.sqrt(size / np.maximum(val, 1e-12))
    if half.max() / half.min() > 4 or spread > 0.06 * r + 0.8 or keep.mean() < 0.55:
        return None
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x - cx) * vec[0, 0] + (y - cy) * vec[1, 0], (x - cx) * vec[0, 1] + (y - cy) * vec[1, 1]
    f = np.sqrt((u / half[0]) ** 2 + (v / half[1]) ** 2)
    slope = np.sqrt((u / half[0] ** 2) ** 2 + (v / half[1] ** 2) ** 2) / np.maximum(f, 1e-6)
    return np.clip(0.5 + (1 - f) / np.maximum(slope, 1e-6) / 1.7, 0, 1), dict(x=cx, y=cy, half=[float(k) for k in half], off=float(spread))


# ---------------------------------------------------------------- the whole stretch


def stamp(path):
    s = Path(path).stat()
    return [Path(path).name, s.st_size, s.st_mtime_ns]


def named(root, info, what, spot, first, last, quality, marks=(), at=None):
    """Where the file of this cut-out lies. The same wish finds the same file again."""
    group = "eyes" if what in EYES else what
    model = model_path(STRONG, root) if quality == "ultra" else None
    state = [VERSION, stamp(safe(root, info["path"])), group, spot, round(first, 3), round(last, 3), quality, list(marks), stamp(model) if model else None, at if spot else None]
    key = hashlib.sha256(json.dumps(state, default=str).encode()).hexdigest()[:24]
    return root / cuts.FOLDER / f"{group}-{key}.cut"


def measure(root, info, what, spot, first, last, quality="fine", marks=(), progress=None, stop=None, at=None):
    """Write the file of a cut-out, unless it is there already. Returns its path and what is known about it.

    at is the second of the file at which somebody pointed at the spot. marks are corrections by hand:
    (x, y, radius, whether it belongs to the thing, second of the file)."""
    path = named(root, info, what, spot, first, last, quality, marks, at)
    if path.is_file():
        cut = cuts.Cut(path)
        try:
            return path, cut.facts
        finally:
            cut.close()
    film = Film(safe(root, info["path"]), info, first, last, QUALITY[quality]["side"])

    def told(done, share=1.0, base=0.0):
        if stop and stop():
            from engine.export import Cancelled

            raise Cancelled("Cut-out cancelled")
        if progress:
            progress(min(film.total, max(0, round(film.total * base + share * done))), film.total)

    if marks:  # The film before this correction is there already, or is made first
        base, _ = measure(root, info, what, spot, first, last, quality, marks[:-1], progress, stop, at)
        return mended(root, base, path, film, what, marks[-1], quality, told)
    at = min(max(at if at is not None else first, first), last) if spot else None
    return (eye_film if what in EYES else thing_film)(root, path, film, what, spot, at, quality, told)


class Film:
    """The pictures of a stretch, forwards and backwards."""

    ROOM = 120e6  # Bytes that may be held at once while going backwards

    def __init__(self, path, info, first, last, side):
        self.path, self.still, self.side = path, info["still"], side
        self.first, self.last = (0.0, None) if self.still else (first, last)
        self.fps = info.get("fps") or 30
        self.total = 1 if self.still else max(1, round((last - first) * self.fps) + 1)

    def on(self, since=None):
        """(second, picture) from a moment to the end."""
        return pictures(self.path, self.first if since is None else since, self.last, self.side)

    def back(self, until, first=None):
        """(second, picture) before a moment, the last one first."""
        first = self.first if first is None else first
        count, seen = 12, until
        while seen > first + 1e-6:
            a = max(first, seen - count / self.fps)
            part = [(t, rgb) for t, rgb in pictures(self.path, a, seen, self.side) if t < seen - 1e-4]
            if not part and a <= first:
                return
            for t, rgb in reversed(part):
                yield t, rgb
                seen = t
            if a <= first:
                return
            seen = min(seen, a + 1e-3)
            if part:
                count = int(min(48, max(4, self.ROOM / part[0][1].nbytes)))


def eye_film(root, path, film, what, spot, at, quality, told):
    times, shape = [], []

    def seen():
        for t, rgb in film.on():
            times.append(t)
            shape[:] = rgb.shape[:2]
            yield rgb

    def earlier(n, first):
        for m, (t, rgb) in zip(range(n - 1, first - 1, -1), film.back(times[n], times[first])):
            if abs(t - times[m]) > 1e-3:
                return
            yield m, rgb

    found = follow.eyepath(seen(), lambda n: told(n + 1, 0.8), earlier=None if film.still else earlier)
    if spot and found:  # Only the eyes that somebody pointed at
        h, w = shape
        n = int(np.argmin(np.abs(np.array(times) - at)))

        def far(e):
            p = e.rows[min(max(n - e.first, 0), len(e.rows) - 1)]
            return np.hypot(p[eyes.X] - spot[0] * w, p[eyes.Y] - spot[1] * h) / np.median([p[eyes.HALF] for p in e.rows])

        found = [e for e in found if far(e) < 7]
    if not found:
        raise ValueError("No eyes were found. They must look towards the camera and be at least about 12 pixels wide in the film")
    h, w = shape
    writer = cuts.Writer(path, w, h, follow.LAYERS, what="eyes", quality=quality)
    size = {id(e): float(np.median([p[eyes.HALF] for p in e.rows])) for e in found}
    most = max(size.values())
    found = [e for e in found if size[id(e)] > 0.3 * most]  # Not the people far behind
    sure = []
    try:
        for n, t in enumerate(times):
            masks, places = {k: [] for k in follow.LAYERS}, []
            for e in found:
                i = n - e.first
                if not 0 <= i < len(e.rows):
                    continue
                p = e.rows[i]
                for k, m in follow.eyemasks(e.pieces[i], p, e.usual).items():
                    masks[k].append(m)
                places.append((p[eyes.X], p[eyes.Y], 2 * p[eyes.HALF], p[eyes.TURN], p[eyes.IX], p[eyes.IY] - e.usual[eyes.IY]))
                sure.append(e.good[i])
            writer.add(t, masks, places)
            told(n + 1, 0.2, 0.8)
        together = max(sum(e.first <= n < e.first + len(e.rows) for e in found) for n in range(len(times)))
        facts = dict(eyes=together, width_px=round(2 * most, 1), sure=round(float(np.mean(sure)), 2), pictures=len(times))
        writer.close(**facts)
    except BaseException:
        writer.drop()
        raise
    return path, dict(writer.facts, **facts)


class Finder:
    """Says where the thing is in one picture, roughly, before it is followed."""

    def __init__(self, root, what, model):
        self.root, self.what, self.model = root, what, model
        self.living = what in LIVING
        self.boxes = what == "person" and model_path("yolox.onnx", root) is not None

    def look(self, rgb, spot=None):
        """(rough mask, box or None). Raises ValueError with a sentence for the user when there is nothing."""
        near = None
        if self.living:
            near = person(rgb, self.root, spot) if self.what == "person" else None
            if near is None and self.boxes:
                raise ValueError(f"Nobody was found at {spot[0]:g},{spot[1]:g}" if spot else "Nobody was found in this film. CUTOUT find CLIP subject takes whatever stands out, and object X,Y what you point at")
            sure = self.model.closer(rgb, near)
            rough = in_box(rgb, sure, near) if near else sure > 0.5
            if not near and rough.any() and (rough.mean() < 0.004 or sure[rough].mean() < 0.75):
                rough[:] = False
        elif self.what == "circle":
            rough = disc(rgb, *spot)
        elif self.what == "box":
            x, y, u, v = spot
            h, w = rgb.shape[:2]
            t, b, l, r = int(y * h), max(int(y * h) + 4, int((y + v) * h)), int(x * w), max(int(x * w) + 4, int((x + u) * w))
            rough = boxed(rgb, (t, min(h, b), l, min(w, r)), self.root)
        else:
            rough = around_point(rgb, *spot, self.root)
        rough = cutting.clean(rough)
        if rough.sum() < 30:
            raise ValueError("No person or thing stands out clearly here" if self.living else "Nothing was found there that could be cut out")
        return rough, near


class Watch:
    """Asks the model while a person is followed: every picture or now and then, close to where the person was.

    It also notices that nobody is left, and that somebody has come back."""

    def __init__(self, finder, every, near=None):
        self.finder, self.every, self.frame = finder, every, near
        self.last, self.gone, self.sizes, self.asked = None, 0, [], 0

    def seen(self, mask):
        self.last = mask
        if mask.any():
            self.sizes.append(float(mask.sum()))

    def again(self, n, rgb):
        nobody = np.zeros(rgb.shape[:2], bool)
        if self.last is not None and self.last.sum() < 30:
            self.gone += 1
            if self.gone % 5 == 0:
                try:
                    rough, self.frame = self.finder.look(rgb)
                    self.gone, self.sizes = 0, []
                    return rough
                except ValueError:
                    pass
            return nobody
        if self.finder.boxes and self.sizes and n % 3 == 0 and self.sizes[-1] < 0.15 * np.median(self.sizes[-90:]) and person(rgb, self.finder.root) is None:
            return nobody  # Only a remainder that looks like the background
        if n % self.every:
            return None
        self.asked += 1  # In turn a little closer and from a little further away: the model makes other mistakes then
        near = self.near(rgb)
        out = self.finder.model.closer(rgb, near, (0.14, 0.4)[self.asked % 2])
        if self.finder.boxes and near:  # Beyond the person whatever stands out is something else
            t, b, l, r = near
            y, x = np.arange(rgb.shape[0]), np.arange(rgb.shape[1])
            far = lambda v, a, c: np.maximum(np.maximum(a - v, v - c), 0) / (0.12 * max(b - t, r - l) + 1)  # noqa: E731
            out *= np.float32(np.clip(1.5 - np.maximum(far(y, t, b)[:, None], far(x, l, r)[None]), 0, 1))
        return out if (out > 0.5).sum() > 30 else None

    def near(self, rgb):
        """Where to look: around where the person was, and never suddenly smaller. Otherwise a leg that was lost
        once would lie outside from then on. Now and then the whole person is looked for again."""
        shape = rgb.shape
        found = cutting.box(self.last > 0.5) if self.last is not None else None
        if self.finder.boxes and found is not None and self.asked % max(1, 4 // self.every) == 1 % max(1, 4 // self.every):
            whole = person(rgb, self.finder.root, near=found)
            if whole:
                t, b, l, r = found
                high, wide = 0.25 * (whole[1] - whole[0]), 0.25 * (whole[3] - whole[2])
                self.frame = (min(whole[0], max(t, int(whole[0] - high))), max(whole[1], min(b, int(whole[1] + high))), min(whole[2], max(l, int(whole[2] - wide))), max(whole[3], min(r, int(whole[3] + wide))))
                return self.frame
        old = self.frame
        if found is None:
            return old
        if old is not None:
            t, b, l, r = found
            cy, cx = (t + b) / 2, (l + r) / 2
            high, wide = max(b - t, 0.985 * (old[1] - old[0])), max(r - l, 0.985 * (old[3] - old[2]))
            top, left = min(t, old[0] + 0.3 * (t - old[0])), min(l, old[2] + 0.3 * (l - old[2]))
            low, right = max(b, old[1] + 0.3 * (b - old[1])), max(r, old[3] + 0.3 * (r - old[3]))
            t, b, l, r = min(top, cy - high / 2), max(low, cy + high / 2), min(left, cx - wide / 2), max(right, cx + wide / 2)
            found = max(0, int(t)), min(shape[0], int(b)), max(0, int(l)), min(shape[1], int(r))
        self.frame = found
        return found


def along(film, rough, watch, hair=True, sight=None):
    """(second, exact mask) for every picture of (second, picture), which begins with the one the rough mask belongs to."""
    times = []

    def seen():
        for t, rgb in film:
            times.append(t)
            yield rgb

    for n, mask in enumerate(follow.shape(seen(), rough, None, watch and watch.again, hair=hair, sight=sight)):
        if watch:
            watch.seen(mask)
        yield times[n], mask


class Sheet:
    """Writes the masks of a thing, with the place of each, and collects what is worth knowing about them."""

    def __init__(self, writer, what):
        self.writer, self.what, self.area, self.rounds, self.place = writer, what, {}, [], None

    def add(self, t, mask):
        h, w = mask.shape
        if self.what == "circle" and mask.any():
            better = rounded(mask)
            self.rounds.append(better[1]["off"] if better else None)
            mask = better[0] if better else mask
        self.area[t] = float(mask.sum()) / (h * w)
        place, spots = cutting.box(mask > 0.5), []
        if place:
            top, b, l, r = place
            now = np.array([(l + r) / 2, (top + b) / 2, max(b - top, r - l), 0.0])
            self.place = now if self.place is None else self.place + (now - self.place) * np.array([0.6, 0.6, 0.15, 1])
            spots = [tuple(self.place)]
        self.writer.add(t, dict(thing=mask), spots)

    def empty(self, t):
        self.area.setdefault(t, 0.0)
        self.writer.add(t, {})

    def facts(self):
        area = np.array([self.area[t] for t in sorted(self.area)])
        there = area > 0
        both = there[1:] & there[:-1]
        jumps = np.abs(np.diff(np.log(np.maximum(area, 1e-5))))[both]
        out = dict(pictures=len(area), seen=round(float(there.mean()), 3), share=round(float(np.median(area[there])), 4) if there.any() else 0.0)
        out["steady"] = round(float(1 - min(1, np.percentile(jumps, 95) * 4)), 2) if len(jumps) else 1.0
        if self.what == "circle":
            good = [r for r in self.rounds if r is not None]
            out.update(round=round(len(good) / max(1, len(self.rounds)), 2), off_px=round(float(np.median(good)), 3) if good else None)
        return out


def thing_film(root, path, film, what, spot, at, quality, told):
    """A person, a circle or any other thing, followed from where it is seen first, or from where somebody pointed at it."""
    model = asked(root, quality == "ultra") if what in LIVING else None
    finder, every, hair = Finder(root, what, model), QUALITY[quality]["again"], what != "circle"
    frames, state = film.on(), dict(done=0)
    sheet, problem, pointed, lost, sight, flash = None, None, False, None, follow.Sight(), []

    def shot():
        """The pictures up to the next hard cut."""
        nonlocal sheet
        last = None
        while True:
            item = state.pop("held", None) or next(frames, None)
            if item is None:
                state["over"] = True
                return
            now = follow.tiny(item[1])
            if last is not None and follow.newshot(last, now):
                state.update(held=item, cut=item[0])
                return
            last = state["tiny"] = now
            if sheet is None:
                h, w = item[1].shape[:2]
                sheet = Sheet(cuts.Writer(path, w, h, ["thing"], what=what, quality=quality), what)
            yield item

    def step(t, mask):
        sheet.add(t, mask)
        state["done"] += 1
        told(state["done"])

    try:
        while not state.get("over"):
            pics, before, start = shot(), [], None
            for i, (t, rgb) in enumerate(pics):
                if spot and pointed:  # Somebody pointed at one thing in another shot
                    if lost is not None and i == 0 and follow.alike(lost[0], state["tiny"]) > 0.75:
                        again = sight.find(rgb)  # It was only a flash. The thing has moved on since then
                        start = t, rgb, again[0] if again and again[1] > 0.6 else lost[1], None
                        for u in flash:
                            sheet.add(u, np.float32(lost[1]))
                        break
                elif (t >= at - 1e-3) if spot else (i % 5 == 0):
                    try:
                        rough, near = finder.look(rgb, spot)
                        start = t, rgb, rough, near
                        break
                    except ValueError as exc:
                        problem = problem or exc
                        if spot:
                            raise
                before.append(t)
                told(state["done"] + len(before))
            if start is None:
                flash = before if len(before) < 4 else []
                for t in before:
                    sheet.empty(t)
                state["done"] += len(before)
                continue
            t0, rgb, rough, near = start
            if before and not pointed:  # Back to where it can be seen first
                watch = Watch(finder, every, near) if model else None
                left = set(before)
                for t, mask in along(itertools.chain([(t0, rgb)], film.back(t0, before[0])), rough, watch, hair):
                    if t in left:
                        if mask.sum() < 30:
                            break
                        left.discard(t)
                        step(t, mask)
                before = sorted(left)
                sheet.place = None
            for t in before:
                sheet.empty(t)
            state["done"] += len(before)
            pointed = pointed or bool(spot)
            watch = Watch(finder, every, near) if model else None
            for t, mask in along(itertools.chain([(t0, rgb)], pics), rough, watch, hair, sight):
                step(t, mask)
                if mask.any():
                    lost = state["tiny"], mask > 0.5
        if sheet is None:
            raise ValueError("No picture could be read")
        if not any(sheet.area.values()):
            raise problem or ValueError("Nothing was found that could be cut out")
        facts = dict(sheet.facts(), device=model.where if model else "CPU", model=model.path.name if model else None)
        if spot and state.get("cut"):
            facts["cut"] = round(state["cut"], 3)
        sheet.writer.close(**facts)
    except BaseException:
        if sheet:
            sheet.writer.drop()
        raise
    return path, dict(sheet.writer.facts, **facts)


def unbroken(film):
    """The pictures up to the next hard cut."""
    last = None
    for t, rgb in film:
        now = follow.tiny(rgb)
        if last is not None and follow.newshot(last, now):
            return
        last = now
        yield t, rgb


def mended(root, base, path, film, what, mark, quality, told):
    """One correction by hand. It goes into the picture where it was seen, and from there in both directions, until the
    new outline is the same as the old one. All other pictures stay exactly as they were."""
    x, y, r, yes, when = mark
    old = cuts.Cut(base)
    writer = cuts.Writer(path, old.width, old.height, ["thing"], what=what, quality=quality)
    sheet = Sheet(writer, what)
    try:
        i, _ = old.at(when)
        t0 = old.times[i]
        rgb = next(im for _, im in film.on(t0))
        rough = corrected(rgb, old.whole(i, "thing") > 0.5, x, y, r, yes)
        model = asked(root, quality == "ultra") if what in LIVING else None
        finder, done = Finder(root, what, model), 0
        for pics in (film.on(t0), itertools.chain([(t0, rgb)], film.back(t0))):
            same, sheet.place = 0, None
            watch = Watch(finder, QUALITY[quality]["again"]) if model else None
            for n, (t, mask) in enumerate(along(unbroken(pics), rough, watch, what != "circle")):
                k = int(np.argmin(np.abs(np.array(old.times) - t)))
                if n:
                    was = old.whole(k, "thing")
                    both = np.maximum(mask, was).sum()
                    same = same + 1 if both < 30 or np.minimum(mask, was).sum() / both > 0.985 else 0
                    if same == 2:
                        break
                if n or old.times[k] not in sheet.area:
                    sheet.add(old.times[k], mask)
                done += 1
                told(done)
        for k, t in enumerate(old.times):
            if t not in sheet.area:
                writer.copy(old, k)
                sheet.area[t] = float(sum(int(p.sum()) for p, _, _ in old.pieces(k, "thing"))) / 255 / (old.width * old.height)
        facts = {f: v for f, v in old.facts.items() if f in ("round", "off_px", "device", "model", "cut")}
        facts.update({f: v for f, v in sheet.facts().items() if f not in ("round", "off_px")})
        writer.close(**facts)
    except BaseException:
        writer.drop()
        raise
    finally:
        old.close()
    return path, dict(writer.facts, **facts)


def corrected(rgb, rough, x, y, r, yes):
    """A mask after somebody has said that a place belongs to it, or does not. The whole part around that place that
    looks the same changes sides, not only the spot itself."""
    h, w = rough.shape
    cx, cy, r = x * w, y * h, max(3.0, r * w)
    spot = np.zeros((h, w), np.uint8)
    cv.circle(spot, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
    spot = spot > 0
    t, b, l, z = (int(np.clip(v, 0, m)) for v, m in ((cy - 7 * r, h), (cy + 7 * r, h), (cx - 7 * r, w), (cx + 7 * r, w)))
    part, here, mine = np.ascontiguousarray(rgb[t:b, l:z]), spot[t:b, l:z], rough[t:b, l:z]
    marks = np.where(mine, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    marks[cutting.inside(mine, max(2, int(r))) & ~cutting.around(here, int(r))] = cv.GC_FGD
    marks[~cutting.around(mine, max(2, int(r))) & ~cutting.around(here, int(2 * r))] = cv.GC_BGD
    marks[here] = cv.GC_FGD if yes else cv.GC_BGD
    out = rough.copy()
    try:
        cv.setRNGSeed(7)
        cv.grabCut(part, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv.GC_INIT_WITH_MASK)
        now = (marks == cv.GC_FGD) | (marks == cv.GC_PR_FGD)
        change = (now & ~mine) if yes else (mine & ~now)
    except cv.error:  # Only one side is in sight
        change = np.zeros_like(mine)
    _, label = cv.connectedComponents(np.uint8(change | here), connectivity=4)
    change = np.isin(label, np.unique(label[here])) & (label > 0)
    out[t:b, l:z] = (mine | change) if yes else (mine & ~change)
    return cutting.clean(out)
