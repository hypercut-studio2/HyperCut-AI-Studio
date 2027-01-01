"""Files that hold an exact cut-out for every picture of a film: which part of each pixel belongs to it.

A cut belongs to a file of footage, not to a clip. So it stays right when a clip is trimmed, split, moved,
slowed down or reversed. One file can hold several layers that were found together, such as the white, the
iris and the pupil of both eyes. Each layer of each picture is a small PNG with the place where it lies."""

import json, threading, uuid, zipfile
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import cv2 as cv
import numpy as np

from .model import ROUNDING
from .store import replace

FOLDER = "mattes"
KEPT = 24  # Unpacked masks that a reader remembers


class Writer:
    """Collects masks picture by picture. The file only appears when everything is in it."""

    def __init__(self, path, width, height, layers, **facts):
        self.path, self.facts = Path(path), dict(facts, version=1, width=width, height=height, layers=list(layers))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.part = self.path.with_name(f"{self.path.stem}-{uuid.uuid4().hex[:8]}.part")
        self.zip = zipfile.ZipFile(self.part, "w", zipfile.ZIP_STORED)
        self.rows, self.count = {}, 0

    def add(self, time, masks, places=()):
        """masks: {layer: 0..1 or 8-bit mask of the whole picture, or (mask, top, left) of a piece}, or a list of these.
        places: [(x, y, size, turn)] of what is cut out, for effects that move along."""
        row = {"": [[round(float(v), 3) for v in p] for p in places]} if places else {}
        self.count += 1
        for name, given in masks.items():
            found = []
            for n, mask in enumerate(given if isinstance(given, list) else [given]):
                piece, top, left = mask if isinstance(mask, tuple) else (mask, 0, 0)
                if piece is None:
                    continue
                piece = piece if piece.dtype == np.uint8 else np.uint8(np.clip(piece * 255 + 0.5, 0, 255))
                x, y, w, h = cv.boundingRect(np.uint8(piece > 1))
                if w:
                    entry = f"{self.count}-{self.facts['layers'].index(name)}-{n}.png"
                    self.zip.writestr(entry, cv.imencode(".png", piece[y : y + h, x : x + w], [cv.IMWRITE_PNG_COMPRESSION, 4])[1].tobytes())
                    found.append([entry, top + y, left + x, h, w])
            if found:
                row[name] = found
        self.rows[round(float(time), 6)] = row

    def copy(self, cut, i):
        """One picture of another file, just as it is."""
        self.count += 1
        row = {}
        for name, found in cut.rows[i].items():
            if not name:
                row[name] = found
                continue
            row[name] = []
            for n, (entry, *place) in enumerate(found):
                new = f"{self.count}-{self.facts['layers'].index(name)}-{n}.png"
                self.zip.writestr(new, cut.zip.read(entry))
                row[name].append([new, *place])
        self.rows[cut.times[i]] = row

    def close(self, **facts):
        times = sorted(self.rows)
        self.zip.writestr("index.json", json.dumps(dict(self.facts, **facts, times=times, rows=[self.rows[t] for t in times])))
        self.zip.close()
        replace(self.part, self.path)

    def drop(self):
        self.zip.close()
        self.part.unlink(missing_ok=True)


class Cut:
    """Reads one file. Several threads may ask at the same time."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.facts = json.loads(self.zip.read("index.json"))
        self.times, self.rows = self.facts["times"], self.facts["rows"]
        self.width, self.height, self.layers = self.facts["width"], self.facts["height"], self.facts["layers"]
        self.kept, self.guard = OrderedDict(), threading.Lock()

    def close(self):
        self.zip.close()

    def at(self, time):
        """The number of the picture that is shown at a time of the file, and whether that picture was looked at."""
        if not self.times:
            return None, False
        if len(self.times) == 1:
            return 0, True
        i = max(0, bisect_right(self.times, time + ROUNDING) - 1)
        step = (self.times[-1] - self.times[0]) / max(1, len(self.times) - 1)
        return i, self.times[0] - 1.6 * step <= time <= self.times[-1] + 1.6 * step

    def places(self, i):
        return self.rows[i].get("", [])

    def pieces(self, i, layer):
        """[(mask, top, left)] of one layer in one picture."""
        return [(self.unpacked(entry), top, left) for entry, top, left, _, _ in self.rows[i].get(layer, ())]

    def unpacked(self, entry):
        with self.guard:
            found = self.kept.get(entry)
            if found is None:
                found = cv.imdecode(np.frombuffer(self.zip.read(entry), np.uint8), cv.IMREAD_GRAYSCALE)
                self.kept[entry] = found
                while len(self.kept) > KEPT:
                    self.kept.popitem(last=False)
        return found

    def whole(self, i, layer):
        """One layer of one picture as a mask of the whole picture, 0..1."""
        out = np.zeros((self.height, self.width), np.uint8)
        for piece, top, left in self.pieces(i, layer):
            view = out[top : top + piece.shape[0], left : left + piece.shape[1]]
            np.maximum(view, piece, out=view)
        return out.astype(np.float32) / 255

    def draw(self, i, layers, m, w, h, grow=0.0, soft=0.0):
        """The mask of some layers on a canvas of w x h. m leads from pixels of the footage to the canvas."""
        out = np.zeros((h, w), np.uint8)
        scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
        for piece, top, left in [p for layer in layers for p in self.pieces(i, layer)]:
            # One empty pixel around it, so that the edge is not cut off when it is moved by a part of a pixel
            piece = cv.copyMakeBorder(piece, 2, 2, 2, 2, cv.BORDER_CONSTANT, value=0)
            H, W = piece.shape
            top, left = top - 2, left - 2
            if top + 2 <= 0 or left + 2 <= 0 or top + H - 2 >= self.height or left + W - 2 >= self.width:
                piece = self.beyond(piece, top, left)  # At the edge of the picture the thing goes on
            corners = m[:, :2] @ np.array([[left, left + W, left, left + W], [top, top, top + H, top + H]], float) + m[:, 2:]
            x0, y0 = np.maximum(0, np.floor(corners.min(1)).astype(int) - 1)
            x1, y1 = np.minimum([w, h], np.ceil(corners.max(1)).astype(int) + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            if scale < 0.6:  # warpAffine takes single pixels, so make a finer mask smooth before
                piece = cv.GaussianBlur(piece, (0, 0), 0.4 / scale)
            n = m.copy()
            n[:, 2] += n[:, :2] @ [left, top] - [x0, y0]
            part = cv.warpAffine(piece, n, (int(x1 - x0), int(y1 - y0)), flags=cv.INTER_LINEAR)
            out[y0:y1, x0:x1] = cv.max(out[y0:y1, x0:x1], part)
        return adjusted(out, grow, soft)

    def beyond(self, piece, top, left):
        H, W = piece.shape
        t, l = max(0, -top), max(0, -left)
        b, r = max(0, top + H - self.height), max(0, left + W - self.width)
        inner = piece[t : H - b, l : W - r]
        return cv.copyMakeBorder(inner, t, b, l, r, cv.BORDER_REPLICATE) if inner.size else piece


def adjusted(mask, grow=0.0, soft=0.0):
    """A little larger or smaller, down to parts of a pixel, and a little softer."""
    if grow:
        n = int(abs(grow))
        part = abs(grow) - n
        for r, share in ((n, 1.0), (1, part)):
            if r and share > 0.01:
                k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                moved = (cv.dilate if grow > 0 else cv.erode)(mask, k)
                mask = moved if share == 1 else cv.addWeighted(moved, share, mask, 1 - share, 0)
    return cv.GaussianBlur(mask, (0, 0), soft) if soft else mask


def nearby(rgb, sure, steps=(2.0, 7.0, 24.0)):
    """The colour of the closest sure pixels, everywhere. Floats 0..255."""
    out, left = rgb.astype(np.float32), None
    w, x = sure.astype(np.float32), rgb.astype(np.float32)
    x = x * w[:, :, None]
    for s in steps:
        k = max(1, int(s / 3))
        size = (max(2, w.shape[1] // k), max(2, w.shape[0] // k))
        a, b = (cv.resize(v, size, interpolation=cv.INTER_AREA) if k > 1 else v for v in (x, w))
        a, b = cv.GaussianBlur(a, (0, 0), s / k), cv.GaussianBlur(b, (0, 0), s / k)
        if k > 1:
            a, b = (cv.resize(v, (w.shape[1], w.shape[0]), interpolation=cv.INTER_LINEAR) for v in (a, b))
        good = b > 0.02
        colour = a / np.maximum(b, 1e-4)[:, :, None]
        if left is None:
            out, left = np.where(good[:, :, None], colour, out), ~good
        else:
            out, left = np.where((good & left)[:, :, None], colour, out), left & ~good
        if not left.any():
            break
    return np.float32(out)


def apart(rgb, mask, thing=True):
    """What the pixels on the edge would show if only one side were in them: the thing alone, or the rest alone.

    A pixel on the edge is a mixture. Without this, a thin line of the old background stays around a cut-out, or a
    line of the white around an iris."""
    a = mask.astype(np.float32) / 255
    if not thing:
        a = 1 - a
    edge = (a > 0.01) & (a < 0.995)
    if not edge.any():
        return rgb.astype(np.float32)
    own, other = nearby(rgb, a > 0.94), nearby(rgb, a < 0.06)
    x = rgb.astype(np.float32)
    k = np.maximum(a, 0.12)[:, :, None]
    solved = np.clip((x - (1 - a)[:, :, None] * other) / k, 0, 255)
    trust = np.clip((a - 0.1) / 0.5, 0, 1)[:, :, None]  # With little of it in a pixel, the neighbours know better
    return np.where(edge[:, :, None], own + (solved - own) * trust, np.where((a > 0.5)[:, :, None], x, own))


def closest(x, sure, at, levels=6):
    """The colours of the closest sure pixels, only for the pixels at, and whether there were any. x holds floats."""
    n = len(at[0])
    out, left = np.zeros((n, 3), np.float32), np.ones(n, bool)
    w = np.float32(sure)
    look = cv.merge([*cv.split(cv.multiply(x, cv.merge([w, w, w]))), w])
    y, x = (np.float32(v) for v in at)
    for i in range(levels):
        who = np.nonzero(left)[0]
        X, Y = (np.resize((v[who] + 0.5) / 2**i - 0.5, (-(-len(who) // 1024), 1024)) for v in (x, y))
        got = cv.remap(cv.GaussianBlur(look, (0, 0), 1.6), X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(-1, 4)[: len(who)]
        good = got[:, 3] > 0.03
        here = who[good]
        out[here], left[here] = got[good, :3] / got[good, 3:], False
        if not left.any() or min(look.shape[:2]) < 6:
            break
        look = cv.resize(look, (max(1, look.shape[1] // 2), max(1, look.shape[0] // 2)), interpolation=cv.INTER_AREA)
    return out, ~left


def unmixed(rgb, mask, thing=True):
    """A copy of an 8-bit picture in which the pixels on the edge show only one side, like apart(). All other pixels stay
    as they are. Only the edge is calculated, so this is quick."""
    a = mask if thing else cv.bitwise_not(mask)
    at = np.nonzero((a > 2) & (a < 253))
    if not len(at[0]):
        return rgb
    x, k = rgb.astype(np.float32), a[at].astype(np.float32)[:, None] / 255
    (own, found), (other, known) = closest(x, a > 239, at), closest(x, a < 16, at)
    c = x[at]
    solved = np.clip((c - (1 - k) * other) / np.maximum(k, 0.12), 0, 255)
    trust = np.clip((k - 0.1) / 0.5, 0, 1) * known[:, None]  # With little of it in a pixel, the neighbours know better
    out = rgb.copy()
    out[at] = np.uint8(np.where(found[:, None], own + (solved - own) * trust, c) + 0.5)
    return out
