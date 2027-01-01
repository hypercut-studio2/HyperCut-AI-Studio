"""Exact-area coverage of polygons and strokes, using FreeType's outline rasterizer.

Supersampled OpenCV fills include their boundary pixels, which makes small
shapes visibly too large. FreeType computes the covered area of every pixel.
"""

import ctypes, math, threading
import numpy as np
from freetype.raw import FT_Bitmap, FT_Library, FT_Outline, FT_Outline_Get_Bitmap
from freetype.raw import FT_Init_FreeType

FIELDS = dict(FT_Outline._fields_)
LONG, SHORT = np.dtype(ctypes.c_long), np.dtype(FIELDS["contours"]._type_)
REACH = 16000  # FreeType coordinates are 26.6 fixed point
_local = threading.local()


def library():
    """One FreeType library per thread, as its documentation recommends."""
    if not hasattr(_local, "handle"):
        handle = FT_Library()
        if FT_Init_FreeType(ctypes.byref(handle)):
            raise RuntimeError("FreeType did not start")
        _local.handle = handle
    return _local.handle


OVERFLOW = 98


MOST = 32000  # FreeType counts points and contours in 16 bits


def coverage(contours, w, h, evenodd=True):
    """8-bit area coverage of closed contours in y-down pixel coordinates."""
    out = np.zeros((h, w), np.uint8)
    contours = [c for c in contours if len(c) > 2]
    if not contours:
        return out
    if sum(map(len, contours)) > MOST:
        if evenodd or max(map(len, contours)) > MOST:
            raise ValueError("Shape has too many points")
        group, size = [], 0  # A stroke is the union of its pieces, so they can be drawn in turns
        for c in [*contours, None]:
            if c is None or size + len(c) > MOST:
                out = np.maximum(out, coverage(group, w, h, False))
                group, size = [], 0
            if c is not None:
                group.append(c)
                size += len(c)
        return out
    pts = np.clip(np.vstack(contours), -REACH, REACH)
    v = np.empty((len(pts), 2), LONG)
    v[:, 0] = np.round(pts[:, 0] * 64)
    v[:, 1] = np.round((h - pts[:, 1]) * 64)
    tags = np.ones(len(pts), np.uint8)
    ends = (np.cumsum([len(c) for c in contours]) - 1).astype(SHORT)
    outline = FT_Outline(
        n_contours=len(contours), n_points=len(pts), flags=2 if evenodd else 0
    )
    for name, data in (("points", v), ("tags", tags), ("contours", ends)):
        setattr(outline, name, ctypes.cast(data.ctypes.data, FIELDS[name]))

    def draw(x0, x1):
        bitmap = FT_Bitmap(rows=h, width=x1 - x0, pitch=w, num_grays=256, pixel_mode=2)
        bitmap.buffer = ctypes.cast(
            out.ctypes.data + x0, dict(FT_Bitmap._fields_)["buffer"]
        )
        v[:, 0] -= x0 * 64
        error = FT_Outline_Get_Bitmap(
            library(), ctypes.byref(outline), ctypes.byref(bitmap)
        )
        v[:, 0] += x0 * 64
        if error == OVERFLOW and x1 - x0 > 16:
            # One long, nearly level edge can fill FreeType's fixed cell pool.
            # Narrower strips need fewer cells and give the same coverage.
            out[:, x0:x1] = 0
            middle = (x0 + x1) // 2
            draw(x0, middle)
            draw(middle, x1)
        elif error:
            raise ValueError(f"Outline could not be drawn (FreeType {error})")

    draw(0, w)
    return out


def disc(p, r):
    n = max(8, min(64, int(4 * math.sqrt(r) + 6)))
    a = np.arange(n) * 2 * math.pi / n
    return np.column_stack([p[0] + r * np.cos(a), p[1] + r * np.sin(a)])


def stroke(line, width, closed=False):
    """Outline a polyline with round caps and joins. Fill the result nonzero."""
    p = np.asarray(line, float)
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-3]
    p, r = p[keep], width / 2
    if len(p) < 2:
        return [disc(p[0], r)]
    d = np.diff(p, axis=0)
    d /= np.hypot(*d.T)[:, None]
    turn = np.einsum("ij,ij->i", d[:-1], d[1:])
    corners = np.flatnonzero(turn < 0.94) + 1  # sharper than 20 degrees
    out = [disc(p[i], r) for i in corners]
    if closed or np.hypot(*(p[0] - p[-1])) < 1e-3:
        out.append(disc(p[0], r))
    else:
        out += [disc(p[0], r), disc(p[-1], r)]
    marks = [0, *corners, len(p) - 1]
    for a, b in zip(marks, marks[1:]):
        q, e = p[a : b + 1], d[a:b]
        n = np.vstack([e[:1], e[:-1] + e[1:], e[-1:]])
        n /= np.hypot(*n.T)[:, None]
        # Widen gentle bends so the ribbon keeps its width between vertices.
        mid = np.r_[1.0, np.einsum("ij,ij->i", n[1:-1], e[1:]), 1.0][:, None]
        side = np.column_stack([-n[:, 1], n[:, 0]]) * r / mid
        out.append(np.vstack([q + side, (q - side)[::-1]]))
    for i, c in enumerate(out):  # One direction, so overlaps join
        x, y = c.T
        if np.dot(x, np.roll(y, -1)) < np.dot(y, np.roll(x, -1)):
            out[i] = c[::-1]
    return out
