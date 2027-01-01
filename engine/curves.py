"""Keyframe curves as data: split, smooth and measure them without rendering.

Rows are [time, value, easing] on the clip's own clock. The easing belongs to the
arriving key, so it shapes the segment that ends there.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from .model import CURVES, evaluate

THIRD = 1 / 3
# Exact cubic forms of the polynomial easings.
CUBIC = {
    "linear": (THIRD, THIRD, 2 * THIRD, 2 * THIRD),
    "ease-in": (THIRD, 0, 2 * THIRD, THIRD),
    "ease-out": (THIRD, 2 * THIRD, 2 * THIRD, 1),
    "ease-in-out": (THIRD, 0, 2 * THIRD, 1),
}


def controls(name):
    """Bezier controls of an easing, or None when it has no single-bezier form."""
    name = CURVES.get(name, name)
    if name.startswith("bezier("):
        return tuple(map(float, name[7:-1].split(",")))
    return CUBIC.get(name)


def bezier(*v):
    x1, y1, x2, y2 = v
    v = max(0, x1), y1, min(1, x2), y2
    return "bezier(" + ",".join(f"{n:.7g}" for n in v) + ")"


def rows_of(c, prop):
    if prop == "time":
        return [[u * c["span"], v, e] for u, v, e in c.get("remap", [])]
    return [list(r) for r in c.get("keys", {}).get(prop, [])]


def store(c, prop, rows):
    rows = sorted(rows, key=lambda r: r[0])
    if prop == "time":
        c["remap"] = [[t / c["span"], v, e] for t, v, e in rows]
    else:
        c.setdefault("keys", {})[prop] = rows


def insert(rows, t):
    """Add a key on the curve without changing its shape."""
    if any(abs(r[0] - t) < 1e-4 for r in rows):
        raise ValueError("A key already exists at that time")
    i = sum(r[0] < t for r in rows)
    if i in (0, len(rows)):
        return sorted([*rows, [t, evaluate(rows, t), "linear"]], key=lambda r: r[0])
    (s, a, _), (e, b, name) = rows[i - 1 : i + 1]
    left = right = name
    value = evaluate(rows, t)
    if a != b and name != "hold":
        c = controls(name)
        if c is None:
            raise ValueError(f"'{name}' cannot be split. Give the key a bezier easing")
        x1, y1, x2, y2 = c
        x, lo, hi = (t - s) / (e - s), 0.0, 1.0
        for _ in range(50):
            q = (lo + hi) / 2
            if 3 * q * (1 - q) ** 2 * x1 + 3 * q * q * (1 - q) * x2 + q**3 < x:
                lo = q
            else:
                hi = q
        P = np.array([[0, 0], [x1, y1], [x2, y2], [1, 1]], float)
        A = P[:-1] + (P[1:] - P[:-1]) * q
        B = A[:-1] + (A[1:] - A[:-1]) * q
        m = B[0] + (B[1] - B[0]) * q
        if min(abs(m[1]), abs(1 - m[1])) < 1e-6:
            raise ValueError("The curve crosses a key value here. Move by one frame")
        left = bezier(*(A[0] / m), *(B[0] / m))
        right = bezier(*((B[1] - m) / (1 - m)), *((A[2] - m) / (1 - m)))
    return [*rows[:i], [t, value, left], [e, b, right], *rows[i + 1 :]]


def smooth(rows, ends="rest"):
    """Continuous speed through every key, never passing beyond the key values."""
    if len(rows) < 2:
        raise ValueError("Smoothing needs at least two keys")
    if any(isinstance(r[1], (list, tuple)) for r in rows):
        raise ValueError("Smoothing needs a single number per key")
    x, y = (np.array([r[i] for r in rows], float) for i in (0, 1))
    m = PchipInterpolator(x, y).derivative()(x)
    if ends == "rest":
        m[0] = m[-1] = 0
    else:  # In motion at both ends. The formula gives 0 there when the next stretch is much faster
        for i, k in ((0, 1), (-1, -2)):
            m[i] = m[i] or 0.6 * (y[k] - y[i]) / (x[k] - x[i])
    out = [[*rows[0][:2], "linear"]]
    for i in range(1, len(rows)):
        dv, h = y[i] - y[i - 1], x[i] - x[i - 1]
        name = "linear"
        if dv:
            name = bezier(
                THIRD, m[i - 1] * h / dv / 3, 2 * THIRD, 1 - m[i] * h / dv / 3
            )
        out.append([*rows[i][:2], name])
    return out


def measure(c, prop, samples=25):
    """What a viewer would feel, as numbers. Times are relative to the visible start."""
    rows = rows_of(c, prop)
    if not rows:
        raise ValueError(f"'{prop}' has no keyframes")
    off, keys = c.get("offset", 0), []
    for t, v, e in rows:
        row = dict(time=round(t - off, 6), value=v, easing=e)
        if controls(e):
            row["bezier"] = [round(n, 6) for n in controls(e)]
        keys.append(row)
    out = dict(property=prop, clip_seconds=round(c["dur"], 6), keys=keys)
    if isinstance(rows[0][1], (list, tuple)):
        return out
    n = max(2, min(500, samples))
    out["samples"] = [
        [round(q, 4), float(f"{evaluate(rows, q + off):.6g}")]
        for q in np.linspace(0, c["dur"], n).tolist()
    ]
    if len(rows) < 2:
        return out
    fine = np.linspace(rows[0][0], rows[-1][0], 2001)
    v = np.array([evaluate(rows, q) for q in fine])
    speed = np.abs(np.diff(v)) / np.diff(fine)
    peak, notes = float(speed.max()), []
    out["peak_speed"] = dict(
        units_per_second=round(peak, 5),
        time=round(float(fine[speed.argmax()]) - off, 4),
    )
    low, high = min(r[1] for r in rows), max(r[1] for r in rows)
    eps = 1e-6 * max(1, high - low)
    if v.max() > high + eps or v.min() < low - eps:
        out["overshoot"] = dict(
            below=round(max(0, low - float(v.min())), 5),
            above=round(max(0, float(v.max()) - high), 5),
        )
    for before, key, after in zip(rows, rows[1:], rows[2:]):
        if "hold" in (key[2], after[2]):
            continue
        d = 0.002 * min(key[0] - before[0], after[0] - key[0])
        into = (key[1] - evaluate(rows, key[0] - d)) / d
        outof = (evaluate(rows, key[0] + d) - key[1]) / d
        if abs(outof - into) > 0.25 * peak:
            notes.append(
                dict(
                    code="speed_jump",
                    time=round(key[0] - off, 4),
                    before=round(into, 4),
                    after=round(outof, 4),
                    message="Speed changes abruptly here. KEYFRAME smooth removes it",
                )
            )
    out["notes"] = notes
    return out
