"""Animated values: keys, continuous splines, springs, noise and expressions."""

import math
from functools import lru_cache
import json
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from .expr import evaluate as expression, noise
from .model import ease


@lru_cache(4096)
def curve(state, kind):
    """A velocity-continuous interpolant. smooth is C2, glide never overshoots."""
    rows = json.loads(state)
    x = np.array([r[0] for r in rows], float)
    y = np.array([r[1] for r in rows], float)
    if kind == "smooth":
        return CubicSpline(x, y, bc_type="clamped")
    return PchipInterpolator(x, y)


def spring(s, t):
    """Exact damped oscillator from rest at 'from' toward 'to'."""
    a, b = s.get("from", 0), s.get("to", 1)
    q = t - s.get("start", 0)
    if q <= 0:
        return a
    m = max(1e-6, s.get("mass", 1))
    k, c = max(1e-6, s.get("stiffness", 120)), max(0, s.get("damping", 14))
    v0 = s.get("velocity", 0)
    w0, z = math.sqrt(k / m), c / (2 * math.sqrt(k * m))
    x0 = a - b
    # A spring never quite stops. Once nobody can see it move, it counts as still.
    slowest = z * w0 if z < 1 else w0 / (z + math.sqrt(z * z - 1))
    if math.exp(-slowest * q) * (1 + w0 * q) * (abs(x0) + abs(v0) / w0) < 1e-4 * max(1e-9, abs(x0)):
        return b
    if z < 1 - 1e-6:
        wd = w0 * math.sqrt(1 - z * z)
        x = math.exp(-z * w0 * q) * (
            x0 * math.cos(wd * q) + (v0 + z * w0 * x0) / wd * math.sin(wd * q)
        )
    elif z <= 1 + 1e-6:
        x = math.exp(-w0 * q) * (x0 + (v0 + w0 * x0) * q)
    else:
        r = w0 * math.sqrt(z * z - 1)
        p, n = -z * w0 + r, -z * w0 - r
        A = (v0 - n * x0) / (p - n)
        x = A * math.exp(p * q) + (x0 - A) * math.exp(n * q)
    return b + x


def keyed(spec, t):
    rows = spec["keys"]
    first, last = rows[0][0], rows[-1][0]
    if spec.get("loop") and last > first and t > first:
        t = first + (t - first) % (last - first)
    if t <= first:
        return rows[0][1]
    if t >= last:
        return rows[-1][1]
    kind = spec.get("interp", "ease")
    if kind in ("smooth", "glide"):
        v = curve(json.dumps([r[:2] for r in rows]), kind)(t)
        return v.tolist() if v.ndim else float(v)
    for (s, a, *_), (e, b, *rest) in zip(rows, rows[1:]):
        if t <= e:
            u = ease((t - s) / (e - s), rest[0] if rest else "ease-in-out")
            if isinstance(a, list):
                return [p + (q - p) * u for p, q in zip(a, b)]
            return a + (b - a) * u


def value(v, t, names):
    """Resolve a number, list or animation object at time t."""
    if isinstance(v, bool) or v is None or isinstance(v, (int, float, str)):
        return v
    if isinstance(v, list):
        return [value(x, t, names) for x in v]
    if "keys" in v:
        out = keyed(v, t)
    elif "expr" in v:
        out = expression(v["expr"], t=t, **names)
    elif "spring" in v:
        out = spring(v["spring"], t)
    elif "noise" in v:
        n = v["noise"]
        out = n.get("base", 0) + n.get("amount", 1) * noise(
            t * n.get("freq", 1), n.get("seed", 0)
        )
    else:
        raise ValueError("Use a number, keys, expr, spring or noise")
    if "add" in v:
        extra = value(v["add"], t, names)
        out = (
            [a + b for a, b in zip(out, extra)]
            if isinstance(out, list)
            else out + extra
        )
    return out


KINDS = ("keys", "expr", "spring", "noise")


def check(v, names, where):
    """Validate an animated value without drawing."""
    if isinstance(v, list):
        for x in v:
            check(x, names, where)
    elif isinstance(v, dict):
        if not any(k in v for k in KINDS):
            raise ValueError(f"{where}: use keys, expr, spring or noise")
        if "keys" in v:
            rows = v["keys"]
            if not rows or any(len(r) < 2 for r in rows):
                raise ValueError(f"{where}: keys are [time, value, easing]")
            if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
                raise ValueError(f"{where}: key times must increase")
            if v.get("interp", "ease") not in ("ease", "smooth", "glide"):
                raise ValueError(f"{where}: interp is ease, smooth or glide")
            for r in rows:
                if len(r) > 2:
                    ease(0.5, r[2])
        try:
            value(v, 0.37, names)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
