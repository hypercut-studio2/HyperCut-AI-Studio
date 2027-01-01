"""Shakes for anime and music edits: hard, soft, zoom, twitch and an impact on every hit.

Every jump is drawn with the blur of its own movement, so a shake reads as a strong camera and
not as a broken file. Edges mirror and the picture is a little larger, so no gaps appear. All of
it is drawn here by code, nothing is taken from another product."""

import math
import cv2 as cv
import numpy as np
from .fx import affine, dice, effect, mix, small, split
from .fxink import streak
from .fxmore import flashing, last, strike


def _zoomblur(a, k, n=6):
    """Light rushing to the middle: the picture averaged over a short zoom of k."""
    if k < 0.004:
        return a
    s = small(a, 2)
    acc = s.astype(np.float32)
    for i in range(1, n):
        acc += affine(s, 1 + k * i / (n - 1))
    s = (acc / n).astype(np.uint8)
    return cv.resize(s, (a.shape[1], a.shape[0]), interpolation=cv.INTER_LINEAR)


def _jump(q, rate, seed=0):
    """Where a shaken camera is, and where it was a picture earlier. Values -1..1."""
    i = int(q.t * rate + 1e-6)
    now = (dice(q.seed + seed + i, 1, 3)[0] - 0.5) * 2
    before = (dice(q.seed + seed + i - 1, 1, 3)[0] - 0.5) * 2
    return now, before


def _moved(a, q, dx, dy, turn, grow, blur_dx, blur_dy):
    out = affine(a, grow, turn, dx, dy)
    long = math.hypot(blur_dx, blur_dy)
    return streak(out, long, math.degrees(math.atan2(-blur_dy, blur_dx))) if long > 2 else out


@effect("hard-shake", "motion", "A hard, fast camera shake with the blur of every jump. The favourite of anime edits. SPEED: jumps", moves=True)
def hard_shake(a, q):
    (x, y, turn), (px, py, _) = _jump(q, 22 * q.speed)
    size = 0.034 * q.amount * q.h
    return _moved(a, q, size * x, size * y, 1.8 * q.amount * turn, 1 + 0.085 * q.amount, 0.9 * size * (x - px), 0.9 * size * (y - py))


@effect("soft-shake", "motion", "A calm hand-held float that never jumps. SPEED: how restless", moves=True)
def soft_shake(a, q):
    t = q.t * q.speed
    s = q.seed % 97
    x = math.sin(t * 1.7 + s) * 0.6 + math.sin(t * 3.1 + 2 * s) * 0.4
    y = math.sin(t * 1.3 + 3 * s) * 0.6 + math.sin(t * 2.7 + s) * 0.4
    turn = math.sin(t * 0.9 + s) * 0.5
    size = 0.012 * q.amount * q.h
    return affine(a, 1 + 0.03 * q.amount, 0.6 * q.amount * turn, size * x, size * y)


@effect("zoom-shake", "motion", "The picture throbs closer and back while it shakes, with zoom blur. SPEED: throbs", moves=True)
def zoom_shake(a, q):
    w = 2 * math.pi * 7 * q.speed
    pulse = 0.5 - 0.5 * math.cos(q.t * w)
    speed = abs(math.sin(q.t * w))
    (x, y, turn), _ = _jump(q, 18 * q.speed, 5)
    size = 0.014 * q.amount * q.h
    out = affine(a, 1 + 0.05 * q.amount + 0.09 * q.amount * pulse, 0.8 * q.amount * turn, size * x, size * y)
    return _zoomblur(out, 0.05 * q.amount * speed)


@effect("twitch", "motion", "Still, then now and then a twitch of two pictures: a jump, a split of colours and a pop. SPEED: how often", moves=True)
def twitch(a, q):
    every = 0.32 / q.speed
    n = int(q.t / every)
    since = q.t - n * every
    d = dice(q.seed + 7919 * n, 1, 4)[0]
    if d[3] < 0.35 or since > 2.2 / 30:  # Some beats stay quiet, and a twitch lasts two pictures at 30 a second
        return a
    k = q.amount
    out = affine(a, 1 + 0.07 * k * d[2], (d[0] - 0.5) * 3 * k, (d[0] - 0.5) * 0.06 * k * q.w, (d[1] - 0.5) * 0.04 * k * q.h)
    out = streak(out, 0.03 * k * q.w, 0)
    return split(out, 0.012 * k * q.w * (1 if d[1] > 0.5 else -1))


@effect("impact", "beat", "On every hit: a jump closer, a hard shake that calms, zoom blur and a short white light, at most three a second", moves=True)
def impact(a, q):
    since, n = last(q)
    k = q.amount * strike(q, 0.42)
    if k < 0.01:
        return a
    i = int(since * 30)
    x, y, turn = (dice(q.seed + 131 * n + i, 1, 3)[0] - 0.5) * 2
    px, py, _ = (dice(q.seed + 131 * n + i - 1, 1, 3)[0] - 0.5) * 2
    size = 0.05 * k * q.h
    out = _moved(a, q, size * x, size * y, 2.4 * k * turn, 1 + 0.2 * k, 0.8 * size * (x - px), 0.8 * size * (y - py))
    out = _zoomblur(out, 0.1 * k)
    light = 0.55 * q.amount * flashing(q, 0.09)
    return mix(out, np.full_like(out, 255), light) if light > 0.01 else out
