"""Fifty-eight famous effects from CapCut, After Effects and anime edits.

All effects are authored in pure code using numpy, OpenCV and PIL already required by HyperCut.
Every effect is deterministic from q.t / q.seed / q.hits, handles RGB and RGBA (for moves=True),
handles tiny frames, mirrors edges so no black corners appear, and caps full-frame flashes at
three per second.
"""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import fx
from .fx import (
    affine,
    bend,
    dice,
    effect,
    fluid,
    grid,
    luma,
    mix,
    screen,
    shade,
    small,
    split,
    step,
    tint,
)
from .fxink import soft, streak, torn
from .fxmore import flashing, last, seldom, strike

# ---------------------------------------------------------------- helpers


def _rgb(a):
    return a[:, :, :3] if a.shape[2] == 4 else a


def _with_alpha(rgb, orig):
    if orig.shape[2] == 3:
        return rgb
    return np.dstack([rgb, orig[:, :, 3]])


def _mix_any(a, b, k):
    return b if k >= 1 else a if k <= 0 else cv.addWeighted(a, 1 - k, b, k, 0)


def _zoomblur(a, k, n=6):
    """Fast radial zoom blur scaled down to stay well under 3 s at 1080p."""
    if k < 0.004:
        return a
    s = small(a, 2) if min(a.shape[:2]) >= 120 else a
    acc = s.astype(np.float32)
    for i in range(1, n):
        acc += affine(s, 1.0 + k * i / (n - 1))
    out = np.uint8(np.clip(acc / n + 0.5, 0, 255))
    return cv.resize(out, (a.shape[1], a.shape[0]), interpolation=cv.INTER_LINEAR) if s is not a else out


def _radial_grid(w, h):
    x, y = grid(w, h)
    dx = (x - w * 0.5) / max(w * 0.5, 1.0)
    dy = (y - h * 0.5) / max(h * 0.5, 1.0)
    r = np.hypot(dx, dy)
    return x, y, dx, dy, r


@lru_cache(16)
def _vignette_mask(w, h, inner=0.45, outer=1.25):
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    r = np.hypot(x, y)
    t = np.clip((r - inner) / max(outer - inner, 1e-4), 0.0, 1.0)
    m = t * t * (3.0 - 2.0 * t)
    m.setflags(write=False)
    return m


def _blur_fast(a, sigma):
    """Gaussian blur shrunk for wide kernels so 1080p renders fast."""
    if sigma < 0.35:
        return a
    h, w = a.shape[:2]
    k = max(1, min(8, int(sigma // 3) or 1))
    if k > 1 and min(h, w) >= k * 12:
        s = cv.GaussianBlur(small(a, k), (0, 0), max(0.4, sigma / k))
        return cv.resize(s, (w, h), interpolation=cv.INTER_LINEAR)
    return cv.GaussianBlur(a, (0, 0), sigma)


def _gray(a):
    return cv.cvtColor(_rgb(a), cv.COLOR_RGB2GRAY)


def _edges(a, blur_sig=1.1, low=18, gain=2.2):
    """Soft Sobel edge magnitude at half size for speed."""
    rgb = _rgb(a)
    s = small(rgb, 2) if min(rgb.shape[:2]) >= 120 else rgb
    g = cv.GaussianBlur(cv.cvtColor(s, cv.COLOR_RGB2GRAY), (0, 0), blur_sig)
    gx = cv.Sobel(g, cv.CV_16S, 1, 0, ksize=3)
    gy = cv.Sobel(g, cv.CV_16S, 0, 1, ksize=3)
    e = cv.addWeighted(cv.convertScaleAbs(gx), 0.7, cv.convertScaleAbs(gy), 0.7, 0)
    e = cv.convertScaleAbs(cv.subtract(e, low), alpha=gain)
    return cv.resize(e, (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR) if s is not rgb else e


def _screen_any(a, light):
    out = screen(_rgb(a), light)
    return _with_alpha(out, a)


def _shade_any(a, mask):
    out = shade(_rgb(a), mask)
    return _with_alpha(out, a)


def _tint_rgb(mask, color):
    return tint(mask, color)


def _apply_lut_2d(rgb, lut):
    return cv.LUT(rgb, lut)


# ---------------------------------------------------------------- Batch 1: Camera & Motion (1-8)


@effect("dolly-zoom", "motion", "Background swells around a steady center like a vertigo shot", moves=True)
def dolly_zoom(a, q):
    u = 0.5 - 0.5 * math.cos(q.t * 2.1 * q.speed)
    s = (0.28 + 0.72 * u) * q.amount
    x, y, dx, dy, r = _radial_grid(q.w, q.h)
    # Center stays locked while outer rings expand/contract smoothly (counter-zoom perspective feel)
    warp = 1.0 - 0.42 * s * np.clip(r, 0.0, 1.45) ** 1.25
    zoom_in = 1.0 + 0.16 * s * (1.0 - np.clip(r, 0.0, 1.0))
    nx = q.w * 0.5 + (x - q.w * 0.5) * (warp / np.maximum(zoom_in, 0.55))
    ny = q.h * 0.5 + (y - q.h * 0.5) * (warp / np.maximum(zoom_in, 0.55))
    out = bend(a, nx, ny)
    return _zoomblur(out, 0.045 * s * abs(math.sin(q.t * 2.1 * q.speed)))


@effect("camera-roll", "motion", "Smooth rolling tilt of the frame with mirrored edges", moves=True, takes=("angle",))
def camera_roll(a, q):
    amp = abs(q.angle) if q.angle else 18.0
    deg = amp * q.amount * math.sin(q.t * 1.8 * q.speed)
    # Keep canvas covered at peak tilt without exposed corners
    rad = abs(math.radians(deg))
    aspect = max(q.w / max(q.h, 1), q.h / max(q.w, 1))
    cover = math.cos(rad) + aspect * math.sin(rad)
    return affine(a, max(1.0, cover), deg)


@effect("parallax-drift", "motion", "Layered drift where outer borders glide faster than center", moves=True)
def parallax_drift(a, q):
    ph = q.t * 1.5 * q.speed
    ox = math.sin(ph) * 0.045 * q.amount * q.w
    oy = math.cos(ph * 0.72) * 0.025 * q.amount * q.h
    x, y, dx, dy, r = _radial_grid(q.w, q.h)
    depth = np.clip(r / 1.05, 0.0, 1.0) ** 1.3
    # Slight safe zoom so mirrored margins barely show
    zoom = 1.0 + 0.08 * q.amount
    cx, cy = q.w * 0.5, q.h * 0.5
    nx = cx + (x - cx) / zoom - ox * depth
    ny = cy + (y - cy) / zoom - oy * depth
    return bend(a, nx, ny)


@effect("speed-ramp", "motion", "Snappy zoom surge and drift between calm holds", moves=True)
def speed_ramp(a, q):
    # Fast whip-like ramp once every ~1.25 s at speed=1
    period = max(0.35, 1.25 / max(q.speed, 0.1))
    u = (q.t % period) / period
    # Smooth slow-fast-slow surge envelope
    surge = math.exp(-(((u - 0.48) / 0.14) ** 2))
    zoom = 1.0 + 0.22 * q.amount * surge + 0.04 * q.amount * u
    dx = 0.04 * q.amount * q.w * math.sin(2.0 * math.pi * u) * surge
    out = affine(a, zoom, 1.6 * q.amount * surge * math.sin(u * 6.28), dx, 0.0)
    return _zoomblur(out, 0.11 * q.amount * surge)


@effect("freeze-stutter", "trail", "Holds a recent frame in rapid stutters then snaps live", past=True)
def freeze_stutter(a, q):
    if q.t <= 1e-6:
        return a
    # Cycle every 0.6s: briefly hold an earlier frame in steps, then release live
    cycle = (q.t * max(q.speed, 0.2)) % 0.6
    if cycle > 0.36:
        return a
    step_dt = 0.08 + 0.06 * int(cycle / 0.12)
    old = q.before([step_dt])[0]
    k = min(1.0, q.amount * 1.15)
    out = mix(a, old, k)
    # Subtle stutter hairline shift along top/bottom cue so freeze reads cleanly
    if q.amount > 0.2:
        out = split(out, 0.004 * q.amount * q.w * (1 if int(cycle / 0.06) % 2 else -1))
    return out


@effect("rewind", "trail", "Plays recent moments backward with faint tracking bands", past=True)
def rewind(a, q):
    if q.t <= 1e-6:
        return a
    # Sawtooth pullback 0.04..0.28s into recent frames
    phase = (q.t * 1.3 * max(q.speed, 0.2)) % 1.0
    dt = 0.03 + 0.26 * phase
    old = q.before([dt])[0]
    k = min(1.0, 0.45 + 0.55 * q.amount)
    out = mix(a, old, k)
    # Subtle VHS rewind horizontal tracking lines (soft, never harsh flash)
    h, w = out.shape[:2]
    r = step(q, 20)
    band_y = int(((1.0 - phase) * h) % max(h, 1))
    band_h = max(2, int(h * 0.045))
    y0, y1 = max(0, band_y), min(h, band_y + band_h)
    if y1 > y0:
        row_shift = int((r.random() - 0.5) * 0.04 * q.amount * w)
        out = out.copy()
        out[y0:y1] = np.roll(out[y0:y1], row_shift, axis=1)
        lines = np.zeros((y1 - y0, w), np.uint8)
        lines[::2] = int(95 * q.amount)
        out[y0:y1] = screen(out[y0:y1], lines)
    return split(out, 0.006 * q.amount * w * math.sin(q.t * 9.0))


@effect("flicker-cut", "film", "Subtle projector gate flicker and tiny organic micro-jump", moves=True)
def flicker_cut(a, q):
    # Keep brightness swing safely under 22/255 so never triggers seizure flash detector
    r = step(q, 14 * max(q.speed, 0.2))
    jitter_x = (r.random() - 0.5) * 0.012 * q.amount * q.w
    jitter_y = (r.random() - 0.5) * 0.014 * q.amount * q.h
    gain = 1.0 - q.amount * (0.04 + 0.10 * r.random())
    warm = np.float32([1.0 + 0.05 * q.amount, 1.0, 1.0 - 0.06 * q.amount])
    out = affine(a, 1.0 + 0.025 * q.amount, (r.random() - 0.5) * 0.6 * q.amount, jitter_x, jitter_y)
    rgb = _rgb(out).astype(np.float32) * (gain * warm)
    return _with_alpha(np.clip(rgb, 0, 255).astype(np.uint8), out)


@effect("heartbeat", "beat", "Double-thump lub-dub zoom pulse on every hit", moves=True)
def heartbeat(a, q):
    since, _ = last(q)
    if since is None:
        return a
    # Lub at 0.0s, dub at 0.13s; cleanly decayed well before 0.6s
    lub = math.exp(-((since / 0.055) ** 2)) if since < 0.25 else 0.0
    dub = 0.68 * math.exp(-(((since - 0.13) / 0.05) ** 2)) if since < 0.35 else 0.0
    p = min(1.0, lub + dub) * q.amount
    if p < 0.01:
        return a
    out = affine(a, 1.0 + 0.14 * p)
    # Soft crimson pulse at the outer corners only (skin and center stay clean)
    v = _vignette_mask(q.w, q.h, 0.52, 1.25)
    dark = _shade_any(out, 1.0 - 0.28 * p * v)
    glow = _tint_rgb(np.uint8(np.clip(v * p * 120, 0, 255)), (215, 28, 42))
    return _screen_any(dark, glow)


fx.SHOWN.update({
    "dolly-zoom": 0.9,
    "camera-roll": 0.85,
    "parallax-drift": 0.9,
    "speed-ramp": 0.6,
    "freeze-stutter": 0.18,
    "rewind": 0.55,
    "flicker-cut": 0.7,
    "heartbeat": 1.02,
})


# ---------------------------------------------------------------- Batch 2: Camera & Motion (9-16)


@effect("breathing-zoom", "motion", "Slow calm inhale and exhale push around the center", moves=True)
def breathing_zoom(a, q):
    u = 0.5 - 0.5 * math.cos(q.t * 1.35 * max(q.speed, 0.1))
    # Gentle inhale expansion with tiny organic vertical drift
    scale = 1.0 + 0.13 * q.amount * u
    dy = -0.012 * q.amount * q.h * u
    return affine(a, scale, 0.0, 0.0, dy)


@effect("sway", "motion", "Gentle pendulum sway left and right with slight tilt", moves=True, takes=("angle",))
def sway(a, q):
    ph = q.t * 1.6 * max(q.speed, 0.1)
    amp_deg = abs(q.angle) if q.angle else 5.5
    deg = amp_deg * q.amount * math.sin(ph)
    dx = 0.045 * q.amount * q.w * math.sin(ph)
    dy = 0.018 * q.amount * q.h * (1.0 - math.cos(2.0 * ph)) * 0.5
    # Enough zoom to keep mirrored edges mostly outside the frame
    return affine(a, 1.0 + 0.14 * q.amount, deg, dx, dy)


@effect("whip-zoom-punch", "beat", "Fast zoom punch with directional whip blur on every hit", moves=True)
def whip_zoom_punch(a, q):
    since, n = last(q)
    k = q.amount * strike(q, 0.34)
    if k < 0.01:
        return a
    side = 1.0 if n % 2 else -1.0
    dx = side * 0.055 * k * q.w * math.cos(since * 26.0)
    turn = side * 3.8 * k
    out = affine(a, 1.0 + 0.36 * k, turn, dx, 0.0)
    out = streak(out, 0.075 * k * q.w, 0.0 if side > 0 else 180.0)
    return _zoomblur(out, 0.14 * k)


@effect("stutter-zoom", "motion", "Stepped choppy zoom bursts that snap back in rhythm", moves=True)
def stutter_zoom(a, q):
    # 4 discrete zoom steps per ~0.8s cycle like CapCut stutter zoom
    rate = 5.0 * max(q.speed, 0.1)
    idx = int(q.t * rate + 1e-6) % 4
    zoom = 1.0 + 0.095 * q.amount * idx
    # Subtle micro-tilt on each step for punch
    turn = (idx - 1.5) * 0.9 * q.amount
    return affine(a, zoom, turn)


@effect("wobble", "motion", "Elastic horizontal and vertical wobble like a loose rig", moves=True)
def wobble(a, q):
    ph = q.t * 4.2 * max(q.speed, 0.1)
    x, y, dx, dy, r = _radial_grid(q.w, q.h)
    k = 0.045 * q.amount
    sx = 1.0 + k * math.sin(ph) * (0.4 + 0.6 * np.abs(dx))
    sy = 1.0 - k * math.sin(ph) * (0.4 + 0.6 * np.abs(dy))
    nx = q.w * 0.5 + (x - q.w * 0.5) / np.maximum(sx, 0.5) + 0.02 * q.amount * q.w * math.sin(ph * 0.7) * dy
    ny = q.h * 0.5 + (y - q.h * 0.5) / np.maximum(sy, 0.5) + 0.016 * q.amount * q.h * math.cos(ph * 0.9) * dx
    return bend(a, nx, ny)


def _safe_t(q, base_rate, max_hz):
    """Scale q.t so wall-clock rate never exceeds max_hz even when SPEED is raised to 10."""
    # Because fx.apply already sets q.t = wall_t * q.speed, dividing by max(base, speed) caps wall frequency.
    eff = min(base_rate * max(q.speed, 0.01), max_hz)
    return q.t * (eff / max(q.speed, 1e-6))


@effect("spin-zoom-loop", "motion", "Smooth cycling spin and zoom swell with soft edge blur", moves=True)
def spin_zoom_loop(a, q):
    # Cap wall-clock spin frequency so even high SPEED stays under 3 flashes/s
    u = _safe_t(q, 0.45, 0.65) % 1.0
    bell = math.sin(math.pi * u) ** 1.4
    deg = 360.0 * (u * u * (3.0 - 2.0 * u)) * min(1.0, q.amount * 1.15)
    rad = abs(math.radians(deg))
    aspect = max(q.w / max(q.h, 1), q.h / max(q.w, 1))
    cover = abs(math.cos(rad)) + aspect * abs(math.sin(rad))
    zoom = max(1.0 + 0.35 * q.amount * bell, cover)
    out = affine(a, zoom, deg)
    return _zoomblur(out, 0.14 * q.amount * bell)


@effect("vertical-roll", "motion", "Vertical film-gate roll that loops cleanly across frame", moves=True)
def vertical_roll(a, q):
    h, w = a.shape[:2]
    shift = int((q.t * 0.75 * max(q.speed, 0.1) * q.amount * h) % h)
    if shift == 0:
        return a
    out = np.roll(a, shift, axis=0)
    # Dark narrow film-frame bar at the rolling seam
    bar = max(2, int(h * 0.032 * q.amount))
    out = out.copy()
    y0 = max(0, shift - bar // 2)
    y1 = min(h, shift + (bar - bar // 2))
    if y1 > y0:
        out[y0:y1, :, :3] = (out[y0:y1, :, :3].astype(np.float32) * 0.12).astype(np.uint8)
    # Subtle vertical motion smear proportional to speed
    smear = max(1, int(0.028 * q.amount * h))
    return cv.blur(out, (1, smear)) if smear > 1 else out


@effect("zoom-through", "motion", "Accelerates forward into the frame with radial speed blur", moves=True)
def zoom_through(a, q):
    period = max(0.5, 1.8 / max(q.speed, 0.1))
    u = (q.t % period) / period
    # Exponential rush into center, smoothly wrapping
    rush = u**2.4
    zoom = 1.0 + 1.15 * q.amount * rush
    out = affine(a, zoom)
    return _zoomblur(out, 0.18 * q.amount * rush)


fx.SHOWN.update({
    "breathing-zoom": 2.3,
    "sway": 0.95,
    "whip-zoom-punch": 1.02,
    "stutter-zoom": 0.72,
    "wobble": 0.37,
    "spin-zoom-loop": 0.45,
    "vertical-roll": 0.48,
    "zoom-through": 1.25,
})


# ---------------------------------------------------------------- Batch 3: Digital & Glitch (17-24)


@effect("datamosh", "trail", "Smears stale video blocks along drift like a broken codec", past=True)
def datamosh(a, q):
    if q.t <= 1e-6:
        return a
    old1, old2 = q.before([0.08, 0.16])
    h, w = a.shape[:2]
    bs = max(6, min(32, h // 18))
    # Estimate coarse drift blockwise between current and stale frame
    gx = max(2, w // bs)
    gy = max(2, h // bs)
    diff = np.abs(a.astype(np.int16) - old1.astype(np.int16)).mean(axis=2)
    dsmall = cv.resize(diff.astype(np.float32), (gx, gy), interpolation=cv.INTER_AREA)
    r = step(q, 12 * max(q.speed, 0.2))
    out = a.copy()
    stale = mix(old1, old2, 0.45)
    # Shift stale frame slightly to create classic P-frame melt/smear
    ox = int((r.random() - 0.5) * 0.07 * q.amount * w)
    oy = int((0.02 + 0.04 * r.random()) * q.amount * h)
    drifted = affine(stale, 1.0 + 0.015 * q.amount, 0.0, ox, oy)
    mask = ((dsmall > 8.0) | (r.random((gy, gx)) < 0.38 * q.amount)).astype(np.float32)
    mask_u8 = cv.resize((mask * 255).astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST)
    k = min(1.0, 0.45 + 0.55 * q.amount)
    blended = np.where(mask_u8[..., None] > 127, drifted, out)
    # Keep crisp edges lightly smeared like macroblock bleed
    return mix(a, blended, k)


@effect("lens-fringe", "glitch", "Radial red-cyan chromatic fringing strongest at corners", still=True)
def lens_fringe(a, q):
    h, w = a.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    dx, dy = x - cx, y - cy
    r2 = (dx / max(cx, 1.0)) ** 2 + (dy / max(cy, 1.0)) ** 2
    shift = 0.016 * q.amount * np.clip(r2, 0.0, 2.0)
    r_ch = cv.remap(a[:, :, 0], x - dx * shift, y - dy * shift, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    b_ch = cv.remap(a[:, :, 2], x + dx * shift, y + dy * shift, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return cv.merge([r_ch, a[:, :, 1], b_ch])


@effect("pixel-melt", "glitch", "Bright regions drip downward in wavy vertical streaks", moves=True)
def pixel_melt(a, q):
    h, w = a.shape[:2]
    s = small(_gray(a), 2) if min(h, w) >= 120 else _gray(a)
    sw = max(4, w // 4)
    sh = max(4, h // 4)
    lum = cv.resize(s, (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
    # Cumulative drip weight so highlights pull pixels below them downward
    col_wave = np.sin(np.linspace(0, 26, sw, dtype=np.float32) + q.t * 3.0 * q.speed) * 0.5 + 0.5
    drip_col = (lum.mean(axis=0) * 0.6 + 0.4 * col_wave)
    phase = 0.55 + 0.45 * math.sin(q.t * 2.2 * max(q.speed, 0.1))
    drop = drip_col[None, :] * (np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None] ** 0.7) * 0.24 * q.amount * phase * h
    drop_full = cv.resize(drop.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
    # Soft ripple in y based on local noise column
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return bend(a, x, np.clip(y - drop_full, 0, h - 1))


@effect("scanline-roll", "glitch", "Drifting bright CRT scan band with soft horizontal ripple")
def scanline_roll(a, q):
    h, w = a.shape[:2]
    # Cap wall-clock sweep rate so high SPEED never flashes past 3 passes/s
    u = _safe_t(q, 0.42, 0.85) % 1.0
    y_idx = np.arange(h, dtype=np.float32)
    band = np.exp(-(((y_idx - u * h) / max(4.0, 0.065 * h)) ** 2))
    # Tiny horizontal ripple inside the rolling bar
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), y_idx)
    disp = (band * np.sin(y_idx * 0.25 + q.t * 4.0) * 0.018 * q.amount * w)[:, None]
    out = bend(a, x + disp, y)
    # Subtle fixed scanlines (every 2-3 px) + gentle moving bar sheen (kept below flash threshold)
    stride = max(2, h // 180)
    mask = np.ones((h, 1), dtype=np.float32)
    mask[::stride] = 1.0 - 0.28 * q.amount
    out = shade(out, np.repeat(mask, w, axis=1))
    glow = np.repeat(np.uint8(np.clip(band * 52 * q.amount, 0, 255))[:, None], w, axis=1)
    return screen(out, glow)


@effect("crt-bulge", "glitch", "Curved CRT glass with RGB phosphor mask and dark corners", moves=True, still=True)
def crt_bulge(a, q):
    h, w = a.shape[:2]
    x, y, dx, dy, r = _radial_grid(w, h)
    r2 = dx * dx + dy * dy
    k = 0.26 * q.amount
    # Barrel distortion mapping
    factor = 1.0 + k * r2
    nx = w * 0.5 + (x - w * 0.5) * factor
    ny = h * 0.5 + (y - h * 0.5) * factor
    out = bend(a, nx, ny)
    # RGB phosphor triad tint (gentle, preserves bright colours)
    rgb = _rgb(out).astype(np.float32)
    triad = np.ones((1, w, 3), dtype=np.float32)
    pat = np.arange(w) % 3
    triad[0, pat == 0] = (1.0 + 0.14 * q.amount, 1.0 - 0.07 * q.amount, 1.0 - 0.07 * q.amount)
    triad[0, pat == 1] = (1.0 - 0.07 * q.amount, 1.0 + 0.14 * q.amount, 1.0 - 0.07 * q.amount)
    triad[0, pat == 2] = (1.0 - 0.07 * q.amount, 1.0 - 0.07 * q.amount, 1.0 + 0.14 * q.amount)
    rgb *= triad
    # Fine horizontal scanline shading
    sl = np.ones((h, 1, 1), dtype=np.float32)
    sl[:: max(2, h // 180)] = 1.0 - 0.20 * q.amount
    rgb *= sl
    # Rounded tube vignette
    v = _vignette_mask(w, h, 0.72, 1.38)
    rgb *= (1.0 - 0.62 * q.amount * v)[..., None]
    return _with_alpha(np.clip(rgb, 0, 255).astype(np.uint8), out)


@effect("noise-burst", "glitch", "Rhythmic static grain and subtle contrast bursts")
def noise_burst(a, q):
    r = step(q, 14 * max(q.speed, 0.2))
    # Burst strength pulses smoothly (~25% active spikes, keeps flashes safe)
    burst = 0.25 + 0.75 * (r.random() > 0.42)
    k = q.amount * burst
    h, w = a.shape[:2]
    gh, gw = max(4, h // 2), max(4, w // 2)
    grain = r.normal(0.0, 44.0 * k, (gh, gw, 1)).astype(np.float32)
    grain = cv.resize(grain, (w, h), interpolation=cv.INTER_NEAREST)
    if grain.ndim == 2:
        grain = grain[..., None]
    out = np.clip(a.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    if burst > 0.7:
        out = split(out, 0.008 * k * w * (1 if r.random() > 0.5 else -1))
    return out


@effect("signal-tear", "glitch", "Jagged horizontal sync tears snapping rows sideways")
def signal_tear(a, q):
    h, w = a.shape[:2]
    # Cap tear rate so >25% of frame never flips bright/dark past 3 times/s
    r = step(q, min(9.0, 5.5 * max(q.speed, 0.2)))
    out = a.copy()
    n_tears = max(2, int(3 + 6 * q.amount))
    for _ in range(n_tears):
        y0 = int(r.random() * max(1, h - 2))
        bh = max(1, int((0.008 + 0.032 * r.random()) * h))
        y1 = min(h, y0 + bh)
        shift = int((r.random() - 0.5) * 0.22 * q.amount * w)
        if shift:
            out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)
        if r.random() < 0.45:
            out[y0:y1] = split(out[y0:y1], 0.015 * q.amount * w * (1 if shift >= 0 else -1))
    return out


@effect("color-bleed", "glitch", "Smears saturated colour rightward like analog VHS tape", still=True)
def color_bleed(a, q):
    h, w = a.shape[:2]
    ycrcb = cv.cvtColor(a, cv.COLOR_RGB2YCrCb)
    y, cr, cb = cv.split(ycrcb)
    k = max(3, int(0.055 * q.amount * w) | 1)
    # Directional blur + slight rightward offset on chroma only (luma stays crisp!)
    cr_b = cv.blur(cr, (k, 1), borderType=cv.BORDER_REPLICATE)
    cb_b = cv.blur(cb, (max(3, (k * 3) // 2 | 1), 1), borderType=cv.BORDER_REPLICATE)
    shift = max(1, int(0.016 * q.amount * w))
    cr_b = cv.warpAffine(cr_b, np.float32([[1, 0, shift], [0, 1, 0]]), (w, h), borderMode=cv.BORDER_REPLICATE)
    cb_b = cv.warpAffine(cb_b, np.float32([[1, 0, shift * 0.6], [0, 1, 0]]), (w, h), borderMode=cv.BORDER_REPLICATE)
    # Boost chroma bleed saturation lightly so it reads clearly
    cr_out = np.clip(128.0 + (cr_b.astype(np.float32) - 128.0) * (1.0 + 0.35 * q.amount), 0, 255).astype(np.uint8)
    cb_out = np.clip(128.0 + (cb_b.astype(np.float32) - 128.0) * (1.0 + 0.35 * q.amount), 0, 255).astype(np.uint8)
    return cv.cvtColor(cv.merge([y, cr_out, cb_out]), cv.COLOR_YCrCb2RGB)


fx.SHOWN.update({
    "datamosh": 1.15,
    "lens-fringe": 1.0,
    "pixel-melt": 0.7,
    "scanline-roll": 0.9,
    "crt-bulge": 1.0,
    "noise-burst": 0.85,
    "signal-tear": 0.72,
    "color-bleed": 1.0,
})


# ---------------------------------------------------------------- Batch 4: Light (25-36)


@effect("anamorphic-streak", "light", "Horizontal cinema flare stretching from bright spots", color="#7cc4ff", takes=("size",))
def anamorphic_streak(a, q):
    h, w = a.shape[:2]
    s = small(a, 4) if min(h, w) >= 120 else a
    lum = cv.cvtColor(s, cv.COLOR_RGB2GRAY)
    hi = cv.convertScaleAbs(cv.subtract(lum, 150), alpha=3.6)
    kw = max(5, int(s.shape[1] * 0.72 * q.size) | 1)
    sh = 0.85 + 0.15 * math.sin(q.t * 2.8 * max(q.speed, 0.1))
    bar = cv.GaussianBlur(hi, (kw, 1), max(1.0, kw * 0.28))
    bar = cv.GaussianBlur(bar, (1, 3), 1.0)
    glow = _tint_rgb(cv.convertScaleAbs(bar, alpha=2.2 * q.amount * sh), q.color)
    return screen(a, glow)


@effect("volumetric-beam", "light", "Angled shaft of soft dusty light sweeping from above", color="#ffe8bf", takes=("size", "angle"))
def volumetric_beam(a, q):
    h, w = a.shape[:2]
    sw, sh = max(16, w // 4), max(16, h // 4)
    x = np.linspace(-0.5, 0.5, sw, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    ang = math.radians(q.angle if q.angle else 24.0)
    sway_ = 0.16 * math.sin(q.t * min(1.4, 0.55 * max(q.speed, 0.1)))
    coord = (x - sway_) * math.cos(ang) - (y - 0.15) * math.sin(ang)
    width = 0.12 * q.size * (0.45 + 1.35 * y)
    beam = np.exp(-((coord / np.maximum(width, 0.02)) ** 2))
    # Ray texture via soft moving noise
    dust = np.clip(0.75 + 0.35 * fluid(q, sw, sh, 1.6, 0.04 * q.t, 0.02 * q.t, 4), 0.2, 1.2)
    fall = (1.0 - 0.65 * y) * np.clip((y + 0.05) * 4.0, 0.0, 1.0)
    light = np.clip(beam * dust * fall * 0.85 * q.amount, 0.0, 1.0)
    return screen(a, _tint_rgb(np.uint8(light * 255), q.color))


@effect("lens-dirt", "light", "Soft smudges and warm dust catching bright highlights", color="#ffe2b8", still=True)
def lens_dirt(a, q):
    h, w = a.shape[:2]
    sw, sh = max(16, w // 4), max(16, h // 4)
    # Deterministic organic dirt texture
    r = np.random.default_rng(q.seed * 31 + 17)
    dirt = np.zeros((sh, sw), np.float32)
    for _ in range(55):
        cx, cy = int(r.random() * sw), int(r.random() * sh)
        rad = max(1, int((0.02 + 0.06 * r.random()) * sh))
        val = float(0.25 + 0.75 * r.random())
        cv.circle(dirt, (cx, cy), rad, val, -1, cv.LINE_AA)
    dirt = cv.GaussianBlur(dirt, (0, 0), max(1.0, 0.025 * sh))
    lum = cv.resize(_gray(a), (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
    boost = cv.GaussianBlur(np.clip((lum - 0.35) * 1.6, 0.0, 1.0), (0, 0), max(1.5, 0.06 * sh))
    mask = np.clip((0.18 + 0.82 * boost) * dirt * 0.95 * q.amount, 0.0, 1.0)
    return screen(a, _tint_rgb(np.uint8(mask * 255), q.color))


@effect("halation", "light", "Red-orange film glow halo around bright specular edges", color="#ff5a36", still=True)
def halation(a, q):
    h, w = a.shape[:2]
    s = small(a, 3) if min(h, w) >= 120 else a
    lum = cv.cvtColor(s, cv.COLOR_RGB2GRAY)
    hi = cv.convertScaleAbs(cv.subtract(lum, 138), alpha=3.2)
    r1 = max(1.0, 0.018 * s.shape[0])
    r2 = max(2.0, 0.052 * s.shape[0])
    halo = cv.addWeighted(cv.GaussianBlur(hi, (0, 0), r1), 0.75, cv.GaussianBlur(hi, (0, 0), r2), 0.75, 0)
    return screen(a, _tint_rgb(cv.convertScaleAbs(halo, alpha=1.65 * q.amount), q.color))


@effect("neon-flicker", "light", "Soft humming neon edge glow that flickers gently", color="#35e5ff")
def neon_flicker(a, q):
    # Subtle localized edge hum so full-frame brightness never strobes past 3 flashes/s
    e = _edges(a, blur_sig=1.1, low=22, gain=2.2)
    glow = cv.addWeighted(e, 0.8, _blur_fast(e, max(1.5, 0.014 * q.h)), 0.9, 0)
    r = step(q, min(10.0, 6.0 * max(q.speed, 0.2)))
    hum = 0.72 + 0.28 * (0.5 + 0.5 * math.sin(q.t * 8.0) * (0.3 + 0.7 * r.random()))
    base = cv.convertScaleAbs(a, alpha=1.0 - 0.18 * q.amount)
    return screen(base, _tint_rgb(cv.convertScaleAbs(glow, alpha=1.15 * q.amount * hum), q.color))


@effect("film-burn-edge", "light", "Warm amber-red light burn creeping along frame borders", color="#ff6b1a")
def film_burn_edge(a, q):
    h, w = a.shape[:2]
    sw, sh = max(16, w // 4), max(16, h // 4)
    x = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    edge = np.maximum(np.maximum(1.0 - x, x), np.maximum(1.0 - y, y))
    border = np.clip((edge - 0.62) / 0.38, 0.0, 1.0) ** 1.8
    t_s = _safe_t(q, 0.45, 0.75)
    swirl = 0.5 + 0.5 * np.sin(x * 5.0 + y * 4.0 + t_s * 6.0)
    n = np.clip(0.50 + 0.50 * fluid(q, sw, sh, 0.9, 0.08 * t_s, -0.05 * t_s, 9), 0.0, 1.0)
    cx = 0.5 + 0.48 * math.cos(t_s * 3.1)
    cy = 0.5 + 0.48 * math.sin(t_s * 2.3)
    hot = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / 0.18))
    k = np.clip((border * 0.72 + hot * 0.85) * (0.42 + 0.58 * n * swirl) * q.amount, 0.0, 1.0)
    c = np.float32(q.color)
    burn = np.clip(k[..., None] * (c + (255.0 - c) * 0.55 * k[..., None]), 0, 255).astype(np.uint8)
    return screen(a, burn)


@effect("flashbulb", "beat", "Crisp camera flash with soft bloom and fast falloff", color="#fff8ea")
def flashbulb(a, q):
    # Safety-capped via flashing() so NEVER > 3 flashes/s regardless of HITS/BPM/SPEED
    k = min(1.0, 1.15 * q.amount * flashing(q, 0.16))
    if k < 0.01:
        return a
    s = small(a, 4) if min(a.shape[:2]) >= 120 else a
    bloom = cv.GaussianBlur(s, (0, 0), max(1.2, 0.04 * s.shape[0]))
    washed = mix(a, cv.resize(bloom, (q.w, q.h), interpolation=cv.INTER_LINEAR), 0.55 * k)
    return mix(washed, np.full_like(washed, q.color), 0.82 * k)


@effect("rim-light", "light", "Glowing halo hugging strong foreground edges from one side", color="#80d8ff", takes=("angle",), still=True)
def rim_light(a, q):
    h, w = a.shape[:2]
    s = small(a, 2) if min(h, w) >= 120 else a
    g = cv.GaussianBlur(cv.cvtColor(s, cv.COLOR_RGB2GRAY), (0, 0), 1.0).astype(np.float32)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3)
    ang = math.radians(q.angle if q.angle else 35.0)
    dx, dy = math.cos(ang), -math.sin(ang)
    # Highlight edges facing the light vector
    facing = np.clip((gx * dx + gy * dy) * 0.032 - 0.15, 0.0, 1.0)
    halo = np.clip(facing + cv.GaussianBlur(facing, (0, 0), max(1.2, 0.014 * s.shape[0])) * 0.85, 0.0, 1.0)
    light = _tint_rgb(np.uint8(np.clip(halo * 255 * min(1.2, 1.3 * q.amount), 0, 255)), q.color)
    return screen(a, light)


@effect("shadow-pulse", "light", "Outer shadows breathe darker and open in a calm pulse")
def shadow_pulse(a, q):
    # Cap wall-clock pulse frequency so SPEED 10 still stays well under 3 flashes/s
    u = 0.5 - 0.5 * math.cos(_safe_t(q, 0.65, 1.2) * 2.0 * math.pi)
    v = _vignette_mask(q.w, q.h, 0.25, 1.15)
    dark = 1.0 - (0.18 + 0.58 * u) * q.amount * v
    return shade(a, np.clip(dark, 0.15, 1.0))


@effect("light-wipe", "light", "Soft glowing bar of light sweeps steadily across the shot", color="#fff2d6", takes=("size", "angle"))
def light_wipe(a, q):
    h, w = a.shape[:2]
    sw, sh = max(16, w // 4), max(16, h // 4)
    u = _safe_t(q, 0.52, 0.9) % 1.0
    ang = math.radians(q.angle if q.angle else 18.0)
    dx, dy = math.cos(ang), -math.sin(ang)
    x, y = np.meshgrid(np.linspace(-0.7, 0.7, sw, dtype=np.float32), np.linspace(-0.7, 0.7, sh, dtype=np.float32))
    pos = x * dx + y * dy
    center = -0.85 + 1.7 * u
    wide = 0.11 * q.size
    bar = np.exp(-(((pos - center) / max(wide, 0.02)) ** 2))
    glow = _tint_rgb(np.uint8(np.clip(bar * 185 * q.amount, 0, 255)), q.color)
    return screen(a, glow)


@effect("vignette-pulse", "light", "Corner vignette swells inward gently on a steady pulse")
def vignette_pulse(a, q):
    u = 0.5 - 0.5 * math.cos(_safe_t(q, 0.60, 1.1) * 2.0 * math.pi)
    inner = 0.62 - 0.34 * u * q.amount
    outer = 1.28 - 0.22 * u * q.amount
    v = _vignette_mask(q.w, q.h, max(0.15, inner), max(0.5, outer))
    return shade(a, np.clip(1.0 - 0.82 * q.amount * v, 0.08, 1.0))


@effect("glow-outline", "light", "Glowing neon contour tracing bright and sharp scene edges", color="#ff4fd8")
def glow_outline(a, q):
    e = _edges(a, blur_sig=0.9, low=18, gain=2.6)
    wide = _blur_fast(e, max(1.6, 0.018 * q.h))
    pulse_ = 0.78 + 0.22 * math.sin(q.t * 4.5 * min(2.0, max(q.speed, 0.1)))
    comb = cv.addWeighted(e, 0.85, wide, 1.15, 0)
    return screen(a, _tint_rgb(cv.convertScaleAbs(comb, alpha=1.1 * q.amount * pulse_), q.color))


fx.SHOWN.update({
    "anamorphic-streak": 1.0,
    "volumetric-beam": 0.9,
    "lens-dirt": 1.0,
    "halation": 1.0,
    "neon-flicker": 0.8,
    "film-burn-edge": 0.85,
    "flashbulb": 1.02,
    "rim-light": 1.0,
    "shadow-pulse": 0.83,
    "light-wipe": 1.0,
    "vignette-pulse": 0.9,
    "glow-outline": 0.6,
})


# ---------------------------------------------------------------- Batch 5: Anime & Manga (37-48)


@effect("impact-frame", "beat", "Black-and-white inverted anime strike frame on every hit", color="#ffffff")
def impact_frame(a, q):
    # Strictly rate-limited via seldom() so never more than 3 flashes/s
    since, n = seldom(q)
    if since is None or since > 0.135:
        return a
    h, w = a.shape[:2]
    g = cv.GaussianBlur(_gray(a), (0, 0), max(0.6, h / 720))
    # High-contrast inverted ink silhouette + jagged radial strike cracks
    thr = 255 - np.uint8(np.clip((g.astype(np.float32) - 118.0) * 10.0 + 127.0, 0, 255))
    bw = cv.merge([thr, thr, thr])
    cx, cy = w // 2, h // 2
    d = dice(q.seed + 37 * n, 36, 3)
    for i, (p, r0, r1) in enumerate(d):
        ang = (i + p * 0.6) / len(d) * 2.0 * math.pi
        rad0 = (0.18 + 0.14 * r0) * min(w, h)
        rad1 = (0.62 + 0.55 * r1) * max(w, h)
        p0 = (int(cx + math.cos(ang) * rad0), int(cy + math.sin(ang) * rad0))
        p1 = (int(cx + math.cos(ang) * rad1), int(cy + math.sin(ang) * rad1))
        col = (0, 0, 0) if i % 2 else q.color
        cv.line(bw, p0, p1, col, max(1, h // 270), cv.LINE_AA)
    fade = 1.0 if since < 0.075 else max(0.0, 1.0 - (since - 0.075) / 0.06)
    return mix(a, bw, min(1.0, q.amount * 1.15 * fade))


@effect("screentone", "film", "Classic manga Ben-Day halftone dots scaled by brightness", still=True)
def screentone(a, q):
    h, w = a.shape[:2]
    cell = max(4.0, (h / 1080.0) * (10.0 + 10.0 * q.amount) if h >= 360 else 5.0 + 3.0 * q.amount)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # 45-degree rotated Ben-Day dot grid
    u = (x + y) * (math.pi / cell)
    v = (x - y) * (math.pi / cell)
    dots = 0.5 + 0.25 * (np.cos(u) + np.cos(v))
    g = cv.GaussianBlur(_gray(a), (0, 0), max(0.6, cell * 0.22)).astype(np.float32) / 255.0
    # Soft crisp ink dot pattern on warm manga paper
    ink = np.clip((g - (1.0 - dots) * 0.85) * 6.5 + 0.5, 0.0, 1.0)
    paper = np.stack([ink * 238 + 14, ink * 235 + 13, ink * 226 + 12], axis=-1).astype(np.uint8)
    return mix(a, paper, min(1.0, 0.45 + 0.55 * q.amount))


def _splatter_mask(w, h, seed, count, color_mode="border"):
    m = np.zeros((h, w), np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(count):
        # Concentrate splatter along frame corners and borders
        side = int(rng.integers(0, 4))
        if side == 0:
            cx, cy = int(rng.random() * w), int(rng.random() * 0.20 * h)
        elif side == 1:
            cx, cy = int(rng.random() * w), int(h - rng.random() * 0.20 * h)
        elif side == 2:
            cx, cy = int(rng.random() * 0.16 * w), int(rng.random() * h)
        else:
            cx, cy = int(w - rng.random() * 0.16 * w), int(rng.random() * h)
        rad = max(2, int((0.012 + 0.042 * rng.random() ** 1.6) * min(w, h)))
        cv.circle(m, (cx, cy), rad, 255, -1, cv.LINE_AA)
        for _j in range(int(rng.integers(2, 6))):
            ang = rng.random() * 2.0 * math.pi
            dist = rad * (1.2 + 2.4 * rng.random())
            dr = max(1, int(rad * (0.14 + 0.34 * rng.random())))
            cv.circle(m, (int(cx + math.cos(ang) * dist), int(cy + math.sin(ang) * dist)), dr, 255, -1, cv.LINE_AA)
    return m


@effect("ink-splatter", "film", "Dark organic ink drops and sprays framing the borders", color="#111118", takes=("size",))
def ink_splatter(a, q):
    h, w = a.shape[:2]
    beat_seed = q.seed * 53 + int(_safe_t(q, 1.4, 2.0))
    n = max(10, int((16 + 18 * q.amount) * q.size))
    m = _splatter_mask(w, h, beat_seed, n)
    alpha = (m.astype(np.float32) / 255.0) * min(1.0, 0.55 + 0.45 * q.amount)
    col = np.full_like(a, q.color, dtype=np.float32)
    out = a.astype(np.float32) * (1.0 - alpha[..., None]) + col * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


@effect("cel-shade", "film", "Flat anime shading bands with crisp dark ink outlines", still=True)
def cel_shade(a, q):
    h, w = a.shape[:2]
    s = small(a, 2) if min(h, w) >= 240 else a
    smooth = cv.bilateralFilter(s, 7, 55, 7)
    # Crisp brightness quantization while keeping hues vivid
    hsv = cv.cvtColor(smooth, cv.COLOR_RGB2HSV)
    hue, sat, val = cv.split(hsv)
    levels = max(3, int(round(6 - 2 * q.amount)))
    val_q = np.uint8(np.round(val.astype(np.float32) / 255.0 * levels) / levels * 255.0)
    sat_q = np.uint8(np.clip(sat.astype(np.float32) * (1.0 + 0.25 * q.amount), 0, 255))
    flat = cv.cvtColor(cv.merge([hue, sat_q, val_q]), cv.COLOR_HSV2RGB)
    g = cv.GaussianBlur(cv.cvtColor(s, cv.COLOR_RGB2GRAY), (0, 0), 0.9)
    e = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, max(7, s.shape[0] // 80) | 1, 8)
    inked = cv.min(flat, cv.merge([e, e, e]))
    if s is not a:
        inked = cv.resize(inked, (w, h), interpolation=cv.INTER_LINEAR)
    return mix(a, inked, min(1.0, 0.35 + 0.65 * q.amount))


@effect("ash-rain", "particles", "Soft grey ash flakes drifting diagonally through dim air", color="#d8d4ce")
def ash_rain(a, q):
    h, w = a.shape[:2]
    base = cv.convertScaleAbs(a, alpha=1.0 - 0.18 * q.amount)
    sw, sh = max(32, w // 2), max(32, h // 2)
    flakes = np.zeros((sh, sw), np.uint8)
    d = dice(q.seed + 701, int(45 + 65 * q.amount), 5)
    t = _safe_t(q, 0.85, 1.5)
    for i, (px, py, sz, sp, wob) in enumerate(d):
        x = ((px + t * (0.08 + 0.10 * sp) + 0.03 * math.sin(t * 2.4 + wob * 6.28)) % 1.0) * sw
        y = ((py + t * (0.18 + 0.22 * sp)) % 1.0) * sh
        r = max(1, int((0.004 + 0.011 * sz) * sh))
        val = int(130 + 115 * (1.0 - sz * 0.4))
        cv.ellipse(flakes, (int(x), int(y)), (r, max(1, int(r * 0.6))), int((wob * 180 + t * 40) % 180), 0, 360, val, -1, cv.LINE_AA)
    flakes = cv.GaussianBlur(flakes, (0, 0), 0.7)
    return screen(base, _tint_rgb(cv.convertScaleAbs(flakes, alpha=0.85 * q.amount + 0.15), q.color))


@effect("power-surge", "light", "Electric anime aura waves and sparks surging around frame", color="#4cc9ff")
def power_surge(a, q):
    h, w = a.shape[:2]
    e = _edges(a, blur_sig=1.1, low=20, gain=2.6)
    aura = _blur_fast(e, max(2.0, 0.022 * h))
    # Rising electric streaks around edges
    sw, sh = max(24, w // 3), max(24, h // 3)
    arcs = np.zeros((sh, sw), np.uint8)
    r = step(q, min(10.0, 6.0 * max(q.speed, 0.2)))
    for _ in range(max(4, int(9 * q.amount))):
        side = int(r.integers(0, 2))
        pts = []
        x0 = (0.06 + 0.18 * r.random()) * sw if side == 0 else (0.76 + 0.18 * r.random()) * sw
        y0 = (0.55 + 0.45 * r.random()) * sh
        for j in range(6):
            pts.append([int(np.clip(x0 + (r.random() - 0.5) * 0.08 * sw, 0, sw - 1)), int(np.clip(y0 - j * 0.11 * sh, 0, sh - 1))])
        cv.polylines(arcs, [np.int32(pts)], False, 240, max(1, sh // 90), cv.LINE_AA)
    arcs_glow = cv.addWeighted(arcs, 0.9, cv.GaussianBlur(arcs, (0, 0), max(1.0, 0.02 * sh)), 1.0, 0)
    light = cv.add(cv.convertScaleAbs(aura, alpha=1.25 * q.amount), cv.resize(arcs_glow, (w, h), interpolation=cv.INTER_LINEAR))
    return screen(a, _tint_rgb(light, q.color))


@effect("red-splatter", "film", "Crimson splatter accents radiating from corners and edges", color="#c80e1c", takes=("size",))
def red_splatter(a, q):
    h, w = a.shape[:2]
    beat_seed = q.seed * 61 + int(_safe_t(q, 1.2, 1.8))
    n = max(10, int((18 + 20 * q.amount) * q.size))
    m = _splatter_mask(w, h, beat_seed, n)
    alpha = (m.astype(np.float32) / 255.0) * min(1.0, 0.60 + 0.40 * q.amount)
    col = np.full_like(a, q.color, dtype=np.float32)
    out = a.astype(np.float32) * (1.0 - alpha[..., None]) + col * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


@effect("eye-glint", "light", "Sharp 4-point star glint flashing on bright detail spots", color="#ffffff", takes=("size",))
def eye_glint(a, q):
    h, w = a.shape[:2]
    s = small(a, 4) if min(h, w) >= 120 else a
    lum = cv.GaussianBlur(cv.cvtColor(s, cv.COLOR_RGB2GRAY), (0, 0), 1.0)
    # Find brightest compact spot (usually eyes/specular highlight)
    hi = cv.GaussianBlur(lum.astype(np.float32), (0, 0), 1.0) - cv.GaussianBlur(lum.astype(np.float32), (0, 0), 5.0)
    _, _, _, (mx, my) = cv.minMaxLoc(hi)
    cx = (mx + 0.5) / s.shape[1] * w
    cy = (my + 0.5) / s.shape[0] * h
    sw, sh = max(24, w // 2), max(24, h // 2)
    scx, scy = cx * sw / w, cy * sh / h
    pulse_ = 0.65 + 0.35 * math.sin(q.t * 4.2 * min(1.8, max(q.speed, 0.1)))
    rad = max(6.0, 0.11 * sh * q.size * (0.7 + 0.5 * q.amount) * pulse_)
    x = np.arange(sw, dtype=np.float32) - scx
    y = np.arange(sh, dtype=np.float32) - scy
    bell = lambda d, sig: np.exp(-0.5 * (d / max(0.7, sig)) ** 2)
    star = (
        np.outer(bell(y, rad * 0.055), bell(x, rad * 1.15))
        + 0.85 * np.outer(bell(y, rad * 0.90), bell(x, rad * 0.055))
        + 0.80 * np.outer(bell(y, rad * 0.16), bell(x, rad * 0.16))
    )
    light = np.uint8(np.clip(star * 255.0 * min(1.1, q.amount * 1.25), 0, 255))
    return screen(a, _tint_rgb(light, q.color))


@effect("focus-lines", "film", "Dense radial manga action lines framing the center", color="#ffffff", takes=("size",))
def focus_lines(a, q):
    h, w = a.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    max_r = math.hypot(w, h) * 0.65
    lines = np.zeros((h, w), np.uint8)
    r = step(q, min(14.0, 9.0 * max(q.speed, 0.2)))
    n = int(56 + 48 * q.amount)
    inner_base = (0.34 - 0.12 * q.amount) / max(q.size, 0.4) * min(w, h)
    for i in range(n):
        ang = (i + (r.random() - 0.5) * 0.7) / n * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        r0 = max(12.0, inner_base * (0.75 + 0.65 * r.random()))
        thick = max(1, int((0.003 + 0.007 * r.random()) * min(w, h) * q.size))
        px, py = -sa * thick, ca * thick
        p0 = (int(cx + ca * r0), int(cy + sa * r0))
        p1 = (int(cx + ca * max_r + px), int(cy + sa * max_r + py))
        p2 = (int(cx + ca * max_r - px), int(cy + sa * max_r - py))
        cv.fillPoly(lines, [np.int32([p0, p1, p2])], int(170 + 85 * r.random()), cv.LINE_AA)
    return screen(a, _tint_rgb(cv.convertScaleAbs(lines, alpha=min(1.0, 0.45 + 0.55 * q.amount)), q.color))


@effect("invert-flash", "beat", "Brief full colour-invert pop on hits, max 3 a second")
def invert_flash(a, q):
    since, _ = seldom(q)
    if since is None or since > 0.14:
        return a
    k = min(1.0, q.amount * 1.15 * math.exp(-since / 0.08))
    return mix(a, 255 - a, k)


@effect("line-draw", "film", "Clean charcoal ink linework sketch over pale warm paper", still=True)
def line_draw(a, q):
    h, w = a.shape[:2]
    g = cv.GaussianBlur(_gray(a), (0, 0), max(0.7, h / 640))
    edges = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, max(7, h // 50) | 1, 7)
    fine = cv.convertScaleAbs(cv.subtract(cv.Laplacian(g, cv.CV_16S, ksize=3), 10), alpha=1.8)
    ink = cv.min(edges, 255 - fine)
    paper = np.stack([
        np.clip(ink.astype(np.float32) * 0.94 + 10, 0, 255),
        np.clip(ink.astype(np.float32) * 0.92 + 9, 0, 255),
        np.clip(ink.astype(np.float32) * 0.87 + 8, 0, 255),
    ], axis=-1).astype(np.uint8)
    return mix(a, paper, min(1.0, 0.35 + 0.65 * q.amount))


@effect("panel-split", "film", "Tilted manga panel gutters dividing the frame dynamically", color="#0e0e14", takes=("angle",))
def panel_split(a, q):
    h, w = a.shape[:2]
    out = a.copy()
    ang = math.radians(q.angle if q.angle else 14.0)
    ca, sa = math.cos(ang), math.sin(ang)
    shift = 0.025 * q.amount * math.sin(_safe_t(q, 0.9, 1.5))
    gutter = max(4, int((0.015 + 0.024 * q.amount) * min(w, h)))
    x = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    y = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    # Parallel slanted manga panels framing the center action beat
    p1 = (x + 0.21 + shift) * ca + y * sa
    p2 = (x - 0.21 - shift) * ca + y * sa
    gw = gutter / max(w, 1) * 0.5
    side = (p1 < -gw) | (p2 > gw)
    mono = cv.cvtColor(cv.cvtColor(a, cv.COLOR_RGB2GRAY), cv.COLOR_GRAY2RGB)
    out[side] = cv.addWeighted(a[side], 1.0 - 0.60 * q.amount, mono[side], 0.60 * q.amount, 0)
    # Anti-aliased comic gutters with crisp white borders (safe at any angle including 90 deg)
    span = math.hypot(w, h)
    for xc in (0.29 - shift, 0.71 + shift):
        mx, my = xc * w, h * 0.5
        pt0 = (int(round(mx + sa * span)), int(round(my - ca * span)))
        pt1 = (int(round(mx - sa * span)), int(round(my + ca * span)))
        cv.line(out, pt0, pt1, (244, 242, 236), gutter + max(4, gutter // 2), cv.LINE_AA)
        cv.line(out, pt0, pt1, q.color, gutter, cv.LINE_AA)
    return out


fx.SHOWN.update({
    "impact-frame": 1.01,
    "screentone": 1.0,
    "ink-splatter": 0.9,
    "cel-shade": 1.0,
    "ash-rain": 0.9,
    "power-surge": 0.85,
    "red-splatter": 0.9,
    "eye-glint": 0.4,
    "focus-lines": 0.8,
    "invert-flash": 1.01,
    "line-draw": 1.0,
    "panel-split": 1.0,
})


# ---------------------------------------------------------------- Batch 6: Stylise (49-58)


@effect("double-exposure", "trail", "Soft zoomed ghost overlay blended like double-exposed film", past=True)
def double_exposure(a, q):
    if q.t <= 1e-6:
        return a
    old = q.before([0.22])[0]
    h, w = a.shape[:2]
    t_s = _safe_t(q, 0.55, 0.9)
    ghost = affine(old, 1.12 + 0.06 * math.sin(t_s * 3.0), 3.0 * math.sin(t_s * 2.1), 0.04 * w * math.sin(t_s * 2.5), -0.02 * h)
    # Screen-lighten blend gives classic dreamy film double exposure
    lit = screen(a, cv.convertScaleAbs(ghost, alpha=0.82))
    return mix(a, lit, min(1.0, 0.35 + 0.55 * q.amount))


@effect("mirror-wave", "motion", "Vertical mirror split rippling smoothly like liquid glass", moves=True)
def mirror_wave(a, q):
    h, w = a.shape[:2]
    x, y = grid(w, h)
    # Reflect left side across center with gentle liquid ripple along y
    mid = (w - 1) * 0.5
    rip = 0.032 * q.amount * w * np.sin(y / max(h, 1) * 14.0 - q.t * 3.2 * min(2.0, max(q.speed, 0.1)))
    src_x = np.where(x > mid, (w - 1) - x + rip, x + rip * 0.35)
    return bend(a, np.clip(src_x, 0, w - 1), y)


@effect("liquid-warp", "motion", "Smooth oily liquid ripples bending shapes organically", moves=True)
def liquid_warp(a, q):
    h, w = a.shape[:2]
    x, y = grid(w, h)
    gh, gw = x.shape
    t_s = _safe_t(q, 0.75, 1.2)
    n1 = fluid(q, gw, gh, 0.85, 0.14 * t_s, 0.09 * t_s, 3)
    n2 = fluid(q, gw, gh, 0.85, -0.10 * t_s, 0.13 * t_s, 7)
    amp = 0.055 * q.amount * min(w, h)
    return bend(a, x + amp * n1, y + amp * n2)


@effect("glass-refraction", "motion", "Faceted frosted glass shifting light across wavy panes", moves=True)
def glass_refraction(a, q):
    h, w = a.shape[:2]
    # 1D wave across x only, broadcast via resize/repeat to stay fast at 1080p
    rib_w = max(8.0, w / 18.0)
    phase = q.t * min(1.8, 0.7 * max(q.speed, 0.1))
    xs = np.arange(w, dtype=np.float32)
    ang = xs / rib_w * (2.0 * math.pi) + phase
    shift_1d = np.sin(ang) * (0.018 * q.amount * w)
    x_map = np.broadcast_to((xs + shift_1d)[None, :], (h, w))
    y_base = np.arange(h, dtype=np.float32)[:, None]
    y_map = y_base + (0.25 * shift_1d)[None, :]
    out = bend(a, np.ascontiguousarray(x_map, np.float32), np.ascontiguousarray(y_map, np.float32))
    crest_1d = np.uint8(np.clip((np.clip(np.cos(ang), 0.0, 1.0) ** 3) * 48.0 * q.amount, 0, 255))
    return _screen_any(out, np.broadcast_to(crest_1d[None, :], (h, w)))


@effect("paper-tear", "film", "Ripped fibrous paper border revealing warm torn edges", color="#f2ece0", takes=("angle",))
def paper_tear(a, q):
    h, w = a.shape[:2]
    sw, sh = max(24, w // 2), max(24, h // 2)
    ang = math.radians(q.angle if q.angle else 0.0)
    ca, sa = math.cos(ang), math.sin(ang)
    x = np.linspace(-0.5, 0.5, sw, dtype=np.float32)[None, :]
    y = np.linspace(-0.5, 0.5, sh, dtype=np.float32)[:, None]
    n1 = fluid(q, sw, sh, 2.2, 0.0, 0.0, 13)
    n2 = fluid(q, sw, sh, 7.0, 0.1, 0.2, 19)
    jag = 0.045 * n1 + 0.018 * n2
    edge_dist = np.abs(x * ca + y * sa) - (0.43 - 0.11 * q.amount) + jag
    paper_m = np.clip(edge_dist / 0.015, 0.0, 1.0)
    fib_m = np.clip((edge_dist + 0.025) / 0.012, 0.0, 1.0) * (1.0 - paper_m)
    pf = cv.resize(paper_m.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
    ff = cv.resize((fib_m * 0.85).astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
    r = step(q, min(8.0, 4.0 * max(q.speed, 0.2)))
    tint_k = 0.94 + 0.06 * r.random()
    back_c = tuple(int(min(255, round(ch * tint_k))) for ch in q.color)
    out = cv.blendLinear(np.full_like(a, (248, 244, 236)), a, ff, cv.subtract(1.0, ff))
    return cv.blendLinear(np.full_like(a, back_c), out, pf, cv.subtract(1.0, pf))


@effect("film-scratches", "film", "Vertical projector scratches, gate hair and vintage dust")
def film_scratches(a, q):
    h, w = a.shape[:2]
    # Keep step rate moderate so scratches never strobe on small frames
    r = step(q, min(8.0, 5.0 * max(q.speed, 0.2)))
    out = a.copy()
    n_scr = max(2, int(3 + 5 * q.amount))
    for _ in range(n_scr):
        x0 = int(r.random() * w)
        x1 = int(np.clip(x0 + (r.random() - 0.5) * 0.016 * w, 0, w - 1))
        y0 = int(r.random() * 0.25 * h)
        y1 = int(h - r.random() * 0.25 * h)
        col = (228, 224, 210) if r.random() > 0.35 else (32, 28, 24)
        cv.line(out, (x0, y0), (x1, y1), col, 1, cv.LINE_AA)
    for _ in range(int(8 + 14 * q.amount)):
        cx, cy = int(r.random() * w), int(r.random() * h)
        rad = max(1, int(r.random() * max(1, h // 260)))
        col = (232, 228, 214) if r.random() > 0.5 else (32, 28, 24)
        cv.circle(out, (cx, cy), rad, col, -1, cv.LINE_AA)
    return mix(a, out, min(1.0, 0.35 + 0.45 * q.amount))


@effect("ghost-trail", "trail", "Translucent faded after-images trailing recent motion", past=True)
def ghost_trail(a, q):
    if q.t <= 1e-6:
        return a
    old1, old2, old3 = q.before([0.07, 0.14, 0.22])
    k = q.amount
    # Fast uint8 blended trail with subtle cool shift on older ghosts
    t1 = cv.convertScaleAbs(old1, alpha=1.0)
    t2 = cv.merge([cv.convertScaleAbs(old2[:, :, 0], alpha=0.92), old2[:, :, 1], cv.convertScaleAbs(old2[:, :, 2], alpha=1.08)])
    t3 = cv.merge([cv.convertScaleAbs(old3[:, :, 0], alpha=0.86), old3[:, :, 1], cv.convertScaleAbs(old3[:, :, 2], alpha=1.12)])
    tail = cv.addWeighted(t1, 0.50, cv.addWeighted(t2, 0.62, t3, 0.38, 0), 0.50, 0)
    return mix(a, tail, min(0.82, 0.56 * k))


@effect("pop-out-3d", "film", "Red-cyan anaglyph depth split with gentle stereo drift", moves=True)
def pop_out_3d(a, q):
    h, w = a.shape[:2]
    d = 0.014 * q.amount * w * (0.7 + 0.3 * math.sin(q.t * 2.2 * min(1.8, max(q.speed, 0.1))))
    out = affine(a, 1.0 + 0.05 * q.amount)
    ch = list(cv.split(out))
    ch[0] = cv.warpAffine(ch[0], np.float32([[1, 0, d], [0, 1, 0]]), (w, h), borderMode=cv.BORDER_REPLICATE)
    ch[2] = cv.warpAffine(ch[2], np.float32([[1, 0, -d], [0, 1, 0]]), (w, h), borderMode=cv.BORDER_REPLICATE)
    return cv.merge(ch)


@effect("depth-blur", "film", "Radial bokeh focus blur sharp at center, soft outward", takes=("size",), still=True)
def depth_blur(a, q):
    h, w = a.shape[:2]
    sig = max(1.2, 0.022 * h * (0.4 + 0.9 * q.amount))
    blurred = _blur_fast(a, sig)
    inner = 0.32 * max(q.size, 0.4)
    outer = max(inner + 0.35, 1.05 * max(q.size, 0.4))
    m = _vignette_mask(w, h, inner, outer) * np.float32(min(1.0, 0.5 + 0.5 * q.amount))
    return cv.blendLinear(blurred, a, m, cv.subtract(1.0, m))


@effect("drop-shadow-pop", "film", "Inset card lifted off a soft darkened blurred backdrop", still=True)
def drop_shadow_pop(a, q):
    h, w = a.shape[:2]
    bg = cv.convertScaleAbs(_blur_fast(a, max(2.0, 0.026 * h)), alpha=0.45)
    scale = 1.0 - 0.16 * q.amount
    cw, ch = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    # Compute shadow mask at quarter resolution for fast 1080p renders
    div = 4 if min(h, w) >= 160 else 1
    sw, sh = max(4, w // div), max(4, h // div)
    sh_off = max(1, int(0.024 * sh * q.amount))
    sx0, sy0 = min(sw - 1, x0 // div + sh_off // 2), min(sh - 1, y0 // div + sh_off)
    sh_small = np.zeros((sh, sw), np.float32)
    sh_small[sy0 : min(sh, sy0 + max(1, ch // div)), sx0 : min(sw, sx0 + max(1, cw // div))] = 0.72 * q.amount
    sh_small = cv.GaussianBlur(sh_small, (0, 0), max(0.8, 0.028 * sh))
    keep = cv.resize(1.0 - sh_small, (w, h), interpolation=cv.INTER_LINEAR)
    bg = shade(bg, keep)
    card = cv.resize(a, (cw, ch), interpolation=cv.INTER_AREA)
    border = max(1, int(round(min(w, h) * 0.006)))
    cv.rectangle(card, (0, 0), (cw - 1, ch - 1), (242, 240, 236), border)
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    return bg


fx.SHOWN.update({
    "double-exposure": 1.0,
    "mirror-wave": 0.9,
    "liquid-warp": 0.9,
    "glass-refraction": 0.9,
    "paper-tear": 1.0,
    "film-scratches": 0.9,
    "ghost-trail": 1.0,
    "pop-out-3d": 0.9,
    "depth-blur": 1.0,
    "drop-shadow-pop": 1.0,
})

# Let non-beat effects that respond to rhythm accept HITS as well
fx.RHYTHM.update({"heartbeat", "whip-zoom-punch", "flashbulb", "impact-frame", "invert-flash"})
