"""Forty new transitions for HyperCut, all working with TRANSITION between a b NAME 0.3s.

All 40 transitions keep the outgoing shot underneath (BOTH) so no exposed black corners or gaps
appear. Transitions that shape alpha are listed in ALPHA so engine/render.py disables the opaque
fast path for the incoming clip. All procedural noise is deterministic and computed at reduced
resolution for fast CPU rendering.
"""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np

from .neon import noise

ABOUT = {
    "cube-spin": "3D-style horizontal cube turn joining both shots along a seam",
    "page-turn": "Outgoing shot curls back like a turning page to reveal the next",
    "door-open": "Double doors part down the middle revealing the next shot",
    "shatter": "Polygonal glass shards assemble across the cut with glint",
    "glass-break": "Spiderweb cracks burst from center into the next shot",
    "ink-wipe": "Organic ink-brush wave sweeps diagonally across the frame",
    "smoke-wipe": "Soft billowing mist wipes cleanly into the next shot",
    "fire-wipe": "Glowing orange flame edge sweeps across into the next shot",
    "water-ripple": "Concentric water ripples blend both shots together",
    "lens-flare-wipe": "Cinema flare streak sweeps sideways across the cut",
    "light-streak": "Diagonal bright light beam slices smoothly across the cut",
    "film-roll": "Vertical film-strip scroll with frame border between shots",
    "vhs-rewind": "Tracking bands, chroma smear and rewind pull across cut",
    "tv-channel": "Quick vertical channel-hop roll with static band into next shot",
    "pixelate": "Coarsens into big squares at the cut and sharpens into next",
    "mosaic": "Tile grid snaps in diagonally to reveal the next shot",
    "radial-wipe": "Soft circular wave expands from center to reveal next shot",
    "clock-wipe": "Clockwise sweep from 12 o'clock reveals the next shot",
    "iris-in": "Circular iris expands smoothly from center over previous shot",
    "iris-out": "Incoming shot closes inward as a shrinking circle cutout",
    "split-slide": "Opposite sliding halves bring the next shot cleanly together",
    "barn-doors": "Vertical center seam widens outward revealing the next shot",
    "venetian": "Horizontal blind slats rotate open to show the next shot",
    "zoom-through-cut": "Punches forward with zoom blur and lands on the next shot",
    "dolly-push": "Smooth lateral camera dolly with gentle blur across both shots",
    "shutter": "Crisp diagonal shutter sweep with subtle light edge",
    "glitch-slice": "Horizontal digital slices snap across to reveal the next shot",
    "datamosh-cut": "Drifting macroblocks bleed the next shot over the previous",
    "rgb-tear": "Red, green and blue tear sideways across the cut and lock",
    "shake-cut": "Hard impact shake with motion blur peaking right on the cut",
    "speed-ramp-cut": "Fast ramping zoom-whip surge across cut, settling smoothly",
    "blur-slide": "Smooth sideways slide paired with heavy mid-cut blur",
    "spin-zoom": "Spins and zooms through the cut with rotational blur",
    "tilt-shift-wipe": "Soft moving focus band glides across revealing the next shot",
    "mirror-flip": "Perspective card flip turning cleanly from one shot to next",
    "vertical-roll-cut": "Continuous vertical scroll pulling the next shot up",
    "ink-bleed": "Organic ink blooms spread and merge revealing the next shot",
    "petal-sweep": "Diagonal sweep trailing soft drifting blossom petals",
    "lightning-cut": "Jagged electric bolt slashes across revealing the next shot",
    "shadow-sweep": "Soft angled shadow band glides across hiding the cut",
}

NAMES = tuple(ABOUT)
BOTH = set(NAMES)

# Transitions that write layer[:, :, 3] on the incoming (or outgoing) shot
ALPHA = {
    "cube-spin",
    "page-turn",
    "door-open",
    "shatter",
    "glass-break",
    "ink-wipe",
    "smoke-wipe",
    "fire-wipe",
    "film-roll",
    "mosaic",
    "radial-wipe",
    "clock-wipe",
    "iris-in",
    "iris-out",
    "split-slide",
    "barn-doors",
    "venetian",
    "shutter",
    "glitch-slice",
    "datamosh-cut",
    "tilt-shift-wipe",
    "mirror-flip",
    "vertical-roll-cut",
    "ink-bleed",
    "petal-sweep",
    "lightning-cut",
    "shadow-sweep",
}

# ---------------------------------------------------------------- helpers


def _go(u):
    """Quartic ease in/out: still at ends, fastest at mid-cut, settles smoothly."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return 8.0 * u**4 if u < 0.5 else 1.0 - (2.0 - 2.0 * u) ** 4 * 0.5


def _smoothstep(a, b, x):
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    t = np.clip((x - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)
    return np.where(a > b, 1.0 - s, s).astype(np.float32)


def _speed(u):
    e = 0.005
    return (_go(min(1.0, u + e)) - _go(max(0.0, u - e))) / (2.0 * e) / 4.0


def _warp(layer, scale=1.0, turn=0.0, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
    h, w = layer.shape[:2]
    m = cv.getRotationMatrix2D((w * 0.5, h * 0.5), turn, scale)
    m[0, 0] *= sx
    m[0, 1] *= sx
    m[1, 0] *= sy
    m[1, 1] *= sy
    m[0, 2] = w * 0.5 - (m[0, 0] * w * 0.5 + m[0, 1] * h * 0.5) + dx
    m[1, 2] = h * 0.5 - (m[1, 0] * w * 0.5 + m[1, 1] * h * 0.5) + dy
    return cv.warpAffine(layer, m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)


def _line_blur(layer, length, horizontal=True):
    if length < 1.5:
        return layer
    h, w = layer.shape[:2]
    k = 4 if length > 24 else 1
    s = cv.resize(layer, (max(2, w // k), max(2, h // k)), interpolation=cv.INTER_AREA) if k > 1 else layer
    n = max(1, int(length / k))
    s = cv.blur(s, (n, 1) if horizontal else (1, n), borderType=cv.BORDER_REFLECT)
    return cv.resize(s, (w, h), interpolation=cv.INTER_LINEAR) if k > 1 else s


def _radial_blur(layer, strength, n=6):
    if strength < 0.004:
        return layer
    h, w = layer.shape[:2]
    s = cv.resize(layer, (max(2, w // 2), max(2, h // 2)), interpolation=cv.INTER_AREA)
    sh, sw = s.shape[:2]
    acc = s.astype(np.float32)
    for i in range(1, n):
        m = cv.getRotationMatrix2D((sw * 0.5, sh * 0.5), 0.0, 1.0 + strength * i / (n - 1))
        acc += cv.warpAffine(s, m, (sw, sh), borderMode=cv.BORDER_REFLECT)
    return cv.resize(np.uint8(np.clip(acc / n + 0.5, 0, 255)), (w, h), interpolation=cv.INTER_LINEAR)


def _turn_blur(layer, deg, n=5):
    if abs(deg) < 0.4:
        return layer
    h, w = layer.shape[:2]
    s = cv.resize(layer, (max(2, w // 2), max(2, h // 2)), interpolation=cv.INTER_AREA)
    sh, sw = s.shape[:2]
    acc = np.zeros(s.shape, np.float32)
    for i in range(n):
        ang = deg * (i / (n - 1) - 0.5)
        acc += cv.warpAffine(s, cv.getRotationMatrix2D((sw * 0.5, sh * 0.5), ang, 1.0), (sw, sh), borderMode=cv.BORDER_REFLECT)
    return cv.resize(np.uint8(np.clip(acc / n + 0.5, 0, 255)), (w, h), interpolation=cv.INTER_LINEAR)


def _screen_rgb(layer, light_rgb):
    """Screen-blend an 8-bit 3-channel light onto layer[:, :, :3] without touching alpha."""
    out = layer.copy()
    rgb = out[:, :, :3]
    if light_rgb.shape[:2] != rgb.shape[:2]:
        light_rgb = cv.resize(light_rgb, (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR)
    out[:, :, :3] = cv.bitwise_not(cv.multiply(cv.bitwise_not(rgb), cv.bitwise_not(light_rgb), scale=1 / 255))
    return out


def _set_alpha(layer, mask_f):
    """Multiply layer alpha by float mask 0..1 at layer resolution."""
    h, w = layer.shape[:2]
    if mask_f.shape != (h, w):
        mask_f = cv.resize(mask_f.astype(np.float32), (w, h), interpolation=cv.INTER_LINEAR)
    out = layer.copy()
    a = out[:, :, 3].astype(np.float32) * np.clip(mask_f, 0.0, 1.0)
    out[:, :, 3] = np.clip(a + 0.5, 0, 255).astype(np.uint8)
    return out


def _grid_small(w, h, div=4):
    sw, sh = max(16, w // div), max(16, h // div)
    x = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    return sw, sh, x, y


@lru_cache(16)
def _noise_field(seed, sw, sh):
    n = noise(seed % 9973)
    x, y = np.meshgrid(np.linspace(0, 255, sw, dtype=np.float32), np.linspace(0, 255, sh, dtype=np.float32))
    out = cv.remap(n, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-5)
    out.setflags(write=False)
    return out


@lru_cache(8)
def _voronoi_cells(sw, sh, n_cells=28, seed=11):
    rng = np.random.default_rng(seed)
    pts = rng.random((n_cells, 2)).astype(np.float32)
    yy, xx = np.mgrid[:sh, :sw].astype(np.float32)
    xn, yn = xx / max(sw - 1, 1), yy / max(sh - 1, 1)
    # Closest cell index and distance to center
    d2 = (xn[..., None] - pts[:, 0]) ** 2 + (yn[..., None] - pts[:, 1]) ** 2
    idx = np.argmin(d2, axis=-1).astype(np.int16)
    dist = np.sqrt(np.min(d2, axis=-1))
    # Sort order from center outward + jitter
    order = np.hypot(pts[:, 0] - 0.5, pts[:, 1] - 0.5) * 0.7 + rng.random(n_cells) * 0.3
    order = (order - order.min()) / max(float(order.max() - order.min()), 1e-5)
    cell_t = order[idx].astype(np.float32)
    # Edge highlight where neighbouring cell differs
    edge = np.zeros((sh, sw), bool)
    edge[:, 1:] |= idx[:, 1:] != idx[:, :-1]
    edge[1:, :] |= idx[1:, :] != idx[:-1, :]
    edge = edge.astype(np.float32)
    cell_t.setflags(write=False)
    edge.setflags(write=False)
    dist.setflags(write=False)
    return cell_t, edge, dist


def _perspective_panel(layer, left_x, right_x, y_tilt_left, y_tilt_right, w, h, shade_k=1.0):
    """Map full image onto a vertical-trapezoid quad in [0..w, 0..h], with alpha=0 outside."""
    out = np.zeros_like(layer)
    if right_x - left_x < 1.5:
        return out
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [left_x, y_tilt_left],
        [right_x, y_tilt_right],
        [right_x, h - y_tilt_right],
        [left_x, h - y_tilt_left],
    ])
    m = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(layer, m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if shade_k < 0.999:
        warped[:, :, :3] = np.clip(warped[:, :, :3].astype(np.float32) * shade_k, 0, 255).astype(np.uint8)
    return warped


# ---------------------------------------------------------------- main dispatcher


def apply(layer, c, name, u, incoming, w, h, q=0.0, d=0.3):
    """Transform one side of a transition. u runs 0..1 across the overlap on both shots."""
    u = float(min(1.0, max(0.0, u)))
    if not incoming and u <= 1e-5:
        return layer
    if incoming and u >= 1.0 - 1e-5:
        return layer
    g = _go(u)
    sp = _speed(u)
    lh, lw = layer.shape[:2]

    # --- 1. cube-spin ---
    if name == "cube-spin":
        split_x = (1.0 - g) * lw
        pinch = math.sin(math.pi * g) * 0.14 * lh
        if not incoming:
            # Left face shrinks from [0..lw] to [0..split_x] with slight dark shading (keep >= 0.42)
            out = _perspective_panel(layer, 0.0, split_x, 0.0, pinch, lw, lh, shade_k=1.0 - 0.52 * g)
            # Fill behind with heavily darkened self so no pure-black corner peeks behind perspective pinch
            bg = (layer[:, :, :3].astype(np.float32) * 0.45).astype(np.uint8)
            base = layer.copy()
            base[:, :, :3] = bg
            a = out[:, :, 3:4].astype(np.float32) / 255.0
            base[:, :, :3] = np.uint8(out[:, :, :3] * a + base[:, :, :3] * (1.0 - a))
            return base
        return _perspective_panel(layer, split_x, float(lw), pinch, 0.0, lw, lh, shade_k=0.48 + 0.52 * g)

    # --- 2. page-turn ---
    if name == "page-turn":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        # Diagonal gentle curl sweeping right -> left
        front = 1.18 - 1.36 * g
        pos = x + (y - 0.5) * 0.14 * math.sin(math.pi * g)
        mask = _smoothstep(front - 0.025, front + 0.025, pos)
        out = _set_alpha(layer, mask)
        # Paper-curl highlight + cast shadow band right along the moving edge
        curl = np.exp(-(((pos - front) / 0.055) ** 2))
        shadow = np.exp(-(((pos - (front + 0.04)) / 0.045) ** 2))
        out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * (1.0 - 0.35 * cv.resize(shadow, (lw, lh))[..., None]), 0, 255).astype(np.uint8)
        glow = np.repeat(np.uint8(np.clip(curl * 115 * math.sin(math.pi * g), 0, 255))[..., None], 3, axis=2)
        return _screen_rgb(out, glow)

    # --- 3. door-open ---
    if name == "door-open":
        half = lw * 0.5
        open_w = g * half
        if not incoming:
            # Left and right panels of outgoing slide outward smoothly
            out = layer.copy()
            mid = lw // 2
            shift = int(open_w)
            if shift > 0:
                left_src = layer[:, :mid]
                right_src = layer[:, mid:]
                out[:, : max(0, mid - shift)] = left_src[:, min(mid, shift) :]
                if mid + shift < lw:
                    out[:, mid + shift :] = right_src[:, : lw - (mid + shift)]
            return out
        # Incoming expands from center slit with gentle zoom-settle
        x0 = half - open_w
        x1 = half + open_w
        out = _warp(layer, 1.08 - 0.08 * g)
        mask = np.zeros((lh, lw), np.float32)
        ix0, ix1 = max(0, int(round(x0))), min(lw, int(round(x1)))
        if ix1 > ix0:
            mask[:, ix0:ix1] = 1.0
        # Soft thin bright seam edge along doors
        edge_w = max(2, lw // 120)
        seam = np.zeros((lh, lw), np.float32)
        for ex in (ix0, ix1):
            seam[:, max(0, ex - edge_w) : min(lw, ex + edge_w)] = 0.55 * math.sin(math.pi * g)
        out = _set_alpha(out, mask)
        return _screen_rgb(out, np.repeat(np.uint8(seam * 255)[..., None], 3, axis=2))

    # --- 4. shatter ---
    if name == "shatter":
        if not incoming:
            jolt = math.sin(u * 26.0) * math.exp(-3.0 * u) * 0.015 * lw
            return _warp(layer, 1.0 + 0.04 * g, 0.0, jolt, 0.0)
        sw, sh, _, _ = _grid_small(lw, lh, 4)
        cell_t, edge, _ = _voronoi_cells(sw, sh, n_cells=32, seed=13)
        thr = g * 1.18 - 0.06
        mask = np.clip((thr - cell_t) / 0.08, 0.0, 1.0)
        glint = edge * np.clip(1.0 - np.abs(cell_t - thr) / 0.14, 0.0, 1.0) * math.sin(math.pi * g)
        out = _warp(layer, 1.06 - 0.06 * g)
        out = _set_alpha(out, mask)
        return _screen_rgb(out, np.repeat(np.uint8(np.clip(glint * 220, 0, 255))[..., None], 3, axis=2))

    # --- 5. glass-break ---
    if name == "glass-break":
        if not incoming:
            # Tiny impact crack punch on outgoing
            return _warp(layer, 1.0 + 0.08 * math.sin(math.pi * min(1.0, u * 1.4)))
        sw, sh, x, y = _grid_small(lw, lh, 4)
        dx, dy = (x - 0.5) * (lw / max(lh, 1)), y - 0.5
        ang = np.arctan2(dy, dx)
        rad = np.hypot(dx, dy)
        # 14 radial triangular shards erupting from center
        sector = np.floor((ang + math.pi) / (2.0 * math.pi) * 14.0).astype(np.int32) % 14
        rng = np.random.default_rng(7)
        delay = rng.random(14)[sector] * 0.28
        reach = np.clip((g - delay) / 0.72, 0.0, 1.0) * 1.35
        mask = _smoothstep(reach + 0.03, reach - 0.03, rad)
        crack = np.exp(-(((np.abs(rad - reach)) / 0.022) ** 2)) * (g > 0.04) * (g < 0.96)
        out = _set_alpha(layer, mask)
        return _screen_rgb(out, np.repeat(np.uint8(np.clip(crack * 235, 0, 255))[..., None], 3, axis=2))

    # --- 6. ink-wipe ---
    if name == "ink-wipe":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        n = _noise_field(42, sw, sh)
        diag = x * 0.72 + y * 0.28
        front = diag + 0.28 * (n - 0.5)
        thr = -0.18 + 1.36 * g
        mask = _smoothstep(thr + 0.035, thr - 0.035, front)
        # Crisp dark ink rim along wet edge
        rim = np.exp(-(((front - thr) / 0.042) ** 2)) * math.sin(math.pi * g)
        out = layer.copy()
        rim_full = cv.resize(rim, (lw, lh), interpolation=cv.INTER_LINEAR)[..., None]
        out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * (1.0 - 0.72 * rim_full), 0, 255).astype(np.uint8)
        return _set_alpha(out, mask)

    # --- 7. smoke-wipe ---
    if name == "smoke-wipe":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        n1 = _noise_field(19, sw, sh)
        n2 = _noise_field(73, sw, sh)
        field = x * 0.65 + (0.6 * n1 + 0.4 * n2 - 0.5) * 0.65
        thr = -0.28 + 1.56 * g
        mask = _smoothstep(thr + 0.16, thr - 0.12, field)
        mist = np.exp(-(((field - thr) / 0.14) ** 2)) * math.sin(math.pi * g)
        tint = np.stack([mist * 165, mist * 172, mist * 188], axis=-1).astype(np.uint8)
        return _screen_rgb(_set_alpha(layer, mask), tint)

    # --- 8. fire-wipe ---
    if name == "fire-wipe":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        n1 = _noise_field(55, sw, sh)
        n2 = _noise_field(91, sw, sh)
        # Flames sweep left -> right with upward flickering tongues
        field = x * 0.78 + (0.55 * n1 + 0.45 * n2 - 0.5) * 0.52 - 0.08 * np.sin(y * 18.0 + u * 8.0)
        thr = -0.24 + 1.48 * g
        mask = _smoothstep(thr + 0.08, thr - 0.04, field)
        ember = np.exp(-(((field - thr) / 0.095) ** 2)) * math.sin(math.pi * g)
        flame = np.stack([ember * 255, ember * 145, ember * 28], axis=-1).astype(np.uint8)
        return _screen_rgb(_set_alpha(layer, mask), flame)

    # --- 9. water-ripple ---
    if name == "water-ripple":
        m = math.sin(math.pi * g)
        sw, sh = max(16, lw // 4), max(16, lh // 4)
        gx, gy = np.meshgrid(np.linspace(0, lw - 1, sw, dtype=np.float32), np.linspace(0, lh - 1, sh, dtype=np.float32))
        dx, dy = gx - lw * 0.5, gy - lh * 0.5
        r = np.hypot(dx, dy) / max(lh, 1) + 1e-4
        wave = np.sin(26.0 * r - 10.0 * u) * np.exp(-1.1 * r) * 0.048 * m
        nx = cv.resize(gx + dx * wave / r, (lw, lh), interpolation=cv.INTER_LINEAR)
        ny = cv.resize(gy + dy * wave / r, (lw, lh), interpolation=cv.INTER_LINEAR)
        out = cv.remap(layer, nx, ny, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.22, 0.78, u))
        return out

    # --- 10. lens-flare-wipe ---
    if name == "lens-flare-wipe":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.32, 0.68, u))
        sw, sh, x, y = _grid_small(lw, lh, 4)
        fx = -0.15 + 1.30 * g
        d = np.hypot((x - fx) * (lw / max(lh, 1)), y - 0.45)
        core = np.exp(-((d / 0.22) ** 2)) + 0.75 * np.exp(-(((y - 0.45) / 0.06) ** 2)) * np.exp(-(((x - fx) / 0.48) ** 2))
        k = np.clip(core * 0.85 * math.sin(math.pi * g), 0.0, 0.92)
        light = np.stack([k * 255, k * 218, k * 155], axis=-1).astype(np.uint8)
        return _screen_rgb(layer, light)

    # --- 11. light-streak ---
    if name == "light-streak":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.35, 0.65, u))
        sw, sh, x, y = _grid_small(lw, lh, 4)
        pos = x * 0.82 + y * 0.57
        center = -0.25 + 1.85 * g
        beam = np.exp(-(((pos - center) / 0.14) ** 2)) * math.sin(math.pi * g)
        light = np.stack([beam * 225, beam * 240, beam * 255], axis=-1).astype(np.uint8)
        return _screen_rgb(layer, light)

    # --- 12. film-roll ---
    if name == "film-roll":
        shift = g * lh
        if not incoming:
            out = _warp(layer, 1.0, 0.0, 0.0, -shift)
            return _line_blur(out, 0.18 * sp * lh, horizontal=False)
        out = _warp(layer, 1.0, 0.0, 0.0, lh - shift)
        out = _line_blur(out, 0.18 * sp * lh, horizontal=False)
        cut_y = int(round(lh - shift))
        mask = np.zeros((lh, lw), np.float32)
        if cut_y < lh:
            mask[max(0, cut_y) :, :] = 1.0
        # Narrow film-frame border line right along the roll seam (not a full black frame!)
        bar = max(2, lh // 36)
        b0, b1 = max(0, cut_y - bar // 2), min(lh, cut_y + bar // 2 + 1)
        if b1 > b0:
            out = out.copy()
            out[b0:b1, :, :3] = 22
            mask[b0:b1, :] = 1.0
        return _set_alpha(out, mask)

    # --- 13. vhs-rewind ---
    if name == "vhs-rewind":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.32, 0.68, u))
        m = math.sin(math.pi * g)
        shift = int((-1 if not incoming else 1) * (1.0 - g if incoming else g) * 0.22 * lw)
        out = _warp(layer, 1.0 + 0.04 * m, 0.0, shift, 0.0).copy()
        # Horizontal tracking noise bands + chroma offset
        d = max(1, int(0.025 * m * lw))
        out[:, :, 0] = np.roll(out[:, :, 0], d, axis=1)
        out[:, :, 2] = np.roll(out[:, :, 2], -d, axis=1)
        rng = np.random.default_rng(int(u * 25) + 5)
        for _ in range(4):
            y0 = int(rng.random() * max(1, lh - 3))
            bh = max(2, int(0.045 * lh))
            out[y0 : min(lh, y0 + bh)] = np.roll(out[y0 : min(lh, y0 + bh)], int((rng.random() - 0.5) * 0.14 * m * lw), axis=1)
        return _line_blur(out, 0.08 * sp * lw, horizontal=True)

    # --- 14. tv-channel ---
    if name == "tv-channel":
        m = math.sin(math.pi * g)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.42, 0.58, u))
        # Quick vertical hop + narrow snow band
        dy = (0.18 * g if not incoming else -0.18 * (1.0 - g)) * lh
        out = _warp(layer, 1.0 + 0.05 * m, 0.0, 0.0, dy).copy()
        rng = np.random.default_rng(int(u * 30) + 19)
        band_y = int(((u * 1.4) % 1.0) * max(1, lh - 4))
        bh = max(3, int(0.14 * m * lh))
        y0, y1 = max(0, band_y - bh // 2), min(lh, band_y + bh // 2 + 1)
        if y1 > y0 and m > 0.1:
            snow = rng.integers(80, 230, (y1 - y0, lw), dtype=np.uint8)
            out[y0:y1, :, :3] = cv.addWeighted(out[y0:y1, :, :3], 1.0 - 0.65 * m, np.repeat(snow[..., None], 3, 2), 0.65 * m, 0)
        return out

    # --- 15. pixelate ---
    if name == "pixelate":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.32, 0.68, u))
        m = math.sin(math.pi * g) ** 1.15
        block = max(1, int(round(1 + m * 0.12 * lh)))
        if block <= 1:
            return layer
        sw, sh = max(2, lw // block), max(2, lh // block)
        s = cv.resize(layer, (sw, sh), interpolation=cv.INTER_AREA)
        return cv.resize(s, (lw, lh), interpolation=cv.INTER_NEAREST)

    # --- 16. mosaic ---
    if name == "mosaic":
        if not incoming:
            return layer
        cols, rows_ = 8, 5
        sw, sh = cols, rows_
        xx, yy = np.meshgrid(np.linspace(0, 1, cols, dtype=np.float32), np.linspace(0, 1, rows_, dtype=np.float32))
        rng = np.random.default_rng(23)
        order = (xx * 0.5 + yy * 0.35 + rng.random((rows_, cols)) * 0.28).astype(np.float32)
        order = (order - order.min()) / max(float(order.max() - order.min()), 1e-5)
        mask_small = np.clip((g * 1.18 - order) / 0.14, 0.0, 1.0)
        mask = cv.resize(mask_small, (lw, lh), interpolation=cv.INTER_NEAREST)
        return _set_alpha(layer, mask)

    # --- 17. radial-wipe ---
    if name == "radial-wipe":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        rad = np.hypot((x - 0.5) * (lw / max(lh, 1)), y - 0.5)
        max_r = math.hypot(0.5 * (lw / max(lh, 1)), 0.5)
        reach = g * (max_r + 0.12)
        mask = _smoothstep(reach + 0.04, reach - 0.04, rad)
        return _set_alpha(layer, mask)

    # --- 18. clock-wipe ---
    if name == "clock-wipe":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        # Angle clockwise from 12 o'clock, normalized 0..1
        ang = np.arctan2(x - 0.5, -(y - 0.5))
        frac = ((ang + 2.0 * math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
        thr = g * 1.06 - 0.03
        mask = _smoothstep(thr + 0.025, thr - 0.025, frac)
        return _set_alpha(layer, mask)

    # --- 19. iris-in ---
    if name == "iris-in":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        rad = np.hypot((x - 0.5) * (lw / max(lh, 1)), y - 0.5)
        max_r = math.hypot(0.5 * (lw / max(lh, 1)), 0.5)
        reach = g * (max_r + 0.06)
        mask = _smoothstep(reach + 0.018, reach - 0.018, rad)
        return _set_alpha(layer, mask)

    # --- 20. iris-out ---
    if name == "iris-out":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        rad = np.hypot((x - 0.5) * (lw / max(lh, 1)), y - 0.5)
        max_r = math.hypot(0.5 * (lw / max(lh, 1)), 0.5)
        hole = (1.0 - g) * (max_r + 0.06)
        # Incoming closes inward from outer frame over outgoing (zero black!)
        mask = _smoothstep(hole - 0.018, hole + 0.018, rad)
        return _set_alpha(layer, mask)

    # --- 21. split-slide ---
    if name == "split-slide":
        if not incoming:
            return layer
        half = lh // 2
        out = np.zeros_like(layer)
        dx = int(round((1.0 - g) * lw))
        # Top half slides in from left, bottom half slides in from right
        if dx < lw:
            out[:half, : lw - dx] = layer[:half, dx:]
            out[half:, dx:] = layer[half:, : lw - dx]
        return _line_blur(out, 0.14 * sp * lw, horizontal=True)

    # --- 22. barn-doors ---
    if name == "barn-doors":
        if not incoming:
            return layer
        sw, sh, x, _ = _grid_small(lw, lh, 4)
        dist = np.abs(x - 0.5) * 2.0
        thr = g * 1.06 - 0.03
        mask = _smoothstep(thr + 0.015, thr - 0.015, dist)
        seam = np.exp(-(((dist - thr) / 0.028) ** 2)) * math.sin(math.pi * g)
        out = _set_alpha(layer, mask)
        return _screen_rgb(out, np.repeat(np.uint8(seam * 150)[..., None], 3, axis=2))

    # --- 23. venetian ---
    if name == "venetian":
        if not incoming:
            return layer
        n = 10
        sw, sh, _, y = _grid_small(lw, lh, 4)
        local = (y * n) % 1.0
        dist = np.abs(local - 0.5) * 2.0
        thr = g * 1.12 - 0.06
        mask = _smoothstep(thr + 0.04, thr - 0.04, dist)
        return _set_alpha(layer, mask)

    # --- 24. zoom-through-cut ---
    if name == "zoom-through-cut":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.36, 0.64, u))
            z = 0.55 + 0.45 * g
            return _radial_blur(_warp(layer, max(0.55, 1.0 + 0.55 * (1.0 - g))), 0.28 * sp)
        z = 1.0 + 1.45 * g**1.8
        return _radial_blur(_warp(layer, z), 0.34 * sp)

    # --- 25. dolly-push ---
    if name == "dolly-push":
        shift = g if not incoming else g - 1.0
        z = 1.0 + 0.14 * math.sin(math.pi * g)
        out = _warp(layer, z, 0.0, -shift * lw, 0.0)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.35, 0.65, u))
        return _line_blur(out, 0.16 * sp * lw, horizontal=True)

    # --- 26. shutter ---
    if name == "shutter":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        # Diagonal sweeping shutter blade + subtle light flash edge
        diag = x * 0.85 + y * 0.15
        thr = -0.05 + 1.10 * g
        mask = _smoothstep(thr + 0.015, thr - 0.015, diag)
        bar = np.exp(-(((diag - thr) / 0.03) ** 2)) * math.sin(math.pi * g)
        out = _set_alpha(layer, mask)
        return _screen_rgb(out, np.repeat(np.uint8(np.clip(bar * 220, 0, 255))[..., None], 3, axis=2))

    # --- 27. glitch-slice ---
    if name == "glitch-slice":
        if not incoming:
            return layer
        n = 14
        rng = np.random.default_rng(31)
        order = rng.random(n) * 0.65
        out = np.zeros_like(layer)
        sh_row = lh / n
        m = math.sin(math.pi * g)
        for i in range(n):
            y0, y1 = int(round(i * sh_row)), int(round((i + 1) * sh_row))
            if y1 <= y0:
                continue
            local = max(0.0, min(1.0, (g - order[i] * 0.55) / 0.45))
            if local <= 0.01:
                continue
            dx = int((1.0 - local) * (1 if i % 2 else -1) * 0.35 * lw)
            part = layer[y0:y1].copy()
            if dx:
                part = np.roll(part, dx, axis=1)
            d_rgb = int(0.025 * (1.0 - local) * m * lw)
            if d_rgb:
                part[:, :, 0] = np.roll(part[:, :, 0], d_rgb, axis=1)
                part[:, :, 2] = np.roll(part[:, :, 2], -d_rgb, axis=1)
            out[y0:y1] = part
        return out

    # --- 28. datamosh-cut ---
    if name == "datamosh-cut":
        m = math.sin(math.pi * g)
        if not incoming:
            return _warp(layer, 1.0, 0.0, -0.05 * g * lw, 0.0)
        bs = max(8, lh // 14)
        gx, gy = max(2, lw // bs), max(2, lh // bs)
        rng = np.random.default_rng(77)
        order = rng.random((gy, gx)).astype(np.float32)
        mask_s = (g * 1.15 > order).astype(np.float32)
        mask = cv.resize(mask_s, (lw, lh), interpolation=cv.INTER_NEAREST)
        out = _warp(layer, 1.0, 0.0, int(0.08 * (1.0 - g) * lw), int(0.02 * m * lh))
        return _set_alpha(out, mask)

    # --- 29. rgb-tear ---
    if name == "rgb-tear":
        m = math.sin(math.pi * g)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.32, 0.68, u))
        out = layer.copy()
        d = int(0.08 * m * lw)
        if d:
            out[:, :, 0] = np.roll(out[:, :, 0], d, axis=1)
            out[:, :, 2] = np.roll(out[:, :, 2], -d, axis=1)
        rng = np.random.default_rng(int(u * 20) + 11)
        for _ in range(5):
            y0 = int(rng.random() * max(1, lh - 3))
            bh = max(2, int(0.055 * lh))
            out[y0 : min(lh, y0 + bh), :, 0] = np.roll(out[y0 : min(lh, y0 + bh), :, 0], int((rng.random() - 0.5) * 0.14 * m * lw), axis=1)
        return _line_blur(out, 0.06 * sp * lw, horizontal=True)

    # --- 30. shake-cut ---
    if name == "shake-cut":
        m = math.sin(math.pi * g)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.38, 0.62, u))
        rng = np.random.default_rng(int(u * 36) + 3)
        dx = (rng.random() - 0.5) * 0.14 * m * lw
        dy = (rng.random() - 0.5) * 0.10 * m * lh
        turn = (rng.random() - 0.5) * 5.0 * m
        out = _warp(layer, 1.0 + 0.18 * m, turn, dx, dy)
        return _line_blur(out, 0.09 * sp * lw, horizontal=True)

    # --- 31. speed-ramp-cut ---
    if name == "speed-ramp-cut":
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.36, 0.64, u))
        # Sharp fast surge in middle, smooth coast at both ends
        zoom = 1.0 + 0.52 * sp
        shift = (0.28 * g if not incoming else -0.28 * (1.0 - g)) * lw
        out = _warp(layer, zoom, 0.0, shift, 0.0)
        return _radial_blur(_line_blur(out, 0.18 * sp * lw, horizontal=True), 0.16 * sp)

    # --- 32. blur-slide ---
    if name == "blur-slide":
        m = math.sin(math.pi * g)
        shift = (-g if not incoming else 1.0 - g) * lw * 0.75
        out = _warp(layer, 1.0 + 0.08 * m, 0.0, shift, 0.0)
        out = _line_blur(out, 0.24 * sp * lw, horizontal=True)
        if m > 0.05:
            out = cv.GaussianBlur(out, (0, 0), max(0.5, 0.015 * m * lh))
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.28, 0.72, u))
        return out

    # --- 33. spin-zoom ---
    if name == "spin-zoom":
        m = math.sin(math.pi * g)
        way = -1.0 if not incoming else 1.0
        deg = way * 110.0 * (g if not incoming else 1.0 - g)
        aspect = max(lw / max(lh, 1), lh / max(lw, 1))
        rad = abs(math.radians(deg))
        cover = abs(math.cos(rad)) + aspect * abs(math.sin(rad))
        zoom = max(1.0 + 0.45 * m, cover)
        if incoming:
            c["opacity"] = c.get("opacity", 1.0) * float(_smoothstep(0.36, 0.64, u))
        return _turn_blur(_warp(layer, zoom, deg), 24.0 * sp)

    # --- 34. tilt-shift-wipe ---
    if name == "tilt-shift-wipe":
        if not incoming:
            return layer
        sw, sh, _, y = _grid_small(lw, lh, 4)
        thr = -0.18 + 1.36 * g
        mask = _smoothstep(thr + 0.14, thr - 0.14, y)
        blurred = cv.GaussianBlur(layer, (0, 0), max(1.0, 0.025 * lh))
        band = np.exp(-(((y - thr) / 0.18) ** 2))
        band_f = cv.resize(band, (lw, lh), interpolation=cv.INTER_LINEAR)[..., None]
        out = np.uint8(np.clip(layer.astype(np.float32) * (1.0 - band_f) + blurred.astype(np.float32) * band_f, 0, 255))
        return _set_alpha(out, mask)

    # --- 35. mirror-flip ---
    if name == "mirror-flip":
        # Outgoing narrows horizontally to center seam [0..0.5], incoming unfolds [0.5..1.0]
        if not incoming:
            if u >= 0.5:
                # Hold darkened stretched center sliver under incoming so never a black flash
                return _warp(layer, 1.02)
            sx = max(0.06, math.cos(u * math.pi))
            out = _warp(layer, 1.0, 0.0, 0.0, 0.0, sx=sx)
            half = int(round(lw * sx * 0.5))
            base = (layer[:, :, :3].astype(np.float32) * 0.55).astype(np.uint8)
            x0, x1 = max(0, lw // 2 - half), min(lw, lw // 2 + half)
            res = layer.copy()
            res[:, :, :3] = base
            if x1 > x0:
                res[:, x0:x1, :3] = out[:, x0:x1, :3]
            return res
        if u < 0.5:
            return _set_alpha(layer, np.zeros((lh, lw), np.float32))
        sx = max(0.06, math.cos((1.0 - u) * math.pi))
        out = _warp(layer, 1.0, 0.0, 0.0, 0.0, sx=sx)
        half = int(round(lw * sx * 0.5))
        mask = np.zeros((lh, lw), np.float32)
        mask[:, max(0, lw // 2 - half) : min(lw, lw // 2 + half)] = 1.0
        return _set_alpha(out, mask)

    # --- 36. vertical-roll-cut ---
    if name == "vertical-roll-cut":
        shift = g * lh
        if incoming:
            out = _warp(layer, 1.0, 0.0, 0.0, lh - shift)
            mask = np.zeros((lh, lw), np.float32)
            cut_y = int(round(lh - shift))
            if cut_y < lh:
                mask[max(0, cut_y) :, :] = 1.0
            out = _line_blur(out, 0.22 * sp * lh, horizontal=False)
            return _set_alpha(out, mask)
        out = _warp(layer, 1.0, 0.0, 0.0, -shift)
        return _line_blur(out, 0.22 * sp * lh, horizontal=False)

    # --- 37. ink-bleed ---
    if name == "ink-bleed":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        n = _noise_field(67, sw, sh)
        centers = ((0.24, 0.35), (0.68, 0.30), (0.50, 0.68), (0.18, 0.78), (0.84, 0.72))
        dmin = np.full((sh, sw), 9.0, np.float32)
        for cx, cy in centers:
            d = np.hypot((x - cx) * (lw / max(lh, 1)), y - cy)
            dmin = np.minimum(dmin, d)
        field = dmin + (n - 0.5) * 0.28
        reach = g * 1.15 - 0.05
        mask = _smoothstep(reach + 0.04, reach - 0.03, field)
        rim = np.exp(-(((field - reach) / 0.04) ** 2)) * math.sin(math.pi * g)
        out = layer.copy()
        rim_f = cv.resize(rim, (lw, lh), interpolation=cv.INTER_LINEAR)[..., None]
        out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * (1.0 - 0.68 * rim_f), 0, 255).astype(np.uint8)
        return _set_alpha(out, mask)

    # --- 38. petal-sweep ---
    if name == "petal-sweep":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        diag = x * 0.75 + y * 0.25
        thr = -0.15 + 1.30 * g
        mask = _smoothstep(thr + 0.06, thr - 0.05, diag)
        out = _set_alpha(layer, mask)
        # Draw soft pink drifting blossom petals along the sweep front
        petal_rgb = np.zeros((lh, lw, 3), np.uint8)
        rng = np.random.default_rng(41)
        for _ in range(36):
            px_rel = thr + (rng.random() - 0.5) * 0.22
            py_rel = rng.random()
            # Map back along diagonal front
            px = int((px_rel - py_rel * 0.25) / 0.75 * lw)
            py = int(py_rel * lh)
            if -20 <= px < lw + 20 and -20 <= py < lh + 20:
                rx = max(3, int((0.012 + 0.018 * rng.random()) * lh))
                ry = max(2, int(rx * 0.55))
                cv.ellipse(petal_rgb, (px, py), (rx, ry), int(rng.random() * 180), 0, 360, (255, 195, 222), -1, cv.LINE_AA)
        petal_rgb = cv.GaussianBlur(petal_rgb, (0, 0), max(0.8, 0.004 * lh))
        return _screen_rgb(out, petal_rgb)

    # --- 39. lightning-cut ---
    if name == "lightning-cut":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        # Deterministic jagged vertical bolt sweeping left -> right
        rng = np.random.default_rng(93)
        seg = np.cumsum(rng.normal(0.0, 0.04, sh)).astype(np.float32)
        seg = (seg - seg.mean()) * 0.85
        front = x + seg[:, None]
        thr = -0.10 + 1.20 * g
        mask = _smoothstep(thr + 0.025, thr - 0.025, front)
        bolt = np.exp(-(((front - thr) / 0.022) ** 2)) * math.sin(math.pi * g)
        halo = np.exp(-(((front - thr) / 0.08) ** 2)) * math.sin(math.pi * g)
        glow = np.stack([
            np.clip((bolt * 255 + halo * 115), 0, 255),
            np.clip((bolt * 255 + halo * 175), 0, 255),
            np.clip((bolt * 255 + halo * 255), 0, 255),
        ], axis=-1).astype(np.uint8)
        return _screen_rgb(_set_alpha(layer, mask), glow)

    # --- 40. shadow-sweep ---
    if name == "shadow-sweep":
        if not incoming:
            return layer
        sw, sh, x, y = _grid_small(lw, lh, 4)
        diag = x * 0.82 + y * 0.18
        thr = -0.18 + 1.36 * g
        mask = _smoothstep(thr + 0.08, thr - 0.08, diag)
        band = np.exp(-(((diag - thr) / 0.14) ** 2)) * math.sin(math.pi * g)
        band_f = cv.resize(band, (lw, lh), interpolation=cv.INTER_LINEAR)[..., None]
        out = layer.copy()
        # Soft dark shadow sweep (keeps brightness >= ~0.25 so never a black frame!)
        out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * (1.0 - 0.72 * band_f), 0, 255).astype(np.uint8)
        return _set_alpha(out, mask)

    return layer
