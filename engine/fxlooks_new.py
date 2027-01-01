"""Sixteen hue-aware colour looks for HyperCut, plus 33-point .cube LUT baking.

Every look transforms RGB in [0, 1] with separate hue weighting, skin-tone protection,
vibrance (pale colours gain more saturation than strong ones), balanced highlights,
and lifted/clean shadows so blacks do not crush. All looks are authored in code here.
"""

from pathlib import Path
import numpy as np

from .fx import ALL, LOOKS, Effect, curve, grey, look

# ---------------------------------------------------------------- hue-aware helpers


def _rgb_to_hsv_parts(x):
    """Vectorized hue (0..360 deg), saturation (0..1), value (0..1) for float32 RGB."""
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    d = v - lo
    s = np.where(v > 1e-6, d / np.maximum(v, 1e-6), 0.0)
    safe_d = np.maximum(d, 1e-6)
    h = np.zeros_like(v)
    mr = (v == r) & (d > 1e-6)
    mg = (v == g) & (d > 1e-6) & (~mr)
    mb = (d > 1e-6) & (~mr) & (~mg)
    h[mr] = ((g[mr] - b[mr]) / safe_d[mr]) % 6.0
    h[mg] = (b[mg] - r[mg]) / safe_d[mg] + 2.0
    h[mb] = (r[mb] - g[mb]) / safe_d[mb] + 4.0
    return (h * 60.0).astype(np.float32), s.astype(np.float32), v.astype(np.float32)


def _hue_weight(h, center, width):
    """Smooth cosine bell weight in [0, 1] around target hue in degrees."""
    dist = np.abs(((h - center + 180.0) % 360.0) - 180.0)
    t = np.clip(1.0 - dist / max(width, 1.0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _hue_shift_rgb(x, delta_deg):
    """Rotate RGB around the neutral (1,1,1) axis by delta_deg (array or float)."""
    rad = np.deg2rad(delta_deg).astype(np.float32)
    c = np.cos(rad)
    s = np.sin(rad)
    k = np.float32(1.0 / 3.0)
    sq = np.float32(np.sqrt(1.0 / 3.0))
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    m00 = c + (1.0 - c) * k
    m01 = k * (1.0 - c) - sq * s
    m02 = k * (1.0 - c) + sq * s
    m10 = k * (1.0 - c) + sq * s
    m11 = c + (1.0 - c) * k
    m12 = k * (1.0 - c) - sq * s
    m20 = k * (1.0 - c) - sq * s
    m21 = k * (1.0 - c) + sq * s
    m22 = c + (1.0 - c) * k
    return np.stack(
        [
            r * m00 + g * m01 + b * m02,
            r * m10 + g * m11 + b * m12,
            r * m20 + g * m21 + b * m22,
        ],
        axis=-1,
    ).astype(np.float32)


def _vibrance(x, amount, s=None):
    """Boost pale tones more than already saturated ones."""
    if s is None:
        v = x.max(-1)
        lo = x.min(-1)
        s = (v - lo) / np.maximum(v, 1e-5)
    y = grey(x)
    gain = 1.0 + amount * (1.0 - np.clip(s, 0.0, 1.0)) ** 1.35
    return y + (x - y) * gain[..., None]


def _skin_mask(h, s, v):
    """Soft weight for natural human skin hues (~8..46 deg, moderate sat/value)."""
    hw = _hue_weight(h, 25.0, 26.0)
    sw = np.clip((s - 0.06) / 0.14, 0.0, 1.0) * np.clip((0.88 - s) / 0.3, 0.0, 1.0)
    vw = np.clip((v - 0.12) / 0.15, 0.0, 1.0) * np.clip((1.0 - v) / 0.12 + 0.35, 0.0, 1.0)
    return (hw * sw * vw).astype(np.float32)


def _split_tone(x, sh_tint, mid_tint, hi_tint, strength=1.0):
    """Apply zero-mean colour tints to shadows, mids, and highlights smoothly."""
    y = (x @ np.float32([0.299, 0.587, 0.114]))[..., None]
    sh_w = (1.0 - y) ** 2.2
    hi_w = y**2.2
    mid_w = np.clip(4.0 * y * (1.0 - y), 0.0, 1.0) ** 1.3
    st = np.float32(sh_tint)
    mt = np.float32(mid_tint)
    ht = np.float32(hi_tint)
    st = st - st.mean()
    mt = mt - mt.mean()
    ht = ht - ht.mean()
    return x + strength * (sh_w * st + mid_w * mt + hi_w * ht)


def _soft_roll(x, black_floor=0.012, white_ceil=0.985, power=0.35, shoulder=0.14):
    """Balanced S-curve with gentle shadow floor and highlight shoulder (no clipped blacks/whites)."""
    z = curve(np.clip(x, 0.0, 1.0), power, black_floor, 1.0)
    # Soft highlight rolloff above 0.72
    over = np.maximum(z - 0.72, 0.0) / 0.28
    rolled = 0.72 + (white_ceil - 0.72) * (over / (1.0 + shoulder * over * over))
    # Ensure monotonic compression at top
    top = 0.72 + (white_ceil - 0.72) * (1.0 / (1.0 + shoulder))
    scale = (white_ceil - 0.72) / max(top - 0.72, 1e-5)
    hi = 0.72 + (rolled - 0.72) * scale
    return np.where(z > 0.72, np.minimum(hi, white_ceil), z).astype(np.float32)


def _grade(
    x,
    *,
    hue_shifts=(),
    sat_bands=(),
    vibrance=0.22,
    sh_tint=(0.0, 0.0, 0.0),
    mid_tint=(0.0, 0.0, 0.0),
    hi_tint=(0.0, 0.0, 0.0),
    tint_k=0.18,
    skin_keep=0.65,
    power=0.32,
    black_floor=0.018,
    white_ceil=0.982,
    exposure=1.0,
):
    """General hue-aware look engine with skin protection and balanced tonal ends."""
    orig = np.clip(x.astype(np.float32), 0.0, 1.0)
    h, s, v = _rgb_to_hsv_parts(orig)
    skin = _skin_mask(h, s, v)

    # 1. Selective hue shifts (attenuated gently on skin)
    delta = np.zeros_like(h)
    for center, width, deg in hue_shifts:
        delta += _hue_weight(h, center, width) * deg
    if np.any(delta):
        shifted = _hue_shift_rgb(orig, delta * (1.0 - 0.7 * skin_keep * skin))
    else:
        shifted = orig

    # 2. Vibrance + per-band saturation multipliers
    out = _vibrance(shifted, vibrance, s)
    if sat_bands:
        mul = np.ones_like(h)
        for center, width, factor in sat_bands:
            mul *= 1.0 + _hue_weight(h, center, width) * (factor - 1.0)
        g = grey(out)
        out = g + (out - g) * mul[..., None]

    # 3. Exposure and tonal curve with protected black floor and highlight shoulder
    out = np.clip(out * exposure, 0.0, 1.0)
    out = _soft_roll(out, black_floor=black_floor, white_ceil=white_ceil, power=power)

    # 4. Split-toning (keep skin clean by damping tint shift on skin hues)
    toned = _split_tone(out, sh_tint, mid_tint, hi_tint, strength=tint_k)
    if skin_keep > 0:
        w = (skin * skin_keep)[..., None]
        # Allow a tiny fraction of warm/cool feel so skin blends naturally into the grade
        skin_base = _split_tone(out, sh_tint, mid_tint, hi_tint, strength=tint_k * 0.25)
        out = toned * (1.0 - w) + skin_base * w
    else:
        out = toned

    # 5. Soft final bounds keeping crisp dynamic range without hard clipping blacks
    y = grey(out)
    # Never push shadows below black_floor * 0.7 unless very dark input
    low_lift = np.clip(black_floor * 0.65 - y, 0.0, black_floor) * (1.0 - np.clip(y * 8.0, 0.0, 1.0))
    out = out + low_lift
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- 16 new looks


def amber_film(x):
    return _grade(
        x,
        hue_shifts=((50, 35, -10), (110, 48, -20), (210, 50, -18)),
        sat_bands=((35, 38, 1.28), (210, 42, 0.80), (115, 42, 0.90)),
        vibrance=0.34,
        sh_tint=(0.08, 0.04, -0.10),
        mid_tint=(0.09, 0.05, -0.08),
        hi_tint=(0.16, 0.10, -0.14),
        tint_k=0.72,
        skin_keep=0.68,
        power=0.36,
        black_floor=0.025,
        white_ceil=0.975,
        exposure=1.03,
    )


def leaf_film(x):
    return _grade(
        x,
        hue_shifts=((115, 50, 26), (58, 32, 18), (210, 50, -24)),
        sat_bands=((135, 50, 1.38), (195, 45, 1.18), (25, 30, 0.90)),
        vibrance=0.30,
        sh_tint=(-0.14, 0.12, 0.06),
        mid_tint=(-0.09, 0.09, 0.04),
        hi_tint=(0.02, 0.07, 0.02),
        tint_k=0.80,
        skin_keep=0.78,
        power=0.30,
        black_floor=0.024,
        white_ceil=0.972,
        exposure=1.02,
    )


def teal_blood(x):
    return _grade(
        x,
        hue_shifts=((205, 55, -24), (10, 28, -8), (58, 32, -18), (115, 42, 26)),
        sat_bands=((190, 48, 1.34), (355, 34, 1.48), (115, 38, 0.50), (55, 28, 0.58)),
        vibrance=0.26,
        sh_tint=(-0.22, 0.08, 0.14),
        mid_tint=(-0.12, 0.06, 0.08),
        hi_tint=(0.14, -0.05, -0.08),
        tint_k=0.86,
        skin_keep=0.72,
        power=0.48,
        black_floor=0.020,
        white_ceil=0.975,
        exposure=0.98,
    )


def sunset_orange(x):
    return _grade(
        x,
        hue_shifts=((45, 40, -16), (205, 50, 32), (330, 36, 14)),
        sat_bands=((25, 38, 1.42), (335, 34, 1.24), (210, 42, 0.72), (120, 42, 0.60)),
        vibrance=0.34,
        sh_tint=(0.06, -0.08, 0.14),
        mid_tint=(0.18, 0.04, -0.14),
        hi_tint=(0.24, 0.08, -0.18),
        tint_k=0.82,
        skin_keep=0.66,
        power=0.38,
        black_floor=0.022,
        white_ceil=0.978,
        exposure=1.02,
    )


def moody_blue(x):
    return _grade(
        x,
        hue_shifts=((215, 55, 8), (115, 48, 30), (45, 30, -10)),
        sat_bands=((215, 52, 1.32), (28, 36, 0.62), (115, 44, 0.42)),
        vibrance=0.14,
        sh_tint=(-0.18, -0.02, 0.22),
        mid_tint=(-0.12, -0.01, 0.16),
        hi_tint=(-0.06, 0.02, 0.10),
        tint_k=0.90,
        skin_keep=0.72,
        power=0.44,
        black_floor=0.024,
        white_ceil=0.942,
        exposure=0.92,
    )


def bleach_bypass(x):
    """Retained-silver look with clean highlights, low sat, and crisp mid contrast (never crushed)."""
    orig = np.clip(x.astype(np.float32), 0.0, 1.0)
    h, s, v = _rgb_to_hsv_parts(orig)
    skin = _skin_mask(h, s, v)
    lum = grey(orig)
    soft_s = _soft_roll(lum, black_floor=0.028, white_ceil=0.972, power=0.72, shoulder=0.18)
    vib = _vibrance(orig, 0.18, s)
    desat = lum + (vib - lum) * (0.28 + 0.22 * skin[..., None])
    out = desat * 0.62 + soft_s * 0.38
    out = _split_tone(out, (-0.04, 0.01, 0.06), (0.0, 0.01, 0.02), (0.04, 0.03, -0.02), 0.45)
    return np.clip(out, 0.022, 1.0).astype(np.float32)


def vhs_warm(x):
    return _grade(
        x,
        hue_shifts=((48, 38, -12), (120, 46, -18), (215, 48, -22)),
        sat_bands=((25, 42, 1.12), (220, 48, 0.60), (120, 42, 0.72)),
        vibrance=0.18,
        sh_tint=(0.14, 0.02, 0.08),
        mid_tint=(0.12, 0.05, -0.06),
        hi_tint=(0.15, 0.09, -0.10),
        tint_k=0.70,
        skin_keep=0.68,
        power=-0.10,
        black_floor=0.078,
        white_ceil=0.915,
        exposure=1.00,
    )


def y2k_chrome(x):
    """Cool silver-cyan chrome sheen with gentle violet lift and clean highlights."""
    orig = np.clip(x.astype(np.float32), 0.0, 1.0)
    h, s, v = _rgb_to_hsv_parts(orig)
    skin = _skin_mask(h, s, v)
    out = _hue_shift_rgb(orig, (_hue_weight(h, 210, 52) * -16 + _hue_weight(h, 305, 42) * 14) * (1.0 - 0.7 * skin))
    out = _vibrance(out, 0.28, s)
    y = grey(out)
    chrome_y = _soft_roll(y, black_floor=0.028, white_ceil=0.986, power=0.66, shoulder=0.22)
    out = grey(out) + (out - grey(out)) * (0.48 + 0.30 * skin[..., None])
    out = np.clip(out + (chrome_y - y) * 0.80, 0.0, 1.0)
    toned = _split_tone(out, (-0.12, 0.03, 0.16), (-0.02, 0.04, 0.10), (0.09, 0.05, 0.12), 0.72)
    w = (skin * 0.68)[..., None]
    return np.clip(toned * (1.0 - w) + out * w, 0.0, 1.0).astype(np.float32)


def dark_academia(x):
    return _grade(
        x,
        hue_shifts=((48, 38, -12), (115, 48, -32), (210, 48, -28)),
        sat_bands=((35, 38, 1.08), (120, 45, 0.42), (210, 48, 0.38)),
        vibrance=0.14,
        sh_tint=(0.11, 0.04, -0.09),
        mid_tint=(0.14, 0.06, -0.11),
        hi_tint=(0.16, 0.10, -0.12),
        tint_k=0.78,
        skin_keep=0.70,
        power=0.40,
        black_floor=0.032,
        white_ceil=0.905,
        exposure=0.90,
    )


def manga_ink(x):
    """Crisp black-and-white manga ink print with clean mid paper tones and no harsh shadow crush."""
    orig = np.clip(x.astype(np.float32), 0.0, 1.0)
    h, s, v = _rgb_to_hsv_parts(orig)
    lum = (
        orig[..., 0] * (0.31 + 0.06 * _hue_weight(h, 25, 30))
        + orig[..., 1] * 0.56
        + orig[..., 2] * (0.13 - 0.03 * _hue_weight(h, 25, 30))
    )
    lum = np.clip(lum, 0.0, 1.0)[..., None]
    toned = _soft_roll(np.repeat(lum, 3, axis=-1), black_floor=0.034, white_ceil=0.968, power=0.72, shoulder=0.16)
    return np.clip(toned * np.float32([1.008, 1.000, 0.980]), 0.0, 1.0).astype(np.float32)


def neon_night(x):
    return _grade(
        x,
        hue_shifts=((205, 50, -20), (305, 45, 16), (130, 38, 30)),
        sat_bands=((190, 48, 1.50), (310, 45, 1.50), (35, 30, 0.94), (110, 35, 0.65)),
        vibrance=0.48,
        sh_tint=(-0.12, 0.02, 0.22),
        mid_tint=(0.08, -0.06, 0.14),
        hi_tint=(0.20, -0.08, 0.16),
        tint_k=0.84,
        skin_keep=0.68,
        power=0.46,
        black_floor=0.020,
        white_ceil=0.982,
        exposure=0.96,
    )


def golden_dust(x):
    return _grade(
        x,
        hue_shifts=((48, 38, -10), (110, 45, -26), (210, 48, -24)),
        sat_bands=((42, 38, 1.28), (210, 48, 0.50), (115, 40, 0.66)),
        vibrance=0.26,
        sh_tint=(0.14, 0.08, -0.10),
        mid_tint=(0.18, 0.11, -0.14),
        hi_tint=(0.22, 0.14, -0.16),
        tint_k=0.84,
        skin_keep=0.70,
        power=0.14,
        black_floor=0.056,
        white_ceil=0.958,
        exposure=1.05,
    )


def ice_blue(x):
    return _grade(
        x,
        hue_shifts=((205, 50, -14), (125, 45, 36), (38, 32, 10)),
        sat_bands=((200, 50, 1.38), (120, 42, 0.45), (30, 32, 0.58)),
        vibrance=0.28,
        sh_tint=(-0.18, 0.06, 0.20),
        mid_tint=(-0.12, 0.06, 0.16),
        hi_tint=(-0.08, 0.05, 0.14),
        tint_k=0.90,
        skin_keep=0.78,
        power=0.26,
        black_floor=0.032,
        white_ceil=0.988,
        exposure=1.06,
    )


def crimson_night(x):
    return _grade(
        x,
        hue_shifts=((18, 32, -16), (345, 32, 6), (215, 48, 16), (115, 42, 34)),
        sat_bands=((355, 38, 1.50), (220, 48, 0.85), (120, 44, 0.34), (60, 30, 0.48)),
        vibrance=0.24,
        sh_tint=(-0.10, -0.04, 0.16),
        mid_tint=(0.14, -0.06, 0.02),
        hi_tint=(0.24, -0.06, -0.04),
        tint_k=0.92,
        skin_keep=0.68,
        power=0.48,
        black_floor=0.020,
        white_ceil=0.962,
        exposure=0.94,
    )


def cotton_candy(x):
    return _grade(
        x,
        hue_shifts=((210, 48, -22), (335, 42, -12), (60, 32, -24), (125, 42, 30)),
        sat_bands=((325, 48, 1.38), (195, 48, 1.34), (115, 40, 0.62)),
        vibrance=0.40,
        sh_tint=(0.04, 0.04, 0.18),
        mid_tint=(0.10, -0.03, 0.12),
        hi_tint=(0.20, -0.02, 0.10),
        tint_k=0.84,
        skin_keep=0.72,
        power=0.08,
        black_floor=0.056,
        white_ceil=0.985,
        exposure=1.06,
    )


def retro_sun(x):
    return _grade(
        x,
        hue_shifts=((48, 36, -14), (110, 45, -28), (210, 48, -34)),
        sat_bands=((28, 40, 1.34), (195, 44, 0.88), (115, 42, 0.78)),
        vibrance=0.34,
        sh_tint=(0.08, 0.05, -0.10),
        mid_tint=(0.14, 0.07, -0.12),
        hi_tint=(0.20, 0.13, -0.16),
        tint_k=0.80,
        skin_keep=0.68,
        power=0.18,
        black_floor=0.052,
        white_ceil=0.952,
        exposure=1.03,
    )


NEW_LOOKS = {
    "amber-film": ("Warm 35mm gold film with clean skin and amber highlights", amber_film),
    "leaf-film": ("Lush jade greens with soft highlights and calm skin", leaf_film),
    "teal-blood": ("Deep teal shadows paired with punchy crimson reds", teal_blood),
    "sunset-orange": ("Glowing tangerine sunset with soft violet shadows", sunset_orange),
    "moody-blue": ("Stormy slate-blue grade with subdued warm tones", moody_blue),
    "bleach-bypass": ("Crisp retained-silver contrast with muted colours", bleach_bypass),
    "vhs-warm": ("Faded warm tape look with soft lifted blacks", vhs_warm),
    "y2k-chrome": ("Cool silver-cyan metallic sheen with clean highlights", y2k_chrome),
    "dark-academia": ("Rich espresso browns, muted greens and warm paper light", dark_academia),
    "manga-ink": ("High-clarity black-and-white print with soft paper white", manga_ink),
    "neon-night": ("Electric cyan and magenta nightlife with deep clean darks", neon_night),
    "golden-dust": ("Hazy sunlit amber haze with lifted warm shadows", golden_dust),
    "ice-blue": ("Crisp frosty blue whites and clear glacial shadows", ice_blue),
    "crimson-night": ("Midnight blue darks sliced by deep velvet crimson", crimson_night),
    "cotton-candy": ("Dreamy pastel pink highlights and soft sky-blue shadows", cotton_candy),
    "retro-sun": ("70s faded amber daylight with warm creamy highlights", retro_sun),
}

for _name, (_about, _fn) in NEW_LOOKS.items():
    LOOKS[_name] = (_about, _fn)
    ALL[_name] = Effect(_name, "look", _about, look(_name), still=True)


def write_cubes(out_dir, size=33, overwrite=False):
    """Bake every look in NEW_LOOKS into a standard 33-point Iridas .cube table."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    g = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    grid_rgb = np.stack([r, gg, b], axis=-1)
    written = []
    for name, (about, fn) in NEW_LOOKS.items():
        path = target / f"{name}.cube"
        if path.exists() and not overwrite:
            continue
        out = np.clip(fn(grid_rgb), 0.0, 1.0).reshape(-1, 3)
        lines = [
            f'TITLE "HyperCut {name}"',
            f"# {about}",
            f"LUT_3D_SIZE {size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in out)
        path.write_text("\n".join(lines) + "\n", encoding="utf8")
        written.append(path)
    return written
