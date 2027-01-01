"""Compositing nodes with explicit inputs and normalized coordinates."""

from functools import lru_cache
import math, json
import cv2 as cv
import numpy as np
from .model import safe
from .visual import matte, rgb

JOINS = "dissolve wipe push whip zoom luma glitch black white spin".split()


def combine(a, b, u, kind):
    if u <= 0:
        return a
    if u >= 1:
        return b
    h, w = a.shape[:2]
    if kind == "wipe":
        return np.where((np.arange(w) < w * u)[None, :, None], b, a)
    if kind in ("push", "whip"):
        i = round(w * u)
        frame = np.concatenate((a[:, i:], b[:, :i]), 1)
        return (
            cv.blur(frame, (max(1, int(w * 0.12 * math.sin(math.pi * u))), 1))
            if kind == "whip"
            else frame
        )
    if kind == "luma":
        weight = np.clip(
            (u * 1.1 - cv.cvtColor(b, cv.COLOR_RGBA2GRAY) / 255) * 10, 0, 1
        )
        return np.uint8(a + (b.astype(float) - a) * weight[:, :, None])
    if kind in ("black", "white"):
        solid = np.full_like(a, 255 if kind == "white" else 0)
        solid[:, :, 3] = 255
        return (
            cv.addWeighted(a, 1 - 2 * u, solid, 2 * u, 0)
            if u < 0.5
            else cv.addWeighted(b, 2 * u - 1, solid, 2 - 2 * u, 0)
        )
    if kind in ("zoom", "spin"):

        def warp(im, v):
            return cv.warpAffine(
                im,
                cv.getRotationMatrix2D(
                    (w * 0.5, h * 0.5), v * 160 if kind == "spin" else 0, 1 + abs(v)
                ),
                (w, h),
                borderMode=cv.BORDER_REFLECT,
            )

        a, b = warp(a, u), warp(b, u - 1)
    if kind == "glitch":
        a = a.copy()
        a[::4] = np.roll(a[::4], int(w * 0.2 * math.sin(27 * u)), axis=1)
    # Crossfade premultiplied colors so transparent sources do not darken.
    A = a[:, :, 3:].astype(np.float32) * (1 - u)
    B = b[:, :, 3:].astype(np.float32) * u
    color = (a[:, :, :3] * A + b[:, :, :3] * B) / np.maximum(A + B, 1e-7)
    return np.uint8(np.clip(np.concatenate((color, A + B), 2) + 0.5, 0, 255))


def bezier(points):
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4 or len(pts) % 3 != 1:
        raise ValueError(
            "Path requires a start followed by control/control/end triples"
        )
    t = np.linspace(0, 1, 81)[:, None]
    return np.vstack(
        [
            (1 - t) ** 3 * a
            + 3 * t * (1 - t) ** 2 * b
            + 3 * t * t * (1 - t) * c
            + t**3 * d
            for a, b, c, d in (pts[i : i + 4] for i in range(0, len(pts) - 1, 3))
        ]
    )


def masks(c, w, h):
    stack = c.get("masks", [])
    if "mask" in c:
        stack = [c, *stack]
    alpha = None
    for m in stack:
        if m["mask"] == "bezier":
            m = {**m, "mask": "polygon", "points": bezier(m["points"])}
        b = matte(m, w, h).astype(np.float32) / 255
        op = m.get("operation", "intersect")
        if alpha is None:
            alpha = 1 - b if op == "subtract" else b
        elif op == "union":
            alpha = np.maximum(alpha, b)
        elif op == "subtract":
            alpha *= 1 - b
        elif op == "xor":
            alpha = alpha + b - 2 * alpha * b
        else:
            alpha *= b
    return alpha


def perspective(layer, c):
    h, w = layer.shape[:2]
    ax, ay = np.radians([c.get("tiltx", 0), c.get("tilty", 0)])
    x, y = np.float32(
        [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]
    ).T
    src = np.float32(np.c_[x + w / 2, y + h / 2])
    z = y * np.sin(ax) * np.cos(ay) - x * np.sin(ay)
    d = max(w, h) * 1.8
    k = d / (d + z)
    target = np.float32(
        np.c_[
            (x * np.cos(ay) + y * np.sin(ax) * np.sin(ay)) * k + w / 2,
            y * np.cos(ax) * k + h / 2,
        ]
    )
    return cv.warpPerspective(layer, cv.getPerspectiveTransform(src, target), (w, h))


def gpu_over(canvas, layer, mat, opacity):
    # Both inputs are RGBA. The source is already premultiplied.
    if not cv.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable. Use PROJECT gpu off")
    h, w = canvas.shape[:2]
    src = cv.warpAffine(cv.UMat(layer), mat, (w, h))
    dst = cv.UMat(canvas)
    a = cv.extractChannel(dst, 3)
    b = cv.extractChannel(src, 3)
    alpha = cv.multiply(b, float(opacity))
    keep = cv.multiply(a, cv.subtract(1.0, alpha))
    out = cv.add(keep, alpha)
    numerator = cv.add(
        cv.multiply(dst, cv.merge([keep] * 4)), cv.multiply(src, (float(opacity),) * 4)
    )
    rgba = cv.divide(numerator, cv.merge([cv.add(out, 1e-8)] * 4))
    cv.insertChannel(out, rgba, 3)
    return rgba.get()


@lru_cache(8)
def animation(path):
    from rlottie_python import LottieAnimation

    data = json.loads(path.read_text(encoding="utf8"))
    if any(a.get("p") for a in data.get("assets", [])):
        raise ValueError("Use a self-contained vector Lottie file")
    if not 0 < data["w"] <= 8192 or not 0 < data["h"] <= 8192 or data["fr"] <= 0:
        raise ValueError("Invalid Lottie geometry")
    return LottieAnimation.from_data(json.dumps(data))


def graphic(renderer, c, t, w, h):
    path = safe(renderer.root, renderer.p["assets"][c["ref"]]["path"])
    if c["kind"] == "lottie":
        anim = animation(path)
        count = anim.lottie_animation_get_totalframe()
        i = int(t * anim.lottie_animation_get_framerate()) % count
        return np.asarray(
            anim.render_pillow_frame(i, width=w, height=h).convert("RGBA")
        )
    from .audio import analyze_file

    def envelope(data):
        n = min(w, len(data))
        window = max(1, len(data) // max(1, n))
        step = max(1, 480000 // window)
        groups = []
        for i in range(0, n, step):
            if window > 480000:
                end = (i + 1) * window
                peak = max(
                    np.abs(data[j : min(j + 480000, end)].mean(axis=1)).max()
                    for j in range(i * window, end, 480000)
                )
                groups.append(np.asarray([peak]))
                continue
            x = data[i * window : min(n, i + step) * window].mean(axis=1)
            groups.append(np.max(abs(x.reshape(-1, window)), axis=1))
        return np.concatenate(groups or [[0]])

    if not hasattr(renderer, "signals"):
        renderer.signals = {}
    if (path, w) not in renderer.signals:
        renderer.signals[path, w] = analyze_file(path, envelope)
    peaks = renderer.signals[path, w].copy()
    n = len(peaks)
    out = np.zeros((h, w, 4), np.uint8)
    peaks /= max(1e-6, peaks.max())
    for i, v in enumerate(peaks):
        X = int(i * w / n)
        dy = int(v * h * 0.4)
        color = (
            c.get("highlight", "#84ffcc")
            if i / n < t / c["span"]
            else c.get("color", "#ffffff")
        )
        cv.line(
            out, (X, h // 2 - dy), (X, h // 2 + dy), (*rgb(color), 255), max(1, w // n)
        )
    return out


def interpolate_onnx(path, a, b, u):
    """RIFE ONNX contract: float RGB NCHW pair and scalar or spatial time input."""
    session = load_session(path)
    h, w = a.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32

    def tensor(im):
        return (
            np.pad(im[:, :, :3], ((0, ph), (0, pw), (0, 0)), mode="edge")
            .transpose(2, 0, 1)[None]
            .astype("float32")
            / 255
        )

    inputs = session.get_inputs()
    if len(inputs) != 3:
        raise ValueError("Expected RIFE with img0, img1, timestep inputs")
    shape = inputs[2].shape
    dims = [
        v if isinstance(v, int) else ((h + ph, w + pw)[i - 2] if i >= 2 else 1)
        for i, v in enumerate(shape)
    ]
    values = (tensor(a), tensor(b), np.full(dims, u, np.float32))
    pred = session.run(None, {key.name: value for key, value in zip(inputs, values)})[0]
    out = cv.addWeighted(a, 1 - u, b, u, 0)
    out[:, :, :3] = np.uint8(
        np.clip(pred[0, :3, :h, :w].transpose(1, 2, 0) * 255, 0, 255)
    )
    return out


@lru_cache(2)
def load_session(path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
