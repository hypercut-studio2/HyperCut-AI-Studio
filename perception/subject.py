"""Local foreground segmentation and voice grouping. No cloud inference."""

from functools import lru_cache
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from engine.nodes import load_session
from engine.model import folder


def model_path(name, root=None):
    root = root or folder()
    candidates = [
        root / "models" / name,
        Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1] / "build"))
        / "models"
        / name,
    ]
    return next((p for p in candidates if p.exists()), None)


SIDE = 320  # The model looks at squares of this size


@lru_cache(24)
def found(picture, model):
    """What the model says about one small picture. A photo is asked about once, not for every frame."""
    net = load_session(model)
    frame = np.frombuffer(picture, np.uint8).reshape(SIDE, SIDE, 3).astype(np.float32)
    frame /= max(0.001, float(frame.max()))
    frame = (frame - np.float32([0.485, 0.456, 0.406])) / np.float32(
        [0.229, 0.224, 0.225]
    )
    output = net.run([net.get_outputs()[0].name], {net.get_inputs()[0].name: frame.transpose(2, 0, 1)[None]})[
        0
    ].squeeze()
    output.setflags(write=False)
    return output


def asked(rgb, root):
    model = model_path("u2netp.onnx", root)
    if model is None:
        raise ValueError("Add u2netp.onnx to studio/models")
    small = cv.resize(rgb, (SIDE, SIDE))
    if small.dtype != np.uint8:
        small = np.uint8(np.clip(small * 255 + 0.5, 0, 255))
    return found(small.tobytes(), model)


def outline(rgb, root):
    """How much each pixel of an 8-bit picture belongs to the main subject, 0..255.

    The model sees 320 pixels. Its soft edge is laid on the real edges of the picture, so hair and
    fingers stay inside where they stand out from the background."""
    h, w = rgb.shape[:2]
    k = min(1.0, 720 / max(h, w))
    size = max(8, round(w * k)), max(8, round(h * k))
    rough = cv.resize(np.clip((asked(rgb, root) - 0.04) / 0.92, 0, 1), size, interpolation=cv.INTER_LINEAR)
    guide = cv.cvtColor(cv.resize(rgb, size, interpolation=cv.INTER_AREA), cv.COLOR_RGB2LAB).astype(np.float32) / 255
    out, r = np.zeros_like(rough), max(2, round(max(size) / 90))
    mean = lambda x: cv.blur(x, (2 * r + 1, 2 * r + 1))  # noqa: E731
    base, weight = mean(rough), 0
    for i, share in ((0, 0.5), (1, 0.25), (2, 0.25)):  # Light and both colours, each as a guide of its own
        x = guide[:, :, i]
        mx = mean(x)
        a = (mean(x * rough) - mx * base) / (mean(x * x) - mx * mx + 4e-4)
        out += share * (mean(a) * x + mean(base - a * mx))
        weight += share
    out = np.clip((out / weight - 0.12) / 0.76, 0, 1)
    return cv.resize(np.uint8(out * 255), (w, h), interpolation=cv.INTER_LINEAR)


def clear(mask):
    """How well a subject stands out: {share, sure, whole, box}. sure and whole go from 0 to 1."""
    small = cv.resize(mask, (160, 90), interpolation=cv.INTER_AREA)
    on = small > 128
    share = float(on.mean())
    if not on.any():
        return dict(share=0.0, sure=0.0, whole=0.0, box=None)
    n, _, stats, _ = cv.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    between = float(((small > 40) & (small < 215)).sum())
    edge = float(cv.morphologyEx(on.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).sum())
    x, y, w, h = cv.boundingRect(on.astype(np.uint8))
    return dict(share=round(share, 3), sure=round(max(0.0, 1 - max(0.0, between - 1.6 * edge) / max(1.0, on.sum())), 3),
                whole=round(float(stats[1:, cv.CC_STAT_AREA].max() / on.sum()), 3) if n > 1 else 0.0, box=[x / 160, y / 90, (x + w) / 160, (y + h) / 90])  # fmt: skip


def subject(rgb, root):
    output = asked(rgb, root)
    mask = cv.resize(
        output, (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR
    )
    mask = cv.bilateralFilter(mask.astype("float32"), 5, 0.12, 3)
    return np.clip((mask - 0.04) / 0.92, 0, 1)


def voice_groups(wave, segments, count):
    """Cluster speech intervals using cepstral statistics with caller-supplied speaker count."""
    from scipy.fft import dct
    from scipy.cluster.hierarchy import linkage, cut_tree

    rows = []
    for segment in segments:
        part = wave[round(segment["start"] * 16000) : round(segment["end"] * 16000)]
        if len(part) < 400:
            part = np.pad(part, (0, 400 - len(part)))
        frames = np.lib.stride_tricks.sliding_window_view(part, 400)[::160]
        spectrum = abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
        indices = np.unique(np.round(np.geomspace(2, 255, 40)).astype(int))
        energy = np.add.reduceat(spectrum, indices, axis=1)
        coeffs = dct(np.log(energy + 1e-9), axis=1, norm="ortho")[:, 1:15]
        rows.append(np.r_[coeffs.mean(axis=0), coeffs.std(axis=0)])
    if not rows:
        return
    labels = (
        cut_tree(linkage(rows, method="ward"), n_clusters=min(len(rows), count)).ravel()
        if len(rows) > 1
        else [0]
    )
    for item, label in zip(segments, labels):
        item["speaker_group"] = int(label) + 1
