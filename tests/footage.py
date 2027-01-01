"""Made-up footage whose movement, cuts and sound are known exactly. Used by several tests."""

import subprocess
import cv2, numpy as np
from engine.model import FF

W, H, FPS = 320, 180, 30


def texture(seed, w=900, h=560, fine=4):
    """Large shapes stronger than fine detail, as in real pictures."""
    r = np.random.default_rng(seed)
    out = np.zeros((h, w, 3), np.float32)
    for k in (fine, fine * 4, fine * 16, fine * 50):
        a = r.normal(0, 1, (max(2, h // k + 1), max(2, w // k + 1), 3)).astype(np.float32)
        out += (k / fine) ** 0.5 * cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(125 + 42 * out / out.std(), 0, 255).astype(np.uint8)


def shot(n, seed=1, camera=(0, 0), balls=()):
    """n frames. camera is pixels per frame, a ball is (x, y, dx, dy, radius)."""
    wall, r = texture(seed), np.random.default_rng(seed)
    skins = [texture(70 + k, 80, 80, 5) for k in range(len(balls))]
    for i in range(n):
        m = np.float32([[1, 0, 290 + camera[0] * i], [0, 1, 190 + camera[1] * i]])
        a = cv2.warpAffine(wall, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for (x, y, dx, dy, rad), skin in zip(balls, skins):
            m = np.float32([[1, 0, x + dx * i - 40], [0, 1, y + dy * i - 40]])
            mask = np.zeros((80, 80), np.uint8)
            cv2.circle(mask, (40, 40), rad, 255, -1)
            over = cv2.warpAffine(skin, m, (W, H))
            a[cv2.warpAffine(mask, m, (W, H)) > 127] = over[cv2.warpAffine(mask, m, (W, H)) > 127]
        yield np.clip(a + r.normal(0, 1.5, a.shape), 0, 255).astype(np.uint8)


def dissolve(a, b, n):
    """The last n frames of a run over into the first n of b."""
    a, b = list(a), list(b)
    mix = [cv2.addWeighted(x, 1 - (i + 1) / (n + 1), y, (i + 1) / (n + 1), 0) for i, (x, y) in enumerate(zip(a[-n:], b[:n]))]
    return a[:-n] + mix + b[n:]


def save(path, frames, sound=None, fps=FPS):
    """Write BGR frames and an optional mono signal at 48 kHz."""
    frames = [np.ascontiguousarray(f) for f in frames]
    h, w = frames[0].shape[:2]
    extra = []
    if sound is not None:
        raw = path.with_suffix(".f32")
        np.asarray(sound, "<f4").tofile(raw)
        extra = ["-f", "f32le", "-ar", "48000", "-ac", "1", "-i", str(raw), "-c:a", "aac", "-b:a", "192k"]
    head = [FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    tail = ["-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)]
    r = subprocess.run([*head, *extra, *tail], input=b"".join(f.tobytes() for f in frames), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    if sound is not None:
        raw.unlink()
    return path


def clicks(times, seconds):
    """A quiet hum with short bangs."""
    t = np.arange(int(seconds * 48000)) / 48000
    y = 0.004 * np.sin(2 * np.pi * 180 * t)
    for at in times:
        i = int(at * 48000)
        n = min(2400, len(y) - i)
        y[i : i + n] += 0.8 * np.sin(2 * np.pi * 900 * t[:n]) * np.exp(-t[:n] * 60)
    return y
