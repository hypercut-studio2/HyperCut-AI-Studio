"""Stereo spectral processing and a variable-rate phase vocoder."""

import numpy as np
from scipy.signal import stft, istft
from scipy.ndimage import gaussian_filter1d
from .model import RATE


def _effect(samples: np.ndarray, controls: dict) -> np.ndarray:
    n = len(samples)
    if n < 1024:
        return samples
    _, _, z = stft(samples.T, fs=RATE, nperseg=1024, noverlap=768)
    if "vocals" in controls:
        v = controls["vocals"]
        mid = (z[0] + z[1]) * 0.5
        side = (z[0] - z[1]) * 0.5
        weight = np.abs(mid) ** 2 / (np.abs(mid) ** 2 + 3 * np.abs(side) ** 2 + 1e-10)
        z = z * (1 - v) + mid * weight * v
    if "formant" in controls:
        ratio = 2 ** (controls["formant"] / 12)
        env = gaussian_filter1d(np.log(abs(z) + 1e-6), 7, axis=1)
        index = np.minimum(np.arange(env.shape[1]) / ratio, env.shape[1] - 1)
        i = index.astype(int)
        j = np.minimum(i + 1, env.shape[1] - 1)
        warped = (
            env[:, i, :] + (env[:, j, :] - env[:, i, :]) * (index - i)[None, :, None]
        )
        z *= np.exp(np.clip(warped - env, -2, 2))
    return istft(z, fs=RATE, nperseg=1024, noverlap=768)[1].T[:n].astype(np.float32)


BLOCK = 65536


def spectral(samples, controls, output=None):
    """Hop-aligned windows with one transform of context on each side."""
    if output is None:
        output = np.empty((len(samples), 2), np.float32)
    for i in range(0, len(samples), BLOCK):
        start = max(0, i - 1024)
        stop = min(i + BLOCK, len(samples))
        part = _effect(samples[start : stop + 1024], controls)
        output[i:stop] = part[i - start : stop - start]
    return output


def synthesize(samples, points, length, output, reverse=False):
    """Carry phase and overlap across synthesis blocks, caching one input tile."""
    window, hop = 2048, 256
    size = max(len(samples), window)
    end = (size + hop - 1) // hop
    advance = 2 * np.pi * hop * np.arange(1025) / window
    phase = tile = spec = None
    keep = np.empty((2, 1025, 0), np.complex64)
    for first in range(0, len(points), 256):
        steps = points[first : first + 256] / hop
        out = np.zeros((2, 1025, len(steps)), np.complex64)
        for n, step in enumerate(steps):
            if not 0 <= step <= end:
                continue
            k = min(int(step), end - 1)
            base = k // 256 * 256
            if tile != base:
                tile = base
                a = base * hop - window // 2
                b = base * hop + BLOCK + window // 2
                left, right = max(0, a), min(len(samples), b)
                if reverse:
                    data = samples[len(samples) - right : len(samples) - left][::-1]
                else:
                    data = samples[left:right]
                data = np.pad(data, ((left - a, b - right), (0, 0)))
                spec = stft(
                    data.T,
                    nperseg=window,
                    noverlap=window - hop,
                    boundary=None,
                    padded=False,
                )[2]
            d = step - k
            x, y = spec[:, :, k - base], spec[:, :, k - base + 1]
            if phase is None:
                phase = np.angle(x).astype(float)
            out[:, :, n] = ((1 - d) * abs(x) + d * abs(y)) * np.exp(1j * phase)
            diff = np.angle(y) - np.angle(x) - advance
            phase += advance + diff - 2 * np.pi * np.round(diff / (2 * np.pi))
        block = np.concatenate((keep, out), axis=2)
        wave = istft(block, nperseg=window, noverlap=window - hop)[1].T
        origin = (first - keep.shape[2]) * hop
        lo = max(0, (first - 4) * hop)
        hi = (
            length
            if first + len(steps) == len(points)
            else (first + len(steps) - 4) * hop
        )
        output[lo:hi] = wave[lo - origin : hi - origin]
        keep = block[:, :, -8:].copy()
    return output


def locked(samples, positions):
    out = np.empty((len(positions), 2), np.float32)
    if not len(out):
        return out
    reverse = positions[-1] < positions[0]
    points = np.r_[positions[::256], positions[-1]]
    if reverse:
        points = len(samples) - 1 - points
    return synthesize(samples, points, len(out), out, reverse)
