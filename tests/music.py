"""Made-up music whose hits and beats are known to the sample. Used by several tests."""

import wave
import numpy as np

RATE = 48000


def sounds(r):
    t = np.arange(int(0.25 * RATE)) / RATE
    return dict(
        kick=np.sin(2 * np.pi * (50 * t + 60 * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * 14) * 0.8,
        soft=np.sin(2 * np.pi * 55 * t) * np.exp(-t * 9) * np.minimum(1, t / 0.004) * 0.7,
        snare=r.normal(0, 1, len(t)) * np.exp(-t * 28) * 0.35 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 20) * 0.3,
        hat=np.diff(r.normal(0, 1, len(t) + 1)) * np.exp(-t * 90) * 0.09,
        pluck=sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((330, 660, 990, 1320), 1)) * np.exp(-t * 11) * np.minimum(1, t / 0.0015) * 0.2,
    )


def song(bpm, start=0.4137, seconds=30, seed=1, noise=0.004, swing=0.0, wander=0.0, thin=0.0, kick="kick", quiet_until=0):
    """(stereo samples, [(time, sound)], times of the beats).

    wander lets the tempo go up and down by that share, thin leaves out hits, and quiet_until is the
    number of the beat at which the music opens up."""
    r = np.random.default_rng(seed)
    s, n = sounds(r), int(seconds * RATE)
    y, truth, beats, at, k = np.zeros(n), [], [], start, 0
    while at < seconds - 0.3:
        beats.append(at)
        now = 60 / bpm * (1 + wander * np.sin(2 * np.pi * at / 27))
        rows = [(0, kick if k % 2 == 0 else "snare"), (0.5 + swing, "hat")]
        rows += [(0, "pluck")] if k % 4 == 0 else []
        rows += [(0.75, "hat")] if k % 8 == 7 else []
        for part, name in rows:
            if thin and r.random() < thin:
                continue
            i = round((at + part * now) * RATE)
            piece = s[name][: max(0, n - i)] * (0.3 if k < quiet_until else 1)
            y[i : i + len(piece)] += piece
            truth.append((i / RATE, name))
        at += now
        k += 1
    p = np.arange(n) / RATE
    y += r.normal(0, noise, n) + 0.05 * np.sin(2 * np.pi * 220 * p) * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * p)) + 0.04 * np.sin(2 * np.pi * 277 * p)
    return np.column_stack([y, y]).astype(np.float32), sorted(truth), np.array(beats)


def store(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32000).astype("<i2").tobytes())
    return path


def distance(found, wanted):
    """How far each wanted time is from the nearest found one, in milliseconds."""
    found = np.asarray(found)
    return np.array([1000 * np.abs(found - t).min() for t in wanted])
