import math
import numpy as np
from scipy.signal import find_peaks, lfilter
from scipy.ndimage import maximum_filter1d
from .spectral import locked, spectral
from .model import RATE, ends, ff, source, safe, evaluate


def pcm(path, filters=""):
    raw = ff(
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        path,
        "-vn",
        *(["-af", filters] if filters else []),
        "-f",
        "f32le",
        "-ac",
        2,
        "-ar",
        RATE,
        "pipe:1",
    )
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def tempo(onset):
    """Periodicity of the onset envelope between 60 and 200 BPM."""
    x = onset - onset.mean()
    if len(x) < 400 or not x.any():
        return None
    size = 2 ** int(np.ceil(np.log2(2 * len(x))))
    corr = np.fft.irfft(abs(np.fft.rfft(x, size)) ** 2)[: len(x)]
    lags = np.arange(30, 101)
    # A mild preference for moderate tempi settles octave ambiguity.
    weight = np.exp(-0.5 * (np.log2(6000 / lags / 120) / 0.9) ** 2)
    k = int(lags[np.argmax(corr[lags] * weight)])


    def peak(i):
        around = corr[i - 1 : i + 2]
        bend = around[0] - 2 * around[1] + around[2]
        return i + float(np.clip(0.5 * (around[0] - around[2]) / bend if bend else 0, -0.5, 0.5))

    # Many beats later the same small error has become a large one, so the length is measured there
    long, n = peak(k), 1
    while n < 64 and 2 * n * long + 3 < len(x) * 0.6:
        n *= 2
        near = round(n * long)
        i = near - 2 + int(np.argmax(corr[near - 2 : near + 3]))
        if corr[i] < 0.35 * corr[k] or i in (near - 2, near + 2):
            break
        long = peak(i) / n
    return dict(
        bpm=round(6000 / long, 2),
        confidence=round(float(np.clip(corr[k] / corr[0], 0, 1)), 3),
    )


def loudness(samples):
    """Integrated loudness in LUFS (ITU-R BS.1770 gating) at 48 kHz, or None."""
    hop, n = RATE // 10, len(samples)
    if n < 4 * hop:
        return None
    states = [np.zeros((2, 2)), np.zeros((2, 2))]
    powers = []
    for start in range(0, n - n % hop, hop * 128):
        x = samples[start : min(n - n % hop, start + hop * 128)]
        x, states[0] = lfilter(
            [1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1, -1.69065929318241, 0.73248077421585],
            x,
            axis=0,
            zi=states[0],
        )
        x, states[1] = lfilter(
            [1, -2, 1],
            [1, -1.99004745483398, 0.99007225036621],
            x,
            axis=0,
            zi=states[1],
        )
        powers.append(np.add.reduceat(x**2, np.arange(0, len(x), hop), axis=0))
    power = np.concatenate(powers)
    blocks = np.convolve(power.sum(axis=1), np.ones(4), "valid") / (4 * hop)
    level = -0.691 + 10 * np.log10(np.maximum(blocks, 1e-12))
    keep = level > -70
    if not keep.any():
        return None
    gate = -0.691 + 10 * np.log10(blocks[keep].mean()) - 10
    return round(float(-0.691 + 10 * np.log10(blocks[keep & (level > gate)].mean())), 2)


def analyze_file(path, action):
    from pathlib import Path
    from .model import folder
    from .store import scratch

    with scratch(folder() / "cache") as tmp:
        raw = Path(tmp) / "signal.f32"
        ff(
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            path,
            "-vn",
            "-f",
            "f32le",
            "-ac",
            2,
            "-ar",
            RATE,
            raw,
        )
        return action(DiskStereo(raw))


def metrics(samples):
    hop = 480
    powers, basses = [], []
    for start in range(0, len(samples), hop * 1024):
        mono = samples[start : start + hop * 1024].mean(axis=1)
        z = np.pad(mono, (0, (-len(mono)) % hop)).reshape(-1, hop)
        powers.append(np.sqrt(np.mean(z**2, axis=1)))
        basses.append(np.linalg.norm(np.fft.rfft(z, axis=1)[:, 1:3], axis=1) / hop)
    power = np.concatenate(powers or [[]])
    bass = np.concatenate(basses or [[]])
    onset = np.maximum(0, np.diff(power, prepend=0))
    peaks = find_peaks(onset, height=max(0.003, float(onset.std()) * 1.5), distance=20)[
        0
    ]
    edges = np.flatnonzero(np.diff(np.r_[False, power < 0.008, False].astype(int)))
    # Choose a four-beat phase by onset strength rather than assuming beat one.
    accents = [
        float(onset[peaks[j::4]].mean()) if len(peaks) > j else 0 for j in range(4)
    ]
    phase = int(np.argmax(accents))
    return dict(
        onsets=[[int(k) / 100, round(float(onset[k]), 5)] for k in peaks],
        tempo=tempo(onset),
        estimated_downbeats=(peaks[phase::4] / 100).tolist() if len(peaks) >= 4 else [],
        beats=(peaks / 100).tolist(),
        bpm=round(6000 / float(np.median(np.diff(peaks))), 2)
        if len(peaks) > 1
        else None,
        silence=[
            [float(a / 100), float(b / 100)]
            for a, b in edges.reshape(-1, 2)
            if b - a >= 25
        ],
        bass_peaks=(
            find_peaks(bass, height=bass.mean() + 2 * bass.std(), distance=40)[0] / 100
        ).tolist(),
        rms=[
            round(float(power[i : i + 25].mean()), 5) for i in range(0, len(power), 25)
        ],
    )


# Ready-made treatments of a voice, as chains of FFmpeg filters. {quiet} becomes noise
# reduction set to the noise that was measured in the recording.
SQUEEZE = "deesser=i={0},acompressor=threshold={1}:ratio={2}:attack=8:release=160:makeup=1.5"
VOICES = dict(
    clean="highpass=f=75,{quiet}," + SQUEEZE.format(0.3, 0.12, 2.5),
    warm="highpass=f=70,{quiet},equalizer=f=180:t=q:w=0.9:g=2.5,equalizer=f=3200:t=q:w=1:g=1.5," + SQUEEZE.format(0.35, 0.12, 2.5),
    bright="highpass=f=90,{quiet},equalizer=f=300:t=q:w=0.9:g=-2.5,equalizer=f=4200:t=q:w=0.9:g=3.5," + SQUEEZE.format(0.45, 0.11, 3),
    phone="highpass=f=320,highpass=f=320,lowpass=f=3300,lowpass=f=3300,acompressor=threshold=0.08:ratio=6:makeup=2",
)


def hushed(amount, floor=None):
    """Noise reduction. FFmpeg's filter answers 25 ms late, which would show on the lips."""
    level = "" if floor is None else f":nf={min(-20.0, max(-80.0, floor + 3)):.1f}"
    return f"apad=pad_dur=0.025,afftdn=nr={amount}{level},atrim=start=0.025,asetpts=PTS-STARTPTS"


def noise_floor(x):
    """Level of the quietest moments in dB, which is what a recording hums on its own."""
    hop, rows = RATE // 100, []
    for start in range(0, len(x), hop * 1024):
        y = x[start : start + hop * 1024].mean(axis=1)
        y = y[: len(y) // hop * hop].reshape(-1, hop)
        rows.append(np.sqrt((y**2).mean(axis=1)))
    e = np.concatenate(rows or [np.zeros(1)])
    e = e[e > 1e-5]  # Digital silence says nothing about the room
    return round(float(20 * np.log10(np.percentile(e, 8))), 1) if len(e) > 20 else -60.0


# One side of a recording on both ears, or both sides mixed
SIDES = dict(left="c0=c0|c1=c0", right="c0=c1|c1=c1", mix="c0=.5*c0+.5*c1|c1=.5*c0+.5*c1")


def filters(c):
    out = []
    for key, v in sorted(c.get("dsp", {}).items(), key=lambda row: row[0] != "mono"):
        if key == "mono":  # Before everything else, so that filters work on what will be heard
            out.append("aformat=channel_layouts=stereo,pan=stereo|" + SIDES[v])
        elif key == "eq":
            for freq, width, gain in v if isinstance(v[0], list) else [v]:
                out.append(f"equalizer=f={freq}:t=q:w={width}:g={gain}")
        elif key == "voice":
            floor = c.get("noise", -50.0)
            gate = min(0.05, 10 ** ((floor - 4) / 20))
            quiet = hushed(20, floor) + f",agate=threshold={gate:.5f}:ratio=2.5:range=0.12:attack=4:release=240:knee=5"
            out.append(VOICES[v].replace("{quiet}", quiet))
        elif key == "highpass":
            out.append(f"highpass=f={v}")
        elif key == "lowpass":
            out.append(f"lowpass=f={v}")
        elif key == "gate":
            out.append(f"agate=threshold={v}:ratio=8:attack=5:release=180")
        elif key == "deess":
            out.append(f"deesser=i={v}")
        elif key == "compress":
            out.append(f"acompressor=threshold={v}:ratio=4")
        elif key == "limit":
            out.append(f"alimiter=limit={v}:latency=1")
        elif key == "lufs":
            out.append(f"loudnorm=I={v}:TP=-1.5:LRA=11")
        elif key == "denoise":
            out.append(hushed(v, c.get("noise")))
        elif key == "pitch":
            out.append(
                f"aresample=48000,asetrate={round(RATE * v)},aresample=48000,atempo={1 / v}"
            )
        elif key == "echo":
            out.append(f"aecho=0.8:0.7:{v}:0.35")
        elif key == "reverb":
            out.append(f"aecho=0.8:0.7:31|59|103:0.3|0.2|{v}")
    if c.get("preserve") and "remap" not in c:
        rate = c["length"] / c["span"]
        while rate < 0.5:
            out.append("atempo=0.5")
            rate *= 2
        out.append(f"atempo={rate}")
    return ",".join(out)


class DiskStereo:
    """Map only requested ranges. Never retain previously touched PCM pages."""

    def __init__(self, path):
        self.path = path
        self.size = path.stat().st_size // 8

    def __len__(self):
        return self.size

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, end, _ = key.indices(self.size)
            if end <= start:
                return np.empty((0, 2), np.float32)
            view = np.memmap(
                self.path,
                dtype="<f4",
                mode="r",
                offset=start * 8,
                shape=(end - start, 2),
            )
            return np.array(view)
        lo, hi = int(key.min()), int(key.max()) + 1
        if hi - lo <= 2**20:
            return self[lo:hi][key - lo]
        # Reopen between gathers, even on a fast ramp through a long file.
        result = np.empty((len(key), 2), np.float32)
        for left in range(0, len(key), 8192):
            view = np.memmap(self.path, dtype="<f4", mode="r", shape=(self.size, 2))
            result[left : left + 8192] = view[key[left : left + 8192]]
            del view
        return result

    def __setitem__(self, key, values):
        if len(values):
            view = np.memmap(
                self.path,
                dtype="<f4",
                mode="r+",
                offset=key.start * 8,
                shape=values.shape,
            )
            view[:] = values


def finished(p, root):
    """(gain, ceiling) that bring the whole mix to the level of AUDIO master, or None.

    The gain comes from the whole timeline, so a preview of a part sounds like the film. It is
    remembered until something that can be heard changes."""
    import hashlib, json
    from . import store

    goal = p.get("master")
    end = max((c["at"] + c["dur"] for c in p["clips"].values()), default=0)
    if not goal or end <= 0:
        return None
    heard = {k: c for k, c in p["clips"].items() if "asset" in c or "sequence" in c}
    stamps = [[k, a["path"], safe(root, a["path"]).stat().st_mtime_ns] for k, a in p["assets"].items() if a.get("audio") and safe(root, a["path"]).is_file()]
    skip = {"keys", "x", "y", "scale", "opacity", "fx", "crop", "cover"}
    rows = {k: {f: v for f, v in c.items() if f not in skip} | {"automation": [c["keys"].get(f) for f in ("volume", "pan")]} for k, c in heard.items()}
    desk = {k: [t.get(f) for f in ("mute", "solo", "volume", "pan")] for k, t in p["tracks"].items()}
    text = json.dumps([goal, rows, desk, stamps, end, "2"], sort_keys=True, default=str)
    saved = root / "cache" / f"master-{hashlib.sha256(text.encode()).hexdigest()[:32]}.json"
    if saved.is_file():
        try:
            return tuple(json.loads(saved.read_text(encoding="utf8")))
        except ValueError:
            pass
    ceiling = 0.985 * 10 ** (goal.get("peak", -1.0) / 20)  # What four points per sample can miss
    with store.scratch(root / "cache") as tmp:
        from pathlib import Path

        flat = Path(tmp) / "mix.f32"
        write_flat(p, root, 0, end, flat, False)
        now, gain = loudness(DiskStereo(flat)), 1.0
        if now is None:
            return None
        known, gain = (0.0, now), min(100.0, 10 ** ((goal["lufs"] - now) / 20))
        for _ in range(7):  # Limiting takes loudness away again, so approach the goal in steps
            trial = Path(tmp) / "trial.f32"
            limited(DiskStereo(flat), trial, gain, ceiling)
            got = loudness(DiskStereo(trial))
            if got is None or abs(got - goal["lufs"]) < 0.15:
                break
            db = 20 * math.log10(gain)
            slope = min(1.0, max(0.2, (got - known[1]) / max(1e-6, db - known[0])))
            known = db, got
            gain = min(100.0, 10 ** ((db + (goal["lufs"] - got) / slope) / 20))
        part = saved.with_suffix(f".{Path(tmp).name}.part")
        part.write_text(json.dumps([gain, ceiling]), encoding="utf8")
        store.replace(part, saved)
    return gain, ceiling


LOOK, STEP = 256, 64  # Samples that the limiter sees ahead, about 5 ms, and one step of its gain


def limited(x, path, gain, ceiling, first=0, count=None):
    """Write x times gain so that no peak, also between samples, passes the ceiling.

    Every sample is multiplied by a mean of gains that are each low enough for it, so the
    ceiling holds by construction. The gain falls before a peak and recovers in about a tenth
    of a second. first and count choose the part to write. All of x shapes the gain."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly

    n, block = len(x), STEP * 7500
    low = np.ones(-(-n // STEP), np.float64)
    for start in range(0, n, block):
        a, b = max(0, start - 2 * LOOK), min(n, start + block + 2 * LOOK)
        y = x[a:b].astype(np.float32) * np.float32(gain)
        top = np.abs(y).max(axis=1)
        if top.max(initial=0) < 0.7 * ceiling:
            continue  # Between samples a peak is at most a little higher
        for ch in range(2):  # Four times as many points show the peaks between samples
            top = np.maximum(top, np.abs(resample_poly(y[:, ch], 4, 1)[: 4 * len(y)]).reshape(-1, 4).max(axis=1))
        need = minimum_filter1d(np.minimum(1.0, ceiling / np.maximum(top, 1e-9)), 2 * LOOK + 1)
        need = need[start - a : start - a + min(block, n - start)]
        low[start // STEP : start // STEP + -(-len(need) // STEP)] = np.minimum.reduceat(need, np.arange(0, len(need), STEP))
    if low.min(initial=1) < 1:
        # held[i] = min(low[i], 1 - (1 - held[i-1]) * k), solved for all steps at once.
        slope, i = STEP / (0.12 * RATE), np.arange(len(low))
        with np.errstate(divide="ignore"):
            low = 1 - np.exp(np.maximum.accumulate(np.log(1 - low) + i * slope) - i * slope)
    last = n if count is None else min(n, first + count)
    with open(path, "wb") as f:
        for start in range(first, last, block):
            stop = min(last, start + block)
            y = x[start:stop].astype(np.float32) * np.float32(gain)
            a, b = max(0, start - LOOK), min(n, stop + LOOK)
            part = low[a // STEP : -(-b // STEP)]
            if len(part) and part.min() < 1:
                shape = uniform_filter1d(np.repeat(part, STEP), LOOK, mode="nearest")
                at = start - a // STEP * STEP
                y *= shape[at : at + len(y), None].astype(np.float32)
            np.clip(y, -ceiling, ceiling).astype("<f4", copy=False).tofile(f)


def write_mix(p, root, start, end, raw, limit=True):
    goal = finished(p, root) if limit and p.get("master") else None
    if not goal:
        return write_flat(p, root, start, end, raw, limit)
    # The limiter must know what comes before and after the part that is asked for.
    total = max(c["at"] + c["dur"] for c in p["clips"].values())
    a, b = max(0.0, start - 1), min(max(total, end), end + 0.1)
    flat = raw.with_name(raw.name + ".flat")
    write_flat(p, root, a, b, flat, False)
    limited(DiskStereo(flat), raw, *goal, round((start - a) * RATE), round((end - start) * RATE))
    flat.unlink(missing_ok=True)


def write_flat(p, root, start, end, raw, limit=True):
    import tempfile
    from pathlib import Path
    from .spectral import synthesize

    with tempfile.TemporaryDirectory(dir=raw.parent, ignore_cleanup_errors=True) as tmp:
        files = {}

        def cache(key, render):
            if key not in files:
                dest = Path(tmp) / f"{len(files)}.f32"
                render(dest)
                files[key] = DiskStereo(dest)
            return files[key]

        def decode(path, chain):
            return cache(
                (path, chain),
                lambda dest: ff(
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    path,
                    "-vn",
                    *(["-af", chain] if chain else []),
                    "-f",
                    "f32le",
                    "-ac",
                    2,
                    "-ar",
                    RATE,
                    dest,
                ),
            )

        def transformed(c, data, delay):
            def render(dest):
                with dest.open("wb") as f:
                    f.truncate(len(data) * 8)
                spectral(data, c["dsp"], DiskStereo(dest))

            if set(c.get("dsp", {})) & {"formant", "vocals"}:
                data = cache(("fx", id(c)), render)
            if c.get("preserve") and "remap" in c:
                origin = max(0, round((c["at"] - start) * RATE))
                count = min(total, round((c["at"] + c["dur"] - start) * RATE)) - origin

                def stretch(dest):
                    with dest.open("wb") as f:
                        f.truncate(count * 8)
                    times = (
                        (origin + np.r_[np.arange(0, count, 256), count - 1]) / RATE
                        + start
                        - c["at"]
                        + c["offset"]
                    )
                    points = (source(c, times, 1 / RATE) - delay) * RATE
                    rev = points[-1] < points[0]
                    if rev:
                        points = len(data) - 1 - points
                    synthesize(data, points, count, DiskStereo(dest), rev)

                return cache(("stretch", id(c)), stretch), origin
            return data, None

        def nested(c):
            return cache(
                ("nested", id(c)),
                lambda dest: write_flat(c["sequence"], root, 0, c["length"], dest),
            )

        total = round((end - start) * RATE)
        block = RATE * 8
        with raw.open("wb") as stream:
            for cursor in range(0, total, block):
                lead = (
                    min(cursor, 3 * RATE)
                    if any("duck" in c for c in p["clips"].values())
                    else 0
                )
                part = mix(
                    p,
                    root,
                    start + (cursor - lead) / RATE,
                    start + min(total, cursor + block) / RATE,
                    decode,
                    limit,
                    (nested, transformed, cursor - lead),
                )
                part[lead:].astype("<f4", copy=False).tofile(stream)


def audible(p, c):
    """False when a mute, a freeze or the solo of another track keeps a clip silent."""
    tr = p["tracks"][c["track"]]
    if c.get("mute") or tr.get("mute") or c.get("freeze"):
        return False
    return bool(tr.get("solo")) or not any(t.get("solo") for t in p["tracks"].values())


def mix(p, root, start, end, decode=pcm, limit=True, streaming=None):
    n = round((end - start) * RATE)
    bus = np.zeros((n, 2), np.float32)
    voices = {}
    for name, c in p["clips"].items():
        if not audible(p, c):
            continue
        tr = p["tracks"][c["track"]]
        if "sequence" not in c and (
            "asset" not in c or not p["assets"][c["asset"]]["audio"]
        ):
            continue
        a = max(0, round((c["at"] - start) * RATE))
        b = min(n, round((c["at"] + c["dur"] - start) * RATE))
        if a >= b:
            continue
        if "sequence" in c:
            if c.get("dsp") or c.get("preserve"):
                raise ValueError("Apply DSP before grouping")
            data = (
                streaming[0](c)
                if streaming
                else mix(c["sequence"], root, 0, c["length"], decode)
            )
        else:
            info = p["assets"][c["asset"]]
            data = decode(safe(root, info["path"]), filters(c))
            if not streaming and set(c.get("dsp", {})) & {"formant", "vocals"}:
                data = spectral(data, c["dsp"])
        t = np.arange(a, b) / RATE + start - c["at"] + c["offset"]
        delay = 0 if "sequence" in c else info.get("audio_start", 0)
        origin = None
        if streaming:
            data, origin = streaming[1](c, data, delay)
        if origin is None:
            pos = (source(c, t, 1 / RATE) - delay) * RATE
        if origin is not None:
            i = streaming[2] + a - origin
            y = data[i : i + b - a]
        elif c.get("preserve") and "remap" in c:
            y = locked(data, pos)
        else:
            if c.get("preserve"):
                pos *= c["span"] / c["length"]
            indices = np.clip(np.floor(pos).astype(np.int64), 0, len(data) - 1)
            fraction = (pos - indices)[:, None]
            y = (
                data[indices] * (1 - fraction)
                + data[np.minimum(indices + 1, len(data) - 1)] * fraction
            )
            y[(pos < 0) | (pos > len(data) - 1)] = 0

        def automation(k, default):
            if k not in c["keys"]:
                return c.get(k, default)
            tt = np.linspace(t[0], t[-1], max(2, len(t) // 48))
            return np.interp(t, tt, [evaluate(c["keys"][k], s) for s in tt])

        first, last = ends(c)
        gain = automation("volume", 1) * tr.get("volume", 1) * np.ones_like(t)
        if c.get("fadein"):
            gain *= np.clip((t - first) / c["fadein"], 0, 1)
        if c.get("fadeout"):
            gain *= np.clip((last - t) / c["fadeout"], 0, 1)
        if c.get("joinin"):
            gain *= np.clip((t - c["offset"]) / c["joinin"], 0, 1)
        if c.get("joinout"):
            gain *= np.clip((c["dur"] + c["offset"] - t) / c["joinout"], 0, 1)
        for edge, fade in zip((0, 1), c.get("splice", ())):
            if fade:
                q = t - c["offset"]
                gain *= np.clip((c["dur"] - q if edge else q) / fade, 0, 1)
        pan, lean = automation("pan", 0), tr.get("pan", 0)
        y[:, 0] *= gain * np.minimum(1, 1 - pan) * min(1, 1 - lean)
        y[:, 1] *= gain * np.minimum(1, 1 + pan) * min(1, 1 + lean)
        voices[name] = np.zeros_like(bus)
        voices[name][a:b] = y
    for name, y in voices.items():
        if "duck" in p["clips"][name]:
            side, db, attack, release = p["clips"][name]["duck"]
            if side in voices:
                peak = maximum_filter1d(np.max(abs(voices[side]), axis=1), 960)[::48]
                env = []
                v = 0
                for value in peak:
                    tar = float(value > 0.02)
                    v += (tar - v) * (
                        1 - np.exp(-0.001 / max(0.001, attack if tar > v else release))
                    )
                    env.append(v)
                y *= (
                    10
                    ** (
                        db / 20 * np.interp(np.arange(n) / 48, np.arange(len(env)), env)
                    )[:, None]
                )
        bus += y
    return np.clip(bus, -1, 1) if limit else bus


BANDS = dict(all=(30, 14000), bass=(30, 160), mid=(250, 2500), high=(4000, 14000))


def envelope(x, band="all", rate=60):
    """Strength of a band 0..1, rate times a second. 1 is what the loud parts reach."""
    lo, hi = BANDS[band]
    hop, size, out = RATE // rate, 2048, []
    window = np.hanning(size)[None, :]
    pick = np.fft.rfftfreq(size, 1 / RATE)
    pick = (pick >= lo) & (pick <= hi)
    for start in range(0, len(x), hop * 512):
        a = max(0, start - size // 2)
        y = x[a : start + hop * 512 + size].mean(axis=1)
        y = np.pad(y, (max(0, size // 2 - start), size))
        rows = np.lib.stride_tricks.sliding_window_view(y, size)[::hop][: min(512, -(-(len(x) - start) // hop))]
        out.append(np.sqrt((np.abs(np.fft.rfft(rows * window, axis=1)[:, pick]) ** 2).sum(axis=1)))
    e = np.concatenate(out or [np.zeros(1)])
    low, high = np.percentile(e, 10), np.percentile(e, 98)
    return np.clip((e - low) / max(1e-9, high - low), 0, 1) if high > 1e-3 else np.zeros(len(e))


def eased(e, rate, fall):
    """Rises at once and falls slowly, as the eye expects of something that is hit."""
    out, level, keep = np.empty(len(e)), 0.0, math.exp(-1 / max(1e-6, fall * rate))
    for i, v in enumerate(e):
        level = max(v, level * keep)
        out[i] = level
    return out


def thinned(t, v, tolerance):
    """The fewest points whose straight connections stay within the tolerance."""
    keep, todo = {0, len(t) - 1}, [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        line = v[a] + (v[b] - v[a]) * (t[a + 1 : b] - t[a]) / (t[b] - t[a])
        off = np.abs(v[a + 1 : b] - line)
        k = int(off.argmax())
        if off[k] > tolerance:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def camera_offset(master, angle):
    """Seconds to add to master time when reading camera two at 8 kHz."""
    from scipy.signal import correlate

    n = min(len(master), len(angle))
    if n < 8000:
        raise ValueError("Record at least one second of shared sound")
    a, b = (v[:n] - np.mean(v[:n]) for v in (master, angle))
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-7:
        raise ValueError("Silent recording. Align manually")
    limit = n // 2
    scores = np.abs(correlate(b, a, method="fft")[n - 1 - limit : n + limit]) / norm
    idx = int(np.argmax(scores))
    best = scores[idx]
    scores[max(0, idx - 80) : idx + 81] = 0
    if best < 0.16 or scores.max() > 0.89 * best:
        raise ValueError("No unique sound match. Align manually or use a distinct clap")
    return (idx - limit) / 8000


def sync_sources(root, master, angle):
    def sample(info):
        if not info.get("audio"):
            raise ValueError("Both cameras need sound for SYNC")
        return np.frombuffer(
            ff(
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                safe(root, info["path"]),
                "-t",
                "60",
                "-vn",
                "-ac",
                1,
                "-ar",
                8000,
                "-f",
                "f32le",
                "pipe:1",
            ),
            "<f4",
        )

    return (
        camera_offset(sample(master), sample(angle))
        + angle.get("audio_start", 0)
        - master.get("audio_start", 0)
    )
