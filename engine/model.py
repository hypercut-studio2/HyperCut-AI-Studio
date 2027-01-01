from fractions import Fraction
import re
import math, os, shutil, subprocess
from bisect import bisect_left
from pathlib import Path
import numpy as np
import av
import imageio_ffmpeg

FF = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
RATE = 48000


def ff(*args) -> bytes:
    p = subprocess.run(
        [FF, "-nostdin", "-v", "error", "-y", *map(str, args)], capture_output=True
    )
    if p.returncode:
        raise ValueError(p.stderr.decode(errors="replace")[-800:])
    return p.stdout


def folder() -> Path:
    root = Path(os.getenv("HC_HOME", "studio")).resolve()
    for d in ("assets", "fonts", "luts", "proxies", "cache", "out", "models", "mattes"):
        (root / d).mkdir(parents=True, exist_ok=True)
    return root


def safe(root: Path, name: str) -> Path:
    p = (root / name).resolve()
    if not p.is_relative_to(root) or p == root or ":" in name or "\\" in name:
        raise ValueError("Use a relative workspace filename")
    return p


# These formats open other files, so a renamed playlist could read outside assets.
PLAYLISTS = {"concat", "concatf", "hls", "dash", "imf", "sdp", "rtsp"}


def probe(path: Path) -> dict:
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        if set(f.format.name.split(",")) & PLAYLISTS:
            raise ValueError("Playlists are not media. Import the files they name")
        v = next(iter(f.streams.video), None)
        a = next(iter(f.streams.audio), None)
        if not (a or v):
            raise ValueError("No playable stream")
        still = path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        return dict(
            path=path.parent.name + "/" + path.name,
            duration=5 if still else (f.duration or 0) / 1e6,
            width=v.codec_context.width if v else 0,
            height=v.codec_context.height if v else 0,
            fps=float(v.average_rate or 30) if v else 0,
            still=still,
            audio=bool(a),
            audio_start=max(
                0, float((a.start_time or 0) * a.time_base) - (f.start_time or 0) / 1e6
            )
            if a
            else 0.0,
            video_start=max(
                0, float((v.start_time or 0) * v.time_base) - (f.start_time or 0) / 1e6
            )
            if v
            else 0.0,
        )


def frame_rate(value):
    text = str(value).lower().removesuffix("fps")
    rate = Fraction(text).limit_denominator(1000000)
    for n in (24, 30, 60, 120):
        if abs(float(rate) - n * 1000 / 1001) < 0.0002:
            rate = Fraction(n * 1000, 1001)
    if not 1 <= rate <= 240:
        raise ValueError("Rate must be 1..240 fps")
    return int(rate) if rate.denominator == 1 else float(rate)


def rate_arg(fps):
    return str(Fraction(fps).limit_denominator(1000000))


def project(name="Untitled", size="1280x720", fps="30fps") -> dict:
    w, h = map(int, size.lower().split("x"))
    rate = frame_rate(fps)
    if min(w, h) < 2 or max(w, h) > 8192 or w % 2 or h % 2 or not 1 <= rate <= 240:
        raise ValueError("Use even dimensions 2..8192 and fps 1..240")
    return dict(
        name=name,
        width=w,
        height=h,
        fps=rate,
        background="#10121c",
        assets={},
        tracks={
            k: dict(type=t)
            for k, t in zip(["V1", "T1", "A1"], ["video", "text", "audio"])
        },
        clips={},
        markers={},
        beats=[],
    )


def duration(p: dict) -> float:
    return max((c["at"] + c["dur"] for c in p["clips"].values()), default=0)


ROUNDING = 1e-3  # Seconds. People write times with three decimals, and some files count in thousandths


def frames_in(seconds, fps):
    """How many pictures a length needs, and the number of the first picture that begins at a time or later.

    A thousandth of a second is rounding. Otherwise a cut at 2.367 would appear one picture after 71/30."""
    return math.ceil((seconds - ROUNDING) * fps - 1e-6)


def shows(c, t):
    """Whether a clip is on the screen in the picture at t."""
    return c["at"] - ROUNDING <= t + 1e-9 and t + 1e-9 < c["at"] + c["dur"] - ROUNDING


def seconds(value, p: dict) -> float:
    s = str(value)
    if s.startswith("beat:"):
        n = int(s[5:])
        if not 1 <= n <= len(p["beats"]):
            raise ValueError("Run BEATS asset and inspect beat count first")
        return p["beats"][n - 1]
    if s.startswith("f:"):
        return float(s[2:]) / p["fps"]
    if ":" in s:
        drop = ";" in s
        h, m, z, f = map(int, s.replace(";", ":").split(":"))
        nominal = round(p["fps"])
        if not (h >= 0 and 0 <= f < nominal and 0 <= m < 60 and 0 <= z < 60):
            raise ValueError("Invalid timecode")
        frames = (3600 * h + 60 * m + z) * nominal + f
        if drop:
            if (
                nominal not in (30, 60, 120)
                or abs(p["fps"] - nominal * 1000 / 1001) > 1e-6
            ):
                raise ValueError("Use NTSC 29.97/59.94/119.88 for drop-frame")
            skipped = nominal // 15
            minutes = 60 * h + m
            if minutes % 10 and not z and f < skipped:
                raise ValueError("Nonexistent drop-frame label")
            frames -= skipped * (minutes - minutes // 10)
        return frames / p["fps"]
    if s in p["markers"]:
        return p["markers"][s]
    if re.fullmatch(r"\d+f", s):
        return int(s[:-1]) / p["fps"]
    try:
        t = float(s[:-2]) / 1000 if s.endswith("ms") else float(s.removesuffix("s"))
    except ValueError:
        raise ValueError(
            f"Unknown time '{s}'. Use 1.5, 1.5s, 250ms, 45f, 00:00:01:15, beat:N or a marker"
        ) from None
    if not math.isfinite(t):
        raise ValueError("Invalid time")
    return t


# Named feels. Each is a plain cubic bezier, so any of them can be edited by hand.
CURVES = {
    "gentle": "bezier(0.37,0,0.63,1)",
    "soft": "bezier(0.65,0,0.35,1)",
    "dramatic": "bezier(0.87,0,0.13,1)",
    "snappy": "bezier(0.16,1,0.3,1)",
    "launch": "bezier(0.7,0,0.84,0)",
    "overshoot": "bezier(0.34,1.56,0.64,1)",
    "anticipate": "bezier(0.36,0,0.66,-0.56)",
    "linger": "bezier(0.1,0.7,0.9,0.3)",
    "glide": "bezier(0.05,0.7,0.1,1)",
    "late": "bezier(0.95,0.05,0.8,0.04)",
    "whip": "bezier(0.95,0,0.05,1)",
    "settle": "bezier(0.3,1.45,0.55,1)",
    "swing": "bezier(0.68,-0.55,0.27,1.55)",
}
# These have no bezier form of their own.
FORMS = "spring elastic bounce spring-in elastic-in bounce-in steps".split()


def ease(x: float, name: str) -> float:
    x = min(1, max(0, x))
    if x in (0, 1):
        return x
    name = CURVES.get(name, name)
    if name == "linear":
        return x
    if name == "hold":
        return 0.0
    if name == "ease-in":
        return x * x
    if name == "ease-out":
        return 1 - (1 - x) ** 2
    if name == "ease-in-out":
        return x * x * (3 - 2 * x)
    if name == "spring":
        return 1 - math.cos(x * 12) * math.exp(-6 * x)
    if name == "elastic":
        return 1 - 2 ** (-10 * x) * math.cos(21 * x)
    if name in ("spring-in", "elastic-in", "bounce-in"):  # Trembles first and then leaves
        return 1 - ease(1 - x, name[:-3])
    if name == "steps":  # Six jerks, like a puppet that is moved by hand
        return math.floor(6 * x + 1e-9) / 6
    if name == "bounce":
        for b, o, h in [
            (1, 0, 0),
            (2, 1.5, 0.75),
            (2.5, 2.25, 0.9375),
            (3, 2.625, 0.984375),
        ]:
            if x < b / 2.75:
                return 7.5625 * (x - o / 2.75) ** 2 + h
    if name.startswith("bezier(") and name.endswith(")"):
        a, b, c, d = map(float, name[7:-1].split(","))
        # Time must never run backwards. Controls within 0..1 always satisfy this.
        # Part of a split curve can reach slightly further and still be valid.
        if a < 0 or c > 1 or a - c > math.sqrt(a * (1 - c)) + 1e-5:
            raise ValueError("Bezier x controls must be 0..1")

        def cubic(t, u, v):
            return 3 * t * (1 - t) ** 2 * u + 3 * t * t * (1 - t) * v + t**3

        lo, hi = 0.0, 1.0
        for _ in range(24):
            t = (lo + hi) / 2
            if cubic(t, a, c) < x:
                lo = t
            else:
                hi = t
        return cubic(t, b, d)
    raise ValueError("Unknown easing " + name)


def evaluate(points, t):
    if t <= points[0][0]:
        return points[0][1]
    if t > points[-1][0]:
        return points[-1][1]
    k = bisect_left(points, t, key=lambda e: e[0])
    (s, a, _), (e, b, curve) = points[k - 1], points[k]
    u = ease((t - s) / (e - s), curve)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * u
    return (np.asarray(a) + (np.asarray(b) - a) * u).tolist()


EDGES = (("intro", "fadein"), ("outro", "fadeout"))


def ends(c):
    """Local times at which the entrance of a clip begins and its exit is over."""
    if c.get("ends") == "visible":
        return c["offset"], c["offset"] + c["dur"]
    return 0, c["span"]


def attach(c):
    """From now on entrance, exit and fades belong to the visible ends of a clip.

    Up to version 0.4 they belonged to its untrimmed length, so a fade on a trimmed clip was
    never seen. A clip from an old project changes only when somebody edits its ends."""
    if c.get("ends") == "visible":
        return
    for names, hidden in zip(EDGES, (c["offset"], c["span"] - c["offset"] - c["dur"])):
        for k in names:
            d = c.get(k) or 0
            if d and hidden >= (d[1] if isinstance(d, list) else d) - 1e-6:
                del c[k]  # It was trimmed away before
    c["ends"] = "visible"


def divided(left, right):
    """Two parts of one clip. The entrance stays with the first, the exit with the second."""
    for c, names in ((left, EDGES[1]), (right, EDGES[0])):
        for k in names:
            c.pop(k, None)


def animated(c: dict, t: float) -> dict:
    result = {**c, **{k: evaluate(v, t) for k, v in c.get("keys", {}).items()}}
    if c.get("masks"):
        result["masks"] = [animated(m, t) for m in c["masks"]]
    return result


RAMPS = {
    "hero": [0, 0.42, 0.5, 0.58, 1],
    "montage": [0, 0.1, 0.6, 0.72, 1],
    "bullet": [0, 0.45, 0.49, 0.52, 1],
    "jump": [0, 0.05, 0.12, 0.92, 1],
    "flash-in": [0, 0.65, 0.82, 0.93, 1],
    "flash-out": [0, 0.07, 0.18, 0.35, 1],
    "rush": [0, 0.07, 0.5, 0.93, 1],
    "double": [0, 0.24, 0.29, 0.5, 0.71, 0.76, 1],
    "wave": [0, 0.21, 0.26, 0.47, 0.53, 0.74, 0.79, 1],
}


def source(c: dict, t, sample_step=None):
    u = t / c["span"]
    if "remap" in c:
        pts = c["remap"]
        if np.ndim(u):
            u = np.interp(
                u,
                np.linspace(0, 1, 4097),
                [evaluate(pts, x / 4096) for x in range(4097)],
            )
        else:
            u = evaluate(pts, u)
    if c.get("reverse"):
        u = (
            1
            - u
            - (sample_step if sample_step is not None else 1 / c["sourcefps"])
            / c["length"]
        )
    return c["in"] + np.clip(u, 0, 1) * c["length"]
