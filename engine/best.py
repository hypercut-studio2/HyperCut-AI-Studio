"""Best quality for a finished film, only when the person asks for it (EXPORT ... BEST).

Every different picture goes once through the anime upscaler Real-ESRGAN, RIFE makes the
pictures in between, and the film is written again with the same sound. Both programs run on
the graphics chip and are not part of HyperCut: HC_REALESRGAN and HC_RIFE name their folders,
otherwise HyperCut looks under HC_TOOLS and tools/ beside the program.
Real-ESRGAN (BSD-3-Clause) and rife-ncnn-vulkan (MIT) by nihui and xinntao.
"""

import os, subprocess, time
from pathlib import Path
import cv2 as cv
import numpy as np
from .model import FF

UPSCALER, INBETWEEN = "realesrgan-ncnn-vulkan", "rife-ncnn-vulkan"
STEPS = 4  # in-between pictures per pair of different pictures, minus one
SAME = 0.42  # mean difference at 320x180 below which two pictures count as one drawing
LEAP = 16  # mean difference above which two pictures are a cut: no in-between
SECONDS = 3.0  # rough time for one different picture on a laptop, for the warning


def _find(program, env):
    names = [program + (".exe" if os.name == "nt" else "")]
    places = [Path(os.environ[env])] if os.getenv(env) else []
    places += [Path(os.getenv("HC_TOOLS") or Path(__file__).parents[1] / "tools"), Path(__file__).parents[1] / "tools"]
    for base in places:
        if base.is_file() and base.name in names:
            return base
        if base.is_dir():
            for n in names:
                found = sorted(base.rglob(n))
                if found:
                    return found[0]
    return None


def tools():
    """(upscaler, rife) program paths, or None where one is missing."""
    return _find(UPSCALER, "HC_REALESRGAN"), _find(INBETWEEN, "HC_RIFE")


def missing():
    """A sentence about what is missing, or ''."""
    up, rife = tools()
    gone = [n for n, t in ((UPSCALER, up), (INBETWEEN, rife)) if not t]
    if not gone:
        return ""
    return (
        f"BEST needs {' and '.join(gone)} on this computer. Unpack the Windows builds from "
        "github.com/xinntao/Real-ESRGAN and github.com/nihui/rife-ncnn-vulkan, then set HC_REALESRGAN "
        "and HC_RIFE to their folders, or put them under HC_TOOLS"
    )


def _small(a):
    return cv.resize(cv.cvtColor(a, cv.COLOR_BGR2GRAY), (320, 180), interpolation=cv.INTER_AREA)


def _run(args, cancelled):
    proc = subprocess.Popen([str(a) for a in args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while proc.poll() is None:
        if cancelled and cancelled():
            proc.kill()
            raise InterruptedError("cancelled")
        time.sleep(0.25)
    if proc.returncode:
        raise RuntimeError(f"{Path(args[0]).stem} stopped: {proc.stderr.read().decode(errors='ignore')[-300:]}")


def improve(src, dst, work, fps=None, size=None, crf=16, progress=None, cancelled=None, facts=None):
    """Write dst from the finished film src: sharper drawings, smooth motion at fps (60 when not given)."""
    facts = {} if facts is None else facts
    up, rife = tools()
    if not (up and rife):
        raise RuntimeError(missing())
    work = Path(work)
    raw, big, mid = (work / k for k in ("drawings", "sharp", "between"))
    for d in (raw, big, mid):
        d.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda done, total: None)
    cap = cv.VideoCapture(str(src))
    sfps = cap.get(cv.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    keep, last, n = [], None, 0  # indices of the different pictures
    while True:
        ok, a = cap.read()
        if not ok:
            break
        g = _small(a)
        if last is None or float(cv.absdiff(g, last).mean()) > SAME:
            cv.imwrite(str(raw / f"{len(keep):08d}.png"), a, [cv.IMWRITE_PNG_COMPRESSION, 1])
            keep.append(n)
            last = g
        n += 1
        say(0.05 * n / max(total, 1), 1)
    cap.release()
    if not keep:
        raise ValueError("The film has no pictures")
    h0, w0 = cv.imread(str(raw / "00000000.png")).shape[:2]
    w, h = size or (w0, h0)
    out_fps = fps or max(60.0, sfps)
    facts.setdefault("warnings", []).append(dict(code="best_quality_slow", message=f"{len(keep)} different pictures went through the upscaler and RIFE, about {SECONDS:g} s each on a laptop"))
    say(0.06, 1)
    _run([up, "-i", raw, "-o", big, "-n", "realesr-animevideov3", "-s", "2", "-m", up.parent / "models", "-f", "png", "-j", "1:1:2"], cancelled)
    say(0.45, 1)
    model = next((d for d in sorted(rife.parent.glob("rife-v4*"), reverse=True) if d.is_dir()), rife.parent / "rife-v4.6")
    if len(keep) > 1:
        _run([rife, "-i", big, "-o", mid, "-n", str(STEPS * len(keep)), "-m", model, "-j", "1:1:2"], cancelled)
    else:
        os.replace(big / "00000000.png", mid / "00000001.png")
    say(0.85, 1)
    pic = lambda i: cv.imread(str(mid / f"{min(i, STEPS * len(keep) - 1) + 1:08d}.png"))
    leap = {q: float(cv.absdiff(_small(pic(STEPS * q)), _small(pic(STEPS * q + STEPS))).mean()) > LEAP or keep[q + 1] - keep[q] > 8 for q in range(len(keep) - 1)}
    count = max(1, round(n / sfps * out_fps))
    enc = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(out_fps), "-i", "-", "-i", str(src),
                            "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                            "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)  # fmt: skip
    cache = {}

    def get(i):
        if i not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[i] = pic(i).astype(np.float32)
        return cache[i]

    try:
        for j in range(count):
            if cancelled and cancelled():
                raise InterruptedError("cancelled")
            x = j / out_fps * sfps
            q = max(0, int(np.searchsorted(keep, x, side="right")) - 1)
            if q >= len(keep) - 1 or leap[q]:
                y = get(STEPS * q)  # a cut or a long hold stays as it is
            else:
                s = (x - keep[q]) / (keep[q + 1] - keep[q]) * STEPS
                i, f = int(s), s - int(s)
                y = get(STEPS * q + i) if f < 0.02 else get(STEPS * q + i) * (1 - f) + get(STEPS * q + i + 1) * f
            y = cv.resize(y, (w, h), interpolation=cv.INTER_AREA if y.shape[1] >= w else cv.INTER_CUBIC)
            enc.stdin.write(np.clip(y + 0.5, 0, 255).astype(np.uint8).tobytes())
            say(0.85 + 0.15 * (j + 1) / count, 1)
    finally:
        enc.stdin.close()
        enc.wait()
    if enc.returncode:
        raise RuntimeError("Writing the best quality film failed")
    facts.update(best=dict(different=len(keep), fps=out_fps, size=[w, h]))
    return count
