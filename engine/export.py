"""Frame-exact delivery. Pictures are rendered in order by a bounded worker set."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import os, tempfile, subprocess
import cv2 as cv
from .model import FF, RATE, duration, ff, frames_in, rate_arg
from . import fx
from .audio import write_mix
from .draft import possible, shrink
from .store import scratch
from .render import Renderer

CODECS = {
    "h264": "libx264",
    "h265": "libx265",
    "av1": "libaom-av1",
    "vp9": "libvpx-vp9",
    "prores": "prores_ks",
    "gif": "gif",
}


# Swscale converts RGB with BT.601 unless told otherwise. Convert and tag as BT.709.
MATRIX = (
    "scale=out_color_matrix=bt709:out_range=tv,setparams=range=tv:"
    "color_primaries=bt709:color_trc=bt709:colorspace=bt709"
)


class Cancelled(Exception):
    """The caller asked a running export to stop."""


class EncoderFailed(ValueError):
    """FFmpeg stopped. A picture that cannot be drawn raises its own error instead."""


def available_memory():
    """Available physical bytes. Leave the old CPU policy intact on unknown systems."""
    try:
        if os.name == "nt":
            import ctypes

            # MEMORYSTATUSEX has two DWORDs followed by eight-byte counters.
            buf = ctypes.create_string_buffer(64)
            ctypes.c_uint32.from_buffer(buf).value = len(buf)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
                return ctypes.c_uint64.from_buffer(buf, 16).value
        else:
            with open("/proc/meminfo") as info:
                for line in info:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except (AttributeError, OSError, ValueError, IndexError):
        pass
    return None


def workers(p, w, h):
    """Choose a frame-parallel width that fits the machine and the picture size."""
    fixed = os.getenv("HC_RENDER_THREADS")
    if fixed:
        return max(1, min(16, int(fixed)))
    if p.get("gpu") or any(c["kind"] == "gauge" for c in p["clips"].values()):
        return 1
    if any(c.get("cutout") is True or c.get("rife") or fx.asks(c, "subject") for c in p["clips"].values()):
        return 1  # The models use every core themselves
    cores = os.cpu_count() or 2
    # Measured on a four-core laptop: more workers only cost more processor time per frame.
    limit = max(1, min(cores // 2, 3 if w * h <= 2_100_000 else 2))
    free = available_memory()
    if free is None:
        return limit
    # Reserve room for the OS and encoder. Budget decoder surfaces and float composites.
    largest = max((int(a.get("width") or 0) * int(a.get("height") or 0)
                   for a in p.get("assets", {}).values()), default=0)
    cost = 96 * 1024**2 + 32 * max(largest, w * h) + (128 if p.get("scenes") else 96) * w * h
    return max(1, min(limit, (free - 768 * 1024**2) // cost))


def pictures(p, root, start, fps, n, threads, first=0, review=False):
    """Yield n frames in order. Each worker owns its decoders and caches.

    first counts the pictures since start that were made before, for a film that is made in parts."""
    # Workers share the processor already. More decoder threads would only hold more pictures.
    decode = max(1, (os.cpu_count() or 2) // threads) if threads > 1 else 0
    from .review import Review

    cache = Review(p, root) if review else None
    renderers = [Renderer(p, root, decode) for _ in range(threads)]
    for r in renderers[1:]:
        r.trail = renderers[0].trail
    pools = [ThreadPoolExecutor(1, "render") for _ in renderers]
    pending = deque()
    inner = cv.getNumThreads()
    if threads > 1:  # Workers share the processor better than OpenCV's own threads do
        cv.setNumThreads(1)
    try:
        for i in range(n):
            k = i % threads
            t = start + (first + i) / fps
            if cache and cache.folder:
                pending.append(pools[k].submit(cache.sample, renderers[k], t, fps))
            else:
                pending.append(pools[k].submit(renderers[k].sample, t, fps))
            if len(pending) > threads + 1:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        cv.setNumThreads(inner)
        for job in pending:
            job.cancel()
        for pool in pools:
            pool.shutdown(wait=True)
        for r in renderers:
            r.close()


@lru_cache(32)
def encoder(codec, w, h):
    for backend in ("nvenc", "videotoolbox", "qsv"):
        name = ("hevc" if codec == "h265" else codec) + "_" + backend
        try:
            ff(
                "-f",
                "lavfi",
                "-i",
                f"color=size={w}x{h}",
                "-frames:v",
                1,
                "-c:v",
                name,
                "-f",
                "null",
                "-",
            )
            return name
        except ValueError:
            pass
    if Path("/dev/dri/renderD128").exists():
        name = ("hevc" if codec == "h265" else codec) + "_vaapi"
        try:
            ff(
                "-vaapi_device",
                "/dev/dri/renderD128",
                "-f",
                "lavfi",
                "-i",
                f"color=size={w}x{h}",
                "-vf",
                "format=nv12,hwupload",
                "-frames:v",
                1,
                "-c:v",
                name,
                "-f",
                "null",
                "-",
            )
            return name
        except ValueError:
            pass
    return CODECS[codec]


def aims(name, crf):
    """Flags that make a hardware encoder keep about the quality of this CRF."""
    return {
        "nvenc": ["-rc", "vbr", "-cq", str(crf), "-b:v", "0"],
        # Measured on a UHD 48: two steps finer than x264 gives nearly the same picture.
        "qsv": ["-global_quality", str(max(1, crf - 2))],
        "vaapi": ["-qp", str(crf)],
        "videotoolbox": ["-q:v", str(max(1, 100 - 2 * crf))],
    }.get(name.rsplit("_", 1)[-1], [])


@lru_cache(32)
def accepted(name, w, h, crf):
    """Quality flags, or None when this encoder does not take them."""
    flags = aims(name, crf)
    chip = name.endswith("_vaapi")
    try:
        ff(
            *(["-vaapi_device", "/dev/dri/renderD128"] if chip else []),
            *("-f", "lavfi", "-i", f"color=size={w}x{h}"),
            *(["-vf", "format=nv12,hwupload"] if chip else []),
            *("-frames:v", 1, "-c:v", name, *flags, "-f", "null", "-"),
        )
        return flags
    except ValueError:
        return None


def choose(codec, w, h, crf, bitrate, hw):
    """(encoder, its quality flags, why software replaces the video chip).

    A chip that cannot be told the quality would quietly use its own. The software encoder
    keeps the promise instead, and the caller is told."""
    soft = CODECS[codec]
    if not hw or codec not in ("h264", "h265"):
        return soft, None, None
    name = encoder(codec, w, h)
    if name == soft or bitrate:
        return name, [], None
    flags = accepted(name, w, h, crf)
    if flags is None:
        return soft, None, f"{name} does not accept a quality setting"
    return name, flags, None


def export(
    p,
    root,
    path: Path,
    start=0,
    end=None,
    fps=None,
    size=None,
    codec=None,
    crf=18,
    bitrate=None,
    audio=True,
    hw=False,
    pq=False,
    progress=None,
    cancelled=None,
    draft=False,
    facts=None,
):
    """Render [start, end) to path. progress(done, total) runs after each frame.

    facts, a dictionary, receives the encoder that was used and any warnings."""
    facts = {} if facts is None else facts
    if end is None:
        end = duration(p)
    fps = fps or p["fps"]
    w, h = size or (p["width"], p["height"])
    last = duration(p)
    if last < end < last + 1 / fps + 1e-6:  # The last picture may be shown for only a part of its time
        end = last
    if (
        not 0 <= start < end <= last + 1e-6
        or not 1 <= fps <= 240
        or min(w, h) < 2
        or max(w, h) > 8192
        or w % 2
        or h % 2
    ):
        raise ValueError("Check range, even resolution and frame rate")
    ext = path.suffix.lower()
    if ext == ".png":
        r = Renderer(p, root)
        try:
            if not cv.imwrite(
                str(path), cv.cvtColor(r.frame(start), cv.COLOR_RGBA2BGRA)
            ):
                raise ValueError("PNG write failed")
        finally:
            r.close()
        return 1
    codec = codec or {".webm": "vp9", ".mov": "prores", ".gif": "gif"}.get(ext, "h264")
    with scratch(root / "cache") as temp:
        raw = Path(temp) / "audio.f32"
        aud = ["-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", str(raw)]
        if audio and ext != ".gif":
            write_mix(p, root, start, end, raw)
            if ext in (".mp3", ".wav", ".aac"):
                ff(*aud, path)
                return 0
        else:
            aud = []
        if pq and (codec not in ("h265", "av1") or hw):
            raise ValueError("PQ requires software H265 or AV1")
        enc, flags, why = choose(codec, w, h, crf, bitrate, hw)
        n = max(1, frames_in(end - start, fps))
        k = max(w / p["width"], h / p["height"])
        if draft and k < 0.8 and possible(p):
            p = shrink(p, k)

        def encode(enc, flags):
            args = command(path, enc, flags, codec, w, h, fps, crf, bitrate, draft, pq, aud)
            feed(args, pictures(p, root, start, fps, n, workers(p, w, h), review=draft), n, w, h, progress, cancelled)

        try:
            encode(enc, flags)
        except EncoderFailed as exc:
            if enc == CODECS[codec]:
                raise
            # A chip can also give up later, for example when another program takes it.
            why, enc = f"{enc} stopped ({str(exc).strip().splitlines()[-1][:120]})", CODECS[codec]
            encode(enc, None)
        facts["encoder"] = enc
        if why:
            aim = f"bitrate {bitrate}" if bitrate else f"CRF {crf}"
            facts["warnings"] = [
                dict(code="software_encoder", message=f"{why}, so {enc} made the file at {aim}. It took longer and keeps the quality you asked for")
            ]  # fmt: skip
        return n


def sound_options(ext):
    return ["-c:a", {".webm": "libopus", ".mov": "pcm_s16le"}.get(ext, "aac"), *(["-b:a", "256k"] if ext == ".mp4" else [])]


def command(path, enc, flags, codec, w, h, fps, crf, bitrate, draft, pq, aud):
    """The FFmpeg call for one file. flags is the quality of a video chip."""
    ext, opts = path.suffix.lower(), ["-c:v", enc]
    if codec == "prores":
        opts += ["-profile:v", "4", "-vf", MATRIX, "-pix_fmt", "yuva444p10le"]
    elif codec == "gif":
        # One palette per frame keeps memory bounded for long clips.
        opts += [
            "-filter_complex",
            "[0:v]split[a][b];[a]palettegen=stats_mode=single[p];"
            "[b][p]paletteuse=new=1:dither=sierra2_4a",
        ]
    else:
        opts += (
            ["-vf", MATRIX + ",format=nv12,hwupload"]
            if enc.endswith("_vaapi")
            else ["-vf", MATRIX, "-pix_fmt", "yuv420p"]
        )
        if bitrate:
            opts += ["-b:v", bitrate]
        else:
            opts += ["-crf", str(crf)] if flags is None else flags
        if enc == "libx264":
            # A preview is watched once, so a larger file made sooner is the better deal.
            opts += ["-preset", "ultrafast" if draft else "veryfast"]
        if ext == ".mp4":
            opts += ["-movflags", "+faststart"]
    if pq:
        opts = opts[: opts.index("-vf")] + opts[opts.index("-vf") + 2 :]
        opts[opts.index("yuv420p")] = "yuv420p10le"
        opts += [
            "-vf",
            "format=gbrpf32le,zscale=pin=709:tin=iec61966-2-1:min=gbr:rin=full:p=2020:t=smpte2084:m=2020_ncl:r=limited:npl=203,format=yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
        ]
    if aud:
        opts += sound_options(ext)
    return [
        FF, "-v", "error", "-y",
        *(["-vaapi_device", "/dev/dri/renderD128"] if enc.endswith("_vaapi") else []),
        *("-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", rate_arg(fps), "-i", "pipe:0"),
        *aud, *opts, str(path),
    ]  # fmt: skip


def feed(args, frames, n, w, h, progress, cancelled, gentle=False):
    """Hand every picture to the encoder in order. Raises its message if it fails.

    A gentle encoder lets everything else on the computer go first."""
    below = dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) if gentle and os.name == "nt" else {}
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log, **below) as proc,
    ):
        last = data = None
        try:
            for i, frame in enumerate(frames, 1):
                if frame is not last:
                    last = data = frame
                    if frame.shape[:2] != (h, w):
                        data = cv.resize(frame, (w, h), interpolation=cv.INTER_AREA)
                    if not data.flags.c_contiguous:
                        data = data.copy()
                if cancelled and cancelled():
                    raise Cancelled("Export cancelled")
                proc.stdin.write(memoryview(data).cast("B"))
                if progress:
                    progress(i, n)
        except (BrokenPipeError, OSError):
            pass  # The encoder exited. Its message is raised below.
        except BaseException:
            proc.kill()
            raise
        finally:
            frames.close()
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait()
        if proc.returncode:
            log.seek(0)
            raise EncoderFailed(log.read().decode(errors="replace")[-900:] or "The encoder stopped")
