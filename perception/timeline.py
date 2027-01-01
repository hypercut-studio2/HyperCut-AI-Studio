"""Timeline measurement with reuse. An edit re-renders only the chunks it touches."""

import hashlib, json, math
import cv2 as cv
import numpy as np
from engine.audio import metrics, write_mix
from engine.export import pictures, workers
from engine.model import duration, frames_in, safe

SPAN = 2.0  # seconds per cached chunk
BUDGET = 400_000_000
ENGINE = "3"


def cuts_of(c):
    """Names of the exact cut-outs that a clip uses."""
    found = [r.get("in") or r.get("out") for r in c.get("fx", ())]
    return sorted({n for n in [*found, c.get("cutout")] if isinstance(n, str)})


def scene_files(p, root, scenes):
    """An image inside a scene can be a loose file even without an IMPORT."""
    out = {}

    def visit(layers):
        for layer in layers:
            if layer.get("type") == "image":
                name = layer["asset"]
                if name in p["assets"]:
                    file = safe(root, p["assets"][name]["path"])
                else:
                    file = safe(root / "assets", name)
                if file.is_file():
                    stat = file.stat()
                    out["image " + name] = [str(file), stat.st_mtime_ns, stat.st_size]
            visit(layer.get("children", ()))

    for scene in scenes.values():
        visit(scene.get("layers", ()))
    return out


def stamps(p, root, clips):
    """Files whose replacement changes the picture."""
    from engine.scene import inside

    out, seen = {}, set()
    for c in clips:
        if "scene" in c:
            seen.update(inside(p, c["scene"]))
        names = [c.get("asset"), c.get("ref"), *(n for _, n in c.get("angles", []))]
        for n in filter(None, names):
            path = p["assets"][n]["path"]
            out[path] = safe(root, path).stat().st_mtime_ns
        for folder, field in (
            ("assets", "score"),
            ("luts", "lut"),
            ("assets", "texture"),
        ):
            if field in c:
                file = safe(root / folder, c[field])
                out[field + c[field]] = file.stat().st_mtime_ns if file.exists() else 0
        for name in cuts_of(c):
            about = p.get("cuts", {}).get(name)
            out["cut " + name] = json.dumps(about, sort_keys=True)
        if "sequence" in c:
            q = c["sequence"]
            out.update(stamps(q, root, q["clips"].values()))
    if seen:
        out.update(scene_files(p, root, {k: p["scenes"][k] for k in seen}))
    return out


def chunk_key(p, root, start, end):
    rows, used = [], []
    for name, c in p["clips"].items():
        tr = p["tracks"][c["track"]]
        if tr["type"] == "audio" or tr.get("hide"):
            continue
        if c["at"] < end and c["at"] + c["dur"] > start:
            used.append(c)
            rows.append([name, {**{f: v for f, v in c.items() if f != "by"}, "at": round(c["at"] - start, 6)}])
    # Merged nodes such as GAUGE draw from sequence time, so position matters.
    absolute = start if any(c["kind"] == "gauge" for c in used) else 0
    from engine.scene import inside

    scenes = {k: p["scenes"][k] for c in used if "scene" in c for k in inside(p, c["scene"])}
    order = [t for t in p["tracks"] if any(c["track"] == t for c in used)]
    frame = [
        p.get(k) for k in "width height fps background backdrop shutter samples".split()
    ]
    from engine.parts import letters

    state = [ENGINE, rows, order, scenes, frame, absolute, stamps(p, root, used), letters(p, root, used, scenes)]
    text = json.dumps(state, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:40]


def pack(rows):
    return np.array([len(r) for r in rows], np.int64), np.frombuffer(
        b"".join(rows), np.uint8
    )


def unpack(sizes, data):
    at = 0
    for n in sizes:
        yield data[at : at + n]
        at += int(n)


def chunk(p, root, start, n, fps, stats):
    """Small pictures for every frame plus one 640-wide picture per quarter second."""
    folder = root / "cache" / "frames"
    folder.mkdir(exist_ok=True)
    path = folder / (chunk_key(p, root, start, start + n / fps) + ".npz")
    if path.exists():
        try:
            with np.load(path) as f:
                stored = [f[k] for k in ("ss", "sd", "ls", "ld")]
            if len(stored[0]) == n:
                path.touch()
                stats["reused"] += 1
                return stored
        except (OSError, ValueError, KeyError):
            pass
    stats["rendered"] += 1
    small, large = [], []
    last = code = None
    bucket = None
    wide = (640, max(2, round(640 * p["height"] / p["width"])))
    for i, a in enumerate(
        pictures(p, root, start, fps, n, workers(p, p["width"], p["height"]), review=True)
    ):
        if a is not last:
            last = a
            bgr = cv.cvtColor(a, cv.COLOR_RGBA2BGR)
            tiny = cv.resize(bgr, (256, 144), interpolation=cv.INTER_AREA)
            code = cv.imencode(".jpg", tiny, [cv.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        small.append(code)
        mark = int((start + i / fps) * 4 + 1e-6)
        if mark != bucket:
            bucket = mark
            big = cv.resize(bgr, wide, interpolation=cv.INTER_AREA)
            large.append(
                cv.imencode(".jpg", big, [cv.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            )
    stored = [*pack(small), *pack(large)]
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, ss=stored[0], sd=stored[1], ls=stored[2], ld=stored[3])
    temp.replace(path)
    rows = sorted(folder.glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)
    total = 0
    for f in rows:
        total += f.stat().st_size
        if total > BUDGET:
            f.unlink(missing_ok=True)
    return stored


def frames(p, root, stats, start=0.0, end=None):
    """Yield (t, 256x144 BGR, 640-wide RGB getter) at up to 30 fps."""
    end = duration(p) if end is None else end
    rate = p["fps"] / max(1, math.ceil(p["fps"] / 30 - 1e-6))
    stats.update(analysis_fps=rate, rendered=0, reused=0)
    size = max(1, round(SPAN * rate))
    count = frames_in(end - start, rate)
    first = round(start * rate)
    for block in range(first // size * size, first + count, size):
        n = min(size, frames_in(duration(p), rate) - block)
        ss, sd, ls, ld = chunk(p, root, block / rate, n, rate, stats)
        large = list(unpack(ls, ld))
        base = int(block / rate * 4 + 1e-6)
        for i, code in enumerate(unpack(ss, sd)):
            if not first <= block + i < first + count:
                continue
            t = (block + i) / rate

            def full(k=int(t * 4 + 1e-6) - base, rows=large):
                a = cv.imdecode(rows[min(k, len(rows) - 1)], cv.IMREAD_COLOR)
                return cv.cvtColor(a, cv.COLOR_BGR2RGB)

            yield round(t, 6), cv.imdecode(code, cv.IMREAD_COLOR), full


def analyze_timeline(p, root, tmp, stt=False, speakers=0, objects=False):
    from .index import measure, transcript

    length = duration(p)
    if length <= 0:
        raise ValueError("The timeline is empty")
    stats = {}
    raw = tmp / "mix.f32"
    write_mix(p, root, 0, length, raw)
    from engine.audio import DiskStereo

    sound = DiskStereo(raw)
    audible = any(sound[i : i + 480000].any() for i in range(0, len(sound), 480000))
    result = dict(
        media=dict(
            path="timeline",
            duration=length,
            width=p["width"],
            height=p["height"],
            fps=p["fps"],
            audio=bool(audible),
        )
    )
    if audible:
        result.update(metrics(sound))
        if stt:
            result["speech"] = transcript(sound, speakers=speakers)
    result.update(measure(frames(p, root, stats), length, objects, min(30, p["fps"])))
    result["analysis"] = dict(stats, chunk_seconds=SPAN)
    return result
