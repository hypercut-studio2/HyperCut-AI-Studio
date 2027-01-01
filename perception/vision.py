"""Find moments by describing them. Local SigLIP 2 picture and text encoders.

Footage is encoded once and remembered, so a new question only encodes its own words.
Pictures and words meet in one space. The closest pictures are the answer.
"""

import base64, hashlib, json, os, threading
import av
import cv2 as cv
import numpy as np
from engine.model import duration, safe

FILES = "vision_model_quantized.onnx text_model_quantized.onnx tokenizer.json".split()
MODEL = "siglip2-base-patch16-224-q8"
EVERY = 0.5  # seconds between looks
LOOKS = 1500  # most pictures taken from one file
# Cosine similarity. Measured on benchmarks/search: see docs/MEASUREMENTS.md
LIKELY, POSSIBLE = 0.075, 0.06
IDLE = 60  # seconds before the word model gives its memory back
_lock = threading.Lock()
_held = {}


def home(root=None):
    from .subject import model_path

    found = [model_path("siglip2/" + f, root) for f in FILES]
    return (
        found[0].parent if all(found) and len({f.parent for f in found}) == 1 else None
    )


def need(root):
    where = home(root)
    if where is None:
        raise ValueError(
            "Finding shots by description needs the SigLIP 2 model, about 412 MB. "
            "Run python packaging/models.py --search"
        )
    return where


def session(path):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False  # Return memory after each picture
    o.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) - 1))
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def reader(where):
    """The word model takes over a second to load, and questions come in groups."""
    if _held.get("where") != where:
        from tokenizers import Tokenizer

        _held.update(
            where=where,
            words=Tokenizer.from_file(str(where / "tokenizer.json")),
            net=session(where / "text_model_quantized.onnx"),
        )
    if "timer" in _held:
        _held["timer"].cancel()
    _held["timer"] = threading.Timer(IDLE, release)
    _held["timer"].daemon = True
    _held["timer"].start()
    return _held["words"], _held["net"]


def release():
    with _lock:
        _held.clear()


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def save(path, **arrays):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.npz")
    np.savez(tmp, **arrays)
    try:
        tmp.replace(path)
    except OSError:  # Another reader has it open. It already holds the same answer.
        tmp.unlink(missing_ok=True)


def ask(root, text):
    """One unit vector for a question. Kept on disk, because the encoder is large."""
    text = " ".join(text.lower().split())
    if not text:
        raise ValueError("Describe what to look for")
    key = hashlib.sha256(f"{MODEL}|{text}".encode()).hexdigest()[:40]
    path = root / "cache" / "words" / (key + ".npz")
    if path.is_file():
        try:
            with np.load(path) as f:
                return f["v"]
        except (OSError, ValueError, KeyError):
            pass
    where = need(root)
    with _lock:
        words, net = reader(where)
        ids = words.encode(text).ids[:64]
        out = net.run(["pooler_output"], {"input_ids": np.array([ids], np.int64)})[0][0]
    v = unit(out.astype(np.float32))
    save(path, v=v)
    return v


def shots_of(path):
    """(time, small RGB picture) at regular intervals."""
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        s = f.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        length = float(s.duration * s.time_base) if s.duration else 0
        if not length and f.duration:
            length = f.duration / av.time_base
        step, due = max(EVERY, length / LOOKS), 0.0
        w = 448
        h = max(2, round(w * s.codec_context.height / s.codec_context.width / 2) * 2)
        for frame in f.decode(s):
            t = float(((frame.pts or 0) - (s.start_time or 0)) * s.time_base)
            if t + 1e-6 >= due:
                yield t, frame.reformat(w, h, "rgb24").to_ndarray()
                due = max(due + step, t + step / 2)


def timeline_shots(p, root):
    from .timeline import frames

    length = duration(p)
    step, due = max(EVERY, length / LOOKS), 0.0
    for t, _, full in frames(p, root, {}):
        if t + 1e-6 >= due:
            yield t, full()
            due += step


def encode(root, rows, progress=None):
    """Times, unit vectors and thumbnails. An unchanged picture is encoded once."""
    where, net = need(root), None
    times, vectors, thumbs, last = [], [], [], None
    for t, im in rows:
        tiny = cv.resize(im, (32, 18), interpolation=cv.INTER_AREA).astype(int)
        if last is not None and np.abs(tiny - last).mean() < 1.5:
            times.append(t)
            vectors.append(vectors[-1])
            thumbs.append(thumbs[-1])
            continue
        last = tiny
        x = cv.resize(im, (224, 224), interpolation=cv.INTER_AREA)
        x = (x.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        with _lock:
            net = net or session(where / "vision_model_quantized.onnx")
            v = net.run(["pooler_output"], {"pixel_values": x})[0][0]
        small = cv.resize(
            im,
            (192, max(2, round(192 * im.shape[0] / im.shape[1]))),
            interpolation=cv.INTER_AREA,
        )
        code = cv.imencode(".jpg", small[..., ::-1], [cv.IMWRITE_JPEG_QUALITY, 80])[1]
        times.append(t)
        vectors.append(unit(v.astype(np.float32)))
        thumbs.append(code.tobytes())
        if progress:
            progress(t)
    if not times:
        raise ValueError("No picture could be read")
    return np.array(times), np.array(vectors, np.float16), thumbs


def look(p, root, name, progress=None):
    """The remembered vectors for one asset or for the timeline."""
    if name == "timeline":
        from .timeline import chunk_key

        length = duration(p)
        if not length:
            raise ValueError("The timeline is empty")
        stamp = chunk_key(p, root, 0, length)
        rows = lambda: timeline_shots(p, root)
    else:
        source = safe(root, p["assets"][name]["path"])
        info = source.stat()
        length = p["assets"][name]["duration"]
        stamp = json.dumps([str(source), info.st_size, info.st_mtime_ns])
        rows = lambda: shots_of(source)
    key = hashlib.sha256(f"{MODEL}|{EVERY}|{LOOKS}|{stamp}".encode()).hexdigest()[:40]
    path = root / "cache" / "seen" / (key + ".npz")
    if path.is_file():
        try:
            with np.load(path) as f:
                ends = np.cumsum(f["sizes"])
                blob = f["thumbs"].tobytes()
                thumbs = [blob[b - n : b] for n, b in zip(f["sizes"], ends)]
                return f["times"], f["vectors"].astype(np.float32), thumbs, length
        except (OSError, ValueError, KeyError):
            pass
    times, vectors, thumbs = encode(root, rows(), progress)
    save(
        path,
        times=times,
        vectors=vectors,
        sizes=np.array([len(b) for b in thumbs]),
        thumbs=np.frombuffer(b"".join(thumbs), np.uint8),
    )
    return times, vectors.astype(np.float32), thumbs, length


def moments(times, vectors, question, length, count):
    """Best separate stretches. A stretch ends when the picture or the match changes."""
    score = vectors @ question
    middle = float(np.median(score))
    step = float(np.median(np.diff(times))) if len(times) > 1 else length
    free = np.ones(len(times), bool)
    for _ in range(count):
        if not free.any():
            return
        k = int(np.argmax(np.where(free, score, -9)))
        floor = score[k] - max(0.012, 0.35 * (score[k] - middle))
        a = b = k
        same = lambda i: free[i] and score[i] >= floor and vectors[i] @ vectors[k] > 0.8
        while a > 0 and same(a - 1):
            a -= 1
        while b < len(times) - 1 and same(b + 1):
            b += 1
        free[a : b + 1] = False
        stop = times[b + 1] if b + 1 < len(times) else length
        yield (
            dict(
                start=round(float(times[a]), 3),
                end=round(float(min(length, max(stop, times[a] + min(step, 0.1)))), 3),
                best=round(float(times[k]), 3),
                score=round(float(score[k]), 4),
            ),
            k,
        )


def grade(score):
    return "likely" if score >= LIKELY else "possible" if score >= POSSIBLE else "weak"


def find(p, root, query, where=None, limit=5, thumbs=False, progress=None):
    """Rank moments of the chosen footage by how well the picture fits the words."""
    if where in (None, "all"):
        names = [
            k for k, a in p["assets"].items() if a.get("width") and not a.get("graphic")
        ]
        if not names:
            raise ValueError("Import footage or pictures first")
    else:
        if where != "timeline" and not p["assets"][where].get("width"):
            raise ValueError(f"'{where}' has no picture")
        names = [where]
    if not 1 <= limit <= 50:
        raise ValueError("--limit is 1..50")
    need(root)
    question, rows = ask(root, query), []
    for name in names:
        times, vectors, pics, length = look(p, root, name, progress)
        for row, k in moments(times, vectors, question, length, limit):
            still = name != "timeline" and p["assets"][name]["still"]
            row = dict(asset=name, verified=False, **row, match=grade(row["score"]))
            if name != "timeline":
                span = "" if still else f" IN {row['start']} OUT {row['end']}"
                row["use"] = f"CLIP add {name} ON V1 AT 0{span}"
            if thumbs:
                row["picture"] = (
                    "data:image/jpeg;base64," + base64.b64encode(pics[k]).decode()
                )
            rows.append(row)
    rows.sort(key=lambda r: -r["score"])
    rows = rows[:limit]
    out = dict(
        query=query, method="model: SigLIP 2 picture and text similarity", results=rows
    )
    if not any(r["match"] == "likely" for r in rows):
        out["note"] = (
            "Nothing matches well. These are only the closest pictures. Look at them "
            "before use, or describe the shot differently"
        )
    out["weak_only"] = not any(r["match"] == "likely" for r in rows)
    out["note"] = out.get(
        "note",
        "Review each suggestion. Even a high similarity score can identify an absent object.",
    )
    out["limits"] = (
        "Single pictures are compared, so actions over time, sounds and small details can be missed"
    )
    return out
