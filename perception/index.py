import threading
from contextlib import contextmanager
import av, cv2 as cv, numpy as np
from engine.audio import analyze_file, metrics, DiskStereo
from engine.export import Cancelled
from engine.model import probe
from engine.render import Reader
from . import motion


REST = 20  # Seconds until the speech model gives its memory back
_speech, _turn = {}, threading.RLock()


@contextmanager
def recogniser(weights):
    """The speech model for one listener at a time. Loading it takes longer than hearing a short clip,
    and clips often follow each other, so it stays for a moment."""
    from faster_whisper import WhisperModel

    with _turn:
        if _speech.get("timer"):
            _speech["timer"].cancel()
        if _speech.get("name") != (weights, WhisperModel):
            _speech.update(model=None)  # Never two at the same time
            _speech.update(name=(weights, WhisperModel), model=WhisperModel(weights, device="cpu", compute_type="int8"))
        try:
            yield _speech["model"]
        finally:
            _speech["timer"] = threading.Timer(REST, forget_speech)
            _speech["timer"].daemon = True
            _speech["timer"].start()


def forget_speech():
    with _turn:
        _speech.clear()


def transcript(path, model="tiny", speakers=0):
    from scipy.signal import resample_poly
    from pathlib import Path

    if model not in (
        "tiny",
        "base",
        "small",
        "medium",
        "large-v3",
        "large-v3-turbo",
        "turbo",
    ):
        raise ValueError("Choose a supported Whisper model")
    if not isinstance(path, (np.ndarray, DiskStereo)):
        return analyze_file(Path(path), lambda x: transcript(x, model, speakers))
    data = path
    if len(data) > 90 * 48000:
        combined = []
        for offset in range(0, len(data), 60 * 48000):
            for row in transcript(data[offset : offset + 60 * 48000], model, speakers):
                for key in ("start", "end"):
                    row[key] += offset / 48000
                for word in row["words"]:
                    word[0] += offset / 48000
                    word[1] += offset / 48000
                combined.append(row)
        return combined
    wave = resample_poly(data[:].mean(axis=1), 1, 3).astype("float32")
    if wave.size == 0 or np.max(np.abs(wave)) < 0.001:
        return []
    from .subject import model_path, voice_groups

    weights = model_path(model)
    with recogniser(str(weights) if weights else model) as ears:
        chunks, _ = ears.transcribe(
            wave, word_timestamps=True, condition_on_previous_text=False, vad_filter=True
        )
        result = [
            {
                "start": s.start,
                "end": s.end,
                "text": s.text.strip(),
                "words": [[w.start, w.end, w.word] for w in s.words or []],
            }
            for s in chunks  # The work happens here, one part after the other
        ]

    if speakers:
        voice_groups(wave, result, speakers)
    return result


def analyze(path, stt=False, speakers=0, objects=False, stop=None):
    """Measure a media file. stop is asked before every picture."""
    info = probe(path)
    result = {"media": info}
    if info["audio"]:
        result.update(analyze_file(path, metrics))
        if stt:
            result["speech"] = transcript(path, speakers=speakers)
    if not info["width"]:
        return result

    result.update(measure(watched(path, stop), info["duration"], objects, info["fps"] or 30))
    return result


def watched(path, stop=None, rate=None, a=0.0, b=None):
    """(seconds, small picture, getter of the full one). rate is the most pictures a second."""
    with av.open(str(path)) as f:
        s = f.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        if rate:  # Others look at the same time, and every thread holds several whole pictures
            s.codec_context.thread_count = 3
        if rate and float(s.average_rate or 0) > 2 * rate:
            s.codec_context.skip_frame = "NONREF"  # Pictures that no other one needs are not even unpacked
        first, due = s.start_time or 0, a
        if a > 1:
            f.seek(first + int(a / s.time_base), stream=s, backward=True)
        for picture in f.decode(s):
            if stop and stop():
                raise Cancelled("Nobody needs this measurement any more")
            t = float(((picture.pts or 0) - first) * s.time_base)
            if t < a - 1e-6 or (rate and t < due - 1e-6):
                continue
            if b is not None and t >= b - 1e-6:
                break
            due = t + 0.9 / rate if rate else t
            small = picture.reformat(256, 144, "bgr24").to_ndarray()
            yield round(t, 6), small, lambda p=picture: p.to_ndarray(format="rgb24")


def glance(path, stop=None, rate=10, most=120.0, part=10.0):
    """A quick look at a film, two to three times faster than analyze. Enough to choose good moments.

    It looks at ten pictures a second, and of a long film only at evenly spread parts. The end of a
    shot is known to a tenth of a second, so a shot counts as over at the last picture that surely
    belongs to it. Single odd pictures are not found. closer() looks at every picture of a stretch."""
    info = probe(path)
    length, fps = info["duration"], info["fps"] or 30
    n = 1 if length <= most else int(most // part)
    size = length if n == 1 else part
    out = dict(media=info, glance=True, shots=[], motion=[], faces=[], moving=[], blends=[], odd_frames=[], looked=round(min(length, n * size), 3))
    for i in range(n):
        a = 0.0 if n == 1 else round((i + 0.5) * length / n - size / 2, 3)
        b = length if n == 1 else a + size
        data = measure(watched(path, stop, rate, a, b), b, False, min(rate, fps))
        times = [r[0] for r in data["frame_energy"]]
        if not times:
            continue
        for x, y in zip(data["shots"], [*(s["start"] for s in data["shots"][1:]), None]):
            start = max(a, x["start"])
            end = b if y is None else max([t for t in times if t < y - 1e-6] or [start])
            if end - start > 0.3:
                out["shots"].append(dict(start=start, end=end, duration=end - start))
        slower = max(1.0, fps * (times[-1] - times[0]) / max(1, len(times) - 1))
        for w in data["motion"]:  # Movement from one picture of the file to the next, as analyze gives it
            w["energy"] = round(w["energy"] / slower, 4)
            out["motion"].append(w)
        for k in ("faces", "moving"):
            out[k] += [dict(r, id=r["id"] + 1000 * i) for r in data[k]]
        out["blends"] += data["blends"]
    return out


def closer(path, a, b, stop=None):
    """Every picture of one stretch: times of cuts and of single odd pictures inside it."""
    data = measure(watched(path, stop, None, a, b), b, False, probe(path)["fps"] or 30, light=True)
    return dict(cuts=[s["start"] for s in data["shots"][1:]], odd=data["odd_frames"], pictures=len(data["frame_energy"]))


def camera(prev, gray):
    """Global similarity motion between frames with an inlier-based confidence."""
    pts = cv.goodFeaturesToTrack(prev, 120, 0.01, 7)
    if pts is None or len(pts) < 8:
        return None
    nxt, ok, _ = cv.calcOpticalFlowPyrLK(prev, gray, pts, None)
    good = ok.ravel() == 1
    if good.sum() < 8:
        return None
    m, inliers = cv.estimateAffinePartial2D(pts[good], nxt[good])
    if m is None:
        return None
    h, w = gray.shape
    move = m @ np.array([w / 2, h / 2, 1]) - [w / 2, h / 2]
    zoom = float(np.hypot(m[0, 0], m[1, 0]))
    roll = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    share = float(inliers.mean()) * float(good.mean())
    return [float(move[0] / w), float(move[1] / h), zoom - 1, roll, share]


def label_motion(cam, mag, explained=None):
    """Name the dominant camera move. Picture content moves opposite to the camera.

    explained is the share of all movement that one movement of the whole picture accounts
    for. When it is low, things move, and not the camera."""
    if mag < 0.2:
        return "static"
    if cam is None or cam[4] < 0.45 or (explained is not None and explained < 0.4):
        return "shake_or_local"
    x, y, zoom, roll, _ = cam
    size = dict(
        pan_left=x,
        pan_right=-x,
        tilt_up=y,
        tilt_down=-y,
        zoom_in=zoom * 0.5,
        zoom_out=-zoom * 0.5,
        roll_left=np.radians(roll) * 0.5,
        roll_right=-np.radians(roll) * 0.5,
    )
    name = max(size, key=size.get)
    return name if size[name] > 0.0012 else "shake_or_local"


def structure_match(a, b):
    """Correlation of blurred brightness. Exposure changes and flashes score 1."""
    x, y = (
        cv.resize(v, (32, 18), interpolation=cv.INTER_AREA).astype(np.float32)
        for v in (a, b)
    )
    x, y = x - x.mean(), y - y.mean()
    if x.std() < 4 or y.std() < 4:
        return 1.0
    return float((x * y).mean() / (x.std() * y.std()))


def unbarred(a, b):
    """The picture between plain bars, or None. Bars hide changes when compared."""
    corner = a[0, 0].astype(int)
    ends = np.array([v[y, x] for v in (a, b) for y in (0, -1) for x in (0, -1)], int)
    if np.abs(ends - corner).max() > 3:
        return None
    low = tuple(np.clip(corner - 10, 0, 255).tolist())
    high = tuple(np.clip(corner + 10, 0, 255).tolist())
    used = cv.bitwise_and(cv.inRange(a, low, high), cv.inRange(b, low, high)) == 0
    rows, cols = (np.flatnonzero(used.any(axis=k)) for k in (1, 0))
    if not len(rows):
        return None
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    H, W = used.shape
    full = (y1 - y0 >= H - 4, x1 - x0 >= W - 4)
    # Real bars leave a filled rectangle. A small moving shape does not.
    if full[0] == full[1] or used[y0:y1, x0:x1].mean() < 0.5:
        return None
    if min(y1 - y0, x1 - x0) < 16:
        return None
    return slice(y0, y1), slice(x0, x1)


def spread(a):
    h = cv.calcHist([a], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).flatten()
    return (h / (a.shape[0] * a.shape[1])).astype("float32")


def borders(gray):
    """Shares of the picture that are plain bars at the left, top, right and bottom."""
    out = []
    for a in (gray.T, gray, gray.T[::-1], gray[::-1]):
        plain = np.ptp(a.astype(np.int16), axis=1) <= 6
        same = np.abs(a.mean(axis=1) - float(a[0].mean())) <= 4
        n = int(np.argmin(plain & same)) if not (plain & same).all() else 0
        out.append(round(n / len(a), 3))
    return out


def measure(frames, length, objects=False, fps=30, light=False):
    """Analyse (time, 256x144 BGR, full RGB getter) rows in one pass. light finds only cuts and odd frames."""
    from .objects import Tracks

    tracks = Tracks()
    objects_seen = []
    detector = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    prev = hist = None
    last = {}
    uid = 0
    cuts, windows, boxes, energy = [0.0], [], [], []
    heat = np.zeros((9, 16), int)
    bucket = -1
    still = np.zeros((144, 256, 2), np.float32)
    before = None
    alike = 1.0
    regions, blends, odd = motion.Regions(), motion.Blends(min(fps, 120)), motion.Odd()
    parts, since = [], 0.0
    for i, (t, a, full) in enumerate(frames):
        same = before is not None and (a is before or np.array_equal(a, before))
        old = before
        before = a
        gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
        ch = hist
        cut = False
        if not same:
            ch = (
                cv.calcHist([a], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).flatten()
                / gray.size
            )
            cut = hist is not None and (
                cv.compareHist(
                    hist.astype("float32"),
                    ch.astype("float32"),
                    cv.HISTCMP_BHATTACHARYYA,
                )
                > 0.56
            )
            # Shots can share colours. A sudden loss of structure is also a cut.
            # Fast pans lower the match on every frame, so they do not qualify.
            now = structure_match(prev, gray) if prev is not None else 1.0
            part = unbarred(old, a) if old is not None else None
            if part:
                now = structure_match(prev[part], gray[part])
                cut = cut or (
                    cv.compareHist(
                        spread(np.ascontiguousarray(old[part])),
                        spread(np.ascontiguousarray(a[part])),
                        cv.HISTCMP_BHATTACHARYYA,
                    )
                    > 0.56
                )
            # A still picture that changes in layout and colour at once is a cut as well, even
            # when neither change alone would be enough.
            colour = 0.0
            if hist is not None and alike > 0.9:
                colour = cv.compareHist(hist.astype("float32"), ch.astype("float32"), cv.HISTCMP_BHATTACHARYYA)
            cut = cut or (now < 0.35 and alike > 0.75) or 1 - now + colour > 1
            alike = 1.0 if cut else now
        if cut:
            cuts.append(t)
            last = {}
            if regions.frames > 2:
                parts += regions.window((since + t) / 2, t - since)[1]
            regions.cut()
            blends.cut()
            since = t
        moved = prev is not None and not cut and not same and not light
        d = (
            cv.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            if moved
            else still
        )
        mag = float(np.mean(np.linalg.norm(d, axis=2))) if moved else 0.0
        travels = regions.add(prev, gray, d) if moved else False
        if not light:
            blends.add(t, gray, travels)
        odd.add(t, gray)
        step = float(cv.absdiff(prev, gray).mean()) if prev is not None and not same else 0.0
        energy.append([t, round(mag, 4), round(float(gray.mean()), 2), round(step, 2)])
        if not light and (int(t * 4 + 1e-6) != bucket or cut):
            bucket = int(t * 4 + 1e-6)
            if objects:
                objects_seen.extend(tracks.update(full(), t, cut))
            cam = camera(prev, gray) if moved else None
            grad = cv.convertScaleAbs(cv.Laplacian(gray, cv.CV_16S, ksize=3))
            facts, found = regions.window((since + t) / 2, t - since)
            parts += found
            since = t
            if not same or not windows:
                big = full()
                wide = 480 / max(1, big.shape[1])
                big = cv.cvtColor(big, cv.COLOR_RGB2GRAY)
                if wide < 1:
                    big = cv.resize(big, None, fx=wide, fy=wide, interpolation=cv.INTER_AREA)
                look = dict(
                    sharpness=motion.sharpness(big),
                    exposure=motion.exposure(big),
                    bars=borders(gray),
                    print=motion.fingerprint(gray),
                )
            windows.append(
                dict(
                    t=t,
                    frame=i,
                    motion=label_motion(cam, mag, facts["explained"]),
                    energy=round(mag, 4),
                    camera=None
                    if cam is None
                    else dict(
                        zip(
                            ("dx", "dy", "zoom", "roll", "confidence"),
                            [round(v, 5) for v in cam],
                        )
                    ),
                    busy=cv.resize(grad, (16, 9), interpolation=cv.INTER_AREA).tolist(),
                    luma=cv.resize(gray, (16, 9), interpolation=cv.INTER_AREA).tolist(),
                    histogram=np.round(ch, 4).tolist(),
                    **facts,
                    **look,
                )
            )
            current = {}
            for X, Y, W, H in detector.detectMultiScale(gray, 1.1, 4, minSize=(18, 18)):
                x, y, w, h = map(float, (X / 256, Y / 144, W / 256, H / 144))
                heat[
                    int(y * 9) : int((y + h) * 9) + 1,
                    int(x * 16) : int((x + w) * 16) + 1,
                ] += 1
                _, k = min(
                    [
                        (((x - u) ** 2 + (y - v) ** 2) ** 0.5, key)
                        for key, (u, v, _) in last.items()
                        if key not in current
                    ]
                    + [(0.2, None)],
                    key=lambda row: row[0],
                )
                if k is None:
                    uid += 1
                    k = uid
                    vx = vy = 0
                else:
                    u, v, old = last[k]
                    vx = (x - u) / max(0.001, t - old)
                    vy = (y - v) / max(0.001, t - old)
                current[k] = (x, y, t)
                boxes.append(dict(id=k, t=t, box=[x, y, w, h], velocity=[vx, vy]))
            last = current
        hist = ch
        prev = gray
    # One odd frame inside a shot is a defect or a flash, not two cuts.
    times = [r[0] for r in energy]
    for t in odd.found:
        after = next((x for x in times if x > t + 1e-6), None)
        cuts = [x for x in cuts if x == 0.0 or (abs(x - t) > 1e-6 and x != after)]
    if regions.frames > 2:
        parts += regions.window((since + energy[-1][0]) / 2, max(1e-3, energy[-1][0] - since))[1]
    result = {}
    if objects:
        result.update(objects=objects_seen, object_heatmap=tracks.heat.tolist())
    result.update(
        shots=[
            dict(start=x, end=y, duration=y - x)
            for x, y in zip(cuts, cuts[1:] + [length])
        ],
        motion=windows,
        frame_energy=energy,
        faces=boxes,
        face_heatmap=heat.tolist(),
        moving=parts,
        blends=blends.found,
        odd_frames=odd.found,
    )
    return result


def track(path, start, end, fps, box):
    reader = Reader(path)
    x, y, w, h = box
    points = []
    old = None
    try:
        for i in range(int((end - start) * fps)):
            t = start + i / fps
            im = cv.cvtColor(reader.read(t), cv.COLOR_RGBA2GRAY)
            H, W = im.shape
            if old is None:
                mask = np.zeros_like(im)
                mask[int(y * H) : int((y + h) * H), int(x * W) : int((x + w) * W)] = 255
                template = im[
                    int(y * H) : int((y + h) * H), int(x * W) : int((x + w) * W)
                ].copy()
                pts = cv.goodFeaturesToTrack(im, 80, 0.01, 4, mask=mask)
                if pts is None:
                    raise ValueError("Tracking region needs more contrast")
            else:
                nxt, status, _ = cv.calcOpticalFlowPyrLK(old, im, pts, None)
                ok = status.ravel() == 1
                if ok.sum() < 4:
                    corr = cv.matchTemplate(im, template, cv.TM_CCOEFF_NORMED)
                    _, score, _, (tx, ty) = cv.minMaxLoc(corr)
                    if score < 0.62:
                        raise ValueError(f"Lost target at {t:.3f}s")
                    x, y = tx / W, ty / H
                    mask.fill(0)
                    mask[ty : ty + template.shape[0], tx : tx + template.shape[1]] = 255
                    pts = cv.goodFeaturesToTrack(im, 80, 0.01, 4, mask=mask)
                    if pts is None:
                        raise ValueError(f"Unable to reacquire at {t:.3f}s")
                else:
                    dx, dy = np.median((nxt - pts)[ok, 0], axis=0)
                    x += float(dx / W)
                    y += float(dy / H)
                    pts = nxt[ok]
            points.append([i / fps, x + w / 2, y + h / 2])
            old = im
    finally:
        reader.file.close()
    return points
