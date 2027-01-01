"""Questions answered from measurements. Every answer names its method."""

import re
import numpy as np
from .objects import CLASSES


def peaks(rows, gap, count):
    """Strongest separated samples from [t, value]."""
    out = []
    for t, v in sorted(rows, key=lambda r: -r[1]):
        if v > 0 and all(abs(t - u) >= gap for u, _ in out):
            out.append((t, v))
            if len(out) == count:
                break
    return out


def smooth(data):
    e = np.array([[r[0], r[1]] for r in data.get("frame_energy", [])], float)
    if len(e) > 4:
        e[:, 1] = np.convolve(e[:, 1], np.ones(5) / 5, "same")
    return e


def moves(data):
    """Merge neighbouring windows that share a camera label."""
    out = []
    rows = data.get("motion", [])
    ends = [r["t"] for r in rows[1:]] + [data["media"]["duration"]]
    for r, end in zip(rows, ends):
        speed = conf = 0.0
        if r.get("camera"):
            speed = float(np.hypot(r["camera"]["dx"], r["camera"]["dy"]))
            speed += abs(r["camera"]["zoom"]) * 0.5
            conf = r["camera"]["confidence"]
        if out and out[-1]["motion"] == r["motion"] and out[-1]["end"] >= r["t"] - 1e-6:
            row = out[-1]
            row["end"] = end
            row["speed"] = max(row["speed"], speed)
            row["_c"].append(conf)
        else:
            out.append(
                dict(motion=r["motion"], start=r["t"], end=end, speed=speed, _c=[conf])
            )
    for row in out:
        row["confidence"] = round(float(np.mean(row.pop("_c"))), 3)
        row["speed"] = round(row["speed"], 5)
    return out


def rank(data, count=8):
    """A compact list of moments worth looking at."""
    return dict(
        cuts=[s["start"] for s in data.get("shots", [])[1:]],
        motion_peaks=[
            dict(t=round(t, 3), energy=round(v, 3))
            for t, v in peaks(smooth(data).tolist(), 0.4, count)
        ],
        audio_impacts=[
            dict(t=t, strength=v) for t, v in peaks(data.get("onsets", []), 0.15, count)
        ],
        camera_moves=[
            m for m in moves(data) if m["motion"] not in ("static", "shake_or_local")
        ][:40],
        silences=data.get("silence", []),
        tempo=data.get("tempo"),
        faces=len({f["id"] for f in data.get("faces", [])}),
        method="measured optical flow, histograms and onset energy",
    )


def words(q):
    return set(re.findall(r"[a-z]+", q.lower()))


def classes_in(q):
    w = words(q)
    w |= {x[:-1] for x in w if x.endswith("s")} | {
        x[:-2] for x in w if x.endswith("es")
    }
    found = [c for c in CLASSES if set(c.split("_")) <= w]
    if w & {"vehicle"}:
        found += "car bus truck motorcycle".split()
    if w & {"people", "human", "man", "woman"}:
        found.append("person")
    return list(dict.fromkeys(found))


SPOKEN = {
    "say",
    "says",
    "said",
    "saying",
    "word",
    "mention",
    "mentions",
    "talk",
    "talks",
    "spoken",
}


def needs(q):
    flags = ["--objects"] if classes_in(q) else []
    return flags + (["--transcript"] if words(q) & SPOKEN else [])


def search(data, q, limit=5, fps=30):
    w = words(q)
    end = data["media"]["duration"]

    def answer(method, rows, note=None):
        out = dict(query=q, method=method, results=rows[:limit])
        return dict(out, note=note) if note else out

    def around(t, before=0.4, after=0.6):
        return dict(
            start=round(max(0, t - before), 3), end=round(min(end, t + after), 3)
        )

    similar = re.search(r"(?:similar to|like|matches)\s+(f:)?([\d.]+)", q.lower())
    if similar:
        t = float(similar.group(2)) / (fps if similar.group(1) else 1)
        rows = data.get("motion", [])
        if not rows:
            return answer("unavailable", [], "No picture was measured")
        ref = min(rows, key=lambda r: abs(r["t"] - t))

        def score(r):
            colour = np.sum(np.sqrt(np.multiply(r["histogram"], ref["histogram"])))
            a, b = (np.array(x["luma"], float) for x in (r, ref))
            return 0.5 * colour + 0.5 * (1 - np.mean(abs(a - b)) / 255)

        best = peaks(
            [(r["t"], score(r)) for r in rows if abs(r["t"] - ref["t"]) > 0.5],
            0.75,
            limit,
        )
        return answer(
            "heuristic: colour histogram and brightness layout",
            [dict(t=a, confidence=round(float(b), 3), **around(a)) for a, b in best],
        )
    names = classes_in(q)
    if names:
        if "objects" not in data:
            return answer("unavailable", [], "Install yolox.onnx for object search")
        rows = []
        for s in data["shots"]:
            hits = [
                o
                for o in data["objects"]
                if o["label"] in names and s["start"] <= o["t"] < s["end"]
            ]
            if hits:
                top = max(hits, key=lambda o: o["confidence"])
                rows.append(
                    dict(
                        start=s["start"],
                        end=s["end"],
                        first_seen=min(o["t"] for o in hits),
                        label=top["label"],
                        box=top["box"],
                        confidence=round(top["confidence"], 3),
                    )
                )
        rows.sort(key=lambda r: -r["confidence"])
        return answer("model: YOLOX detections grouped by shot", rows)
    if w & SPOKEN:
        if "speech" not in data:
            return answer("unavailable", [], "No transcript was produced")
        wanted = (
            w
            - SPOKEN
            - set(
                "the a an find when they he she it someone about where every shot".split()
            )
        )
        rows = []
        for s in data["speech"]:
            hit = wanted & words(s["text"])
            if hit:
                share = round(len(hit) / len(wanted), 3)
                rows.append(
                    dict(
                        start=s["start"], end=s["end"], text=s["text"], confidence=share
                    )
                )
        rows.sort(key=lambda r: -r["confidence"])
        return answer("model: Whisper transcript word match", rows)
    if w & {"face", "faces"} and w & {"cover", "caption", "covers", "text", "title"}:
        low = [f for f in data.get("faces", []) if f["box"][1] + f["box"][3] > 0.72]
        spans = []
        for f in low:
            if spans and f["t"] - spans[-1]["end"] < 0.6:
                spans[-1]["end"] = f["t"] + 0.25
            else:
                spans.append(dict(start=f["t"], end=f["t"] + 0.25, box=f["box"]))
        return answer(
            "model: frontal-face detector against a bottom caption band", spans
        )
    if w & {"silence", "silent", "quiet", "pause", "pauses"}:
        rows = [dict(start=a, end=b) for a, b in data.get("silence", [])]
        return answer(
            "measured: level below 0.008 RMS for 250 ms",
            sorted(rows, key=lambda r: r["start"] - r["end"]),
        )
    if w & {"audio", "sound", "loud", "loudest", "impact", "hit", "beat", "bang"}:
        rows = peaks(data.get("onsets", []), 0.15, limit)
        top = rows[0][1] if rows else 1
        return answer(
            "measured: onset energy",
            [
                dict(t=t, strength=v, relative=round(v / top, 3), **around(t))
                for t, v in rows
            ],
        )
    if w & {"camera", "pan", "tilt", "zoom", "roll"}:
        kinds = w & {"pan", "tilt", "zoom", "roll"}
        rows = [
            m
            for m in moves(data)
            if m["motion"] not in ("static", "shake_or_local")
            and (not kinds or m["motion"].split("_")[0] in kinds)
        ]
        slow = w & {"slow", "slowest", "gentle"}
        rows.sort(key=lambda m: m["speed"] if slow else -m["speed"])
        return answer("measured: similarity transform fitted to tracked points", rows)
    if w & {"dark", "darkest", "bright", "brightest"}:
        sign = -1 if w & {"dark", "darkest"} else 1
        rows = peaks(
            [(r[0], 256 + sign * r[2]) for r in data.get("frame_energy", [])],
            0.75,
            limit,
        )
        return answer(
            "measured: mean brightness",
            [
                dict(t=t, brightness=round((v - 256) * sign, 1), **around(t))
                for t, v in rows
            ],
        )
    if w & {"static", "still", "calm", "slowest"}:
        rows = [m for m in moves(data) if m["motion"] == "static"]
        rows.sort(key=lambda m: m["start"] - m["end"])
        return answer("measured: optical-flow energy", rows)
    if w & {"motion", "movement", "fastest", "fast", "action", "moving"}:
        rows = peaks(smooth(data).tolist(), 0.5, limit)
        return answer(
            "measured: optical-flow energy",
            [dict(t=round(t, 3), energy=round(v, 3), **around(t)) for t, v in rows],
        )
    return answer(
        "unsupported",
        [],
        "No local model understands this request. Supported: motion, camera, audio impacts, "
        "silence, brightness, faces under captions, COCO objects, spoken words, similar to TIME",
    )


ZONES = dict(
    lower=(0.1, 0.74, 0.8, 0.18),
    upper=(0.1, 0.07, 0.8, 0.18),
    middle=(0.1, 0.41, 0.8, 0.18),
    lower_left=(0.05, 0.74, 0.42, 0.18),
    lower_right=(0.53, 0.74, 0.42, 0.18),
    upper_left=(0.05, 0.07, 0.42, 0.18),
    upper_right=(0.53, 0.07, 0.42, 0.18),
)


def safe_zones(data, start=0.0, end=None):
    """Rank caption rectangles by face overlap, then by detail behind the text."""
    end = data["media"]["duration"] if end is None else end
    rows = [r for r in data.get("motion", []) if start - 0.25 <= r["t"] < end]
    if not rows:
        raise ValueError("No measured pictures in this range")
    busy = np.max([r["busy"] for r in rows], axis=0) / 255
    luma = np.mean([r["luma"] for r in rows], axis=0) / 255
    faces = [f["box"] for f in data.get("faces", []) if start - 0.25 <= f["t"] < end]
    objects = [
        o["box"]
        for o in data.get("objects", [])
        if start - 0.25 <= o["t"] < end and o["label"] == "person"
    ]

    def covered(zone, boxes):
        x, y, w, h = zone
        area = 0
        for u, v, a, b in boxes:
            over = max(0, min(x + w, u + a) - max(x, u)) * max(
                0, min(y + h, v + b) - max(y, v)
            )
            area = max(area, over / max(1e-6, a * b))
        return area

    out = []
    for name, zone in ZONES.items():
        x, y, w, h = zone
        cells = np.s_[
            int(y * 9) : int(np.ceil((y + h) * 9)),
            int(x * 16) : int(np.ceil((x + w) * 16)),
        ]
        face, person = covered(zone, faces), covered(zone, objects)
        detail, light = float(busy[cells].mean()), float(luma[cells].mean())
        out.append(
            dict(
                zone=name,
                box=list(zone),
                pos=[round(x + w / 2, 3), round(y + h / 2, 3)],
                score=round(max(0, 1 - 1.5 * face - 0.3 * person - 1.2 * detail), 3),
                face_overlap=round(face, 3),
                person_overlap=round(person, 3),
                detail=round(detail, 3),
                brightness=round(light, 3),
                text_color="#ffffff" if light < 0.55 else "#101010",
            )
        )
    out.sort(key=lambda r: -r["score"])
    return dict(
        start=start,
        end=end,
        zones=out,
        method="frontal-face boxes and local detail. Profiles and hidden faces can be missed",
    )
