"""Cut-list export for other editors. Effects, type and grades do not transfer."""

import json
from pathlib import Path
from .model import duration

LOST = "Transferred: clip order, source ranges, constant speed and markers. Not transferred: text, shapes, effects, colour, masks, keyframes, ramps and mix automation."


def rational(t, rate):
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": round(t * rate, 6)}


def span(start, length, rate):
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": rational(start, rate),
        "duration": rational(length, rate),
    }


def rows(p, track):
    """Media clips of one track in time order. Later overlaps win."""
    out = []
    for k, c in sorted(p["clips"].items(), key=lambda r: r[1]["at"]):
        if c["track"] == track and c["kind"] == "clip":
            rate = c["length"] / c["span"]
            start = c["in"] + c["offset"] * rate
            at, dur = c["at"], c["dur"]
            if out and out[-1][2] + out[-1][3] > at + 1e-9:
                k0, c0, at0, _, start0, rate0 = out.pop()
                if at > at0 + 1e-9:
                    out.append((k0, c0, at0, at - at0, start0, rate0))
            out.append((k, c, at, dur, start, rate))
    return out


def otio(p):
    fps, tracks = p["fps"], []
    for name, tr in p["tracks"].items():
        children, cursor = [], 0.0
        for k, c, at, dur, start, rate in rows(p, name):
            if at - cursor > 1e-6:
                children.append(
                    {
                        "OTIO_SCHEMA": "Gap.1",
                        "name": "",
                        "source_range": span(0, at - cursor, fps),
                        "effects": [],
                        "markers": [],
                        "metadata": {},
                    }
                )
            info = p["assets"][c["asset"]]
            effects = []
            if abs(rate - 1) > 1e-6 or c.get("reverse"):
                effects = [
                    {
                        "OTIO_SCHEMA": "LinearTimeWarp.1",
                        "name": "",
                        "effect_name": "LinearTimeWarp",
                        "time_scalar": -rate if c.get("reverse") else rate,
                        "metadata": {},
                    }
                ]
            children.append(
                {
                    "OTIO_SCHEMA": "Clip.1",
                    "name": k,
                    "source_range": span(start, dur, fps),
                    "media_reference": {
                        "OTIO_SCHEMA": "ExternalReference.1",
                        "target_url": info["path"],
                        "available_range": span(0, info["duration"], fps),
                        "metadata": {},
                    },
                    "effects": effects,
                    "markers": [],
                    "metadata": {"hypercut": {"asset": c["asset"]}},
                }
            )
            cursor = at + dur
        if children:
            tracks.append(
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": name,
                    "kind": "Audio" if tr["type"] == "audio" else "Video",
                    "children": children,
                    "source_range": None,
                    "effects": [],
                    "markers": [],
                    "metadata": {},
                }
            )
    marks = [
        {
            "OTIO_SCHEMA": "Marker.2",
            "name": k,
            "color": "GREEN",
            "marked_range": span(t, 0, fps),
            "metadata": {},
        }
        for k, t in p["markers"].items()
    ]
    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": p["name"],
        "global_start_time": None,
        "metadata": {"hypercut": {"notes": LOST}},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "source_range": None,
            "children": tracks,
            "effects": [],
            "markers": marks,
            "metadata": {},
        },
    }


def edl(p):
    """CMX3600 for the first picture track that carries footage."""
    n = round(p["fps"])

    def code(t):
        f = round(t * p["fps"])
        return f"{f // n // 3600:02}:{f // n // 60 % 60:02}:{f // n % 60:02}:{f % n:02}"

    names = [k for k, t in p["tracks"].items() if t["type"] != "audio" and rows(p, k)]
    if not names:
        raise ValueError("EDL export needs footage on a picture track")
    lines = [f"TITLE: {p['name']}", "FCM: NON-DROP FRAME", ""]
    for i, (k, c, at, dur, start, rate) in enumerate(rows(p, names[0]), 1):
        lines.append(
            f"{i:03}  AX       V     C        {code(start)} {code(start + dur * rate)} {code(at)} {code(at + dur)}"
        )
        if abs(rate - 1) > 1e-6:
            lines.append(
                f"M2   AX       {rate * p['fps']:.1f}                {code(start)}"
            )
        lines += [
            f"* FROM CLIP NAME: {Path(p['assets'][c['asset']]['path']).name}",
            f"* HYPERCUT ID: {k}",
        ]
    return "\n".join(lines) + "\n", names


def write(p, path):
    if not duration(p):
        raise ValueError("The timeline is empty")
    if path.suffix == ".otio":
        path.write_text(json.dumps(otio(p), indent=1), encoding="utf8")
        return LOST
    text, names = edl(p)
    path.write_text(text, encoding="utf8")
    skipped = f" Only track {names[0]} is written." if len(names) > 1 else ""
    return LOST + skipped
