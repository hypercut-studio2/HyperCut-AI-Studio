"""Answers about what happens in a stretch of footage or of the timeline.

Every answer says what was measured and what was only inferred. A measurement comes from
pixels or samples. An inference comes from a detector or a language model, can be wrong and
carries its confidence where the detector gives one.
"""

import math
from collections import Counter, defaultdict
import numpy as np
from . import events
from .motion import WAYS, repeated, way

MEASURED = "measured: optical flow, brightness, colour and sound levels"
DETECTORS = dict(
    face="inferred: frontal-face detector without a confidence. Profiles and small faces are missed",
    object="inferred: YOLOX. confidence is the mean of its scores",
    region="measured: moves differently from the rest of the picture. It is not recognised",
)


def inside(rows, a, b, key="t"):
    return [r for r in rows if a - 1e-6 <= r[key] < b]


def span(data, a=None, b=None):
    end = data["media"]["duration"]
    a, b = 0.0 if a is None else max(0.0, a), end if b is None else min(b, end)
    if b <= a:
        raise ValueError(f"Choose a range inside 0..{end:g} s")
    return a, b


def tracks(rows, a, b, step=0.25):
    """Rows that share a number, as one path each."""
    by = defaultdict(list)
    for r in inside(rows, a, b):
        by[r["id"]].append(r)
    out = []
    for k, group in by.items():
        box = np.array([r["box"] for r in group], float)
        t = np.array([r["t"] for r in group])
        x, y = box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2
        dx, dy = float(x[-1] - x[0]), float(y[-1] - y[0])
        gone = float(np.hypot(np.diff(x), np.diff(y)).sum())
        cut = (box[:, 0] < 0.01) | (box[:, 1] < 0.01) | (box[:, 0] + box[:, 2] > 0.99) | (box[:, 1] + box[:, 3] > 0.99)
        keep = np.unique(np.linspace(0, len(t) - 1, min(12, len(t))).round().astype(int))
        row = dict(
            id=k,
            start=round(float(t[0]), 3),
            end=round(float(min(b, t[-1] + step)), 3),
            present=round(min(1.0, len(t) * step / max(step, b - a)), 3),
            size=round(float((box[:, 2] * box[:, 3]).mean()), 4),
            touches_edge=round(float(cut.mean()), 3),
            path=[[round(float(v), 3) for v in (t[i], x[i], y[i], box[i, 2], box[i, 3])] for i in keep],
            travelled=round(gone, 3),
        )
        if math.hypot(dx, dy) > 0.04:
            row["heading"] = way(dx, dy)
        if len(t) > 1:
            row["speed"] = round(float(np.max(np.hypot(np.diff(x), np.diff(y)) / np.maximum(1e-3, np.diff(t)))), 3)
        out.append((len(group), row, group))
    out.sort(key=lambda r: (-r[0], -r[1]["size"]))
    return [(row, group) for _, row, group in out]


def subjects(data, a=None, b=None, limit=8):
    """INSPECT subjects: faces, objects and moving regions with their paths."""
    a, b = span(data, a, b)
    out = []
    for kind, name in (("face", "faces"), ("object", "objects"), ("region", "moving")):
        for row, group in tracks(data.get(name, []), a, b)[:limit]:
            row = dict(kind=kind, **row)
            if kind == "object":
                row["label"] = group[0]["label"]
                row["confidence"] = round(float(np.mean([g["confidence"] for g in group])), 3)
            out.append(row)
    used = {r["kind"] for r in out}
    known = [r for r in out if r["kind"] != "region"]
    for r in out:
        if r["kind"] == "region":  # Name what a detector saw in the same place
            for k in known:
                if near(r["path"], k["path"]):
                    r["same_place_as"] = f"{k['kind']} {k['id']}"
                    break
    return dict(
        start=a,
        end=b,
        subjects=out,
        methods={k: v for k, v in DETECTORS.items() if k in used},
        not_asked=[] if "objects" in data else ["objects. Add --objects for people, cars, animals and 77 more"],
        path="seconds, centre x, centre y, width, height as shares of the picture",
    )


def near(p, q):
    """Whether two paths share the place at the same time."""
    hits = 0
    for t, x, y, w, h in p:
        u = min(q, key=lambda r: abs(r[0] - t))
        hits += abs(u[0] - t) < 0.3 and abs(u[1] - x) < (u[3] + w) / 2 and abs(u[2] - y) < (u[4] + h) / 2
    return hits > len(p) / 2


def motion(data, a=None, b=None):
    """INSPECT motion: how much moves, where to, and whether camera or things move."""
    a, b = span(data, a, b)
    e = np.array([r[:2] for r in inside([dict(t=r[0], r=r) for r in data.get("frame_energy", [])], a, b) for r in [r["r"]]], float)
    if not len(e):
        raise ValueError("There is no picture in this range")
    rows = inside(data["motion"], a, b)
    votes = Counter()
    for r in rows:
        if r.get("heading"):
            votes[r["heading"]] += r["energy"] * r["coherence"]
    moves = [m for m in events.moves(data) if m["end"] > a and m["start"] < b and m["motion"] not in ("static", "shake_or_local")]
    explained = [r["explained"] for r in rows if r.get("explained") is not None and r["energy"] > 0.2]
    regions = [row for row, _ in tracks(data.get("moving", []), a, b)[:8]]
    whole = float(np.mean(explained)) if explained else None
    top = int(np.argmax(e[:, 1]))
    if e[:, 1].max() < 0.2:  # A small thing hardly changes the mean of the whole picture
        kind = "things move in front of a still picture" if regions else "still"
    elif whole is not None and whole > 0.6:
        kind = "the whole picture moves" + (", and something in it moves on its own" if regions else "")
    elif regions:
        kind = "things move in front of a still picture"
    else:
        kind = "many small or changing movements"
    return dict(
        start=a,
        end=b,
        summary=kind,
        energy=dict(
            mean=round(float(e[:, 1].mean()), 3),
            peak=round(float(e[top, 1]), 3),
            peak_at=round(float(e[top, 0]), 3),
            still_share=round(float((e[:, 1] < 0.2).mean()), 3),
        ),
        picture_moves=votes.most_common(1)[0][0] if votes else None,
        camera=[{k: m[k] for k in ("motion", "start", "end", "speed", "confidence")} for m in moves[:20]],
        explained_by_camera=None if whole is None else round(whole, 3),
        regions=regions,
        windows=[[round(r["t"], 3), r["energy"], r["motion"], r.get("heading")] for r in thin(rows, 40)],
        method=MEASURED,
        units="energy is the mean displacement per frame in a picture 256 pixels wide. The picture "
        "moves the opposite way to the camera",
    )


def thin(rows, most):
    step = max(1, -(-len(rows) // most))
    return rows[::step]


def side(windows, at, before):
    """The measured window just before or after a cut."""
    rows = [w for w in windows if (w["t"] < at - 1e-6 if before else w["t"] >= at - 1e-6)]
    return (rows[-1] if before else rows[0]) if rows else None


def continuity(data, a=None, b=None):
    """INSPECT continuity: what happens at every change of shot, and what repeats."""
    a, b = span(data, a, b)
    windows, shots = data.get("motion", []), data.get("shots", [])
    joins, notes = [], []
    for s in shots[1:]:
        t = s["start"]
        if not a <= t < b:
            continue
        x, y = side(windows, t, True), side(windows, t, False)
        row = dict(t=round(t, 3), kind="cut")
        if x and y:
            u, v = (np.array(w["luma"], float).ravel() for w in (x, y))
            flat = u.std() < 2 or v.std() < 2
            row["layout_likeness"] = None if flat else round(float(np.corrcoef(u, v)[0, 1]), 3)
            row["colour_likeness"] = round(float(np.sum(np.sqrt(np.multiply(x["histogram"], y["histogram"])))), 3)
            row["brightness_step"] = round(float(v.mean() - u.mean()), 1)
            if not flat and row["layout_likeness"] > 0.8 and row["colour_likeness"] > 0.9:
                row["note"] = "jump cut: both sides show nearly the same picture"
            elif abs(row["brightness_step"]) > 60:
                row["note"] = "large step in brightness"
            elif opposite(x, y):
                row["note"] = f"movement turns from {x['heading']} to {y['heading']}"
            if "note" in row:
                notes.append(dict(t=row["t"], note=row["note"]))
        joins.append(row)
    for r in data.get("blends", []):
        if r["end"] > a and r["start"] < b:
            joins.append(dict(t=round(r["start"], 3), end=round(r["end"], 3), kind=r["kind"], confidence=r["fit"]))
    joins.sort(key=lambda r: r["t"])
    for t in data.get("odd_frames", []):
        if a <= t < b:
            notes.append(dict(t=round(t, 3), note="one frame differs from both neighbours"))
    inner = [s for s in shots if s["end"] > a and s["start"] < b]
    for s in inner:
        if s["duration"] < 0.2 and len(shots) > 1:
            notes.append(dict(t=round(s["start"], 3), note=f"this shot lasts only {s['duration']:.2f} s"))
    twins = repeated(windows, inner)
    for r in twins:
        notes.append(dict(t=round(r["times"][1], 3), note=f"looks like the shot at {r['times'][0]:.2f} s"))
    return dict(
        start=a,
        end=b,
        shots=[dict(start=round(s["start"], 3), end=round(s["end"], 3)) for s in inner],
        changes=joins,
        repeated=twins,
        notes=sorted(notes, key=lambda r: r["t"]),
        method="measured: brightness layout, colour and contrast on both sides of each change",
        limits="Notes describe what is there. A jump cut or a repeated shot can be intended",
    )


def opposite(x, y):
    if not (x.get("heading") and y.get("heading")) or min(x["energy"], y["energy"]) < 0.5 or min(x["coherence"], y["coherence"]) < 0.5:
        return False
    return (WAYS.index(x["heading"]) - WAYS.index(y["heading"])) % 8 in (3, 4, 5)


def composition(data, a=None, b=None):
    """INSPECT composition: where the weight and the main subject of the picture are."""
    a, b = span(data, a, b)
    rows = inside(data.get("motion", []), a, b) or data.get("motion", [])[:1]
    if not rows:
        raise ValueError("There is no picture in this range")
    busy = np.mean([r["busy"] for r in rows], axis=0)
    total = float(busy.sum())
    gx, gy = (np.arange(16) + 0.5) / 16, (np.arange(9) + 0.5) / 9
    centre = [round(float((busy.sum(axis=0) * gx).sum() / total), 3), round(float((busy.sum(axis=1) * gy).sum() / total), 3)] if total > 1 else None
    left, right = float(busy[:, :8].sum()), float(busy[:, 8:].sum())
    found = subjects(data, a, b, 4)["subjects"]
    order = dict(face=0, object=1, region=2)
    main = min(found, key=lambda r: (order[r["kind"]], -r["size"] * r["present"]), default=None)
    out = dict(start=a, end=b, centre_of_detail=centre, balance=round((right - left) / max(1.0, left + right), 3))
    bars = np.median([r.get("bars", [0, 0, 0, 0]) for r in rows], axis=0)
    out["empty_bars"] = dict(zip(("left", "top", "right", "bottom"), [round(float(v), 3) for v in bars]))
    notes = []
    if bars.max() > 0.02:
        notes.append("Part of the picture is a plain bar")
    if main:
        x, y = (float(np.mean([p[i] for p in main["path"]])) for i in (1, 2))
        far = min(math.hypot(x - u, y - v) for u in (1 / 3, 2 / 3) for v in (1 / 3, 2 / 3))
        out["main_subject"] = dict(
            kind=main["kind"], id=main["id"], label=main.get("label"), centre=[round(x, 3), round(y, 3)],
            size=main["size"], from_a_third_point=round(far, 3), from_the_middle=round(math.hypot(x - 0.5, y - 0.5), 3),
        )  # fmt: skip
        if main["touches_edge"] > 0.3:
            notes.append("The main subject is cut off by the edge of the picture for part of the time")
        if main["kind"] == "face":
            top = float(np.mean([p[2] - p[4] / 2 for p in main["path"]]))
            out["main_subject"]["room_above"] = round(top, 3)
            if top < 0.03:
                notes.append("There is hardly any room above the face")
        if main.get("heading") in ("left", "right") and (x > 0.7 if main["heading"] == "right" else x < 0.3):
            notes.append("The subject moves towards the near edge, with little room ahead")
    out.update(
        notes=notes,
        method="measured from detail. The main subject comes from the detectors under INSPECT subjects",
        limits="Numbers for a decision, not a judgement of taste",
    )
    return out


def picture(data, a=None, b=None):
    """Sharpness and exposure of a stretch, compared with the rest of the same footage."""
    a, b = span(data, a, b)
    every = [r for r in data.get("motion", []) if "exposure" in r]
    rows = inside(every, a, b) or every[:1]
    crisp = [r["sharpness"] for r in every if r["sharpness"] is not None]
    here = [r["sharpness"] for r in rows if r["sharpness"] is not None]
    best = float(np.percentile(crisp, 90)) if crisp else 0
    out = dict(
        sharpness=round(float(np.median(here)), 3) if here else None,
        level=round(float(np.mean([r["exposure"]["level"] for r in rows])), 1),
        dark=round(float(np.mean([r["exposure"]["dark"] for r in rows])), 3),
        blown=round(float(np.mean([r["exposure"]["blown"] for r in rows])), 3),
    )
    soft = [r["t"] for r in rows if r["sharpness"] is not None and r["sharpness"] < min(0.3, 0.45 * best)]
    notes = []
    if soft and best > 0.35:
        notes.append(f"Soft or out of focus compared with the rest, {len(soft) * 0.25:.1f} s in all")
        out["soft_at"] = [round(t, 3) for t in thin(soft, 10)]
    if out["blown"] > 0.12:
        notes.append("Large parts are pure white")
    if out["level"] < 28:
        notes.append("Very dark")
    return dict(out, notes=notes)


def sound(data, a=None, b=None):
    a, b = span(data, a, b)
    if not data["media"].get("audio"):
        return dict(state="no sound")
    level = data.get("rms", [])[int(a * 4) : max(int(a * 4) + 1, math.ceil(b * 4))]
    quiet = [[max(a, s), min(b, e)] for s, e in data.get("silence", []) if e > a and s < b]
    hits = sorted((r for r in data.get("onsets", []) if a <= r[0] < b), key=lambda r: -r[1])[:8]
    out = dict(
        level=round(float(np.sqrt(np.mean(np.square(level)))), 4) if level else 0,
        peak_level=max(level, default=0),
        silence=quiet,
        silent_share=round(sum(e - s for s, e in quiet) / (b - a), 3),
        strongest_sounds=[dict(t=t, strength=v) for t, v in sorted(hits)],
        tempo=data.get("tempo"),
    )
    if "speech" in data:
        out["speech"] = [dict(start=round(s["start"], 2), end=round(s["end"], 2), text=s["text"]) for s in data["speech"] if s["end"] > a and s["start"] < b]
    return out


def audio_sync(data, a=None, b=None):
    """INSPECT audio_sync: how pictures and sound line up."""
    a, b = span(data, a, b)
    if not data["media"].get("audio") or not data.get("frame_energy"):
        return dict(start=a, end=b, state="unavailable", why="This needs both picture and sound")
    hits = [r for r in data.get("onsets", []) if a <= r[0] < b]
    cuts = [s["start"] for s in data.get("shots", [])[1:] if a <= s["start"] < b]
    near_ = []
    for t in cuts:
        if hits:
            h = min(hits, key=lambda r: abs(r[0] - t))
            near_.append(dict(cut=round(t, 3), sound=h[0], offset_ms=round((h[0] - t) * 1000)))
    out = dict(start=a, end=b, state="measured", cuts=near_[:60])
    if near_:
        out["cuts_on_sound"] = round(sum(abs(r["offset_ms"]) <= 50 for r in near_) / len(near_), 3)
    whole = lag(data, a, b)
    out["impacts"] = whole or dict(state="unchecked", why="Too few clear movements and sounds to compare")
    if whole and b - a >= 12:
        third = (b - a) / 3
        ends = [lag(data, a, a + third), lag(data, b - third, b)]
        if all(ends) and min(e["confidence"] for e in ends) > 0.25:
            out["drift_ms"] = ends[1]["offset_ms"] - ends[0]["offset_ms"]
    out.update(
        method="measured: sound onsets against cuts, and against sudden changes of the picture",
        units="A positive offset means that the sound comes later than the picture",
        limits="Impacts need events that can be both seen and heard, such as a clap or a hit",
    )
    return out


def lag(data, a, b, reach=0.5):
    """The shift that lines up sudden changes in the picture with sounds."""
    rate = 200
    n = int((b - a) * rate) + 1
    seen, heard = np.zeros(n), np.zeros(n)
    rows = [r for r in data["frame_energy"] if a <= r[0] < b]
    if len(rows) < 8 or n < rate:
        return None
    step = np.array([r[3] if len(r) > 3 else r[1] for r in rows], float)
    push = np.maximum(0, np.diff(step, prepend=step[0]))
    if push.max() <= 0.3:
        return None
    for r, v in zip(rows, push / push.max()):
        seen[int((r[0] - a) * rate)] += v if v > 0.15 else 0
    hits = [r for r in data.get("onsets", []) if a <= r[0] < b]
    if len(hits) < 2 or (seen > 0).sum() < 2:
        return None
    top = max(v for _, v in hits)
    for t, v in hits:
        heard[int((t - a) * rate)] += v / top
    bell = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    x, y = np.convolve(seen, bell, "same"), np.convolve(heard, bell, "same")
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    if norm < 1e-9:
        return None
    m = int(reach * rate)
    size = 2 ** math.ceil(math.log2(2 * n))
    c = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)
    c = np.concatenate([c[-m:], c[: m + 1]]) / norm
    k = int(np.argmax(c))
    return dict(state="measured", offset_ms=round((k - m) / rate * 1000), confidence=round(float(c[k]), 3))


def frames(data, a, b):
    """INSPECT frames: every frame of a short range, for a close look at a transition."""
    a, b = span(data, a, b)
    if b - a > 5:
        raise ValueError("INSPECT frames covers at most 5 seconds")
    cuts = [s["start"] for s in data.get("shots", [])[1:]]
    odd = data.get("odd_frames", [])
    rows = []
    for r in data.get("frame_energy", []):
        if a - 1e-6 <= r[0] < b:
            row = dict(t=r[0], change=r[3], movement=r[1], brightness=r[2])
            if any(abs(r[0] - c) < 1e-4 for c in cuts):
                row["event"] = "cut"
            elif any(abs(r[0] - c) < 1e-4 for c in odd):
                row["event"] = "single odd frame"
            else:
                for x in data.get("blends", []):
                    if x["start"] <= r[0] <= x["end"]:
                        row["event"] = x["kind"]
            rows.append(row)
    return dict(start=a, end=b, frames=rows, method=MEASURED, units="change is the mean difference to the frame before, of 255")


def segment(data, a, b, p=None):
    """INSPECT segment: everything known about a stretch of time, in one answer."""
    a, b = span(data, a, b)
    seen, moved, joins = subjects(data, a, b), motion(data, a, b), continuity(data, a, b)
    frame, pic = composition(data, a, b), picture(data, a, b)
    out = dict(
        start=a,
        end=b,
        shots=joins["shots"],
        changes=joins["changes"],
        motion={k: moved[k] for k in ("summary", "energy", "picture_moves", "camera")},
        subjects=seen["subjects"],
        composition={k: frame[k] for k in ("centre_of_detail", "balance", "empty_bars", "main_subject") if k in frame},
        picture=pic,
        sound=sound(data, a, b),
        notes=[*(n["note"] + f" ({n['t']:.2f} s)" for n in joins["notes"]), *frame["notes"], *pic["notes"]],
    )
    if p is not None:
        live = {k: c for k, c in p["clips"].items() if c["at"] < b and c["at"] + c["dur"] > a}
        out["clips"] = [
            dict(id=k, kind=c["kind"], start=round(max(a, c["at"]), 3), end=round(min(b, c["at"] + c["dur"]), 3), **({"text": c["text"]} if c["kind"] == "text" else {}))
            for k, c in sorted(live.items(), key=lambda r: r[1]["at"])
        ]
    kinds = {s["kind"] for s in seen["subjects"]}
    out["how"] = dict(
        measured=["shots", "changes", "motion", "composition", "picture", "sound levels", *(["moving regions"] if "region" in kinds else [])],
        inferred=[DETECTORS[k] for k in ("face", "object") if k in kinds] + (["inferred: Whisper speech recognition"] if "speech" in data else []),
        not_asked=seen["not_asked"] + ([] if "speech" in data else ["speech. Add --transcript for the words"]),
    )
    return out


# ---------------------------------------------------------------- the timeline itself


def boxes(p, root, name, moments=3):
    """[(time, box in canvas shares)] of a title while it is on screen."""
    from . import quality

    c, out = p["clips"][name], []
    w, h = p["width"], p["height"]
    for i in range(moments):
        t = c["offset"] + c["dur"] * (i + 0.5) / moments if i != moments // 2 else quality.settled(c)
        box = quality.text_box(p, root, name, t)[0]
        out.append((c["at"] + t - c["offset"], [box[0] / w, box[1] / h, box[2] / w, box[3] / h]))
    return out


def face_of(root, c):
    """Family, style and weight that the font file itself states."""
    import io
    from fontTools.ttLib import TTFont
    from engine.type import fontdata

    font = TTFont(io.BytesIO(fontdata(root, c.get("font", ""))), lazy=True)
    names = font["name"]
    weight = int(font["OS/2"].usWeightClass) if "OS/2" in font else None
    axes = {a.axisTag: [a.minValue, a.maxValue] for a in font["fvar"].axes} if "fvar" in font else {}
    if "wght" in axes:
        weight = int(c.get("axes", {}).get("wght", next(a.defaultValue for a in font["fvar"].axes if a.axisTag == "wght")))
    return dict(
        family=names.getDebugName(16) or names.getDebugName(1),
        style=names.getDebugName(17) or names.getDebugName(2),
        weight=weight,
        variable=bool(axes),
    )


def typography(p, root, names=None):
    """INSPECT typography: the face, size, contrast and place of every title, and collisions."""
    from engine.shaping import fallback_plan
    from engine.type import fontdata
    from . import quality

    rows, places = {}, {}
    chosen = [k for k, c in p["clips"].items() if c["kind"] == "text" and c["text"].strip() and (not names or k in names)]
    h = p["height"]
    for k in chosen:
        c = p["clips"][k]
        row = dict(text=c["text"], start=round(c["at"], 3), end=round(c["at"] + c["dur"], 3))
        try:
            row["font"] = dict(asked=c.get("font") or "built-in bold sans", **face_of(root, c))
            fonts, lost = fallback_plan(root, c, c["text"], fontdata)
            if lost:
                row["cannot_draw"] = sorted(lost)
            places[k] = boxes(p, root, k)
            box, size = quality.text_box(p, root, k, quality.settled(c))
            ratio = quality.contrast(p, root, k)[0]
        except (ValueError, OSError, KeyError) as exc:
            rows[k] = dict(row, state="unchecked", why=str(exc)[:200])
            continue
        letters = len("".join(c["text"].split()))
        need = max(0.8, len(c["text"]) / 17)
        row.update(
            size=dict(pixels=round(size, 1), share_of_height=round(size / h, 4)),
            box=[round(v, 4) for v in places[k][1][1]],
            contrast=None if ratio is None else round(ratio, 2),
            characters_per_second=round(letters / c["dur"], 1),
            comfortable_seconds=round(need, 2),
        )
        notes = []
        if c["dur"] < 0.7 * need:
            notes.append(f"On screen for {c['dur']:.2f} s. Reading it takes about {need:.1f} s")
        if size < 0.022 * h:
            notes.append("Very small")
        if ratio is not None and ratio < 3:
            notes.append(f"Contrast is only {ratio:.1f}:1")
        for t, b in places[k]:
            if min(b[0], b[1], 1 - b[2], 1 - b[3]) < 0:
                notes.append(f"Leaves the picture at {t:.2f} s")
                break
        rows[k] = dict(row, notes=notes)
    hits = collisions(p, places)
    fonts = Counter(f"{r['font']['family']} {r['font']['weight']}" for r in rows.values() if "font" in r)
    return dict(
        titles=rows,
        collisions=hits,
        fonts=dict(fonts),
        method="measured on the drawn letters. Family and weight are read from the font file",
        limits="Titles on the timeline only. Text inside scenes, groups and footage is not covered",
    )


def collisions(p, places):
    """Titles that cover each other at the same time."""
    out, keys = [], list(places)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            x, y = p["clips"][a], p["clips"][b]
            s, e = max(x["at"], y["at"]), min(x["at"] + x["dur"], y["at"] + y["dur"])
            if e - s <= 0.5 / p["fps"]:
                continue
            u, v = (min(places[k], key=lambda r: abs(r[0] - (s + e) / 2))[1] for k in (a, b))
            over = max(0, min(u[2], v[2]) - max(u[0], v[0])) * max(0, min(u[3], v[3]) - max(u[1], v[1]))
            small = min((u[2] - u[0]) * (u[3] - u[1]), (v[2] - v[0]) * (v[3] - v[1]))
            if over > 0.03 * max(1e-9, small):
                out.append(dict(clips=[a, b], start=round(s, 3), end=round(e, 3), share=round(over / small, 3)))
    return out
