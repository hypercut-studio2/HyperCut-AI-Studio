"""Deterministic technical checks. Creative remarks are labelled separately."""

import tempfile
from fractions import Fraction
from pathlib import Path
import av
import cv2 as cv
import numpy as np
from dsl import query
from engine.audio import audible, loudness, write_mix
from engine.model import RATE, animated, duration, ends, safe
from engine.render import Renderer, placement
from engine.shaping import fallback_plan
from engine.type import fontdata, typography_tile

RANK = dict(error=0, warning=1, info=2)


def issue(
    code, severity, message, start, end, clip=None, kind="technical", fix=None, **data
):
    row = dict(code=code, severity=severity, kind=kind, message=message)
    row.update(start=round(float(start), 4), end=round(float(end), 4))
    if clip:
        row["clip"] = clip
    if fix:
        row["fix"] = fix
    return {**row, **data}


def text_box(p, root, name, t):
    """Canvas-pixel bounds and rendered line height of a text clip at local time t."""
    c = animated(p["clips"][name], t)
    w, h = p["width"], p["height"]
    tile = typography_tile(root, c, t, w, h)
    H, W = tile.img.shape[:2]
    mat = placement(c, w, h)
    x, y = tile.x, tile.y
    corners = (
        mat[:, :2] @ np.array([[x, x + W, x + W, x], [y, y, y + H, y + H]]) + mat[:, 2:]
    )
    box = [*corners.min(axis=1), *corners.max(axis=1)]
    size = c.get("size", 54) * float(np.linalg.norm(mat[:, 1]))
    return [float(v) for v in box], size


def settled(c):
    """A local time when entrances have finished and exits have not begun."""
    a, b = c["offset"], c["offset"] + c["dur"]
    first, last = ends(c)
    if "intro" in c:
        a = max(a, first + c["intro"][1])
    if "outro" in c:
        b = min(b, last - c["outro"][1])
    return (a + b) / 2 if b > a else c["offset"] + c["dur"] / 2


def structure(p, root):
    out, end = [], duration(p)
    if not p["clips"]:
        return [issue("empty_timeline", "error", "The timeline has no clips", 0, 0)]
    solo = [k for k, t in p["tracks"].items() if t.get("solo")]
    quiet = {c["track"] for c in p["clips"].values() if solo and not audible(p, c) and audible({**p, "tracks": {c["track"]: {**p["tracks"][c["track"]], "solo": True}}}, c)
             and ("sequence" in c or ("asset" in c and p["assets"][c["asset"]]["audio"]))}  # fmt: skip
    if quiet:
        out.append(issue("track_solo", "warning", f"Solo on {', '.join(solo)} silences {', '.join(sorted(quiet))}, also in the export", 0, end))
    used = {}
    for k, c in p["clips"].items():
        for ref in filter(
            None, [c.get("asset"), c.get("ref"), *(n for _, n in c.get("angles", []))]
        ):
            used.setdefault(ref, []).append(c)
    for name, info in p["assets"].items():
        path = safe(root, info["path"])
        if name in used and not path.is_file():
            a = min(c["at"] for c in used[name])
            b = max(c["at"] + c["dur"] for c in used[name])
            out.append(
                issue(
                    "missing_asset",
                    "error",
                    f"Asset '{name}' has no file at {info['path']}",
                    a,
                    b,
                    fix=f"RELINK {name} FILE",
                    asset=name,
                )
            )
    for g in query.gaps(p):
        if g["scope"] == "picture":
            out.append(
                issue(
                    "picture_gap",
                    "warning",
                    "No picture layer covers this interval",
                    g["start"],
                    g["end"],
                )
            )
    audio = {k for k, t in p["tracks"].items() if t["type"] == "audio"}
    for o in query.overlaps(p):
        a, b = (p["clips"][k] for k in o["clips"])
        if a["kind"] == b["kind"] == "text":
            out.append(
                issue(
                    "overlapping_captions",
                    "warning",
                    "Two text clips share a track and time",
                    o["start"],
                    o["end"],
                    o["clips"][0],
                    fix="QUALITY fix",
                    other=o["clips"][1],
                )
            )
        elif o["track"] not in audio and a["kind"] == b["kind"] == "clip":
            if "intro" in b and o["end"] - o["start"] <= b["intro"][1] + 1 / p["fps"]:
                continue  # A transition between the two shots
            out.append(
                issue(
                    "hidden_overlap",
                    "info",
                    "The later clip covers the earlier one",
                    o["start"],
                    o["end"],
                    o["clips"][0],
                    other=o["clips"][1],
                )
            )
    for row in query.conflicts(p):
        c = p["clips"][row["clip"]]
        out.append(
            issue(
                row["code"],
                "warning",
                row["code"].replace("_", " ").capitalize(),
                c["at"],
                c["at"] + c["dur"],
                row["clip"],
            )
        )
    w, h = p["width"], p["height"]
    for k, c in p["clips"].items():
        a, b = c["at"], c["at"] + c["dur"]
        for folder, field in (
            ("luts", "lut"),
            ("assets", "texture"),
            ("assets", "score"),
        ):
            if field in c and not safe(root / folder, c[field]).is_file():
                out.append(
                    issue(
                        "missing_file",
                        "error",
                        f"{field} file '{c[field]}' is missing",
                        a,
                        b,
                        k,
                    )
                )
        if c["kind"] == "clip" and p["assets"][c["asset"]]["width"]:
            info = p["assets"][c["asset"]]
            fit = (max if c.get("cover") else min)(
                w / info["width"], h / info["height"]
            )
            crop = c.get("crop", [0, 0, 1, 1])
            fit /= max(1e-6, min(crop[2] - crop[0], crop[3] - crop[1]))
            scale = max(
                [
                    abs(c.get("scale", 1)),
                    *(abs(e[1]) for e in c["keys"].get("scale", [])),
                ]
            )
            if fit * scale > 2.05:
                out.append(
                    issue(
                        "heavy_upscale",
                        "warning",
                        f"Footage is enlarged about {fit * scale:.1f} times",
                        a,
                        b,
                        k,
                    )
                )
        if c["kind"] == "text" and c["text"].strip():
            t = settled(c)
            try:
                box, size = text_box(p, root, k, t)
            except (ValueError, OSError) as exc:
                out.append(issue("text_failure", "error", str(exc), a, b, k))
                continue
            lost = fallback_plan(root, c, c["text"], fontdata)[1]
            if lost:
                shown = " ".join(f"{ch} (U+{ord(ch):04X})" for ch in sorted(lost)[:5])
                out.append(
                    issue(
                        "missing_glyph",
                        "error",
                        f"No installed font can draw {shown}",
                        a,
                        b,
                        k,
                        fix=f"SET {k} FALLBACK FONTFILE",
                    )
                )
            x0, y0, x1, y1 = box
            row = dict(box=[round(v / s, 4) for v, s in zip(box, (w, h, w, h))])
            if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
                out.append(
                    issue(
                        "text_outside",
                        "error",
                        "Text is completely outside the canvas",
                        a,
                        b,
                        k,
                        fix="QUALITY fix",
                        **row,
                    )
                )
            elif x0 < -1 or y0 < -1 or x1 > w + 1 or y1 > h + 1:
                out.append(
                    issue(
                        "text_clipped",
                        "error",
                        "Text crosses the canvas edge",
                        a,
                        b,
                        k,
                        fix="QUALITY fix",
                        **row,
                    )
                )
            elif x0 < 0.03 * w or y0 < 0.03 * h or x1 > 0.97 * w or y1 > 0.97 * h:
                out.append(
                    issue(
                        "title_safe",
                        "info",
                        "Text is within 3% of the edge",
                        a,
                        b,
                        k,
                        kind="creative",
                        **row,
                    )
                )
            if size < 0.02 * h:
                out.append(
                    issue(
                        "small_text",
                        "warning",
                        f"Text is {size:.0f} px on a {h} px canvas",
                        a,
                        b,
                        k,
                    )
                )
            rate = len(c["text"]) / c["dur"]
            if rate > 25 and len(c["text"]) > 8:
                out.append(
                    issue(
                        "reading_speed",
                        "warning",
                        f"{rate:.0f} characters per second",
                        a,
                        b,
                        k,
                        kind="creative",
                    )
                )
    if end <= 0:
        out.append(
            issue("empty_timeline", "error", "The sequence has no duration", 0, 0)
        )
    return out


def linear(rgb):
    v = np.asarray(rgb, float) / 255
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return v @ [0.2126, 0.7152, 0.0722]


def contrast(p, root, name, decode=0):
    """Measured contrast of glyph pixels against what they cover, WCAG formula."""
    c = p["clips"][name]
    t = c["at"] + settled(c) - c["offset"]
    # A small sequence with only the clips visible now keeps this quick.
    live = {k: v for k, v in p["clips"].items() if v["at"] <= t < v["at"] + v["dur"]}
    rest = {k: v for k, v in live.items() if k != name}
    pair, readers = [], {}
    try:
        for clips in (live, rest):
            r = Renderer({**p, "clips": clips}, root, decode).borrow(readers)
            try:
                pair.append(r.frame(t)[:, :, :3].astype(np.int16))
            finally:
                r.close()
    finally:
        for x in readers.values():
            x.file.close()
    plain = {
        f: v
        for f, v in c.items()
        if f not in ("box", "shadow", "glows", "glowcolor", "strokes", "highlight")
    }
    r = Renderer(
        {**p, "clips": {name: plain}, "background": "#00000000", "backdrop": ["solid"]},
        root,
    )
    try:
        alpha = r.frame(t)[:, :, 3]
        # Glyph cores, also when the whole title is partly transparent.
        ink = alpha > max(12, 0.78 * int(alpha.max()))
    finally:
        r.close()
    if ink.sum() < 20:
        return None, pair
    glyph = np.median(linear(pair[0][ink]))
    ring = (
        cv.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~ink
    )
    under = (
        np.median(linear(pair[0][ring]))
        if ring.any()
        else np.median(linear(pair[1][ink]))
    )
    hi, lo = max(glyph, under), min(glyph, under)
    return float((hi + 0.05) / (lo + 0.05)), pair


def pictures(p, root, start, end, stats):
    from .timeline import frames

    return [(t, a) for t, a, _ in frames(p, root, stats, start, end)]


def runs(flags, times, step, shortest):
    """Join consecutive true samples into intervals."""
    out, first = [], None
    for t, flag in zip([*times, None], [*flags, False]):
        if flag and first is None:
            first = t
        if flag:
            last = t
        elif first is not None:
            if last + step - first >= shortest - 1e-6:
                out.append((first, last + step))
            first = None
    return out


def moving(p, a, b):
    """Footage or animation that should change between a and b."""
    for k, c in p["clips"].items():
        if p["tracks"][c["track"]]["type"] == "audio" or p["tracks"][c["track"]].get(
            "hide"
        ):
            continue
        if c["at"] < b and c["at"] + c["dur"] > a:
            if (
                c["kind"] == "clip"
                and not p["assets"][c["asset"]].get("still")
                and not c.get("freeze")
            ):
                yield k


def picture_checks(p, root, start, end, stats):
    rows = pictures(p, root, start, end, stats)
    if not rows:
        return [issue("no_frames", "error", "No frames in this range", start, end)]
    out, step = [], 1 / stats["analysis_fps"]
    times = [t for t, _ in rows]
    peak = [int(np.percentile(a, 99.5)) for _, a in rows]
    for a, b in runs([v < 17 for v in peak], times, step, 2 * step):
        out.append(issue("black_frames", "warning", "Frames are black", a, b))
    small = [
        cv.resize(
            cv.cvtColor(a, cv.COLOR_BGR2GRAY), (64, 36), interpolation=cv.INTER_AREA
        ).astype(np.int16)
        for _, a in rows
    ]
    delta = [255.0] + [float(np.abs(a - b).max()) for a, b in zip(small, small[1:])]
    for a, b in runs([d <= 1 for d in delta], times, step, 0.5):
        names = list(moving(p, a, b))
        if names:
            out.append(
                issue(
                    "frozen_frames",
                    "warning",
                    "Moving footage shows the same picture",
                    a,
                    b,
                    names[0],
                )
            )
    # Photosensitivity: area-weighted luminance reversals of 10% of full scale.
    lum = np.array([(a / 255.0) ** 2.2 for a in small])
    change = np.diff(lum, axis=0)
    up = (change > 0.1).mean(axis=(1, 2)) > 0.25
    down = (change < -0.1).mean(axis=(1, 2)) > 0.25
    marks, state = [], 0
    for t, u, d in zip(times[1:], up, down):
        now = 1 if u else -1 if d else 0
        if now and now != state:
            marks.append(t)
            state = now
    for i in range(len(marks) - 6):
        if marks[i + 6] - marks[i] <= 1:
            out.append(
                issue(
                    "flashing",
                    "error",
                    "More than three flashes within one second",
                    marks[i],
                    marks[i + 6],
                )
            )
            break
    detector = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    names = [
        k
        for k, c in p["clips"].items()
        if c["kind"] == "text"
        and c["text"].strip()
        and not p["tracks"][c["track"]].get("hide")
        and c["at"] < end
        and c["at"] + c["dur"] > start
    ]
    limit = 40
    for k in names[:limit]:
        c = p["clips"][k]
        a, b = c["at"], c["at"] + c["dur"]
        try:
            ratio, (_, clean) = contrast(p, root, k)
            box, size = text_box(p, root, k, settled(c))
        except (ValueError, OSError):
            continue  # Already reported by the structural check
        need = 3 if size >= 0.035 * p["height"] else 4.5
        if ratio is not None and ratio < need:
            out.append(
                issue(
                    "low_contrast",
                    "warning",
                    f"Contrast is {ratio:.1f}:1, below {need}:1",
                    a,
                    b,
                    k,
                    ratio=round(ratio, 2),
                )
            )
        gray = cv.cvtColor(clean.astype(np.uint8), cv.COLOR_RGB2GRAY)
        f = 480 / max(gray.shape)
        gray = cv.resize(gray, None, fx=f, fy=f, interpolation=cv.INTER_AREA)
        for x, y, w, h in detector.detectMultiScale(gray, 1.1, 6, minSize=(28, 28)):
            over = max(0, min(box[2], (x + w) / f) - max(box[0], x / f)) * max(
                0, min(box[3], (y + h) / f) - max(box[1], y / f)
            )
            if over > 0.15 * w * h / f**2:
                out.append(
                    issue(
                        "face_covered",
                        "warning",
                        "Text covers a detected face",
                        a,
                        b,
                        k,
                        method="frontal-face detector",
                    )
                )
                break
    if len(names) > limit:
        out.append(
            issue(
                "partial_check",
                "info",
                f"Contrast was measured on {limit} of {len(names)} text clips",
                start,
                end,
            )
        )
    return out


def sound_checks(p, root, start, end):
    voices = [
        k
        for k, c in p["clips"].items()
        if audible(p, c)
        and ("sequence" in c or ("asset" in c and p["assets"][c["asset"]]["audio"]))
        and c["at"] < end
        and c["at"] + c["dur"] > start
    ]
    if not voices:
        return [
            issue("no_audio", "info", "The sequence has no audible clips", start, end)
        ], {}
    with tempfile.TemporaryDirectory(dir=root / "cache", ignore_cleanup_errors=True) as tmp:
        raw = Path(tmp) / "mix.f32"
        # With AUDIO master the finished level counts, otherwise what the clips add up to.
        write_mix(p, root, start, end, raw, limit=bool(p.get("master")))
        from engine.audio import DiskStereo

        x = DiskStereo(raw)
        peak = count = 0
        for i in range(0, len(x), 480000):
            block = np.abs(x[i : i + 480000]).max(axis=1)
            peak = max(peak, float(block.max()))
            idx = np.flatnonzero(block > 1)
            if len(idx):
                if not count:
                    first = i + idx[0]
                last = i + idx[-1]
                count += len(idx)
        stats = dict(peak=round(peak, 4), lufs=loudness(x))
    out = []

    if peak <= 1e-4:
        out.append(
            issue("silent_mix", "error", "Audible clips produce silence", start, end)
        )
    if count:
        hits = np.array([first, last]) / RATE + start
        out.append(
            issue(
                "audio_clipping",
                "error",
                f"The mix peaks at {20 * np.log10(peak):+.1f} dBFS and is clipped",
                hits[0],
                hits[-1],
                fix="QUALITY fix",
                samples=count,
            )
        )
    return out, stats


def levels(p, root, start, end):
    """Loudness and peak of the finished mix, and of every track alone before AUDIO master."""

    def measured(q):
        _, stats = sound_checks(q, root, start, end)
        peak = stats.get("peak", 0)
        lufs = stats.get("lufs")
        return dict(lufs=None if lufs is None else round(lufs, 1), peak_db=round(20 * np.log10(peak), 1) if peak > 1e-6 else None)

    plain = {k: v for k, v in p.items() if k != "master"}
    tracks = {}
    for k in p["tracks"]:
        clips = {j: c for j, c in p["clips"].items() if c["track"] == k and audible(p, c) and ("sequence" in c or ("asset" in c and p["assets"][c["asset"]]["audio"]))}
        if clips:
            tracks[k] = measured({**plain, "clips": clips})
    return dict(start=round(start, 3), end=round(end, 3), mix=measured(p), tracks=tracks, master=p.get("master"))


def report(p, root, start=0.0, end=None, static=False):
    end = duration(p) if end is None else min(end, duration(p))
    issues = structure(p, root)
    checked, stats, sound = ["structure", "typography"], {}, {}
    blocked = any(
        i["code"] in ("missing_asset", "missing_file", "empty_timeline") for i in issues
    )
    skipped = []
    if static or blocked:
        skipped = ["picture", "audio"]
    else:
        issues += picture_checks(p, root, start, end, stats)
        rows, sound = sound_checks(p, root, start, end)
        issues += rows
        checked += ["picture", "audio"]
    issues.sort(key=lambda i: (RANK[i["severity"]], i["start"]))
    count = {s: sum(i["severity"] == s for i in issues) for s in RANK}
    return dict(
        passed=count["error"] == 0 and not skipped,
        range=[start, end],
        counts=count,
        issues=issues,
        checked=checked,
        skipped=skipped,
        audio=sound,
        analysis=stats,
        limits="Heuristic detectors can miss defects. A pass covers only the listed checks.",
    )


def fix(p, root):
    """Apply corrections whose cause and remedy are unambiguous."""
    changes = []
    clips = p["clips"]

    def free(k):
        return not p["tracks"][clips[k]["track"]].get("lock")

    for o in query.overlaps(p):
        a, b = o["clips"]
        first, second = clips[a], clips[b]
        room = second["at"] - first["at"]
        if (
            first["kind"] == second["kind"] == "text"
            and room > 1 / p["fps"]
            and free(a)
        ):
            old, first["dur"] = first["dur"], room
            changes.append(
                dict(
                    clip=a, code="overlapping_captions", field="dur", old=old, new=room
                )
            )
    w, h = p["width"], p["height"]
    for k, c in clips.items():
        if (
            c["kind"] != "text"
            or not c["text"].strip()
            or not free(k)
            or {"x", "y", "scale"} & set(c["keys"])
        ):
            continue
        box, _ = text_box(p, root, k, settled(c))
        x0, y0, x1, y1 = box
        if x0 >= -1 and y0 >= -1 and x1 <= w + 1 and y1 <= h + 1:
            continue
        fit = min(1, 0.94 * w / (x1 - x0), 0.94 * h / (y1 - y0))
        if fit < 1:
            c["scale"] = c.get("scale", 1) * fit
            changes.append(
                dict(clip=k, code="text_clipped", field="scale", new=c["scale"])
            )
            x0, y0, x1, y1 = text_box(p, root, k, settled(c))[0]
        for f, lo, hi, full in (("x", x0, x1, w), ("y", y0, y1, h)):
            shift = max(0, 0.03 * full - lo) - max(0, hi - 0.97 * full)
            if shift:
                old = c.get(f, 0.5)
                c[f] = old + shift / full
                changes.append(
                    dict(clip=k, code="text_clipped", field=f, old=old, new=c[f])
                )
    end = duration(p)
    if end:
        rows, stats = sound_checks(p, root, 0, end)
        if any(r["code"] == "audio_clipping" for r in rows):
            gain = 0.97 / stats["peak"]
            names = [
                k
                for k, c in clips.items()
                if not c.get("mute")
                and (
                    "sequence" in c
                    or ("asset" in c and p["assets"][c["asset"]]["audio"])
                )
            ]
            if all(map(free, names)):
                for k in names:
                    c = clips[k]
                    old, c["volume"] = c.get("volume", 1), c.get("volume", 1) * gain
                    for e in c["keys"].get("volume", []):
                        e[1] *= gain
                    changes.append(
                        dict(
                            clip=k,
                            code="audio_clipping",
                            field="volume",
                            old=old,
                            new=c["volume"],
                        )
                    )
    return changes


def verify_media(path, p=None):
    """Decode a whole file. Compare it with the sequence when one is given."""
    if not Path(path).is_file():
        raise ValueError("No such output: " + Path(path).name)
    problems, facts = [], dict(file=Path(path).name, bytes=Path(path).stat().st_size)
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        v = next(iter(f.streams.video), None)
        if v:
            v.codec_context.thread_type = "AUTO"
            rate = v.average_rate or Fraction(0)
            last, count, bad, back = None, 0, 0, 0
            for frame in f.decode(v):
                count += 1
                bad += bool(frame.is_corrupt)
                if last is not None and (frame.pts is None or frame.pts <= last):
                    back += 1
                last = frame.pts
                if count == 1:
                    facts.update(
                        codec=v.codec_context.name,
                        pixel_format=frame.format.name,
                        width=frame.width,
                        height=frame.height,
                        color=[
                            int(frame.colorspace),
                            int(frame.color_primaries or 0),
                            int(frame.color_trc or 0),
                        ],
                    )
            facts.update(
                frames=count,
                fps=round(float(rate), 4),
                video_seconds=round(count / float(rate), 4) if rate else None,
            )
            if not count:
                problems.append("No video frame decodes")
            if bad:
                problems.append(f"{bad} corrupt frames")
            if back:
                problems.append(f"{back} timestamps do not increase")
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        a = next(iter(f.streams.audio), None)
        if a:
            samples = sum(frame.samples for frame in f.decode(a))
            facts.update(
                audio_codec=a.codec_context.name,
                audio_seconds=round(samples / a.codec_context.sample_rate, 4),
            )
    if v and a and facts.get("video_seconds"):
        drift = facts["audio_seconds"] - facts["video_seconds"]
        facts["audio_minus_video"] = round(drift, 4)
        if abs(drift) > 0.06:
            problems.append(f"Audio and video lengths differ by {drift:.3f} s")
    if p and p["clips"]:
        length = duration(p)
        got = facts.get("video_seconds") or facts.get("audio_seconds") or 0
        facts["sequence_seconds"] = round(length, 4)
        facts["matches_sequence_length"] = abs(got - length) <= 1.5 / p["fps"] + 0.03
    return dict(ok=not problems, problems=problems, **facts)
