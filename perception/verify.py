"""VERIFY: a list of checks, each with its result, its evidence and how it was made.

PASS       measured, and nothing is wrong
WARNING    measured, and worth a look
FAIL       measured, and wrong
UNCHECKED  it could not be measured. This is never counted as a pass

Levels build on each other. structural reads the timeline. sampled draws chosen moments.
full looks at every frame and the whole mix. A finished file has its own level, export.
"""

import math, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import av
import cv2 as cv
import numpy as np
from engine.audio import audible
from engine.model import RATE, animated, duration, ends
from engine.render import Reader, Renderer
from . import quality, visibility

LEVELS = ("structural", "sampled", "full")
ORDER = ("FAIL", "UNCHECKED", "WARNING", "PASS")
EYES = min(3, os.cpu_count() or 1)  # Measurements side by side. More are not faster on four cores
MANY = 60  # Clips that are drawn one by one before the rest is reported as unchecked
KNOWN = dict(
    media="Every file that the timeline uses is there",
    timeline="No empty stretches and no clips that contradict each other",
    fonts="Every title has its font, and the font can draw its characters",
    titles_on_canvas="Titles lie inside the picture",
    reading_time="Titles stay long enough to be read",
    every_clip_seen="Every picture clip can be seen at some time",
    contrast="Titles stand out from what is behind them",
    title_collisions="Titles do not cover each other",
    transitions="Every transition changes the picture",
    borders="Footage leaves no empty bars",
    transparency="The finished picture is opaque",
    moving_titles="Moving titles stay inside the picture",
    faces="Titles do not cover faces",
    black_frames="No black pictures",
    frozen_frames="Moving footage does not stand still",
    odd_frames="No single frames that differ from both neighbours",
    flashing="No flashing above three times a second",
    sound="The mix is neither silent nor clipped",
    silence="No long silent stretches",
)
STAGES = dict(
    structural="media timeline fonts titles_on_canvas reading_time".split(),
    sampled="every_clip_seen contrast title_collisions transitions borders transparency moving_titles".split(),
    full="faces black_frames frozen_frames odd_frames flashing sound silence".split(),
)


class Unchecked(Exception):
    """A measurement was not possible. The text says why."""


class Report:
    def __init__(self, pool=None):
        self.rows, self.pool, self.later, self.last = [], pool, [], []

    def check(self, name, method, work, about=None):
        """Run one measurement. work returns (problems, evidence). With a pool several run side by side."""
        row = dict(check=name, about=about or KNOWN.get(name, name))
        self.rows.append(row)
        if self.pool:
            self.later.append(self.pool.submit(self.measure, row, method, work))
        else:
            self.measure(row, method, work)
        return row

    def each(self, name, method, items, work, about=None):
        """The same measurement of many clips, side by side when there is a pool."""
        n = min(len(items), EYES) if self.pool else 0
        if n < 2:
            return self.check(name, method, lambda: work(items), about)
        cut = [len(items) * i // n for i in range(n + 1)]  # Neighbours in time stay together, so a film is read forwards
        jobs = [self.pool.submit(work, items[a:b]) for a, b in zip(cut, cut[1:])]

        def together():
            rows, evidence = [], {}
            for job in jobs:
                more, facts = job.result()
                rows += more
                for k, v in facts.items():
                    evidence[k] = {**evidence.get(k, {}), **v} if isinstance(v, dict) else evidence.get(k, 0) + v
            return sorted(rows, key=lambda x: x.get("start", 0)), evidence

        row = dict(check=name, about=about or KNOWN.get(name, name))
        self.rows.append(row)
        self.last.append(lambda: self.measure(row, method, together))

    @staticmethod
    def measure(row, method, work):
        """A crash is not a pass."""
        try:
            problems, evidence = work()
            worst = min((ORDER.index(x["status"]) for x in problems), default=3)
            row.update(status=ORDER[worst], evidence=evidence, method=method)
            if problems:
                row["problems"] = problems[:20]
                if len(problems) > 20:
                    row["more_problems"] = len(problems) - 20
        except Unchecked as exc:
            row.update(status="UNCHECKED", why=str(exc), method=method)
        except Exception as exc:
            row.update(status="UNCHECKED", why=f"{type(exc).__name__}: {exc}"[:300], method=method)

    def result(self, level, **extra):
        for job in self.later:
            job.result()
        for gather in self.last:
            gather()
        counts = {s: sum(r["status"] == s for r in self.rows) for s in ORDER}
        return dict(
            verdict=next((s for s in ORDER if counts[s]), "UNCHECKED"),
            level=level,
            counts=counts,
            checks=sorted(self.rows, key=lambda r: ORDER.index(r["status"])),
            **extra,
        )


def problem(status, message, **where):
    return dict(status=status, message=message, **{k: round(v, 3) if isinstance(v, float) else v for k, v in where.items() if v is not None})


# ---------------------------------------------------------------- the timeline


def timeline(p, root, tmp, level="sampled", pool=None):
    """Check the timeline up to a level. Checks of higher levels are named, not assumed."""
    if level not in LEVELS:
        raise ValueError("Levels are " + ", ".join(LEVELS))
    if pool is None and level != "structural" and len(p["clips"]) > 2:
        with ThreadPoolExecutor(EYES, "verify") as own:
            return timeline(p, root, tmp, level, own)
    depth, r = LEVELS.index(level), Report(pool)
    if not p["clips"]:
        r.check("timeline", "the clip list", lambda: ([problem("FAIL", "The timeline is empty")], {}))
        return r.result(level, not_covered=[])
    issues = structural(p, root, r)
    if depth >= 1:
        sampled(p, root, r, issues)
    if depth >= 2:
        full(p, root, tmp, r)
    return r.result(
        level,
        source="timeline",
        not_covered=[n for s in LEVELS[depth + 1 :] for n in STAGES[s]],
        limits="A pass covers the listed checks. It does not say that the video is good.",
    )


def picked(issues, codes, status=None):
    """Problems made of the rows that QUALITY reports under these codes."""
    grade = dict(error="FAIL", warning="WARNING")
    return [
        problem(status or grade[i["severity"]], i["message"], clip=i.get("clip"), start=i["start"], end=i["end"], fix=i.get("fix"))
        for i in issues
        if i["code"] in codes and i["severity"] in grade
    ]


def structural(p, root, r):
    found, trouble = [], None
    try:
        found = quality.structure(p, root)
    except Exception as exc:
        trouble = f"{type(exc).__name__}: {exc}"

    def from_issues(codes, evidence):
        def work():
            if trouble:
                raise Unchecked(trouble)
            return picked(found, codes), evidence

        return work

    files = {c.get("asset") or c.get("ref") for c in p["clips"].values()} - {None}
    titles = [c for c in p["clips"].values() if c["kind"] == "text" and c["text"].strip()]
    how = "reads the timeline and the file system"
    r.check("media", how, from_issues({"missing_asset", "missing_file"}, dict(files_used=len(files))))
    odd = {"empty_timeline", "picture_gap", "picture_on_audio_track", "silent_asset_on_audio_track", "missing_sidechain", "shorter_than_a_frame", "edges_longer_than_clip"}
    r.check("timeline", how, from_issues(odd, dict(clips=len(p["clips"]), seconds=round(duration(p), 3))))
    r.check("fonts", "opens every font file and asks it for every character", from_issues({"missing_glyph", "text_failure"}, dict(titles=len(titles))))
    r.check("titles_on_canvas", "bounds of the drawn letters once they have settled", from_issues({"text_outside", "text_clipped"}, dict(titles=len(titles))))

    def reading():
        rows = []
        for k, c in p["clips"].items():
            if c["kind"] != "text" or len(c["text"].strip()) < 2:
                continue
            need = max(0.5, len(c["text"]) / 25)
            if c["dur"] < 0.6 * need:
                rows.append(problem("FAIL" if c["dur"] < 0.3 * need else "WARNING", f"{len(c['text'])} characters in {c['dur']:.2f} s", clip=k, start=c["at"], end=c["at"] + c["dur"]))
        return rows, dict(titles=len(titles), rule="25 characters a second at most, and half a second at least")

    r.check("reading_time", how, reading)
    if p.get("memory"):
        from dsl.memory import problems

        def remembered():
            return [problem("FAIL" if x["kind"] == "approved" else "WARNING", x["message"], clip=x["clip"]) for x in problems(p)], dict(restrictions_to_read=p["memory"].get("restrictions", []))

        r.check("memory", "compares the timeline with the project memory", remembered, "Approved scenes are unchanged and nothing rejected is used")
    return found


def sampled(p, root, r, issues):
    how = "small pictures drawn with and without each clip"
    pictures = [
        k for k, c in sorted(p["clips"].items(), key=lambda r: r[1]["at"])
        if p["tracks"][c["track"]]["type"] != "audio" and not p["tracks"][c["track"]].get("hide")
        and (c["kind"] != "clip" or p["assets"][c["asset"]]["width"])
    ]  # fmt: skip
    broken = any(i["code"] in ("missing_asset", "missing_file") for i in issues)

    def need_pictures():
        if broken:
            raise Unchecked("A file is missing, so the picture cannot be drawn")

    def seen(names):
        need_pictures()
        rows = []
        with visibility.Look(p, root, 2 if r.pool else 0) as look:
            for k in names:
                got = visibility.find(look, k, quick=True)
                if got["seen"] and got.get("how") != "heard only":
                    continue
                c = p["clips"][k]
                bad = c["kind"] in ("text", "neon")
                why = got.get("why") or got["picture"]
                rows.append(problem("FAIL" if bad else "WARNING", f"Never visible: {why}", clip=k, start=c["at"], end=c["at"] + c["dur"]))
        if len(pictures) > MANY and names[:1] == pictures[:1]:
            rows.append(problem("UNCHECKED", f"Only the first {MANY} of {len(pictures)} clips were drawn"))
        return rows, dict(clips_drawn=len(names))

    texts = [k for k in pictures if p["clips"][k]["kind"] == "text" and p["clips"][k]["text"].strip()]

    def contrast(names):
        need_pictures()
        rows, table = [], {}
        for k in names:
            c, ratio = p["clips"][k], quality.contrast(p, root, k, 2 if r.pool else 0)[0]
            table[k] = None if ratio is None else round(ratio, 2)
            if ratio is None:
                rows.append(problem("FAIL", "No letter can be seen while the title should be settled", clip=k, start=c["at"], end=c["at"] + c["dur"]))
            elif ratio < 3:
                rows.append(problem("FAIL" if ratio < 1.8 else "WARNING", f"Contrast is {ratio:.1f}:1. Aim for 3:1 or more", clip=k, start=c["at"], end=c["at"] + c["dur"], fix=f"SET {k} BOX #000000b0"))
        if len(texts) > MANY and names[:1] == texts[:1]:
            rows.append(problem("UNCHECKED", f"Only the first {MANY} of {len(texts)} titles were measured"))
        return rows, dict(ratios=table)

    def collisions():
        from .moments import boxes, collisions as overlapping

        hits = overlapping(p, {k: boxes(p, root, k) for k in texts[: 4 * MANY]})
        return [
            problem("FAIL" if h["share"] > 0.15 else "WARNING", f"{h['clips'][0]} and {h['clips'][1]} overlap by {h['share']:.0%} of the smaller one", clip=h["clips"][0], start=h["start"], end=h["end"])
            for h in hits
        ], dict(titles=len(texts))

    def transitions():
        need_pictures()
        rows, count = [], 0
        with visibility.Look(p, root, 2 if r.pool else 0) as look:
            q = look.p
            for k in pictures:
                c = q["clips"][k]
                first, last = ends(c)
                edges = [(side, c["at"] - c["offset"] + (first + c[side][1] / 2 if side == "intro" else last - c[side][1] / 2)) for side in ("intro", "outro") if side in c]
                if "join" in c:
                    first, second = (c["sequence"]["clips"][n] for n in c["join"][:2])
                    edges.append(("join", c["at"] - c["offset"] + (second["at"] + first["at"] + first["dur"]) / 2))
                for side, t in edges:
                    if not c["at"] <= t < c["at"] + c["dur"]:
                        rows.append(problem("WARNING", f"The {side} transition was trimmed away", clip=k, start=c["at"], end=c["at"] + c["dur"]))
                        continue
                    count += 1
                    if count > MANY:
                        continue
                    bare = dict(c)
                    if side == "join":  # The outgoing clip alone, without the incoming one
                        bare["sequence"] = {**c["sequence"], "clips": {c["join"][0]: c["sequence"]["clips"][c["join"][0]]}}
                        bare.pop("join")
                    else:
                        bare.pop(side)
                    other = Renderer({**q, "clips": {**q["clips"], k: bare}}, root, look.decode).borrow(look.readers)
                    try:
                        a = other.frame(t)[:, :, :3].astype(np.int16)
                    finally:
                        other.close()
                    if float((np.abs(look.frame(t) - a).max(axis=2) > visibility.LEVEL).mean()) < visibility.LEAST:
                        name = c["join"][2] if side == "join" else c[side][0]
                        rows.append(problem("WARNING", f"The {side} transition '{name}' changes nothing that can be seen", clip=k, start=t, end=t))
        if count > MANY:
            rows.append(problem("UNCHECKED", f"Only the first {MANY} of {count} transitions were drawn"))
        return rows, dict(transitions=count)

    def borders():
        need_pictures()
        from .brief import bars

        rows = [problem("WARNING", f"{share:.0%} of the picture is empty beside the footage", start=t, end=t, fix="PROJECT background blur 24") for t, share in bars(p, root)]
        return rows, dict(rule="footage on the plain background, middle of up to 24 stretches")

    def opaque():
        need_pictures()
        rows, low = [], 255
        end = duration(p)
        with visibility.Look(p, root, 2 if r.pool else 0) as look:
            for t in visibility.times(0, end, 7):
                a = look.renderer().frame(t)[:, :, 3]
                low = min(low, int(a.min()))
                if a.min() < 250:
                    rows.append(problem("WARNING", f"{float((a < 250).mean()):.0%} of the picture is transparent. MP4 shows it as black. Use MOV or WebM, or set a background", start=t, end=t))
                    break
        return rows, dict(lowest_opacity=round(low / 255, 3), moments=7)

    def moving():
        rows, count = [], 0
        margin = (p.get("brief") or {}).get("safe_area", 0.0)
        w, h = p["width"], p["height"]
        for k, c in p["clips"].items():
            if c["kind"] != "text" or not c["text"].strip() or not {"x", "y", "scale", "rotation"} & set(c["keys"]):
                continue
            count += 1
            times = [c["offset"] + c["dur"] * i / 12 for i in range(13)]
            for t in times:
                now = animated(c, min(t, c["offset"] + c["dur"] - 0.5 / p["fps"]))
                if now.get("opacity", 1) < 0.1:
                    continue
                box = quality.text_box(p, root, k, min(t, c["offset"] + c["dur"] - 0.5 / p["fps"]))[0]
                inner = min(box[0] / w, box[1] / h, 1 - box[2] / w, 1 - box[3] / h)
                if inner < margin - 0.002:
                    where = "leaves the picture" if inner < 0 else f"comes within {inner:.1%} of the edge"
                    rows.append(problem("WARNING", f"The title {where} while it moves", clip=k, start=c["at"] + t - c["offset"], end=c["at"] + t - c["offset"]))
                    break
        return rows, dict(moving_titles=count, margin=margin, moments_per_title=13)

    r.each("every_clip_seen", how, pictures[:MANY], seen)
    r.each("contrast", "letters against their surroundings, WCAG formula", texts[:MANY], contrast)
    r.check("title_collisions", "bounds of the drawn letters at three moments", collisions)
    r.check("transitions", "the picture halfway, with and without the transition", transitions)
    r.check("borders", "transparency around the footage", borders)
    r.check("transparency", "alpha of the finished picture", opaque)
    r.check("moving_titles", "bounds of the letters along their way", moving)


def full(p, root, tmp, r):
    from dsl.runner import inspect_video

    end, stats, trouble, rows, data = duration(p), {}, None, [], {}
    try:
        rows = quality.picture_checks(p, root, 0, end, stats)
        data = inspect_video(p, ["inspect", "video", "timeline"], root, tmp)
    except Exception as exc:
        trouble = f"{type(exc).__name__}: {exc}"

    def from_pictures(codes):
        def work():
            if trouble:
                raise Unchecked(trouble)
            partial = [i for i in rows if i["code"] == "partial_check"]
            more = [problem("UNCHECKED", i["message"]) for i in partial if "face_covered" in codes]
            return picked(rows, codes) + more, dict(frames=round(end * stats["analysis_fps"]), frames_per_second=stats["analysis_fps"])

        return work

    how = "every frame of the timeline, at most 30 a second"
    r.check("faces", "frontal-face detector on the settled moment of each title", from_pictures({"face_covered"}))
    r.check("black_frames", how, from_pictures({"black_frames", "no_frames"}))
    r.check("frozen_frames", how, from_pictures({"frozen_frames"}))
    r.check("flashing", how, from_pictures({"flashing"}))

    def odd():
        if trouble:
            raise Unchecked(trouble)
        return [problem("WARNING", "One frame differs from both neighbours", start=t, end=t) for t in data.get("odd_frames", [])], dict(frames=len(data.get("frame_energy", [])))

    r.check("odd_frames", how, odd)
    heard = {}

    def sound():
        found, stats = quality.sound_checks(p, root, 0, end)
        heard.update(stats)
        if not stats:
            return [], dict(state="The timeline has no audible clips")
        return picked(found, {"silent_mix", "audio_clipping"}), dict(peak=stats["peak"], loudness=stats["lufs"])

    def silence():
        if trouble:
            raise Unchecked(trouble)
        if not heard:
            return [], dict(state="The timeline has no audible clips")
        rows = [problem("WARNING", f"Silent for {b - a:.1f} s", start=a, end=b) for a, b in data.get("silence", []) if b - a >= 2]
        return rows, dict(longest=round(max((b - a for a, b in data.get("silence", [])), default=0), 2), rule="reported from 2 s")

    r.check("sound", "the whole mix, sample by sample", sound)
    r.check("silence", "the whole mix in steps of 10 ms", silence)


# ---------------------------------------------------------------- a finished file


class Film:
    """Small pictures of a finished file, read forwards."""

    def __init__(self, path, size):
        self.reader, self.size = Reader(path), size
        info = self.reader.stream
        self.fps = float(info.average_rate or 30)

    def frame(self, t):
        a = self.reader.read(t + 0.25 / self.fps)
        return cv.resize(a[:, :, :3], self.size, interpolation=cv.INTER_AREA).astype(np.int16)

    def close(self):
        self.reader.file.close()


def apart(a, b):
    """(mean difference, mean difference of the worst small area) of two pictures."""
    d = np.abs(a - b).mean(axis=2).astype(np.float32)
    n = max(4, d.shape[0] // 14)
    return float(d.mean()), float(cv.blur(d, (n, n)).max())


def export(path, p, root, deep=False):
    """Check a finished file on its own and against the timeline."""
    facts = quality.verify_media(path, p)
    r, clips = Report(), bool(p and p["clips"])
    brief = (p or {}).get("brief") or {}
    end = duration(p) if clips else 0
    picture = facts.get("width")

    r.check("decodes", "decodes the whole file", lambda: ([problem("FAIL", x) for x in facts["problems"]], dict(frames=facts.get("frames"), codec=facts.get("codec") or facts.get("audio_codec"))), "The file can be read to the end")

    def size():
        if not picture:
            raise Unchecked("The file has no picture")
        have, rows = f"{facts['width']}x{facts['height']}", []
        if brief.get("size") and brief["size"] != have:
            rows.append(problem("FAIL", f"The brief asks for {brief['size']}, the file is {have}"))
        if clips and abs(facts["width"] / facts["height"] / (p["width"] / p["height"]) - 1) > 0.01:
            rows.append(problem("FAIL", f"The shape differs from the canvas {p['width']}x{p['height']}, so the picture is stretched"))
        return rows, dict(file=have, canvas=f"{p['width']}x{p['height']}" if p else None)

    def rate():
        if not picture:
            raise Unchecked("The file has no picture")
        want = brief.get("fps") or (p["fps"] if clips else None)
        rows = []
        if want and abs(facts["fps"] - want) > 0.02:
            rows.append(problem("FAIL" if brief.get("fps") else "WARNING", f"{facts['fps']:g} frames a second instead of {want:g}"))
        return rows, dict(file=facts["fps"], wanted=want)

    def length():
        if not clips:
            raise Unchecked("The timeline is empty, so there is nothing to compare with")
        got = facts.get("video_seconds") or facts.get("audio_seconds") or 0
        slack = 1.5 / (facts.get("fps") or p["fps"]) + (0 if picture else 0.05)
        rows = [] if abs(got - end) <= slack else [problem("FAIL", f"The file lasts {got:.3f} s, the timeline {end:.3f} s")]
        return rows, dict(file=got, timeline=round(end, 3))

    def streams():
        if not clips:
            raise Unchecked("The timeline is empty, so there is nothing to compare with")
        wants = bool(quality.sound_checks(p, root, 0, min(end, 0.1))[1]) or sounding(p)
        has = "audio_codec" in facts
        rows = []
        if wants and not has:
            rows.append(problem("FAIL", "The timeline has sound, the file has none"))
        return rows, dict(sound=has, timeline_has_sound=wants)

    def together():
        if not picture or "audio_seconds" not in facts:
            raise Unchecked("This needs both picture and sound")
        off = facts["audio_minus_video"]
        return [problem("FAIL", f"Sound and picture differ by {off:.3f} s in length")] if abs(off) > 0.06 else [], dict(seconds=off)

    def tags():
        if not picture:
            raise Unchecked("The file has no picture")
        if facts["height"] < 720 or facts.get("codec") not in ("h264", "hevc", "av1"):
            return [], dict(state="Players agree on the colours of this kind of file")
        good = facts["color"][1] in (1, 9)
        return [] if good else [problem("WARNING", "HD colours without tags. Some players show them differently")], dict(tags=facts["color"])

    def pictures():
        if not clips or not picture:
            raise Unchecked("This needs a picture in the file and a timeline")
        shape = facts["width"] / facts["height"] / (p["width"] / p["height"])
        if abs(shape - 1) > 0.02:
            raise Unchecked("The shape differs from the canvas, so pixels cannot be compared")
        rows, worst = [], dict(mean=0.0, area=0.0, at=0.0)
        n = facts["frames"]
        with visibility.Look(p, root, 2 if r.pool else 0) as look:
            film, again, exact = Film(path, (look.p["width"], look.p["height"])), 0, None
            try:
                count = n if deep else min(n, 24)
                bad = []
                for i in np.unique(np.linspace(0, n - 1, count).round().astype(int)):
                    t = min(float(i) / film.fps, end - 0.5 / p["fps"])
                    mean, area = apart(film.frame(float(i) / film.fps), look.frame(t))
                    look.frames.clear()
                    if mean > 9 or area > 45:
                        # The timeline was drawn small, and fine lines can look different then. So nothing is
                        # called wrong before the picture was drawn in its real size.
                        if len(bad) < 8:
                            exact, again = exact or Renderer(p, root, 2), again + 1
                            real = cv.resize(exact.frame(t)[:, :, :3], film.size, interpolation=cv.INTER_AREA).astype(np.int16)
                            mean, area = apart(film.frame(float(i) / film.fps), real)
                        if mean > 9 or area > 45:
                            bad.append(t)
                    if area > worst["area"]:
                        worst = dict(mean=round(mean, 2), area=round(area, 2), at=round(t, 3))
                if bad:
                    rows.append(problem("FAIL", f"{len(bad)} of {count} compared pictures differ from the timeline. The timeline was edited after the export, or the file is damaged", start=bad[0], end=bad[-1]))
            finally:
                film.close()
                if exact:
                    exact.close()
        return rows, dict(compared=int(count), largest_difference=worst, drawn_again_in_full_size=again, unit="levels of 255, mean of the picture and of its worst small area")

    def sounds():
        if "audio_codec" not in facts or not clips:
            raise Unchecked("This needs sound in the file and a timeline")
        a, b = envelope_of_file(path), envelope_of_mix(p, root, end)
        n = min(len(a), len(b))
        if n < 20 or b[:n].max() < 1e-3:
            raise Unchecked("The mix is too short or silent")
        best, at = max((like(a, b, k), k) for k in range(-12, 13))
        level = 20 * math.log10(max(1e-6, float(np.sqrt((a[:n] ** 2).mean()))) / max(1e-6, float(np.sqrt((b[:n] ** 2).mean()))))
        rows = []
        if best < 0.9:
            rows.append(problem("FAIL", f"The sound differs from the timeline (likeness {best:.2f} of 1)"))
        elif abs(at) > 4:
            rows.append(problem("FAIL", f"The sound is shifted by {at * 10} ms"))
        if abs(level) > 1.5:
            rows.append(problem("WARNING", f"The sound is {level:+.1f} dB from the timeline"))
        return rows, dict(likeness=round(best, 3), shift_ms=at * 10, level_db=round(level, 2))

    def weight():
        most = brief.get("max_megabytes")
        got = facts["bytes"] / 1e6
        rows = [problem("FAIL", f"{got:.1f} MB, the brief allows {most:g}")] if most and got > most else []
        return rows, dict(megabytes=round(got, 3), allowed=most)

    r.check("size", "the decoded pictures", size, "Width and height are right")
    r.check("frame_rate", "the container", rate, "Frames per second are right")
    r.check("duration", "decoded frames", length, "The file is as long as the timeline")
    r.check("streams", "the container", streams, "Sound is there when the timeline has sound")
    r.check("sound_and_picture_length", "decoded frames and samples", together, "Sound and picture end together")
    r.check("colour_tags", "the decoded pictures", tags, "Players know how to show the colours")
    r.check("pictures_match", f"{'every frame' if deep else 'up to 24 frames'} compared with the timeline", pictures, "The file shows what the timeline shows")
    r.check("sound_matches", "loudness over time compared with the mix", sounds, "The file sounds like the timeline")
    r.check("file_size", "the file system", weight, "The file is not larger than the brief allows")
    return {**facts, **r.result("export", source=Path(path).name)}


def sounding(p):
    return any(
        audible(p, c)
        and ("sequence" in c or ("asset" in c and p["assets"][c["asset"]]["audio"]))
        for c in p["clips"].values()
    )  # fmt: skip


def steps(x):
    """Level in steps of 10 ms."""
    hop = RATE // 100
    n = len(x) // hop * hop
    return np.sqrt((x[:n].reshape(-1, hop, 2) ** 2).mean(axis=(1, 2)))


def envelope_of_file(path):
    out, spare = [], np.zeros((0, 2), np.float32)
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        convert = av.AudioResampler(format="flt", layout="stereo", rate=RATE)
        s = f.streams.audio[0]
        for frame in f.decode(s):
            for part in convert.resample(frame):
                spare = np.vstack([spare, part.to_ndarray().reshape(-1, 2)])
            if len(spare) > RATE:
                n = len(spare) // 480 * 480
                out.append(steps(spare[:n]))
                spare = spare[n:]
    out.append(steps(spare))
    return np.concatenate(out)


def envelope_of_mix(p, root, end):
    from engine.audio import DiskStereo, write_mix
    from engine.store import scratch

    with scratch(root / "cache") as tmp:
        raw = Path(tmp) / "mix.f32"
        write_mix(p, root, 0, end, raw)
        x = DiskStereo(raw)
        return np.concatenate([steps(x[i : i + RATE * 10]) for i in range(0, len(x), RATE * 10)] or [np.zeros(0)])


def like(a, b, k):
    """Correlation of two level curves when the first is moved back by k steps."""
    a, b = (a[k:], b) if k >= 0 else (a, b[-k:])
    n = min(len(a), len(b))
    if n < 10:
        return 0.0
    x, y = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    if x.std() < 1e-5 or y.std() < 1e-5:  # A steady sound has no shape to compare
        return 1.0 if abs(a[:n].mean() - b[:n].mean()) < 0.25 * max(1e-4, b[:n].mean()) else 0.0
    return float((x * y).mean() / (x.std() * y.std()))


# ---------------------------------------------------------------- two versions


def differences(p, root, snapshots, first, second="now", a=0.0, b=None, step=0.25):
    """INSPECT differences: when and where two versions show or sound different.

    A version is a snapshot, 'now', or a file in out/."""
    from dsl import query
    from .timeline import chunk_key

    def source(name):
        if name == "now":
            return p
        if name in snapshots:
            return {k: v for k, v in snapshots[name].items() if k != "brief"}
        from engine.model import safe

        path = safe(root / "out", name.removeprefix("out/"))
        if not path.is_file():
            raise ValueError(f"'{name}' is neither a snapshot nor a file in out/")
        return path

    one, two = source(first), source(second)
    drawn = [x for x in (one, two) if isinstance(x, dict)]
    if not drawn:
        raise ValueError("Compare a file with a snapshot or with now")
    shape = drawn[-1]
    looks, size, ends = [], None, []
    k = visibility.LONG / max(shape["width"], shape["height"])
    size = (max(2, round(shape["width"] * min(1, k) / 2) * 2), max(2, round(shape["height"] * min(1, k) / 2) * 2))
    for x in (one, two):
        if isinstance(x, dict):
            looks.append(visibility.Look(x, root))
            ends.append(duration(x))
        else:
            film = Film(x, size)
            looks.append(film)
            info = quality.verify_media(x)
            ends.append(info.get("video_seconds") or 0)

    def picture(i, t):
        look = looks[i]
        if t >= ends[i] - 1e-6:
            return np.zeros((size[1], size[0], 3), np.int16)
        im = look.frame(t)
        if isinstance(look, visibility.Look):
            look.frames.clear()
        return im if im.shape[1::-1] == size else cv.resize(im, size, interpolation=cv.INTER_AREA)

    pure = len(drawn) == 2  # A file has been compressed, which changes edges and colours a little
    level, grain = (8, np.ones((2, 2), np.uint8)) if pure else (20, np.ones((3, 3), np.uint8))

    def unlike(t):
        a, b = picture(0, t), picture(1, t)
        if not pure:
            a, b = cv.GaussianBlur(a, (0, 0), 1.5), cv.GaussianBlur(b, (0, 0), 1.5)
        d = cv.morphologyEx((np.abs(a - b).max(axis=2) > level).astype(np.uint8), cv.MORPH_OPEN, grain)
        return d if float(d.mean()) >= visibility.LEAST else None

    end = max(ends) if b is None else min(b, max(ends))
    fps, out = shape["fps"], []
    try:
        t, open_, same = a, None, {}
        while t < end - 1e-6:
            block = math.floor(t / 2) * 2.0
            if len(drawn) == 2 and block not in same:
                stop = min(block + 2, end)
                same[block] = stop <= min(ends) + 1e-6 and chunk_key(one, root, block, stop) == chunk_key(two, root, block, stop)
            d = None if same.get(block) else unlike(t)
            if d is not None:
                x, y, w, h = cv.boundingRect(d)
                box = [x / size[0], y / size[1], (x + w) / size[0], (y + h) / size[1]]
                if open_ is None:
                    lo, hi = max(a, t - step), t
                    while hi - lo > 0.6 / fps and t > a:
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if unlike(mid) is not None else (mid, hi)
                    open_ = dict(start=hi if t > a else a, box=box, share=float(d.mean()))
                else:
                    open_["box"] = [min(open_["box"][0], box[0]), min(open_["box"][1], box[1]), max(open_["box"][2], box[2]), max(open_["box"][3], box[3])]
                    open_["share"] = max(open_["share"], float(d.mean()))
            elif open_:
                lo, hi = t - step, t
                while hi - lo > 0.6 / fps:
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if unlike(mid) is not None else (lo, mid)
                out.append(dict(open_, end=hi))
                open_ = None
            t = block + 2 if same.get(block) else t + step
        if open_:
            out.append(dict(open_, end=end))
    finally:
        for look in looks:
            look.__exit__() if isinstance(look, visibility.Look) else look.close()
    rows = [
        dict(start=round(r["start"], 3), end=round(r["end"], 3), box=[round(float(v), 3) for v in r["box"]], largest_share=round(r["share"], 4))
        for r in out
    ]
    result = dict(first=first, second=second, seconds=[round(e, 3) for e in ends], picture=rows, same_picture=not rows)
    if len(drawn) == 2:
        change = query.diff(one, two)
        result["edits"] = {k: change[k] for k in ("added", "removed", "changed", "project")}
        x, y = (envelope_of_mix(v, root, duration(v)) if sounding(v) else np.zeros(0) for v in (one, two))
        n = max(len(x), len(y))
        x, y = (np.pad(v, (0, n - len(v))) for v in (x, y))
        off = np.abs(x - y) > np.maximum(0.004, 0.12 * np.maximum(x, y))
        result["sound"] = [[round(u, 2), round(v, 2)] for u, v in quality.runs(off.tolist(), (np.arange(n) / 100).tolist(), 0.01, 0.05)]
        result["same_sound"] = not result["sound"]
    return dict(
        result,
        method=f"measured: pictures every {step:g} s, with the first and last frame of each change searched",
        limits="A change that lasts for less than the step can be missed. box is left, top, right, bottom",
    )
