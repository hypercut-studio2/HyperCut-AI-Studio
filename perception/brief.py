"""A brief is a list of goals a machine can check. CHECK measures each one.

Goals about picture and sound are measured on rendered frames and mixed samples, so
they work the same on the timeline and on any finished file. Goals about words, media
and protected clips read the timeline. Nothing is assumed: a goal that cannot be
measured is reported as unchecked, never as passed.
"""

import re
from copy import deepcopy
from functools import cached_property
from dsl.schema import EditError, closest
from engine.audio import analyze_file, loudness
from engine.model import animated, duration, project, safe
from . import quality, visibility
from .index import analyze

READABLE = 3.0  # WCAG minimum contrast for large text
FORMATS = {
    "short": (1080, 1920, 60, 0.15),
    "reel": (1080, 1920, 90, 0.15),
    "tiktok": (1080, 1920, 60, 0.18),
    "square": (1080, 1080, 60, 0.08),
    "landscape": (1920, 1080, 600, 0.05),
}


def social(p, args):
    """Aim the project at a platform. Goals the owner made stricter are kept."""
    need(
        len(args) == 1 and args[0].lower() in FORMATS,
        "Choose SOCIAL short, reel, tiktok, square or landscape",
    )
    w, h, most, inset = FORMATS[args[0].lower()]
    old = p.get("brief") or {}
    length = old.get("duration", {})
    if isinstance(length, dict):
        length = {**length, "max": min(most, length.get("max", most))}
        if length.get("min", 0) > length["max"]:
            length = {"max": most}
    elif length > most:
        length = {"max": most}
    new = dict(
        size=f"{w}x{h}",
        duration=length,
        loudness=-14,
        safe_area=max(inset, old.get("safe_area", 0)),
        fill_frame=True,
    )
    p["brief"] = validate({**old, **new})
    p.update(width=w, height=h)
    return {k: dict(old=old[k], new=v) for k, v in new.items() if old.get(k, v) != v}


GOALS = dict(
    safe_area="Inset on all sides for timeline titles, fraction below 0.5",
    fill_frame="true asks for footage without empty bars around it",
    goal="Plain description. Not checked",
    topic="What it is about. Not checked",
    audience="Who it is for. Not checked",
    platform="Where it will be shown. Not checked. SOCIAL sets the matching goals",
    style="How it should feel to watch. Not checked",
    mood="The emotional course, as words or a list. Not checked",
    language="Language code of the titles, such as en or hi. Only the script is checked",
    palette="[#RRGGBB] colours for titles, shapes and cards, besides black, white and grey",
    duration="Seconds, or {min, max}",
    size="Canvas, for example 1080x1920",
    fps="Frames per second",
    loudness="Integrated LUFS, or {target, within}",
    cuts="Number of visible cuts, or {min, max}",
    longest_shot="Longest time in seconds without a cut",
    on_beat="Share of cuts that land on a musical beat, 0..1",
    moves_by="Seconds until something moves or cuts",
    longest_silence="Longest silent stretch in seconds",
    quality="clean allows no warnings. no_errors allows warnings",
    text="[{text, from, to, seconds}] words that must be readable",
    uses="Asset, scene or clip IDs that must be seen or heard",
    visible="[ID or {id, part, area, from, to}] items that must not be cut off or covered",
    story="[{id, from, to, text, uses}] the storyboard, in order",
    protect="{snapshot, clips} clips that must stay exactly as they were",
    verified="structural, sampled or full. No failed and no open check at this level of VERIFY",
    max_megabytes="Largest finished file. Needs CHECK FILE",
)


NOTES = "goal topic audience platform style mood".split()
SCRIPTS = {
    **dict.fromkeys("hi mr ne sa kok mai".split(), ("DEVANAGARI",)),
    **dict.fromkeys("ar fa ur ps sd".split(), ("ARABIC",)),
    **dict.fromkeys("ru uk bg sr mk be kk".split(), ("CYRILLIC",)),
    **dict.fromkeys(["bn", "as"], ("BENGALI",)),
    **dict(pa=("GURMUKHI",), gu=("GUJARATI",), ta=("TAMIL",), te=("TELUGU",), kn=("KANNADA",), ml=("MALAYALAM",)),
    **{"or": ("ORIYA",)},
    **dict(si=("SINHALA",), he=("HEBREW",), el=("GREEK",), th=("THAI",), ka=("GEORGIAN",), hy=("ARMENIAN",)),
    **dict(am=("ETHIOPIC",), ko=("HANGUL",), zh=("CJK",), ja=("CJK", "HIRAGANA", "KATAKANA")),
}


def need(ok, message):
    if not ok:
        raise EditError(message, "invalid_brief", "HELP BRIEF lists every goal")


def positive(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


def names(v):
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def validate(b):
    need(isinstance(b, dict) and b, "A brief is an object of goals")
    for k, v in b.items():
        if k not in GOALS:
            raise EditError(
                f"Unknown goal '{k}'",
                "invalid_brief",
                "HELP BRIEF lists every goal",
                closest(k, GOALS),
            )
        if k in ("duration", "cuts"):
            ok = positive(v) or (
                isinstance(v, dict)
                and v
                and set(v) <= {"min", "max"}
                and all(map(positive, v.values()))
                and v.get("min", 0) <= v.get("max", 1e18)
            )
            need(ok, f"{k} is a number or {{min, max}}")
        elif k == "safe_area":
            need(positive(v) and v < 0.5, "Use an inset from 0 to less than 0.5")
        elif k == "size":
            need(re.fullmatch(r"\d+x\d+", str(v)), "size looks like 1080x1920")
        elif k == "loudness":
            t = v.get("target") if isinstance(v, dict) else v
            near = v.get("within", 1) if isinstance(v, dict) else 1
            need(
                isinstance(t, (int, float)) and -70 < t <= 0 and positive(near),
                "loudness is -70..0 LUFS, or {target, within}",
            )
        elif k in ("topic", "audience", "platform", "style"):
            need(isinstance(v, str), f"{k} is plain text")
        elif k == "mood":
            need(isinstance(v, str) or names(v), "mood is plain text or a list of words")
        elif k == "language":
            need(isinstance(v, str) and re.fullmatch(r"[a-z]{2,3}(-\w+)?", v), "language is a code such as en or hi")
        elif k == "palette":
            need(names(v) and v and all(re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in v), "palette is a list of #RRGGBB colours")
        elif k == "verified":
            need(v in ("structural", "sampled", "full"), "verified is structural, sampled or full")
        elif k == "fill_frame":
            need(v is True, "fill_frame is true. Leave it out to allow bars")
        elif k == "quality":
            need(v in ("clean", "no_errors"), "quality is clean or no_errors")
        elif k == "protect":
            need(
                isinstance(v, dict)
                and set(v) == {"snapshot", "clips"}
                and isinstance(v["snapshot"], str)
                and names(v["clips"]),
                "protect needs a snapshot name and a list of clips",
            )
        elif k == "uses":
            need(names(v), "uses is a list of IDs")
        elif k == "visible":
            need(isinstance(v, list) and v, "visible is a list")
            for row in v:
                if isinstance(row, str):
                    continue
                need(
                    isinstance(row, dict)
                    and isinstance(row.get("id"), str)
                    and set(row) <= {"id", "part", "area", "from", "to"},
                    "Each visible row is an ID or {id, part, area, from, to}",
                )
                need(
                    all(positive(row.get(x, 0)) and row.get(x, 0) <= 1 for x in ("part", "area")),
                    "part and area are shares from 0 to 1",
                )
                need(
                    all(positive(row.get(x, 0)) for x in ("from", "to"))
                    and row.get("from", 0) < row.get("to", 1e18),
                    "visible rows need from < to in seconds",
                )
        elif k in ("text", "story"):
            need(isinstance(v, list) and v, f"{k} is a list")
            allowed = {"text", "from", "to", "seconds"} | (
                {"id", "uses"} if k == "story" else set()
            )
            for row in v:
                need(isinstance(row, dict), f"Each {k} row is an object")
                extra = set(row) - allowed
                need(not extra, f"Unknown {k} field {sorted(extra)}")
                need(k == "story" or row.get("text"), "Each text row needs text")
                need(isinstance(row.get("text", ""), str), "text is words in quotes")
                need(
                    all(positive(row.get(x, 0)) for x in ("from", "to", "seconds")),
                    "from, to and seconds are positive numbers",
                )
                need(names(row.get("uses", [])), "uses is a list of IDs")
                need(
                    row.get("from", 0) < row.get("to", 1e18), f"{k} rows need from < to"
                )
                need(
                    k != "story" or {"id", "from", "to"} <= set(row),
                    "Each story row needs id, from and to",
                )
        elif k != "goal":
            need(positive(v), f"{k} is a positive number")
    return b


class Facts:
    """Measurements of the timeline or of one finished file, made only when asked."""

    def __init__(self, p, root, tmp, path=None):
        self.p, self.root, self.tmp, self.path = p, root, tmp, path

    def look(self, p):
        from dsl.runner import inspect_video

        return inspect_video(p, ["inspect", "video", "timeline"], self.root, self.tmp)

    @cached_property
    def seen(self):
        return analyze(self.path) if self.path else self.look(self.p)

    @cached_property
    def shots(self):
        """Shots of the footage. A large title that pops up is not a cut."""
        clips = {k: c for k, c in self.p["clips"].items() if c["kind"] != "text"}
        if self.path or not clips or len(clips) == len(self.p["clips"]):
            return self.seen.get("shots", [])
        shots = self.look({**self.p, "clips": clips}).get("shots", [])
        end = duration(self.p)  # Titles may run on after the footage
        if shots:
            shots[-1].update(end=end, duration=end - shots[-1]["start"])
        return shots

    @cached_property
    def sound(self):
        """(LUFS or None, sample peak)"""
        if self.path:
            if not self.seen["media"]["audio"]:
                return None, 0
            return analyze_file(self.path, loudness), None
        _, s = quality.sound_checks(self.p, self.root, 0, duration(self.p))
        return s.get("lufs"), s.get("peak")

    @cached_property
    def report(self):
        return quality.report(self.p, self.root)

    @cached_property
    def media(self):
        if self.path:
            from .quality import verify_media

            v = verify_media(self.path)
            return dict(
                duration=v.get("video_seconds") or v.get("audio_seconds") or 0,
                width=v.get("width"),
                height=v.get("height"),
                fps=v.get("fps"),
            )
        return dict(
            duration=duration(self.p),
            width=self.p["width"],
            height=self.p["height"],
            fps=self.p["fps"],
        )

    @cached_property
    def cuts(self):
        return [s["start"] for s in self.shots[1:]]


def plain(s):
    return " ".join(re.sub(r"[^\w\s%]", "", str(s).casefold()).split())


def visible(p):
    return {
        k: c
        for k, c in p["clips"].items()
        if not p["tracks"][c["track"]].get("hide")
        and (c.get("opacity", 1) > 0 or c.get("keys", {}).get("opacity"))
    }


def scene_words(p, c):
    """Text layers of a scene clip as (text, start, end) on the timeline."""

    def walk(rows, a, b):
        for r in rows:
            lo, hi = max(a, r.get("in", 0)), min(b, r.get("out", b))
            if hi > lo:
                if r.get("opacity", 1) == 0:
                    continue
                if isinstance(r.get("text"), str):
                    yield (
                        r["text"],
                        c["at"] + lo - c["offset"],
                        c["at"] + hi - c["offset"],
                    )
                yield from walk(r.get("children", []), lo, hi)
                if r.get("type") == "scene":  # Its words, for as long as the inner scene is shown
                    inner = p.get("scenes", {}).get(r["scene"], {})
                    for text, u, v in scene_words(p, dict(scene=r["scene"], at=0, offset=0, dur=inner.get("duration") or hi - lo)):
                        start = r.get("start", r.get("in", 0)) + u / r.get("speed", 1)
                        stop = hi if v >= (inner.get("duration") or 1e9) - 1e-6 else start + (v - u) / r.get("speed", 1)
                        if min(hi, stop) > max(lo, start):
                            yield text, c["at"] + max(lo, start) - c["offset"], c["at"] + min(hi, stop) - c["offset"]

    doc = p.get("scenes", {}).get(c["scene"], {})
    yield from walk(doc.get("layers", []), c["offset"], c["offset"] + c["dur"])


def shown(p, c, a, b):
    """Seconds from a to b in which an animated opacity leaves the words visible."""
    if not c.get("keys", {}).get("opacity"):
        return b - a
    n = max(1, round((b - a) * p["fps"]))
    times = a - c["at"] + c["offset"] + (quality.np.arange(n) + 0.5) * (b - a) / n
    return sum(bool(animated(c, t).get("opacity", 1) >= 0.5) for t in times) * (b - a) / n


def find_text(p, root, row):
    """The longest readable time of the wanted words inside the wanted window."""
    want, a, b = plain(row["text"]), row.get("from", 0), row.get("to", 1e18)
    best = dict(seconds=0.0)
    for k, c in visible(p).items():
        if c["kind"] == "text":
            spans = [(c["text"], c["at"], c["at"] + c["dur"])]
        elif c["kind"] == "neon":
            spans = [(c["params"]["text"], c["at"], c["at"] + c["dur"])]
        elif c["kind"] == "scene":
            spans = scene_words(p, c)
        else:
            continue
        for text, lo, hi in spans:
            held = min(hi, b) - max(lo, a)
            if held > 0:
                held = shown(p, c, max(lo, a), min(hi, b))
            if (
                not want
                or (" " + want + " ") not in (" " + plain(text) + " ")
                or held <= 0
            ):
                continue
            found = dict(seconds=round(held, 3), clip=k, start=round(lo, 3))
            if c["kind"] == "text":
                ratio = quality.contrast(p, root, k)[0]
                found["contrast"] = ratio and round(ratio, 2)

            def rank(value):
                return (
                    (value.get("contrast", READABLE) or 0) >= READABLE,
                    value["seconds"],
                )

            if not best["seconds"] or rank(found) > rank(best):
                best = found
    return best


def bars(p, root, limit=24):
    """[time, empty share] of moments where footage leaves part of the canvas empty."""
    plain = {"#000000", "black", project()["background"][:7].lower()}
    if p.get("backdrop") or p["background"][:7].lower() not in plain:
        return []  # A chosen backdrop is a design, not a mistake
    live = {
        k: c
        for k, c in visible(p).items()
        if c["kind"] != "text" and p["tracks"][c["track"]]["type"] != "audio"
    }
    footage = [c for c in live.values() if "asset" in c or "sequence" in c]
    edges = sorted({t for c in live.values() for t in (c["at"], c["at"] + c["dur"])})
    middles = [
        (a + b) / 2
        for a, b in zip(edges, edges[1:])
        if any(c["at"] <= (a + b) / 2 < c["at"] + c["dur"] for c in footage)
    ]
    step = max(1, -(-len(middles) // limit))
    small = min(1, 360 / max(p["width"], p["height"]))
    size = {k: max(16, round(p[k] * small / 2) * 2) for k in ("width", "height")}
    r = quality.Renderer({**p, **size, "clips": live, "background": "#00000000"}, root)
    out = []
    try:
        for t in middles[::step]:
            alpha = r.frame(t)[:, :, 3]
            # Bars reach across a whole edge. A rounded corner or cut-out does not.
            sides = (alpha[1], alpha[-2], alpha[:, 1], alpha[:, -2])
            empty = float((alpha < 8).mean())
            if empty > 0.01 and any((s < 8).mean() > 0.95 for s in sides):
                out.append([round(t, 3), round(empty, 3)])
    finally:
        r.close()
    return out


def sighted(p, root, names, a=0, b=1e18):
    """(ok, evidence) for things that must be seen or heard between a and b.

    ok is None when a picture could not be drawn, because then nobody knows."""
    out = dict(missing=[], unseen={}, seen={})
    with visibility.Look(p, root) as look:
        for n in dict.fromkeys(names):
            if not visibility.places(look.p, n, a, b):
                out["missing"].append(n)
                out["unseen"][n] = "it is not on a visible track in this time"
                continue
            try:
                r = visibility.find(look, n, a, b)
            except (ValueError, OSError) as exc:
                out.setdefault("unknown", {})[n] = str(exc)[:200]
                continue
            if r.pop("seen"):
                out["seen"][n] = r
            else:
                out["unseen"][n] = r["why"]
    ok = False if out["unseen"] else None if "unknown" in out else True
    return ok, out


def scripts(p, language):
    """(titles that are mostly in another script, letters looked at)."""
    import unicodedata

    want, wrong, seen = SCRIPTS.get(language.split("-")[0], ("LATIN",)), [], 0
    for k, c in visible(p).items():
        rows = [c["text"]] if c["kind"] == "text" else [c["params"]["text"]] if c["kind"] == "neon" else [t for t, *_ in scene_words(p, c)] if c["kind"] == "scene" else []
        for text in rows:
            letters = [unicodedata.name(ch, "") for ch in text if ch.isalpha()]
            seen += len(letters)
            fit = sum(n.startswith(want) for n in letters)
            if letters and fit < 0.6 * len(letters):
                wrong.append(dict(clip=k, text=text[:60]))
    return wrong, seen


def foreign_colours(p, palette):
    """Colours of titles, shapes and cards that are neither grey nor near the palette."""
    from PIL import ImageColor

    allowed = [ImageColor.getrgb(c)[:3] for c in palette]
    found = {}

    def note(c, k):
        if not isinstance(c, str) or not c.startswith("#"):
            return
        rgb = ImageColor.getrgb(c)
        if (len(rgb) == 4 and rgb[3] < 40) or max(rgb[:3]) - min(rgb[:3]) <= 24:
            return
        if all(max(abs(a - b) for a, b in zip(rgb, x)) > 32 for x in allowed):
            found.setdefault(c[:7].lower(), []).append(k)

    def walk(v, k):
        if isinstance(v, dict):
            for x in v.values():
                walk(x, k)
        elif isinstance(v, list):
            for x in v:
                walk(x, k)
        else:
            note(v, k)

    for k, c in visible(p).items():
        if c["kind"] in ("text", "shape", "neon", "waveform"):
            walk({f: v for f, v in c.items() if f not in ("text", "keys", "chroma")}, k)
        elif c["kind"] == "scene":
            walk(p.get("scenes", {}).get(c["scene"], {}), k)
    return [dict(color=c, clips=sorted(set(ks))[:5]) for c, ks in found.items()]


def within(value, spec, slack):
    lo, hi = (
        (spec.get("min", 0), spec.get("max", 1e18))
        if isinstance(spec, dict)
        else (spec, spec)
    )
    return lo - slack <= value <= hi + slack


def evaluate(p, root, tmp, path=None, snapshots=None):
    """Measure every goal. ok is true, false, or null when it could not be measured."""
    b = p.get("brief")
    if not b:
        raise EditError(
            "This project has no brief",
            "no_brief",
            "Start with BRIEF set or HELP BRIEF",
        )
    f, rows = Facts(p, root, tmp, path), []

    def add(goal, ok, wanted, measured, hint=None):
        row = dict(goal=goal, ok=ok if ok is None else bool(ok), wanted=wanted)
        row["measured"] = measured
        if not ok and hint:
            row["hint"] = hint
        rows.append(row)

    def words(goal, row):
        got = find_text(p, root, row)
        least = row.get("seconds", max(1.0, len(row["text"]) / 20))
        where = f"between {row.get('from', 0)} and {row.get('to', 'the end')} s"
        ratio = got.get("contrast", READABLE)
        if got["seconds"] <= 0:
            hint = f'Add the words {where} with TEXT add "{row["text"]}"'
        elif got["seconds"] < least - 1e-3:
            hint = f"Keep {got['clip']} on screen for at least {least:g} s {where}"
        else:
            hint = f"{got['clip']} is hidden or too close to its background. Move it, raise its track or SET {got['clip']} BOX #000000b0"
        ok = got["seconds"] >= least - 1e-3 and (ratio or 0) >= READABLE
        add(goal, ok, dict(row, seconds=least), got, hint)

    empty = not path and not p["clips"]
    for k, v in b.items():
        if k in NOTES:
            continue
        if empty:
            add(k, False, v, None, "The timeline is empty")
        elif k == "safe_area":
            unsafe = []
            for name, c in visible(p).items():
                if c["kind"] != "text" or not c["text"].strip():
                    continue
                w, h = p["width"], p["height"]
                for t in {
                    quality.settled(c),
                    c["offset"],
                    c["offset"] + max(0, c["dur"] - 1 / p["fps"]),
                }:
                    x, y, r, bottom = quality.text_box(p, root, name, t)[0]
                    if min(x / w, y / h, 1 - r / w, 1 - bottom / h) < v:
                        unsafe.append(name)
                        break
            add(
                k,
                not unsafe,
                v,
                dict(
                    outside=unsafe,
                    scope="Timeline text at start, settled and last frame",
                ),
                "Move or shrink the listed titles",
            )
        elif k == "language":
            wrong, seen = scripts(p, v)
            add(
                k,
                not wrong,
                v,
                dict(letters=seen, other_script=wrong[:10], scope="The script of titles, not their spelling"),
                "Replace the listed titles",
            )
        elif k == "palette":
            strays = foreign_colours(p, v)
            add(k, not strays, v, dict(outside=strays[:20]), "Change these colours, or add them to the palette")
        elif k == "fill_frame":
            got = bars(p, root)
            add(
                k,
                not got,
                v,
                dict(empty=got[:10], scope="Timeline, middle of each stretch"),
                "SET the clip COVER on to crop, REFRAME to follow a subject, or "
                "CHECK fix for a blurred background",
            )
        elif k == "duration":
            got = f.media["duration"]
            slack = 1.5 / p["fps"] if isinstance(v, dict) else max(0.05, 1.5 / p["fps"])
            add(
                k,
                within(got, v, slack),
                v,
                round(got, 3),
                "Trim, remove or extend clips",
            )
        elif k == "size":
            got = f"{f.media['width']}x{f.media['height']}"
            add(k, got == v, v, got, "PROJECT resize " + v)
        elif k == "fps":
            got = f.media["fps"] or 0
            add(
                k,
                abs(got - v) < 0.01,
                v,
                round(got, 3),
                f"EXPORT FILE {v:g}fps, or start the project at that rate",
            )
        elif k == "loudness":
            spec = v if isinstance(v, dict) else dict(target=v)
            got, gap = f.sound[0], spec.get("within", 1)
            ok = got is not None and abs(got - spec["target"]) <= gap
            hint = (
                "There is no measurable sound"
                if got is None
                else f"Change volume by {spec['target'] - got:+.1f} dB, or CHECK fix"
            )
            add(k, ok, dict(target=spec["target"], within=gap), got, hint)
        elif k == "cuts":
            add(
                k,
                within(len(f.cuts), v, 0),
                v,
                len(f.cuts),
                "Split, add or remove shots",
            )
        elif k == "longest_shot":
            shots = f.shots
            worst = max(shots, key=lambda s: s["duration"], default=None)
            got = worst and dict(
                seconds=round(worst["duration"], 3), start=round(worst["start"], 3)
            )
            add(
                k,
                worst and worst["duration"] <= v + 1.5 / p["fps"],
                v,
                got,
                "Cut to another shot inside this range",
            )
        elif k == "on_beat":
            beats, cuts = f.seen.get("beats", []), f.cuts
            if not beats or not cuts:
                add(
                    k,
                    False,
                    v,
                    dict(beats=len(beats), cuts=len(cuts)),
                    "Needs music with clear beats and at least one cut",
                )
                continue
            miss = [
                round(c, 3)
                for c in cuts
                if min(abs(c - x) for x in beats) > max(0.05, 1.01 / p["fps"])
            ]
            share = round(1 - len(miss) / len(cuts), 3)
            add(
                k,
                share >= v,
                v,
                dict(share=share, off_beat=miss[:20]),
                "Move these cuts to a beat. BEATS ASSET, then times such as beat:4",
            )
        elif k == "moves_by":
            t = next(
                (r[0] for r in f.seen.get("frame_energy", []) if r[1] > 0.15), None
            )
            first = min([x for x in (t, *f.cuts[:1]) if x is not None], default=None)
            add(
                k,
                first is not None and first <= v,
                v,
                first,
                "Start with movement, for example a KEYFRAME on scale",
            )
        elif k == "longest_silence":
            runs = f.seen.get("silence", [[0, f.media["duration"]]])
            worst = max(runs, key=lambda r: r[1] - r[0], default=[0, 0])
            add(
                k,
                worst[1] - worst[0] <= v + 0.02,
                v,
                dict(seconds=round(worst[1] - worst[0], 3), start=worst[0]),
                "Add sound here or shorten the pause",
            )
        elif k == "quality":
            r = f.report
            bad = [
                i
                for i in r["issues"]
                if i["severity"] == "error"
                or (v == "clean" and i["severity"] == "warning")
            ]
            add(
                k,
                not bad,
                v,
                [
                    dict(message=i["message"], start=i["start"], clip=i.get("clip"))
                    for i in bad[:10]
                ],
                "CHECK fix, then QUALITY for the details",
            )
        elif k == "text":
            for row in v:
                words(f"text: {row['text']}", row)
        elif k == "uses":
            ok, got = sighted(p, root, v)
            add(
                k,
                ok,
                v,
                got,
                "Place, move, uncover or unmute the items under unseen"
                if ok is False
                else "Relink or replace what cannot be drawn",
            )
        elif k == "visible":
            got, ok = {}, True
            with visibility.Look(p, root) as look:
                for row in v:
                    row = dict(part=0.9, **{"id": row}) if isinstance(row, str) else {"part": 0.9, **row}
                    try:
                        r = visibility.part_of(look, row)
                    except (ValueError, OSError) as exc:
                        got[row["id"]], ok = dict(unknown=str(exc)[:200]), ok and None
                        continue
                    got[row["id"]] = r
                    if r["part"] < row["part"] - 0.02 or r["area"] < row.get("area", 0):
                        ok = False
            add(k, ok, v, got, "Move it inside the canvas, raise its track, or shorten what covers it")
        elif k == "story":
            for s in v:
                name = f"story: {s['id']}"
                reached = f.media["duration"] + 1 / p["fps"] >= s["to"]
                here, got = sighted(p, root, s.get("uses", []), s["from"], s["to"])
                gap = [
                    g
                    for g in (
                        i for i in quality.query.gaps(p) if i["scope"] == "picture"
                    )
                    if g["start"] < s["to"] and g["end"] > s["from"]
                ]
                add(
                    name,
                    here if reached and not gap else False,
                    {x: s[x] for x in s if x != "text"},
                    dict(got, empty=[[g["start"], g["end"]] for g in gap]),
                    "Fill this part of the story",
                )
                if s.get("text"):
                    words(
                        name + " text",
                        {x: s[x] for x in s if x in ("text", "from", "to", "seconds")},
                    )
        elif k == "verified":
            from . import verify

            r = verify.export(path, p, root, v == "full") if path else verify.timeline(p, root, tmp, v)
            open_ = [x for x in r["checks"] if x["status"] in ("FAIL", "UNCHECKED")]
            add(
                k,
                None if open_ and not r["counts"]["FAIL"] else not open_,
                v,
                dict(
                    counts=r["counts"],
                    open=[
                        dict(check=x["check"], status=x["status"], first=(x.get("problems") or [x.get("why")])[0])
                        for x in open_[:10]
                    ],
                ),
                "See every problem with VERIFY " + (path.name if path else "timeline " + v),
            )
        elif k == "protect":
            old = (snapshots or {}).get(v["snapshot"])
            if old is None:
                add(
                    k,
                    None,
                    v,
                    None,
                    f"Save the version first with SNAPSHOT {v['snapshot']}",
                )
                continue
            moved = [n for n in v["clips"] if old["clips"].get(n) != p["clips"].get(n)]
            add(k, not moved, v, dict(changed=moved), "Undo the change to these clips")
        elif k == "max_megabytes":
            got = path and round(path.stat().st_size / 1e6, 3)
            add(
                k,
                got <= v if path else None,
                v,
                got,
                "Export, then CHECK FILE. Lower BITRATE if it is too large",
            )
    failed = [r["goal"] for r in rows if r["ok"] is False]
    unchecked = [r["goal"] for r in rows if r["ok"] is None]
    return dict(
        passed=not failed and not unchecked,
        met=sum(r["ok"] is True for r in rows),
        total=len(rows),
        failed=failed,
        unchecked=unchecked,
        goals=rows,
        source=path.name if path else "timeline",
        limits="Checks measure these goals only. Taste still needs a person.",
    )


def repair(p, root, tmp, snapshots=None, rounds=3):
    """Correct what has one safe remedy. Keep a round only if more goals are met."""
    first = best = evaluate(p, root, tmp, snapshots=snapshots)
    changes = []
    for _ in range(rounds):
        trial, done = deepcopy(p), []
        for row in best["goals"]:
            if row["ok"] is not False or row["measured"] is None:
                continue
            if row["goal"] == "size":
                trial["width"], trial["height"] = map(int, row["wanted"].split("x"))
                done.append(dict(goal="size", new=row["wanted"]))
            elif row["goal"] == "quality":
                done += [dict(goal="quality", **c) for c in quality.fix(trial, root)]
            elif row["goal"] == "fill_frame":
                trial["backdrop"] = ["blur", "24"]
                done.append(dict(goal="fill_frame", new="blurred background"))
            elif row["goal"] == "loudness":
                done += level(trial, root, row)
        if not done:
            break
        now = evaluate(trial, root, tmp, snapshots=snapshots)
        kept = {g["goal"] for g in best["goals"] if g["ok"]} <= {
            g["goal"] for g in now["goals"] if g["ok"]
        }
        if now["met"] <= best["met"] or not kept:
            break  # Never trade one goal for another
        p.clear()
        p.update(trial)
        changes += done
        best = now
    return dict(before=first["met"], after=best["met"], changes=changes, **best)


def level(p, root, row):
    """Scale every audible clip together, stopping before the mix would clip."""
    _, s = quality.sound_checks(p, root, 0, duration(p))
    gain = 10 ** ((row["wanted"]["target"] - row["measured"]) / 20)
    if p.get("master") or gain * s["peak"] > 0.97:
        # Turning everything up would clip. The master level limits single peaks instead.
        old = p.get("master")
        p["master"] = dict(lufs=row["wanted"]["target"], peak=(old or {}).get("peak", -1.0))
        return [] if p["master"] == old else [dict(goal="loudness", master=p["master"])]
    names = [
        k
        for k, c in p["clips"].items()
        if not c.get("mute")
        and ("sequence" in c or ("asset" in c and p["assets"][c["asset"]]["audio"]))
    ]
    if abs(gain - 1) < 1e-3 or any(
        p["tracks"][p["clips"][k]["track"]].get("lock") for k in names
    ):
        return []
    for k in names:
        c = p["clips"][k]
        c["volume"] = c.get("volume", 1) * gain
        for e in c["keys"].get("volume", []):
            e[1] *= gain
    return [
        dict(
            goal="loudness", clips=names, gain_db=round(20 * quality.np.log10(gain), 2)
        )
    ]


def command(p, a, root):
    """BRIEF set JSON | load FILE | show | clear"""
    import json

    sub = a[0].lower() if a else "show"
    if sub == "show":
        return p.get("brief") or {}
    if sub == "clear":
        p.pop("brief", None)
        return {}
    need(
        sub in ("set", "load") and len(a) == 2,
        "Use BRIEF set 'JSON', load FILE, show or clear",
    )
    text = (
        a[1] if sub == "set" else safe(root / "assets", a[1]).read_text(encoding="utf8")
    )
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise EditError(
            f"The brief is not valid JSON: {exc}", "invalid_brief"
        ) from None
    p["brief"] = validate(data)
    return p["brief"]
