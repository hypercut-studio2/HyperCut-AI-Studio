import base64, json, uuid, hashlib, re, os, shutil, threading
from datetime import datetime
from pathlib import Path
from contextlib import nullcontext
from copy import deepcopy
from filelock import FileLock, Timeout
import pysubs2, cv2 as cv, numpy as np
from engine.model import frame_rate, project, folder, duration, seconds, safe, ff
from engine import fonts, fx, merge as merging, store, team, template
from engine.draft import possible, shrink
from engine.export import export
from engine.render import Renderer
from perception.index import analyze
from .edit import edit, validate, check, add
from .effects import settle
from .parser import tokens
from . import query, sync
from .schema import EditError, VERBS, check_values, closest, describe, PROPERTIES
from engine.revisions import recover, publish, restore, revision


def size(s):
    table = {
        "720p": (1280, 720),
        "1080p": (1920, 1080),
        "2k": (2560, 1440),
        "4k": (3840, 2160),
    }
    if s.lower() in table:
        return table[s.lower()]
    found = re.fullmatch(r"(\d+)x(\d+)", s.lower())
    if not found:
        raise EditError(f"'{s}' is not a setting of an export or a picture size", "syntax", "Sizes are 1280x720, 720p, 1080p, 2K and 4K. HELP EXPORT lists the settings")
    return int(found[1]), int(found[2])


def single(p, k):
    q = project(k, f"{p['width']}x{p['height']}", str(p["fps"]))
    info = p["assets"][k]
    q["assets"][k] = info
    if info["width"]:
        q.update(width=info["width"] // 2 * 2, height=info["height"] // 2 * 2)
    add(q, "source", "clip", k, {})
    return q


def wanted(p, words):
    """The options of EXPORT and PREVIEW, such as 1080p, HW or PARTS 5s."""
    a, opts = list(words), {}
    while a:
        x = a.pop(0).lower()
        if x in ("crf", "bitrate", "parts", "--format"):
            check(a, f"{x.upper()} needs a value")
        if x.endswith("fps"):
            opts["fps"] = frame_rate(x)
        elif x in ("crf", "bitrate"):
            opts[x] = int(a.pop(0)) if x == "crf" else a.pop(0)
        elif x == "parts":
            opts["parts"] = seconds(a.pop(0), p)
        elif x == "pq":
            opts["pq"] = True
        elif x == "hw":
            opts["hw"] = True
        elif x == "best":
            opts["best"] = True
        elif x == "--silent":
            opts["audio"] = False
        elif x == "--format":
            check(a.pop(0) == "mp4")
        elif x in ("h264", "h265", "av1", "vp9", "prores"):
            opts["codec"] = x
        elif x == "high":
            opts["crf"] = 16
        else:
            opts["size"] = size(x)
    return opts


def output(p, a, root, tmp, files, progress=None, cancelled=None, dry=False):
    """Render one output command into tmp and register it for publication."""
    op = a.pop(0).lower()
    start = 0
    end = duration(p)
    opts = {}
    if op == "preview" and a[:1] and a[0].lower() in ("film", "good"):
        from . import quick

        return quick.command(p, a, root, tmp, files, progress, cancelled, dry)
    if op == "preview":
        check(a and a.pop(0).lower() == "clip", "Use PREVIEW film [START END], PREVIEW good or PREVIEW clip START END")
        start, end = [seconds(a.pop(0), p) for _ in range(2)]
        name = "review-" + uuid.uuid4().hex[:12] + ".mp4"
        opts.update(crf=21, draft=True)
        if "--proxies" in a:
            a.remove("--proxies")
            p = deepcopy(p)
            for info in p["assets"].values():
                if "proxy" in info:
                    info["path"] = info["proxy"]
        if "--source" in a:
            n = a.index("--source")
            p = single(p, a[n + 1])
            del a[n : n + 2]
    elif op == "frame":
        start = seconds(a.pop(0), p)
        name = a.pop(0)
    elif op == "sheet":
        start, end = [seconds(a.pop(0), p) for _ in range(2)]
        name = a.pop(0)
    elif op == "captions":
        a.pop(0)
        name = a.pop(0)
    else:
        name = a.pop(0).removeprefix("out/")
    check(
        re.fullmatch(
            r"[\w .-]+\.(mp4|mov|webm|gif|mp3|wav|aac|png|srt|ass|vtt|otio|edl)", name
        ),
        "Use a simple output filename",
    )
    dest = safe(root / "out", name)
    path = tmp / name
    check(dest not in files, "Duplicate output")
    files[dest] = path
    result = dict(url="/out/" + name)
    if op in ("preview", "export"):
        opts.update(wanted(p, a))
        if "parts" in opts:
            from engine import parts

            check(op == "export", "PARTS belongs to EXPORT")
            check(path.suffix in parts.KINDS, "PARTS joins films, so use a name that ends in .mp4, .mov or .webm")
            check(parts.SHORT <= opts["parts"] <= parts.LONG, f"A part has {parts.SHORT:g} to {parts.LONG:g} seconds, for example PARTS 5s")
        if opts.get("best"):
            from engine import best

            check(op == "export", "BEST belongs to EXPORT")
            check("parts" not in opts, "BEST makes the whole film at once, so leave PARTS out")
            check(path.suffix in (".mp4", ".mov"), "BEST makes a film, so use a name that ends in .mp4 or .mov")
            if best.missing():
                raise EditError(best.missing(), "missing_tool", "Export without BEST, or install the two programs first")
    if dry:
        return dict(
            result,
            dry_run=True,
            would_write=name,
            replaces_existing=dest.exists(),
            frames=round((end - start) * p["fps"]) if op != "frame" else 1,
        )
    if path.suffix in (".otio", ".edl"):
        from engine.interchange import write

        result["notes"] = write(p, path)
        return result
    if op == "captions":
        subs = pysubs2.SSAFile()
        for c in p["clips"].values():
            if c["kind"] == "text":
                if "ass" in c and path.suffix == ".ass":
                    orig, i = c["ass"]
                    doc = pysubs2.SSAFile.from_string(p["ass"][orig], format_="ass")
                    subs.styles.update(doc.styles)
                    subs.info.update(doc.info)
                    event = doc[i]
                    event.start = round(c["at"] * 1000)
                    event.end = round((c["at"] + c["dur"]) * 1000)
                    if c["text"] != event.plaintext:
                        event.plaintext = c["text"]
                    subs.append(event)
                    continue
                subs.append(
                    pysubs2.SSAEvent(
                        start=round(c["at"] * 1000),
                        end=round((c["at"] + c["dur"]) * 1000),
                        text=c["text"].replace("\n", r"\N"),
                    )
                )
        subs.save(str(path))
        return result
    if op == "sheet" and "--detail" in a:
        from perception import detail

        return dict(result, **detail.sheet(p, root, start, end, path))
    if op == "sheet":
        r = Renderer(p, root)
        cells = []
        prev = None
        try:
            for t in np.linspace(start, end, 8, endpoint=False):
                i = round(t * p["fps"])
                t = i / p["fps"]
                im = cv.resize(
                    r.frame(t)[:, :, :3], (320, round(320 * p["height"] / p["width"]))
                )
                label = f"f:{i}  {t:.3f}s" + (
                    " BEAT" if any(abs(t - b) < 0.09 for b in p["beats"]) else ""
                )
                gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
                if prev is not None and "--motion" in a:
                    flow = cv.calcOpticalFlowFarneback(
                        prev, gray, None, 0.5, 4, 21, 4, 5, 1.2, 0
                    )
                    for y in range(26, len(gray), 24):
                        for x in range(12, 320, 24):
                            dx, dy = flow[y, x]
                            if dx**2 + dy**2 >= 1:
                                cv.arrowedLine(
                                    im,
                                    (x, y),
                                    (int(x + dx), int(y + dy)),
                                    (76, 242, 220),
                                    1,
                                    tipLength=0.3,
                                )
                prev = gray
                cv.putText(
                    im,
                    label,
                    (6, 18),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 230, 80),
                    1,
                    cv.LINE_AA,
                )
                cells.append(im)
            cv.imwrite(
                str(path),
                np.vstack([np.hstack(cells[:4]), np.hstack(cells[4:])])[:, :, ::-1],
            )
        finally:
            r.close()
        return result
    facts = {}
    if "parts" in opts:
        result["frames"] = parts.export(p, root, path, opts.pop("parts"), progress=progress, cancelled=cancelled, facts=facts, **opts)
        return judged(p, root, {**result, **facts})
    if opts.pop("best", False):
        from engine import best

        plain = {k: v for k, v in opts.items() if k not in ("fps", "size", "codec", "bitrate", "hw")}
        share = (lambda f: lambda done, total: progress(f(done / max(total, 1)), 1)) if progress else (lambda f: None)
        first = tmp / ("plain-" + path.stem + ".mp4")
        export(p, root, first, start, end, progress=share(lambda x: 0.25 * x), cancelled=cancelled, facts=facts, **{**plain, "crf": 12})
        result["frames"] = best.improve(first, path, tmp / ("best-" + path.stem), opts.get("fps"), opts.get("size"), opts.get("crf", 16),
                                        progress=share(lambda x: 0.25 + 0.75 * x), cancelled=cancelled, facts=facts)  # fmt: skip
        first.unlink(missing_ok=True)
        return judged(p, root, {**result, **facts})
    result["frames"] = export(
        p, root, path, start, end, progress=progress, cancelled=cancelled, facts=facts, **opts
    )
    if op == "preview":
        from .pictures import note

        note(root, {dest: path})  # It is only looked at, and goes when the editing is completed
        return {**result, **facts}
    return judged(p, root, {**result, **facts})


def judged(p, root, result):
    """An export, with a word of warning when the person has not approved the preview of this version."""
    from .quick import doubt

    more = doubt(p, root)
    return dict(result, warnings=[*result.get("warnings", []), more]) if more else result


def bare(p):
    """The project without notes about it. They change nothing that can be seen or heard."""
    clips = {k: merging.plain(c) for k, c in p["clips"].items()}
    return {**{k: v for k, v in p.items() if k not in ("brief", "memory", "plan", "pulse")}, "clips": clips}


_measuring, _guard = {}, threading.Lock()


def remembered(p, a, root):
    """(file to measure, or None for the timeline, and the place in cache/ for the answer)"""
    k = a[2]
    speakers = int(a[a.index("--speakers") + 1]) if "--speakers" in a else 0
    check(0 <= speakers <= 16, "Choose 1..16 speaker groups")
    stt = "--transcript" in a or speakers > 0
    objects = "--objects" in a
    if k == "timeline":
        path = Path("timeline.mp4")
        stamp = [
            (i["path"], safe(root, i["path"]).stat().st_mtime_ns)
            for i in p["assets"].values()
        ]
    else:
        path = safe(root, p["assets"][k]["path"])
        stamp = path.stat().st_mtime_ns
    key = hashlib.sha256(
        str(
            (
                "v6",
                path.name,
                stamp,
                stt,
                speakers,
                objects,
                bare(p) if k == "timeline" else None,
            )
        ).encode()
    ).hexdigest()[:40]  # Short names, because Windows limits a whole path to 260 characters
    return None if k == "timeline" else path, root / "cache" / (key + ".json"), (stt, speakers, objects)


def inspect_video(p, a, root, tmp, stop=None):
    """Everything measured about a file or the timeline, remembered in cache/. stop can end it early."""
    path, cache, (stt, speakers, objects) = remembered(p, a, root)
    if cache.exists():
        return json.loads(cache.read_text())
    with _guard:  # Two who ask for the same file at the same time share one measurement
        turn = _measuring.setdefault(str(cache), threading.Lock())
    with turn:
        if cache.exists():
            return json.loads(cache.read_text())
        if path is None:
            from perception.timeline import analyze_timeline

            data = analyze_timeline(p, root, tmp, stt, speakers, objects)
        else:
            data = analyze(path, stt, speakers, objects, stop)
        partial = tmp / (uuid.uuid4().hex + ".json")
        partial.write_text(json.dumps(data))
        os.replace(partial, cache)
    with _guard:
        _measuring.pop(str(cache), None)
    return data


MOMENTS = "segment motion subjects continuity composition audio_sync frames".split()
READ = {"job", "inspect", "watch", "read", "help", "quality", "verify", "check", "find", "fonts", "team", "sync", "parts", "ab", "mini"}
CHANGING = dict(quality=("fix",), check=("fix",), sync=("fix", "beats"), ab=("choose", "rest"))  # Forms of reading commands that change something
OUTPUT = {"preview", "export", "frame", "sheet"}
UNDO_LIMIT = int(os.getenv("HC_UNDO_LIMIT", "300"))
LOCK_WAIT = float(os.getenv("HC_LOCK_TIMEOUT", "300"))


def changing(a):
    """Whether a command that usually only reads changes the project this time."""
    return any(x.lower() in CHANGING.get(a[0].lower(), ()) for x in a[1:2])


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse(script):
    """Split a batch into (line number, tokens). Blank and # lines vanish."""
    rows = []
    for line, raw in enumerate(
        script.splitlines() if isinstance(script, str) else script, 1
    ):
        try:
            a = (
                [raw["command"], *map(str, raw.get("args", []))]
                if isinstance(raw, dict)
                else tokens(raw)
            )
        except ValueError as exc:
            raise At(line, EditError(f"Cannot parse line: {exc}", "syntax")) from exc
        if a and not a[0].startswith("#"):
            rows.append((line, a))
    return rows


class At(Exception):
    """Carries the source line of a failure."""

    def __init__(self, line, cause):
        self.line, self.cause = line, cause


def explain(exc, p):
    """Convert an exception into code, message, hint and suggestions."""
    code = getattr(exc, "code", None)
    code = code if isinstance(code, str) else None
    hint = getattr(exc, "hint", None)
    names = list(getattr(exc, "suggestions", []))
    message = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, EditError):
        message = str(exc)
    elif isinstance(exc, KeyError) and exc.args:
        key = exc.args[0]
        known = [*p["clips"], *p["assets"], *p["tracks"], *p["markers"]]
        code, message = "not_found", f"Unknown ID or option '{key}'"
        names = closest(key, known + list(PROPERTIES))
        hint = "List current IDs with INSPECT timeline --compact"
    elif isinstance(exc, IndexError):
        code, message = "syntax", "The command ended early"
        hint = "Look up the full form with HELP COMMAND"
    elif isinstance(exc, FileNotFoundError):
        code = "missing_file"
    elif isinstance(exc, PermissionError):
        code, message = "busy", f"Another program is using {Path(exc.filename).name if exc.filename else 'a file'}"
        hint = "A sync program or a virus scanner may hold it for a moment. Nothing was changed. Send the same command again"
    elif message == "ValueError: Check command syntax":
        code, message = "syntax", "The command form or ID is not valid here"
        hint = "IDs must be unused when adding. Look up the form with HELP COMMAND"
    elif " expects " in str(exc):
        code, message = "invalid_value", str(exc)
        hint = f"See units and range with HELP {str(exc).split()[0].lower()}"
    elif str(exc).startswith("Unknown property"):
        code = "unknown_property"
        names = closest(str(exc).split()[-1], PROPERTIES)
        hint = "List properties with HELP properties"
    elif isinstance(exc, Timeout):
        code, message = "busy", "Another command holds this project"
        hint = "Retry later, or start long exports as background jobs"
    row = dict(
        code=code or "invalid",
        error=message,
        hint=hint
        or "Check IDs, units, file availability and syntax with HELP COMMAND. "
        "Retry the corrected batch.",
        suggestions=names,
    )
    if getattr(exc, "conflicts", None):
        row["conflicts"] = exc.conflicts
    return row


def failure(line, command, exc, original, revision):
    return dict(
        status="error",
        line=line,
        command=command,
        **explain(exc, original),
        affected_ids=[],
        warnings=[],
        new_duration=duration(original),
        preview_url=None,
        revision=revision,
    )


def find(p, a, root):
    from perception import vision

    if len(a) < 2:
        raise EditError('Use FIND "a red car" [IN ASSET]', "syntax")
    words = [x.lower() for x in a]
    where = a[words.index("in", 2) + 1] if "in" in words[2:-1] else "all"
    if where.lower() in ("all", "timeline"):
        where = where.lower()
    return vision.find(
        p, root, a[1], where, int(query.value(a, "--limit", 5)), "--thumbs" in a
    )


def list_effects(p, a, root):
    """Names and descriptions. With --thumbs or --sheet also each effect on a frame."""
    group = a[2].lower() if len(a) > 2 and not a[2].startswith("--") else None
    check(group in (None, *fx.GROUPS), "Groups: " + ", ".join(fx.GROUPS))
    out = dict(groups=fx.GROUPS, effects=fx.listing(group))
    if not {"--thumbs", "--sheet"} & set(a):
        return out
    end = duration(p)
    check(end > 0, "Add a clip first")
    at = seconds(query.value(a, "--at", str(end / 2)), p)
    # The picture as it is without effects laid over everything
    p = {**p, "clips": {k: c for k, c in p["clips"].items() if k != "fx-all"}}
    k = 200 / max(p["width"], p["height"])
    r = Renderer(shrink(p, k) if k < 1 and possible(p) else p, root)
    try:
        frame = r.frame(min(max(0, at), end - 1 / p["fps"])).copy()
    finally:
        r.close()
    if max(frame.shape[:2]) > 202:
        frame = cv.resize(frame, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
    frame[:, :, 3] = 255

    def packed(a, quality=80):
        ok, data = cv.imencode(".jpg", cv.cvtColor(a[:, :, :3], cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, quality])
        return "data:image/jpeg;base64," + base64.b64encode(data).decode()

    if "--sheet" in a:
        out["sheet"] = packed(fx.sheet(frame, [e["name"] for e in out["effects"]], root=root))
    else:
        for e in out["effects"]:
            e["picture"] = packed(fx.tried(frame, e["name"], root=root))
    return out


def list_fonts(a, root):
    text, limit = query.value(a, "--text", ""), query.value(a, "--limit", 12)
    words = a[1] if len(a) > 1 and not a[1].startswith("--") else ""
    return fonts.search(root, words, text, int(limit), "--thumbs" in a)


def inspect(p, a, root, tmp, db):
    """Answer one FIND or INSPECT. db holds the snapshots."""
    if a[0].lower() == "find":
        return find(p, a, root)
    what = a[1].lower() if len(a) > 1 else ""
    if what in ("workflow", "techniques"):
        from .workflow import describe

        return describe(p, what, a[2:])
    if what == "timeline":
        return deepcopy(query.timeline(p, a[2:]))
    if what in ("gaps", "overlaps", "conflicts"):
        return {what: getattr(query, what)(p)}
    if what == "curve":
        from engine import curves
        from .edit import animated_part

        if "." not in a[2]:
            c = p["clips"][a[2]]
            props = [*c["keys"], *(["time"] if "remap" in c else [])]
            return {k: curves.measure(c, k, 2)["keys"] for k in props}
        _, c, prop = animated_part(deepcopy(p), a[2])
        c = {"dur": p["clips"][a[2].split(".")[0]]["dur"], **c}
        return curves.measure(c, prop, int(query.value(a, "--samples", 25)))
    if what == "diff":
        return query.diff(db["snapshots"][a[2]], p)
    if what == "history":
        return query.history(db, int(a[2]) if len(a) > 2 else 20)
    if what == "versions":
        return dict(versions=query.versions(db))
    if what == "cutout":
        from .cutouts import look

        check(len(a) in (3, 4) or len(a) == 5 and a[3].lower() == "frame", "Use INSPECT cutout NAME [SECOND | FRAME T]. SECOND is counted in the file, T in the film")
        return look(p, root, a[2], float(a[3].rstrip("s")) if len(a) == 4 else None, seconds(a[4], p) if len(a) == 5 else None)
    if what == "scopes":
        from perception import scopes

        check(len(a) in (3, 4), "Use INSPECT scopes T [CLIP]")
        check(len(a) == 3 or a[3] in p["clips"], f"There is no clip '{a[-1]}'")
        return scopes.look(p, root, seconds(a[2], p), a[3] if len(a) == 4 else None)
    if what == "detail":
        from perception import detail

        span = [seconds(x, p) for x in a[2:] if not x.startswith("--")]
        check(len(span) == 2, "Use INSPECT detail START END, up to 5 seconds")
        return detail.look(p, root, *span, "--thumbs" in a)
    if what == "loudness":
        from perception import quality

        span = [seconds(x, p) for x in a[2:]]
        check(len(span) in (0, 2), "Use INSPECT loudness [T T]")
        return quality.levels(p, root, *(span or [0, duration(p)]))
    if what == "video":
        return inspect_video(p, a, root, tmp)
    if what == "visibility":
        from perception import visibility

        names = [x for x in a[2:] if x in p["clips"]]
        span = [seconds(x, p) for x in a[2:] if x not in names]
        check(len(span) in (0, 2), "Use INSPECT visibility [CLIP...] [T T]")
        return visibility.survey(p, root, names or None, *span)
    if what == "scene":
        from engine.action import report
        from .scenes import find as find_scene

        name = a[2]
        if name not in p.get("scenes", {}) and p["clips"].get(name, {}).get("scene"):
            name = p["clips"][name]["scene"]
        return dict(scene=name, **report(find_scene(p, name), p["fps"]))
    if what == "differences":
        from perception import verify

        rest = a[2:]
        names = [rest.pop(0)] if rest else []
        if rest and (rest[0] == "now" or rest[0] in db["snapshots"] or re.search(r"\.\w{3,4}$", rest[0])):
            names.append(rest.pop(0))
        check(names and len(rest) in (0, 2), "Use INSPECT differences VERSION [VERSION] [T T]")
        span = [seconds(x, p) for x in rest]
        return verify.differences(p, root, db["snapshots"], *(names + ["now"])[:2], *span)
    if what == "typography":
        from perception import moments

        for k in a[2:]:
            p["clips"][k]
        return moments.typography(p, root, a[2:])
    if what in MOMENTS:
        from perception import moments

        flags = [x for x in a[2:] if x in ("--objects", "--transcript")]
        plain = [x for x in a[2:] if x not in flags]
        name = plain.pop(0) if plain and (plain[0] == "timeline" or plain[0] in p["assets"]) else "timeline"
        span = [seconds(x, p) for x in plain]
        check(
            len(span) == 2 or (not span and what not in ("segment", "frames")),
            f"Use INSPECT {what} [ASSET|timeline] START END",
        )
        data = inspect_video(p, ["inspect", "video", name, *flags], root, tmp)
        if what == "segment":
            return dict(of=name, **moments.segment(data, *span, p if name == "timeline" else None))
        return dict(of=name, **getattr(moments, what)(data, *span))
    if what in ("events", "search", "safezones"):
        from perception import events

        flags = [x for x in a[3:] if x == "--objects" or x == "--transcript"]
        if what == "search":
            flags = events.needs(a[3])
        data = inspect_video(p, ["inspect", "video", a[2], *flags], root, tmp)
        if what == "events":
            return events.rank(data)
        if what == "search":
            limit = int(query.value(a, "--limit", 5))
            found = events.search(data, a[3], limit, p["fps"])
            if found["method"] == "unsupported":
                from perception import vision

                if vision.home(root):
                    seen = vision.find(p, root, a[3], a[2], limit)
                    rows = [r for r in seen["results"] if r["match"] == "likely"]
                    if rows:
                        return dict(seen, results=rows)
                    found["note"] += ". FIND shows the closest pictures"
            return found
        t = [seconds(x, p) for x in a[3:5]]
        return events.safe_zones(data, *t)
    raise EditError(
        f"Unknown inspection '{what}'",
        "syntax",
        suggestions=closest(
            what,
            [*"timeline curve gaps overlaps conflicts diff video events search safezones history versions loudness detail".split(), "visibility", "typography", "differences", "scene", *MOMENTS],
        ),
    )


MISSING = set("volume fadein fadeout duck dsp noise cover exposure contrast brightness temperature tint highlights shadows saturation vibrance".split())


def yours(old, new, clips):
    """What a batch would change in clips that a person made. Adding what is missing is fine."""
    for k in clips:
        a, b = merging.own(old["clips"].get(k)), merging.own(new["clips"].get(k))
        if not a or old["clips"][k].get("by") in team.SEATS:
            continue
        fields = [f for f in {**a, **(b or {})} if not b or a.get(f) != b.get(f)]
        if not (a.get("intro") or a.get("outro")):  # Only says that fades sit at the visible ends
            fields = [f for f in fields if f != "ends"]
        if not b or any(f not in MISSING or f in a for f in fields):
            raise EditError(f"'{k}' was made or changed by the person", "yours", "Helpers leave it as it is. Suggest the change in a message instead")


def conflict(found, since, now):
    top = found[0]
    error = EditError(
        f"{top['by'] or 'Somebody'} changed {top['what']} since revision {since}. {top['why']}",
        "revision_conflict",
        f"Look at the timeline again and plan on revision {now}. Nothing was changed",
    )
    error.conflicts = found
    return error


def signed(p, base, clips, name, own, named, everything=False):
    """Write down who made a clip. What a person touches belongs to the person.

    everything tells that the batch only puts the whole film right, such as SYNC fix. Nobody has touched
    a certain clip then, so the helpers may go on with theirs."""
    for k, (before, _) in clips.items():
        c = p["clips"].get(k)
        if not c or (own and before):  # A helper that corrects a clip does not take it over
            continue
        if before and k not in named and (everything or {**merging.own(c), "at": 0} == {**merging.own(base["clips"][k]), "at": 0}):
            continue  # It only moved along, because a gap before it was closed
        c = {f: v for f, v in c.items() if f != "by"}
        if name and (before is None or p["clips"][k].get("by")):
            c["by"] = name
        p["clips"][k] = c


def run(
    script: str | list,
    root=None,
    dry_run=False,
    expect_revision=None,
    request_id=None,
    by=None,
    merge=False,
    uses=None,
    session=None,
) -> dict:
    """Execute one atomic batch.

    dry_run validates and reports a diff without saving or rendering.
    expect_revision rejects the batch if another client edited first. With merge it is
    rejected only when somebody touched what the batch changes, names or lies next to. uses
    adds rows, clips and assets that it depends on, and film means everything.
    request_id makes a retried batch return its first result.
    by names the editor: a seat of the team, guest for an AI app without a seat, or any name.
    session is for the helpers of HyperCut. They never change what a person made.
    """
    root = root or folder()
    state = root / "project.hcut"
    line, command = 0, None
    editor = seat = None
    late, log = False, []
    original, revision_now = project(), 0
    ids, results, files, warnings = [], [], {}, []
    url = None
    try:
        rows = parse(script)
        verbs = {a[0].lower() for _, a in rows}
        for line, a in rows:
            command = a[0]
            if a[0].lower() not in VERBS:
                raise EditError(
                    f"Unknown command '{a[0]}'",
                    "unknown_command",
                    "List commands with HELP",
                    closest(a[0].lower(), VERBS),
                )
        line, command = 0, None
        if [list(map(str.lower, a)) for _, a in rows] == [["project", "recover"]]:
            with FileLock(str(state) + ".lock", timeout=LOCK_WAIT):
                name = store.recover_copy(root)
            return dict(run("INSPECT conflicts", root), recovered_from=name)
        # Queries read an atomically replaced file, so they never wait for a render.
        fixes = any(changing(a) for _, a in rows)
        writes = bool(verbs - READ) or fixes
        helper = session is not None
        if by is not None:
            editor, session, seat = team.enter(root, by, session) if writes and not dry_run else (by, None, None)
        lock = (
            FileLock(str(state) + ".lock", timeout=LOCK_WAIT)
            if writes and not dry_run
            else nullcontext()
        )
        with lock, store.scratch(root / "cache") as t:
            if writes and not dry_run:
                recover(root)
            tmp = Path(t)
            existed = state.exists()
            db = store.load(state)
            original, revision_now, log = db["current"], db["revision"], db.get("log", [])
            if request_id and request_id in db.get("requests", {}):
                return dict(db["requests"][request_id], replayed=True)
            late = expect_revision is not None and expect_revision != revision_now
            if late and not (merge and expect_revision < revision_now):
                raise EditError(
                    f"Project is at revision {revision_now}, not {expect_revision}",
                    "revision_conflict",
                    "Inspect the timeline again, then resend with the new revision",
                )
            p, base = deepcopy(original), original
            dirty = save_snapshot = False

            def change(a):
                """Run one editing command and everything that has to follow it."""
                notes = []
                changed = edit(p, list(a), root, notes)
                warnings.extend(notes)
                ids.extend(changed)
                for node in fonts.text_nodes(p, set(changed)):
                    fonts.settle(root, node, "axes" in map(str.lower, a))
                ids.extend(template.sync(p, root))
                settle(p, a)
                sync.follow(p, root)
                validate(p)
                warnings.extend(check_values(p, changed))
                return changed

            for line, a in rows:
                command = " ".join(a)[:200]
                op = a[0].lower()
                if op in ("undo", "redo"):
                    if len(rows) != 1:
                        raise EditError(f"Send {op.upper()} alone", "syntax")
                    if op == "undo" and len(a) == 3 and a[1].lower() == "by":
                        who, stretch = merging.latest(db["undo"], a[2])
                        if not who:
                            raise EditError(f"Nothing in the history was made by '{a[2]}'", "empty_history", "INSPECT history names who made each step")
                        q, kept, steps = merging.without(p, db["undo"], who, stretch)
                        removed = [k for k in p["clips"] if k not in q["clips"]]
                        p = base = q
                        validate(p)
                        settle(p)
                        sync.follow(p, root)
                        if merging.touched(original, p) == dict(clips={}, other=[]):
                            raise EditError(f"The work of '{a[2]}' has been taken back already", "empty_history")
                        dirty = True
                        ids.append("undo")
                        results.append(dict(taken_back=steps, by=who, removed=removed, kept=kept))
                        continue
                    steps = int(a[1]) if len(a) == 2 and a[1].isdigit() else 0 if len(a) > 1 else 1
                    check(steps > 0, f"Use {op.upper()} or {op.upper()} 3")
                    if not db[op]:
                        raise EditError(f"Nothing to {op}", "empty_history")
                    if steps > len(db[op]):
                        raise EditError(f"There are {len(db[op])} steps to {op}, not {steps}", "empty_history")
                    p, moved = original, []
                    for _ in range(steps):
                        item, before = db[op].pop(), p
                        p = restore(before, item)
                        about = {k: item[k] for k in ("commands", "count", "at", "by", "session") if k in item}
                        db["redo" if op == "undo" else "undo"].append({**revision(p, before), **about})
                        moved.append(query.first(about))
                    ids.append(op)
                    results.append({"undone" if op == "undo" else "redone": moved, "left": len(db[op])})
                elif op == "snapshot" and len(a) == 3 and a[1].lower() == "drop":
                    save_snapshot = True
                    del db["snapshots"][a[2]]
                    db.get("snapshot_times", {}).pop(a[2], None)
                elif op == "snapshot":
                    save_snapshot = True
                    db["snapshots"][a[1]] = deepcopy(p)
                    db.setdefault("snapshot_times", {})[a[1]] = stamp()
                elif op == "restore":
                    p, base = deepcopy(db["snapshots"][a[1]]), db["snapshots"][a[1]]
                    dirty = True
                elif op == "transcript":
                    from perception.words import plan
                    from .edit import ripple_words

                    if a[1].lower() == "hear":
                        from perception.words import hear

                        results.append(hear(p, root, tmp, a[2:], files, dry_run))
                        continue
                    report = plan(p, root, a[1:])
                    results.append(report)
                    if report["cuts"]:
                        ids.extend(ripple_words(p, report["cuts"]))
                        settle(p)
                        validate(p)
                        dirty = True
                elif op == "social":
                    from perception import brief

                    replaced = brief.social(p, a[1:])
                    ids.extend(template.sync(p, root))
                    validate(p)
                    found = brief.evaluate(p, root, tmp, snapshots=db["snapshots"])
                    results.append(dict(replaced=replaced, **found))
                    dirty = True
                elif op == "memory":
                    from . import memory

                    old = deepcopy(p.get("memory"))
                    results.append(deepcopy(memory.command(p, a[1:], root, tmp, files, dry_run)))
                    if p.get("memory") != old:
                        dirty = True
                        ids.append("memory")
                elif op == "plan":
                    from . import director

                    answer, more, altered = director.command(
                        p, a[1:], root, tmp, db["snapshots"], files, change, dry_run
                    )
                    results.append(answer)
                    ids.extend([*more, "plan"] if altered else more)
                    if altered:
                        validate(p)
                        dirty = True
                elif op == "brief":
                    from perception import brief

                    old = p.get("brief")
                    results.append(deepcopy(brief.command(p, a[1:], root)))
                    dirty = dirty or p.get("brief") != old
                elif op == "check":
                    from perception import brief

                    snaps = db["snapshots"]
                    words = [x.lower() for x in a[1:]]
                    if words == ["fix"]:
                        r = brief.repair(p, root, tmp, snaps)
                        if r["changes"]:
                            validate(p)
                            dirty = True
                            ids.append("project")
                        results.append(r)
                    elif words == ["--versions"]:
                        table = {}
                        for name, v in [*snaps.items(), ("current", p)]:
                            trial = {**deepcopy(v), "brief": p.get("brief")}
                            r = brief.evaluate(trial, root, tmp, snapshots=snaps)
                            table[name] = {
                                f: r[f] for f in ("met", "total", "failed", "unchecked")
                            }
                        results.append(dict(versions=table))
                    else:
                        path = None
                        if words:
                            path = safe(root / "out", a[1].removeprefix("out/"))
                            path = files.get(path, path)
                            if not path.is_file():
                                raise ValueError("No such output: " + a[1])
                        results.append(brief.evaluate(p, root, tmp, path, snaps))
                elif op == "job":
                    if len(rows) != 1 or dry_run:
                        raise ValueError("Run JOB alone outside a dry run")
                    from engine.jobs import JOBS

                    results.append(JOBS.command(a[1:], root))
                elif op == "team":
                    from . import crew

                    app = str(by).lower() if str(by).lower() in (*team.SEATS, "guest") else None
                    results.append(crew.command(a[1:], root, db, dry_run, app))
                elif op == "parts":
                    from . import ahead

                    results.append(ahead.command(p, a[1:], root, dry_run))
                elif op == "help":
                    results.append(describe(" ".join(a[1:])))
                elif op == "mini":
                    from engine import mini

                    results.append(mini.command(a[1:], root) if not dry_run else dict(mini="dry run"))
                elif op == "template" and a[1:2] and a[1].lower() == "list":
                    results.append(deepcopy(template.listing(p)))
                elif op == "cutout" and a[1:2] and a[1].lower() == "show":
                    from .cutouts import listing

                    results.append(listing(p, root, *a[2:3]))
                elif op == "fx" and a[1:2] and a[1].lower() == "list":
                    results.append(list_effects(p, a, root))
                elif op == "transition" and a[1:2] and a[1].lower() == "list":
                    from . import arrange

                    results.append(arrange.listing(p, root, a[2:]))
                elif op == "fonts":
                    results.append(list_fonts(a, root))
                elif op == "time" and a[1:2] and a[1].lower() == "list":
                    from engine import timeplay

                    results.append(dict(plays=timeplay.listing()))
                elif op == "sync" or (op == "color" and a[1:2] and a[1].lower() in ("auto", "match", "off", "balance")):
                    if op == "color":
                        from perception import colour

                    answer, more = (sync if op == "sync" else colour).command(p, a[1:], root)
                    results.append(answer)
                    if more:
                        ids.extend(more)
                        settle(p)
                        validate(p)
                        dirty = True
                elif op in ("inspect", "find"):
                    results.append(inspect(p, a, root, tmp, db))
                elif op in ("watch", "read"):
                    from . import reading, watching

                    alone = [x.lower() for x in a] != ["read", "done"] or len(rows) == 1
                    check(alone, "Run READ done alone, after everything else has succeeded")
                    answer = (reading if op == "read" else watching).command(p, a, root, tmp, files, dry_run)
                    url = answer["pictures"][0]["url"] if answer.get("pictures") else None
                    results.append(answer)
                elif op == "ab":
                    from . import versions

                    answer, altered = versions.command(p, a[1:], root, tmp, files, change, dry_run)
                    url = answer.get("url", url)
                    results.append(answer)
                    if altered:
                        ids.append("memory")
                        dirty = True
                elif op == "verify":
                    from perception import verify

                    words = [x.lower() for x in a[1:]]
                    level = next((x for x in words if x in verify.LEVELS), None)
                    names = [x for x in a[1:] if x.lower() not in (*verify.LEVELS, "timeline")]
                    check(len(names) < 2, "Use VERIFY [timeline|FILE] [structural|sampled|full]")
                    if names:
                        path = safe(root / "out", names[0].removeprefix("out/"))
                        # An export from this batch is still staged.
                        path = files.get(path, path)
                        results.append(verify.export(path, p, root, level == "full"))
                    else:
                        results.append(verify.timeline(p, root, tmp, level or "sampled"))
                elif op == "quality":
                    from perception import quality

                    if len(a) > 1 and a[1].lower() == "fix":
                        changes = quality.fix(p, root)
                        results.append(dict(fixed=changes))
                        ids.extend(row["clip"] for row in changes)
                        settle(p)
                        validate(p)
                        dirty = dirty or bool(changes)
                        continue
                    span = [seconds(x, p) for x in a[1:] if not x.startswith("--")]
                    results.append(
                        quality.report(p, root, *span, static="--static" in a)
                    )
                elif op == "proxy":
                    k = a[1]
                    name = hashlib.sha256(k.encode()).hexdigest()[:16] + ".mp4"
                    dest = root / "proxies" / name
                    source = safe(root, p["assets"][k]["path"])
                    dirty = True
                    p["assets"][k]["proxy"] = "proxies/" + name
                    if dry_run:
                        continue
                    path = tmp / name
                    scale = "scale=640:-2 -c:v libx264 -preset veryfast -c:a aac"
                    ff("-i", source, "-vf", *scale.split(), path)
                    files[dest] = path
                elif op in OUTPUT or (op == "captions" and a[1] == "export"):
                    r = output(p, list(a), root, tmp, files, dry=dry_run)
                    url = r["url"]
                    warnings.extend(r.pop("warnings", []))
                    results.append(r)
                else:
                    changed = change(a)
                    words = {x.lower() for x in a}
                    if op == "clip" and a[1].lower() == "add" and "dur" in words:
                        c = p["clips"][changed[0]]
                        if "out" not in words and abs(c["length"] - c["dur"]) > 0.001:
                            warnings.append(
                                dict(
                                    code="speed_changed",
                                    clip=changed[0],
                                    message="DUR without OUT fits the whole source into "
                                    "that time. Use OUT to trim at normal speed.",
                                )
                            )
                    dirty = True
            changed_state = dirty or bool(ids) or save_snapshot
            seen = merging.touched(original, p) if changed_state else dict(clips={}, other=[])
            if late:
                found = merging.clashes(p, log, expect_revision, revision_now, seen, editor, session, merging.words(rows), uses)
                if found:
                    raise conflict(found, expect_revision, revision_now)
            if seat and not dry_run:
                team.blocked(root, seat, seen["clips"])
            if helper:
                yours(original, p, seen["clips"])
            result = dict(
                status="ok",
                affected_ids=list(dict.fromkeys(ids)),
                warnings=list({json.dumps(w): w for w in warnings}.values()),
                new_duration=duration(p),
                preview_url=None if dry_run else url,
                results=results,
                revision=revision_now + bool(changed_state and not dry_run),
            )
            if late:
                result["merged_onto"] = revision_now
            if dry_run:
                return dict(result, dry_run=True, diff=query.diff(original, p))
            lines = [query.spoken(a) for _, a in rows if a[0].lower() not in READ | OUTPUT or changing(a)]
            who = {k: v for k, v in (("by", editor), ("session", session)) if v}
            if dirty and base is not p:
                signed(p, base, merging.touched(base, p)["clips"], editor if seat else None, helper, merging.words(rows), verbs <= {"sync", "color", "project"})
            if dirty:
                # QUALITY fix and CHECK fix change something, although the verbs only read otherwise
                db["undo"].append({**revision(p, original), "commands": lines[:3] or [query.spoken(rows[0][1])], "count": max(1, len(lines)), "at": stamp(), **who})
                del db["undo"][:-UNDO_LIMIT]
                db["redo"] = []
            db["current"] = p
            if writes and (changed_state or not existed):
                db["revision"] = result["revision"]
                if changed_state:
                    said = (lines or [""])[0][:120]
                    db["log"] = [*log, merging.entry(result["revision"], editor, session, seen, said, stamp())][-merging.LOG :]
                if request_id:
                    seen = db.setdefault("requests", {})
                    seen[request_id] = {
                        k: v for k, v in result.items() if k != "results"
                    }
                    while len(seen) > 64:
                        del seen[next(iter(seen))]
                staged = tmp / "project.hcut"
                store.write(staged, db)
                store.keep_copy(root)
                files[state] = staged
            if dirty:
                for name, path in fonts.borrowed(root, p).items():
                    shutil.copyfile(path, tmp / name)
                    files[root / "fonts" / name] = tmp / name
            if files:
                publish(root, tmp, files)
            try:  # The small window follows the work. It never stops an edit
                from engine import mini

                mini.after(root, result, lines, changed_state)
            except Exception:
                pass
            try:  # The edit is saved. That nobody could be told is no reason to report an error
                if changed_state and ["project", "new"] in [[x.lower() for x in a[:2]] for _, a in rows]:
                    team.forget(root)
                if seat and changed_state:
                    team.did(root, seat, seen["clips"], (lines or [""])[0], result["revision"])
            except (OSError, Timeout):
                pass
            return result
    except At as exc:
        return failure(exc.line, None, exc.cause, original, revision_now)
    except Exception as exc:
        if late and getattr(exc, "code", None) != "revision_conflict":  # It failed because of what others did
            found = merging.blame(log, expect_revision, merging.words(rows), editor, session)
            exc = conflict(found, expect_revision, revision_now) if found else exc
        return failure(line, command, exc, original, revision_now)
