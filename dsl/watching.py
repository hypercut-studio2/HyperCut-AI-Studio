"""The command WATCH: which film is meant, what was seen before, and where the pictures go."""

import hashlib, json, os, re, uuid
from pathlib import Path

from engine.model import duration, folder, safe, seconds
from engine.store import replace
from . import pictures, query
from .schema import EditError, closest

FILMS = (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v", ".gif")
MOST = 12  # Pages of shots in one answer


def meant(p, root, name):
    """(path or None for the timeline, the name to show)"""
    if name.lower() == "timeline":
        return None, "timeline"
    if name in p["assets"]:
        info = p["assets"][name]
        if info.get("still") or not info.get("width"):
            raise EditError(f"{name} is no film", "invalid", "WATCH needs moving pictures. FRAME shows a photo, SYNC show the beat of a song")
        return safe(root, info["path"]), name
    plain = name.removeprefix("out/")
    for place, part in (("out", plain), ("assets", name.removeprefix("assets/"))):
        try:
            path = safe(root / place, part)
        except ValueError:
            continue
        if path.is_file() and path.suffix.lower() in FILMS:
            return path, path.name
    there = [*p["assets"], *(f.name for f in (root / "out").glob("*") if f.suffix.lower() in FILMS and not f.name.startswith("review-"))]
    raise EditError(f"There is no film '{name}'", "not_found", "Name the timeline, an asset, or a file in out/. For any other file run: python launcher.py watch FILE", closest(name, there))


def names_at(p):
    """Which clips can be seen between two moments of the timeline, the top one first."""
    rows = [(c["at"], c["at"] + c["dur"], k) for t, row in reversed(p["tracks"].items()) if row["type"] != "audio" and not row.get("hide") for k, c in p["clips"].items() if c["track"] == t]
    return lambda a, b: [k for u, v, k in rows if u < b - 0.02 and v > a + 0.02][:4]


def key_of(p, root, path, options):
    from perception import watch

    if path is None:
        from .runner import remembered

        of = remembered(p, ["inspect", "video", "timeline"], root)[1].name
    else:
        stat = path.stat()
        of = [path.name, stat.st_mtime_ns, stat.st_size]
    return hashlib.sha256(json.dumps([watch.VERSION, of, options]).encode()).hexdigest()[:40]


def called(name, a, b, other=None):
    base = re.sub(r"[^\w-]+", "_", Path(name).stem)[:40].strip("_") or "film"
    if other:
        base += "-beside-" + (re.sub(r"[^\w-]+", "_", Path(other).stem)[:30].strip("_") or "film")
    return "watch-" + base + (f"-{a:.2f}-{b:.2f}".replace(".", "_") if a is not None else "")


def drafted(p, root, tmp, a, b, stop=None, progress=None):
    """A stretch of the timeline as a small film, at the size that is kept anyway. progress goes from 0 to 1."""
    from engine.export import export
    from perception import watch

    k = min(1.0, watch.SIDE / max(p["width"], p["height"]))
    size = [max(16, round(v * k / 2) * 2) for v in (p["width"], p["height"])]
    if (p.get("memory") or {}).get("workflow") == "fast":
        from engine.quick import size_of

        # Match preview geometry where possible, preserving at least the usual READ detail.
        candidate = size_of(p)
        if max(candidate) >= max(size):
            size = candidate
    path = Path(tmp) / (uuid.uuid4().hex + ".mp4")
    part = (lambda done, total: progress(done / max(1, total))) if progress else None
    export(p, root, path, a, b, size=size, crf=20, draft=True, progress=part, cancelled=stop)
    return path


def seen(p, root, tmp, name, a, b, speech, full, stop=None, progress=None):
    """Watch one film. The timeline is drawn first, at the size that is kept anyway."""
    from perception import watch

    path, label = meant(p, root, name)
    names, zero = None, 0.0
    if path is None:
        end = duration(p)
        if end <= 0:
            raise EditError("The timeline is empty", "empty_timeline")
        a, b = max(0.0, a or 0.0), min(end, end if b is None else b)
        if b - a < 2 / p["fps"]:
            raise EditError("Name two times inside the film, at least two pictures apart")
        path = drafted(p, root, tmp, a, b, stop, (lambda v: progress(0.6 * v)) if progress else None)
        names, zero = names_at(p), a
    further = (lambda v: progress(0.6 + 0.4 * v if names else v)) if progress else None
    r = watch.watch(path, a, b, speech, names, stop, further, zero=zero, full=full, end=duration(p) if names else None)
    if names:
        r["facts"].update(size=f"{p['width']}x{p['height']}")
    return r, label


def words_of(a):
    """(film, from, to, other film, options)"""
    words, options = list(a[1:]), dict(pages=4, full=False, speech=None)
    for flag, key, value in (("--full", "full", True), ("--speech", "speech", True), ("--no-speech", "speech", False)):
        if flag in map(str.lower, words):
            words = [w for w in words if w.lower() != flag]
            options[key] = value
    pages = query.value(words, "--pages")
    if pages is not None:
        i = words.index("--pages")
        del words[i : i + 2]
        if not str(pages).isdigit() or not 1 <= int(pages) <= MOST:
            raise EditError(f"--pages is a number from 1 to {MOST}", "syntax")
        options["pages"] = int(pages)
    other = None
    small = [w.lower() for w in words]
    if "vs" in small[1:]:
        i = small.index("vs", 1)
        if len(words) != i + 2:
            raise EditError("Use WATCH FILM VS OTHER", "syntax")
        other = words[i + 1]
        del words[i:]
    name = words.pop(0) if words and len(words) != 2 else "timeline"
    if len(words) not in (0, 2) or (other and words):
        raise EditError("Use WATCH [FILM] [START END] or WATCH FILM VS OTHER", "syntax")
    return name, *(words or (None, None)), other, options


def command(p, a, root, tmp, files, dry=False, stop=None, progress=None):
    """Answer one WATCH. New pictures and reports are staged in tmp and named in files."""
    from perception import board, watch

    name, u, v, other, options = words_of(a)
    if u is not None:
        u, v = sorted(seconds(x, p) for x in (u, v))
    asked = [meant(p, root, x) for x in (name, other) if x]
    if dry:
        return dict(would_watch=[label for _, label in asked])
    base = called(asked[0][1], u, v, other and asked[1][1])
    key = key_of(p, root, asked[0][0], [u, v, options, other and key_of(p, root, asked[1][0], [])])
    saved = root / "cache" / f"watch-{hashlib.sha256(base.encode()).hexdigest()[:24]}.json"
    try:
        old = json.loads(saved.read_text(encoding="utf8"))
        if old["key"] == key and all((root / x["url"][1:]).is_file() for x in [*old["answer"]["pictures"], dict(url=old["answer"]["text"])]):
            return dict(old["answer"], remembered=True)
    except (OSError, ValueError, KeyError):
        pass
    shots = []

    def staged(file, write):
        path = Path(tmp) / file
        write(path)
        files[safe(root / "out", file)] = path
        return "/out/" + file

    def picture(suffix, page, what):
        file = f"{base}-{suffix}.jpg"
        shots.append(dict(url=staged(file, lambda path: page.save(path, quality=86)), shows=what))
        return file, what

    first, label = seen(p, root, tmp, name, u, v, options["speech"], options["full"], stop, progress)
    if other:
        second, beside = seen(p, root, tmp, other, None, None, options["speech"], options["full"], stop)
        table = watch.compared(first, second, label, beside)
        rows = [picture("score", board.beside(first, second, label, beside), "both films on their own time lines, the first one above")]
        for tag, r, title in (("first", first, label), ("second", second, beside)):
            for suffix, page, what in board.draw(r, title, max(1, options["pages"] // 2)):
                if suffix != "score":
                    rows.append(picture(f"{tag}-{suffix}", page, f"{title}: {what}"))
        text = table["text"] + "\n## Look at these pictures\n\n" + "\n".join(f"- `{f}`: {w}" for f, w in rows) + "\n"
        answer = dict(watched=[label, beside], report=text, rows=table["rows"], to_come_closer=table["closer"])
    else:
        rows = [picture(*x) for x in board.draw(first, label, options["pages"])]

        def closer(x):
            f = first["facts"]
            quoted = f'"{label}"' if re.search(r"\s", label) else label
            return f"WATCH {quoted} {max(f['start'], x['at'] - 0.5):.2f} {min(f['end'], x['at'] + 0.5):.2f}"

        short = first["facts"]["seconds"] <= 1.5
        text = watch.report(first, label, rows, None if short else closer)
        answer = dict(watched=label, report=text, facts=first["facts"], faults=first["faults"], questions=first["questions"], moments=first["moments"])
    pictures.note(root, files)
    answer.update(pictures=shots, text=staged(base + ".md", lambda path: path.write_text(text, encoding="utf8")))
    part = saved.with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(dict(key=key, answer=answer)), encoding="utf8")
    replace(part, saved)
    return answer


def anywhere(argv):
    """python launcher.py watch FILE [START END] [vs OTHER] [--to FOLDER] [--pages N] [--full] [--speech|--no-speech]

    For a person or an AI at the command line, and for every film on the computer. Nothing is imported or changed."""
    import tempfile
    from perception import board, watch

    words, to = list(argv), query.value(list(argv), "--to")
    if to:
        i = words.index("--to")
        del words[i : i + 2]
    if not words or words[0] in ("-h", "--help"):
        raise SystemExit(anywhere.__doc__)
    name, u, v, other, options = words_of(["watch", *words])
    films = [Path(x).expanduser().resolve() for x in (name, other) if x]
    for f in films:
        if not f.is_file():
            raise SystemExit(f"There is no file {f}")
    def moment(x):
        parts = [float(y) for y in str(x).rstrip("s").split(":")]
        return sum(y * 60**i for i, y in enumerate(reversed(parts)))

    if u is not None:
        u, v = sorted((moment(u), moment(v)))
    base = called(films[0].name, u, v, other and films[1].name)
    place = Path(to).expanduser().resolve() if to else Path.cwd() / base
    place.mkdir(parents=True, exist_ok=True)
    last = [0]

    def progress(x):
        if x * 100 >= last[0] + 10:
            last[0] = int(x * 100)
            print(f"{last[0]}%", flush=True)

    workspace = folder()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        os.environ["HC_HOME"] = home  # The sound is unpacked there, never in a project
        first = watch.watch(films[0], u, v, options["speech"], progress=progress, full=options["full"])
        pages = []
        if other:
            second = watch.watch(films[1], speech=options["speech"], full=options["full"])
            pages = [("score", board.beside(first, second, films[0].name, films[1].name), "both films on their own time lines, the first one above")]
            for tag, r, f in (("first", first, films[0]), ("second", second, films[1])):
                pages += [(f"{tag}-{s}", page, f"{f.name}: {w}") for s, page, w in board.draw(r, f.name, max(1, options["pages"] // 2)) if s != "score"]
        else:
            pages = board.draw(first, films[0].name, options["pages"])
    rows = []
    for suffix, page, what in pages:
        page.save(place / f"{suffix}.jpg", quality=86)
        rows.append((f"{suffix}.jpg", what))
    pictures.note(workspace, {place / f: place / f for f, _ in rows})
    if other:
        text = watch.compared(first, second, films[0].name, films[1].name)["text"] + "\n## Look at these pictures\n\n" + "\n".join(f"- `{f}`: {w}" for f, w in rows) + "\n"
    else:
        closer = lambda x: f'watch "{films[0]}" {max(first["facts"]["start"], x["at"] - 0.5):.2f} {min(first["facts"]["end"], x["at"] + 0.5):.2f}'  # noqa: E731
        text = watch.report(first, films[0].name, rows, None if first["facts"]["seconds"] <= 1.5 else closer)
    (place / "REPORT.md").write_text(text, encoding="utf8")
    print(f"\nThe report and the pictures are in {place}\n\n{text}")
