"""PARTS: finished parts of a film are exported while the rest is still being edited.

It is off unless somebody asks for it. The person says for example "export in 5 second parts" to an AI
app, which starts it, edits from front to back, says after each part how far the film is finished, and
ends with PARTS finish. That joins everything into one film."""

import re
from pathlib import Path

from engine import parts
from engine.model import duration, seconds
from .schema import EditError, closest

FORM = 'PARTS start ["film.mp4"] [5s] [options of EXPORT] | ready T|all | show | finish | stop | clear'
SUBS = "start ready show finish stop clear".split()


def command(p, a, root, dry=False):
    from engine.jobs import JOBS
    from .runner import wanted

    sub, rest = (a[0].lower(), list(a[1:])) if a else ("show", [])
    if sub not in SUBS:
        raise EditError(f"PARTS has no form '{sub}'", "syntax", f"Use {FORM}", closest(sub, SUBS))
    wish = parts.order(root)
    if sub == "start":
        name = "film"
        if rest and re.fullmatch(r"(out/)?[\w .-]+\.\w{2,4}", rest[0]):
            file = rest.pop(0).removeprefix("out/")
        else:
            name = re.sub(r"[^\w .-]+", "", p["name"]).strip(" .") or name
            file = name + ".mp4"
        long = 5.0
        if rest and re.fullmatch(r"\d+(\.\d+)?s?", rest[0].lower()):
            long = seconds(rest.pop(0), p)
        options = wanted(p, rest)
        if "parts" in options:
            raise EditError("Give the seconds of a part directly after the name", "syntax", 'PARTS start "film.mp4" 5s HW')
        if not parts.SHORT <= long <= parts.LONG:
            raise EditError(f"A part has {parts.SHORT:g} to {parts.LONG:g} seconds", "out_of_range", 'PARTS start "film.mp4" 5s')
        parts.settled(p, Path(file), **{k: v for k, v in options.items() if k != "audio"})
        if not dry:
            parts.arrange(root)
            wish = parts.arrange(root, file=file, seconds=long, words=rest, ready=None, finishing=False)
            if not getattr(JOBS, "foreground", False):
                parts.AHEAD.start(root)
        note = "Finished parts are exported while you go on. Say PARTS ready T when everything up to T is finished, and PARTS finish at the end"
        if getattr(JOBS, "foreground", False):
            note += ". On the command line nothing runs beside your commands, so the work is done by an open HyperCut, or all at once by PARTS finish"
        return dict(on=True, file=file, seconds=long, next=note)
    if sub == "show" and not rest:
        return parts.show(p, root)
    if sub == "clear" and not rest:
        files = [f for f in parts.home(root).iterdir() if f.suffix in parts.KINDS]
        size = sum(f.stat().st_size for f in files)
        for f in () if dry else files:
            f.unlink(missing_ok=True)
        return dict(cleared=len(files), megabytes=round(size / 1e6, 1))
    if not wish:
        raise EditError("Nobody has started an export in parts", "not_started", 'PARTS start "film.mp4" 5s')
    if sub == "stop" and not rest:
        if not dry:
            parts.arrange(root)
        return dict(on=False, note="What is finished is kept, so EXPORT ... PARTS can use it")
    if sub == "ready" and len(rest) == 1:
        said = "all" if rest[0].lower() == "all" else round(seconds(rest[0], p), 6)
        if said != "all" and not 0 < said <= duration(p) + 1e-3:
            raise EditError(f"The film has {duration(p):.2f} s so far", "out_of_range", "Name a time up to which everything is finished, or all")
        if not dry:
            parts.arrange(root, ready=said)
            if not getattr(JOBS, "foreground", False):
                parts.AHEAD.start(root)
        return dict(ready=said, **({} if dry else {k: v for k, v in parts.show(p, root).items() if k in ("parts", "done")}))
    if sub == "finish" and not rest:
        if not duration(p):
            raise EditError("The timeline is empty", "empty_timeline")
        words = ["EXPORT", wish["file"], "PARTS", f"{wish['seconds']:g}s", *wish["words"]]
        if dry:
            return dict(would=" ".join(words))
        parts.arrange(root, ready="all")
        job = JOBS.submit(words, root)
        if getattr(JOBS, "foreground", False):
            JOBS.queue.join()
            job = JOBS.status(job["id"], root)
        return dict(job=job)
    raise EditError(f"PARTS {sub} was not understood", "syntax", f"Use {FORM}")
