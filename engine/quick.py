"""The quick preview: the film as it will be, small and at 30 frames a second, in a fraction of the time.

Every picture of it is a picture of the finished film, at the same moment. Cuts and lengths are the same, and the sound
is mixed from the original project, not from the small one. Only what is slow and changes little is drawn more simply,
and the answer names it. Parts that nobody has changed since the last preview are used again (parts.py)."""

import json, time
from copy import deepcopy
from itertools import islice
from pathlib import Path

from filelock import FileLock

from . import fx, parts, store
from .audio import write_mix
from .draft import possible, shrink
from .export import Cancelled, command, feed, pictures, workers
from .model import RATE as SOUND, duration, frames_in

RATE, SIDE = 30.0, 960  # At most so many frames a second, and pixels on the longer side
PART, CRF = 2.0, 23  # Seconds of one part, and its quality
HOLD = 0.2  # Seconds for which the outline of a subject is used again


def rate_of(fps):
    """The film's own rate divided by a whole number, so that every frame of the preview is a frame of the film."""
    n = 1
    while fps / n > RATE + 0.5:
        n += 1
    return fps / n


def size_of(p):
    """Half of the width and height, and less when the film is larger than Full HD."""
    w, h = p["width"], p["height"]
    k = min(0.5, SIDE / max(w, h))
    return [max(16, round(v * k / 2) * 2) for v in (w, h)]


def simpler(p, notes=None):
    """A copy in which slow drawing is replaced by something that looks nearly the same. notes: {what: [clips]}."""
    notes = {} if notes is None else notes
    p = {**p, "clips": {k: dict(c) for k, c in p["clips"].items()}}
    if p.get("samples", 1) > 1:
        p.pop("samples")
        notes.setdefault("motion blur", [])
    for k, c in p["clips"].items():
        if c.get("flow") or c.get("rife", "off") != "off":
            c.pop("flow", None)
            c.pop("rife", None)
            notes.setdefault("smooth slow motion", []).append(k)
        if isinstance(c.get("cutout"), str):
            c["rough"] = True
            notes.setdefault("edge of cut-outs", []).append(k)
        if fx.asks(c, "subject"):
            c["hold"] = HOLD
            notes.setdefault("outline of the subject", []).append(k)
        if "sequence" in c:
            inner = {}
            c["sequence"] = simpler(c["sequence"], inner)
            for what in inner:
                notes.setdefault(what, []).append(k)
    return p


SAID = {
    "motion blur": "Motion blur (SHUTTER) is left out",
    "smooth slow motion": "Smooth slow motion (FLOW, RIFE) shows the nearest real frame, so slow places look a little jerky",
    "edge of cut-outs": "The edge of exact cut-outs is cleaned in a quicker way. A thin line can look a little different",
    "outline of the subject": "Effects that find the subject by themselves look for it five times a second, so the edge may lag behind quick movement",
    "special": "This film uses drawing that only works in full size, so it is drawn large and made small. That is not much faster",
}


def said(notes):
    return [SAID[k] + (f": {', '.join(v[:8])}" + (" and more" if len(v) > 8 else "") if v else "") for k, v in notes.items()]


def small(p):
    """(the project to draw, its size, its frames a second, what is simpler)"""
    notes = {}
    size, q = size_of(p), simpler(deepcopy(p), notes)
    if possible(q):
        q = shrink(q, size[0] / p["width"])
        size = [q["width"], q["height"]]
    else:
        notes["special"] = []
    return q, size, rate_of(p["fps"]), notes


def home(root):
    """Finished pieces of previews. They are kept apart from the parts of an export, and go when the editing is completed."""
    path = root / "cache" / "quick"
    path.mkdir(parents=True, exist_ok=True)
    return path


class Film:
    """Stretches of one or more projects, drawn as parts and joined to one film with one sound."""

    def __init__(self, root, size, fps):
        self.root, self.fps, self.rows, self.sounds = root, fps, [], []
        self.home = home(root)
        self.how, _ = parts.settled(dict(width=size[0], height=size[1], fps=fps), Path("x.mp4"), fps=fps, size=tuple(size), crf=CRF)
        self.words = {k: v for k, v in self.how.items() if k != "fps"}
        self.total = 0

    def add(self, q, p, start, end, seconds=PART):
        """Pictures of q and sound of p between two moments. p None means silence. Returns where it begins, in seconds."""
        first, last = frames_in(start, self.fps), max(frames_in(start, self.fps) + 1, frames_in(end, self.fps))
        begin = self.total
        whole = parts.joints(q, seconds, self.fps) if q["clips"] else [(first, last)]
        for a, b in whole:
            a, b = max(a, first), min(b, last)
            if b > a:
                path = self.home / (parts.key(q, self.root, a, b, self.fps, self.words) + ".mp4")
                self.rows.append(dict(project=q, first=a, end=b, path=path, at=self.total))
                self.total += b - a
        self.sounds.append((p, first / self.fps, begin, self.total - begin))
        return begin / self.fps

    def draw(self, run, progress, cancelled):
        """Pieces that follow each other are drawn in one go, so that no footage is opened and searched again for each."""
        how, first, q = self.how, run[0]["first"], run[0]["project"]
        images = pictures(q, self.root, 0, self.fps, run[-1]["end"] - first, workers(q, how["w"], how["h"]), first, review=True)
        try:
            for r in run:
                n = r["end"] - r["first"]
                step = (lambda k, _, r=r: progress(r["at"] + k, self.total)) if progress else None
                with store.scratch(self.root / "cache") as tmp:
                    path = Path(tmp) / "piece.mp4"
                    args = command(path, how["enc"], how["flags"], how["codec"], how["w"], how["h"], self.fps, how["crf"], None, True, False, [])
                    feed(args, (im for im in islice(images, n)), n, how["w"], how["h"], step, cancelled)
                    store.replace(path, r["path"])
        finally:
            images.close()

    def write(self, path, progress=None, cancelled=None):
        """Draw what is missing and join everything. Returns how many parts were ready."""
        guard = FileLock(str(self.home / "work.lock"), thread_local=False)
        while True:
            try:
                guard.acquire(timeout=0.3)
                break
            except TimeoutError:
                if cancelled and cancelled():
                    raise Cancelled("Preview cancelled") from None
        try:
            ready, runs = 0, []
            for r in self.rows:
                if r["path"].is_file():
                    r["path"].touch()
                    ready += 1
                elif runs and runs[-1][-1]["project"] is r["project"] and runs[-1][-1]["end"] == r["first"]:
                    runs[-1].append(r)
                else:
                    runs.append([r])
            for run in runs:
                self.draw(run, progress, cancelled)
            if progress:
                progress(self.total, self.total)
            with store.scratch(self.root / "cache") as tmp:
                raw = Path(tmp) / "film.f32"
                with raw.open("wb") as f:
                    for i, (p, start, begin, count) in enumerate(self.sounds):
                        left = 8 * (round((begin + count) / self.fps * SOUND) - round(begin / self.fps * SOUND))
                        end = 0 if p is None else min(duration(p), start + count / self.fps)
                        if end > start:
                            piece = Path(tmp) / f"{i}.f32"
                            write_mix(p, self.root, start, end, piece)
                            with piece.open("rb") as g:
                                while left and (data := g.read(min(left, 1 << 22))):
                                    f.write(data)
                                    left -= len(data)
                            piece.unlink()
                        while left:  # Silence, also after a sound that is shorter than the pictures
                            f.write(b"\0" * min(left, 1 << 22))
                            left -= min(left, 1 << 22)
                lined = [dict(path=r["path"], first=r["at"], end=r["at"] + r["end"] - r["first"]) for r in self.rows]
                parts.join(self.root, tmp, lined, self.how, path, raw, self.home)
        finally:
            guard.release()
        parts.tidy(self.root, {r["path"] for r in self.rows}, self.home)
        return ready


def make(p, root, path, start=0.0, end=None, progress=None, cancelled=None):
    """The quick preview of a film or a stretch of it. Returns facts about it."""
    began = time.perf_counter()
    q, size, fps, notes = small(p)
    film = Film(root, size, fps)
    film.add(q, p, start, duration(p) if end is None else end)
    ready = film.write(path, progress, cancelled)
    return dict(size=f"{size[0]}x{size[1]}", fps=round(fps, 3), seconds=round(film.total / fps, 3), frames=film.total, simpler=said(notes),
                took_seconds=round(time.perf_counter() - began, 1), parts=dict(count=len(film.rows), reused=ready))  # fmt: skip


def state(p):
    """A short name for everything that can be seen or heard in a project."""
    import hashlib

    from dsl.runner import bare

    return hashlib.sha256(json.dumps(bare(p), sort_keys=True, default=str).encode()).hexdigest()[:24]
