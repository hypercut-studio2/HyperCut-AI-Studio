"""PREVIEW film, good: a small film with sound to look at before the full export, and the word of the person about it."""

import json, os, re, uuid

from engine.model import duration, safe, seconds
from engine.store import replace
from . import pictures
from .schema import EditError

FORM = "Use PREVIEW film [START END], or PREVIEW good when the person likes it"


def place(root):
    return root / "cache" / "preview.json"


def known(root):
    try:
        found = json.loads(place(root).read_text(encoding="utf8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(root, **change):
    part = place(root).with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps({**known(root), **change}), encoding="utf8")
    replace(part, place(root))


def free(root, kind, files=()):
    """The next name such as preview-3.mp4. Earlier ones stay until the editing is completed."""
    taken = [f.name for f in (root / "out").glob(kind + "-*.mp4")] + [f.name for f in files]
    numbers = [int(m[1]) for n in taken if (m := re.fullmatch(kind + r"-(\d+)\.mp4", n))]
    n = max(numbers, default=0) + 1
    return f"{kind}-{n}.mp4"


def command(p, a, root, tmp, files, progress=None, cancelled=None, dry=False):
    from engine import quick

    words = [x.lower() for x in a]
    if words == ["good"]:
        if duration(p) <= 0:
            raise EditError("The timeline is empty", "empty_timeline")
        if not dry:
            remember(root, good=quick.state(p))
        return dict(url=None, preview="good", message="Noted: the person likes this version. Now export it in full quality. After another change follow INSPECT workflow")
    if words[:1] != ["film"] or len(a) not in (1, 3):
        raise EditError(FORM, "syntax")
    if duration(p) <= 0:
        raise EditError("The timeline is empty", "empty_timeline")
    start, end = sorted(seconds(x, p) for x in a[1:]) if len(a) == 3 else (0.0, duration(p))
    start, end = max(0.0, start), min(duration(p), end)
    if end - start < 1 / quick.rate_of(p["fps"]):
        raise EditError("Name two times inside the film", "invalid")
    name = free(root, "preview", files)
    size, fps = quick.size_of(p), quick.rate_of(p["fps"])
    if dry:
        return dict(url="/out/" + name, dry_run=True, would_write=name, size=f"{size[0]}x{size[1]}", fps=round(fps, 3))
    path = tmp / name
    facts = quick.make(p, root, path, start, end, progress, cancelled)
    dest = safe(root / "out", name)
    files[dest] = path
    pictures.note(root, {dest: path})
    remember(root, seen=quick.state(p), file=name)
    return dict(url="/out/" + name, file=str(dest), start=round(start, 3), end=round(end, 3), **facts,
                message="Requested preview ready." if (p.get("memory") or {}).get("workflow") == "fast" else "Show this film to the person and ask what to change. Cuts, lengths and sound are those of the full film. Change it and make a new preview, "
                "or run PREVIEW good when they like it, and only then EXPORT in full quality")  # fmt: skip


def doubt(p, root):
    """A warning for EXPORT when this version was previewed, but nobody has said that it is good."""
    from engine import quick

    now = known(root)
    if p.get("memory", {}).get("workflow") == "fast" or not now.get("seen") or now.get("good") == quick.state(p):
        return None
    changed = now["seen"] != quick.state(p)
    return dict(code="preview_not_approved", message=("The film was changed after the last preview" if changed else "The person has not said yet that the last preview is good") + ". Show PREVIEW film, and run PREVIEW good when they like it")
