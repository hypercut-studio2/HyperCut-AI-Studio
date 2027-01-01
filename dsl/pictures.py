"""The pictures of READ and WATCH and the films of PREVIEW and AB, which are only made to look at, and how they go again.

Every one is written into a list when it is made, with its size and its fingerprint. Only a picture that is on this
list and still has the same fingerprint is ever deleted. So a film, a sound, a project, an export, a picture of the
person, or a picture that somebody has changed cannot be hit, whatever its name is. The short texts stay, because they
need almost no space, and the pictures can be made again from the film."""

import hashlib, json, os, time, uuid
from pathlib import Path

from filelock import FileLock

from engine.store import replace, steady

DAYS = 14  # Pictures that nobody cleared away go after so many days. Films wait for the word of the person
KINDS = {".jpg": "", ".mp4": ("preview-", "versions-", "review-")}  # And how the name of a film for looking begins


def place(root):
    return root / "cache" / "pictures.tmp"  # The ending keeps OneDrive away


def held(root):
    place(root).parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(place(root)) + ".lock", timeout=20)


def rows_of(root):
    try:
        rows = json.loads(steady(place(root)))
        return rows if isinstance(rows, dict) else {}
    except (OSError, ValueError):
        return {}


def save(root, rows):
    part = place(root).with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(rows), encoding="utf8")
    replace(part, place(root))


def fits(path):
    kind = path.suffix.lower()
    return kind in KINDS and path.name.lower().startswith(KINDS[kind])


def mark(path):
    data = path.read_bytes()
    return [len(data), hashlib.sha256(data).hexdigest()]


def note(root, files):
    """Remember new pictures and films for looking: {where they will lie: where they lie now}. Forgotten pictures go on
    this occasion."""
    clear(root, older=DAYS)
    with held(root):
        rows = rows_of(root)
        for dest, path in files.items():
            if fits(dest):
                key = dest.relative_to(root).as_posix() if dest.is_relative_to(root) else str(dest)
                rows[key] = [*mark(path), int(time.time())]
        save(root, rows)


def clear(root, dry=False, older=None):
    """Delete the pictures on the list. older leaves those that are younger than so many days."""
    gone, stay, size = [], [], 0
    with held(root):
        rows = rows_of(root)
        for key, (length, print_, made) in list(rows.items()):
            if older is not None and (time.time() - made < older * 86400 or not key.lower().endswith(".jpg")):
                continue
            path = Path(key) if Path(key).is_absolute() else root / key
            why = None
            try:
                if not path.exists():
                    rows.pop(key)
                    continue
                if not fits(path) or path.is_symlink() or not path.is_file():
                    why = "it was not made only for looking"
                elif path.stat().st_size != length or mark(path) != [length, print_]:
                    why = "it was changed after HyperCut made it"
                elif not dry:
                    path.unlink()
            except OSError as exc:
                stay.append(dict(file=key, why=f"it cannot be deleted now: {exc.strerror}"))
                continue
            if why:
                stay.append(dict(file=key, why=why))
                if not dry:
                    rows.pop(key)  # It belongs to the person now
                continue
            gone.append(key)
            size += length
            if not dry:
                rows.pop(key)
        if not dry and (gone or stay or rows != rows_of(root)):
            save(root, rows)
    return dict(deleted=gone, kept=stay, freed_kb=round(size / 1024))


def done(root, dry=False):
    """The person says that the editing is completed: all of these pictures go, and what was remembered to compare them."""
    r = clear(root, dry)
    if not dry:
        cache = root / "cache"
        for path in [*cache.glob("read-*.json"), *(cache / n for n in ("ab.json", "preview.json")), *(cache / "quick").glob("*.mp4")]:
            try:
                path.unlink()
            except OSError:
                pass
    films = sum(k.lower().endswith(".mp4") for k in r["deleted"])
    r["message"] = f"{len(r['deleted']) - films} pictures of READ and WATCH and {films} preview films {'would be' if dry else 'were'} deleted, {r['freed_kb']} kB. Footage, sounds, projects, exports and the texts stay"
    return r
