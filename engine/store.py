"""Project file loading, migration, durable replacement and recovery copies."""

import json, os, shutil, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from filelock import FileLock, Timeout
from .model import project

SCHEMA = 3
KEEP = 12


def replace(src, dst, wait=8.0):
    """os.replace that tolerates readers and sync clients briefly holding dst."""
    stop = time.monotonic() + wait
    while True:
        try:
            return os.replace(src, dst)
        except PermissionError:
            if time.monotonic() > stop:
                raise
            time.sleep(0.05)


def steady(path, wait=5.0):
    """The text of a file that others replace all the time. Windows refuses to read it at that very
    moment, and a moment later all is well."""
    stop = time.monotonic() + wait
    while True:
        try:
            return path.read_text(encoding="utf8")
        except PermissionError:
            if time.monotonic() > stop:
                raise
            time.sleep(0.02)


STALE = 12 * 3600


@contextmanager
def scratch(parent):
    """A temporary folder that other processes can recognise as being in use.

    A virus scanner can hold a file in it for a moment longer than we do. That must not turn
    finished work into an error, so the folder then stays until sweep() removes it."""
    with (
        tempfile.TemporaryDirectory(dir=parent, ignore_cleanup_errors=True) as tmp,
        FileLock(str(Path(tmp) / ".active")),
    ):
        yield tmp


def sweep(cache):
    """Remove folders left by a crash. One that is still in use holds its lock."""
    for path in cache.glob("tmp*"):
        try:
            if not path.is_dir() or time.time() - path.stat().st_mtime < STALE:
                continue
            with FileLock(str(path / ".active"), timeout=0):
                pass
        except (Timeout, OSError):
            continue
        shutil.rmtree(path, ignore_errors=True)


def fresh():
    return dict(
        schema=SCHEMA, revision=0, current=project(), undo=[], redo=[], snapshots={}
    )


def migrate(db):
    """Upgrade in memory. The upgraded form is written with the next edit."""
    version = db.get("schema", 2)
    if version > SCHEMA:
        raise ValueError(
            f"Project schema {version} is newer than this build ({SCHEMA}). Update HyperCut"
        )
    db.setdefault("revision", len(db.get("undo", [])))
    for k, empty in (("undo", []), ("redo", []), ("snapshots", {})):
        db.setdefault(k, empty)
    db["schema"] = SCHEMA
    return db


def load(state: Path):
    if not state.exists():
        return fresh()
    try:
        db = json.loads(steady(state))
        db["current"]["clips"]
    except (ValueError, KeyError, TypeError) as exc:
        copies = [p.name for p in backups(state.parent)]
        error = ValueError("project.hcut is unreadable")
        error.code = "corrupt_project"
        error.hint = (
            f"Send PROJECT recover alone to load the newest of {len(copies)} copies "
            "in backups/. The damaged file is kept."
            if copies
            else "No recovery copy exists in backups/."
        )
        raise error from exc
    return migrate(db)


def backups(root):
    folder = root / "backups"
    return (
        sorted(folder.glob("project-*.hcut"), reverse=True) if folder.is_dir() else []
    )


def keep_copy(root: Path, interval=60):
    """Copy the last committed project at most once per interval."""
    state = root / "project.hcut"
    if not state.is_file():
        return
    rows = backups(root)
    if rows and time.time() - rows[0].stat().st_mtime < interval:
        return
    (root / "backups").mkdir(exist_ok=True)
    name = time.strftime("project-%Y%m%d-%H%M%S.hcut")
    temp = root / "backups" / (name + ".tmp")
    temp.write_bytes(state.read_bytes())
    replace(temp, root / "backups" / name)
    for old in backups(root)[KEEP:]:
        old.unlink(missing_ok=True)


def recover_copy(root: Path):
    """Put the newest readable copy in place and set the damaged file aside."""
    state = root / "project.hcut"
    for path in backups(root):
        try:
            db = migrate(json.loads(path.read_text(encoding="utf8")))
            db["current"]["clips"]
        except (ValueError, KeyError, TypeError):
            continue
        if state.exists():
            replace(state, root / time.strftime("project-damaged-%Y%m%d-%H%M%S.hcut"))
        temp = root / "project.hcut.tmp"
        write(temp, db)
        replace(temp, state)
        return path.name
    raise ValueError("No readable recovery copy")


def write(path: Path, db):
    """One long line. With every number on a line of its own a large project took three times as long."""
    text = json.dumps(db, ensure_ascii=False, allow_nan=False)
    with path.open("w", encoding="utf8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
