"""Coalesce successive EDL revisions. Analyze immutable snapshots off the edit lock."""

import logging, tempfile, threading, os
from pathlib import Path
from engine import store
from engine.model import duration, folder


def watch(root: Path, stop: threading.Event):
    from dsl.runner import inspect_video
    from engine import team
    from engine.export import Cancelled

    project = root / "project.hcut"

    def wanted():  # The team looks at the same files, and it is in a hurry
        return stop.is_set() or team.working(root, team.read(root))

    def mark():  # Reading a large project takes a while, and most of the time nothing has changed
        try:
            s = project.stat()
        except FileNotFoundError:
            return None
        return s.st_mtime_ns, s.st_size

    last = seen = None
    while not stop.wait(2):
        now = mark()
        if now is None or now == seen or wanted():
            continue
        try:
            p = store.load(project)["current"]
            if p == last:
                seen = now
                continue
            if stop.wait(1):
                break
            if store.load(project)["current"] != p:
                continue
            last, seen = p, now
            with tempfile.TemporaryDirectory(dir=root / "cache", ignore_cleanup_errors=True) as tmp:
                for k in p["assets"]:
                    if p["assets"][k].get("graphic"):
                        continue
                    if stop.is_set():
                        return
                    inspect_video(p, ["inspect", "video", k], root, Path(tmp), wanted)
                if duration(p) and not wanted():
                    inspect_video(p, ["inspect", "video", "timeline"], root, Path(tmp))
        except Cancelled:
            last = seen = None
        except Exception:
            logging.exception("Background analysis failed. Use INSPECT video to retry.")


def start():
    stop = threading.Event()
    if os.getenv("HC_AUTO_INDEX", "1") != "0":
        threading.Thread(
            target=watch, args=(folder(), stop), daemon=True, name="timeline-index"
        ).start()
    return stop
