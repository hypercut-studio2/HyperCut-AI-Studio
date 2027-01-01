"""Background exports. A job renders a private copy, so editing continues meanwhile."""

import json, re
from filelock import FileLock, Timeout
import threading, time, uuid
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from queue import Queue
from . import store
from .export import Cancelled
from .model import duration, folder

KEEP = 100
WAITING = 20
MEASURES = [
    ["inspect", x]
    for x in "video events search safezones segment motion subjects continuity composition audio_sync frames visibility typography".split()
]


def record(root, key):
    if not re.fullmatch("[0-9a-f]{12}", key):
        raise KeyError(key)
    return root / "jobs" / (key + ".json")


def save(row):
    path = record(row["_root"], row["id"])
    tmp = path.with_suffix(".part")
    hidden = {"_root", "_lease", "_stop"}
    if row["status"] == "done":
        hidden |= {"_project", "_args"}  # Only an unfinished job can be retried
        path.with_suffix(".cancel").unlink(missing_ok=True)
    store.write(tmp, {k: v for k, v in row.items() if k not in hidden})
    store.replace(tmp, path)


def read(root, key):
    path = record(root, key)
    if not path.is_file():
        raise KeyError(key)
    data = json.loads(path.read_text(encoding="utf8"))
    if data["status"] in ("queued", "running"):
        try:
            with FileLock(str(path) + ".lock", timeout=0):
                data = json.loads(path.read_text(encoding="utf8"))
                if data["status"] in ("queued", "running"):
                    data.update(
                        status="interrupted",
                        url=None,
                        eta_seconds=None,
                        error="Worker stopped. Use JOB retry " + key,
                    )
        except Timeout:
            pass
    return data


def tidy(root):
    """Drop the oldest finished records, and scratch folders left by a crash."""
    paths = sorted((root / "jobs").glob("*.json"), key=lambda p: p.stat().st_mtime)
    for path in paths[:-KEEP]:
        if read(root, path.stem)["status"] not in ("queued", "running"):
            for suffix in (".json", ".cancel", ".json.lock"):
                try:
                    path.with_suffix(suffix).unlink(missing_ok=True)
                except OSError:
                    pass
    store.sweep(root / "cache")


class Jobs:
    def __init__(self):
        self.rows, self.lock = OrderedDict(), threading.Lock()
        self.queue, self.thread = Queue(), None

    def submit(self, command, root=None, snapshot=None):
        """Queue one EXPORT, PREVIEW or measuring INSPECT against the project as it is now."""
        from dsl.parser import tokens
        from dsl.runner import output
        from dsl.schema import EditError

        root = root or folder()
        a = tokens(command) if isinstance(command, str) else list(map(str, command))
        measure = a[:1] and (
            a[0].lower() in ("find", "watch", "read") or [x.lower() for x in a[:2]] in (["ab", "find"], ["ab", "make"]) or [x.lower() for x in a[:2]] in [*MEASURES, ["cutout", "find"]]
        )
        if not a or not (measure or a[0].lower() in ("export", "preview")):
            raise EditError(
                "Jobs accept one EXPORT, PREVIEW, AB make, READ, WATCH, FIND, CUTOUT find or INSPECT video command",
                "syntax",
            )
        db = snapshot or store.load(root / "project.hcut")
        p = deepcopy(db["current"])
        if not measure and not duration(p):
            raise EditError("The timeline is empty", "empty_timeline")
        if not measure:
            output(
                p, list(a), root, root, {}, dry=True
            )  # Check options before queueing
        with self.lock:
            busy = sum(r["status"] in ("queued", "running") for r in self.rows.values())
            if busy >= WAITING:
                raise EditError("Too many waiting jobs", "busy")
            key = uuid.uuid4().hex[:12]
            row = dict(
                id=key,
                status="queued",
                command=" ".join(a),
                revision=db["revision"],
                frames_done=0,
                frames_total=None,
                progress=0.0,
                fps=None,
                eta_seconds=None,
                created=time.time(),
                url=None,
                error=None,
            )
            path = record(root, key)
            path.parent.mkdir(exist_ok=True)
            lease = FileLock(str(path) + ".lock", thread_local=False)
            lease.acquire(timeout=0)
            self.rows[key] = dict(
                row,
                _stop=threading.Event(),
                _root=root,
                _lease=lease,
                _args=list(a),
                _project=p,
            )
            try:
                save(self.rows[key])
            except Exception:
                lease.release()
                del self.rows[key]
                raise
            while len(self.rows) > KEEP:
                old = next(
                    (
                        k
                        for k, r in self.rows.items()
                        if r["status"] not in ("queued", "running")
                    ),
                    None,
                )
                if old is None:
                    break
                del self.rows[old]
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(
                    target=self._work, daemon=True, name="render-jobs"
                )
                self.thread.start()
        tidy(root)
        self.queue.put((key, p, a, root))
        return self.status(key, root)

    def _work(self):
        while True:
            key, p, a, root = self.queue.get()
            row = self.rows.get(key)
            if row:
                try:
                    save(row)
                    self._render(row, deepcopy(p), list(a), root)
                    save(row)
                except Exception as exc:
                    row.update(status="error", error=str(exc), url=None)
                finally:
                    row["_lease"].release()
            self.queue.task_done()

    def _render(self, row, p, a, root):
        from dsl.runner import inspect, output

        def cancelled():
            return (
                row["_stop"].is_set()
                or record(root, row["id"]).with_suffix(".cancel").exists()
            )

        if cancelled():
            row["status"] = "cancelled"
            return
        row["status"] = "running"
        save(row)
        began = time.perf_counter()

        def progress(done, total, fresh=None, parts=None):
            spent = time.perf_counter() - began
            rate = (done if fresh is None else fresh) / max(1e-6, spent)  # Parts that were ready took no time
            if parts:
                row["parts"] = parts
            row.update(
                frames_done=done,
                frames_total=total,
                progress=round(done / total, 4),
                fps=round(rate, 2),
                eta_seconds=round((total - done) / rate, 1),
            )

        try:
            with store.scratch(root / "cache") as tmp:
                files = {}
                if a[0].lower() == "cutout":
                    from dsl.cutouts import job

                    row["result"] = job(p, a, root, progress, cancelled)
                    row.update(status="done", progress=1.0, eta_seconds=0)
                    return
                if a[0].lower() in ("watch", "read"):
                    from dsl import reading, watching

                    row["result"] = (reading if a[0].lower() == "read" else watching).command(p, a, root, tmp, files, stop=cancelled, progress=lambda v: progress(max(1, round(100 * v)), 100))
                    for dest, path in files.items():
                        store.replace(path, dest)
                    pictures = row["result"]["pictures"]
                    row.update(status="done", progress=1.0, eta_seconds=0, fps=None, url=pictures[0]["url"] if pictures else None)
                    return
                if a[0].lower() == "ab":
                    from dsl import versions

                    row["result"], _ = versions.command(p, a[1:], root, Path(tmp), files, None, progress=progress, cancelled=cancelled)
                    for dest, path in files.items():
                        store.replace(path, dest)
                    row.update(status="done", progress=1.0, eta_seconds=0, fps=None, url=row["result"].get("url"))
                    return
                if a[0].lower() in ("inspect", "find"):
                    row["result"] = inspect(p, a, root, Path(tmp), dict(snapshots={}))
                    row.update(status="done", progress=1.0, eta_seconds=0)
                    return
                r = output(p, a, root, Path(tmp), files, progress, cancelled)
                if cancelled():
                    raise Cancelled()
                for dest, path in files.items():
                    store.replace(path, dest)
            row.update(status="done", progress=1.0, eta_seconds=0, url=r["url"])
            row.update({k: r[k] for k in ("encoder", "warnings", "parts", "file", "simpler", "message", "took_seconds") if k in r})
            row["render_seconds"] = round(time.perf_counter() - began, 2)
        except Cancelled:
            row.update(status="cancelled", eta_seconds=None)
        except Exception as exc:
            row.update(
                status="error", error=f"{type(exc).__name__}: {exc}", eta_seconds=None
            )

    def status(self, key, root=None):
        root = root or folder()
        row = self.rows.get(key)
        if row is None or row["_root"] != root:
            row = read(root, key)
        return {k: v for k, v in row.items() if not k.startswith("_")}

    def list(self, root=None):
        root = root or folder()
        paths = sorted(
            (root / "jobs").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        rows = []
        for path in paths[:KEEP]:
            row = self.status(path.stem, root)
            row.pop("result", None)
            rows.append(row)
        return rows

    def cancel(self, key, root=None):
        root = root or folder()
        if self.status(key, root)["status"] in ("queued", "running"):
            record(root, key).with_suffix(".cancel").touch()
        return self.status(key, root)

    def command(self, args, root):
        if len(args) == 1 and args[0].lower() == "list":
            return self.list(root)
        if len(args) == 2:
            op, key = args
            if op.lower() == "status":
                return self.status(key, root)
            if op.lower() == "cancel":
                return self.cancel(key, root)
            if op.lower() == "retry":
                data = read(root, key)
                if data["status"] not in ("interrupted", "error", "cancelled"):
                    raise ValueError("Retry only interrupted, failed or cancelled jobs")
                job = self.submit(
                    data["_args"],
                    root,
                    dict(current=data["_project"], revision=data["revision"]),
                )
                if getattr(self, "foreground", False):
                    self.queue.join()
                    return self.status(job["id"], root)
                return job
        raise ValueError("Use JOB list or JOB status|cancel|retry ID")

    def wait(self, key, timeout=None):
        end = time.monotonic() + timeout if timeout else None
        while self.status(key)["status"] in ("queued", "running"):
            if end and time.monotonic() > end:
                break
            time.sleep(0.1)
        return self.status(key)


JOBS = Jobs()
