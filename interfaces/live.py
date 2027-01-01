"""Quick pictures for people who look at the page.

The frame under the playhead, the outlines of the clips in it, film strips and waveforms.
Nothing here changes a project. Agents use FRAME, SHEET and INSPECT, which are exact."""

import hashlib, json, subprocess, threading, time
from collections import OrderedDict
from pathlib import Path

import av
import cv2 as cv
import numpy as np

from engine import store
from engine.draft import possible, shrink
from engine.model import FF, animated, duration, folder, frames_in, probe, safe
from engine.render import Renderer, edges, placement, transition

IDLE = 5  # Seconds until files are let go, so that they can be moved or replaced
HIGH = 54  # Height of the pictures in a strip
BUDGET = 4.0  # Seconds that exact pictures of a strip may take. After that, near ones do
PEAKS = 24000  # Most values of a waveform


class Monitor:
    """Draws frames of the saved project and keeps its decoders open between two looks."""

    def __init__(self):
        self.lock = threading.RLock()
        self.read = None, None  # (path and time of the project file, its content)
        self.renderer, self.key = None, None
        self.stamps, self.done, self.timer = {}, OrderedDict(), None

    def project(self, root):
        path = root / "project.hcut"
        try:
            info = path.stat()
            key = str(path), info.st_mtime_ns, info.st_size
        except OSError:
            key = str(path), 0, 0
        if self.read[0] != key:
            db = store.load(path)
            self.read = key, (db["revision"], db["current"])
        return self.read[1]

    def close(self):
        with self.lock:
            if self.renderer:
                self.renderer.close()
            self.renderer, self.key, self.stamps = None, None, {}
            self.done.clear()

    def ready(self, root, width):
        """A renderer for the project as it is now, at about the wanted width."""
        rev, p = self.project(root)
        k = min(1.0, max(0.05, width / p["width"]))
        k = k if k < 0.98 and possible(p) else 1.0
        key = self.read[0], round(p["width"] * k)
        if key != self.key:
            q, old, files = shrink(p, k) if k < 1 else p, self.renderer, {}
            for path, reader in old.readers.items() if old else ():
                try:
                    same = self.stamps.get(path) == path.stat().st_mtime_ns
                except OSError:
                    same = False
                if same:
                    files[path] = reader  # Opening a long film again takes a moment
                else:
                    reader.file.close()
            for child in old.children.values() if old else ():
                child.close()
            self.renderer, self.key = Renderer(q, root, 2), key
            self.renderer.readers = files
            if [x[0] for x in list(self.done)[:1]] not in ([], [key[0]]):
                self.done.clear()
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(IDLE, self.close)
        self.timer.daemon = True
        self.timer.start()
        return self.renderer, rev, p

    def frame(self, root, n, width):
        """JPEG of frame n, and the revision that it shows."""
        with self.lock:
            r, rev, p = self.ready(root, width)
            end = max(0, frames_in(duration(p), p["fps"]) - 1)
            n = min(max(0, n), end)
            key = *self.key, n
            if key not in self.done:
                a = r.frame(n / p["fps"])
                for path in r.readers:
                    self.stamps.setdefault(path, path.stat().st_mtime_ns)
                rgb = cv.cvtColor(a, cv.COLOR_RGBA2BGR)
                if p["background"].startswith("#") and len(p["background"]) == 9:
                    rgb = cv.multiply(rgb, cv.merge([a[:, :, 3]] * 3), scale=1 / 255)
                if rgb.shape[1] > 1.3 * width:  # Drawn in full because it cannot be drawn small
                    rgb = cv.resize(rgb, (width, round(width * rgb.shape[0] / rgb.shape[1])), interpolation=cv.INTER_AREA)
                self.done[key] = cv.imencode(".jpg", rgb, [cv.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()
                while len(self.done) > 60:
                    self.done.popitem(last=False)
            return self.done[key], rev

    def outlines(self, root, n):
        """Four corners of every clip in frame n, in shares of the canvas. The last lies on top."""
        with self.lock:
            r, rev, p = self.ready(root, 480)
            w, h, time_ = r.p["width"], r.p["height"], n / p["fps"]
            rows = []
            for name, item, t in r.active(time_):
                if item["kind"] == "adjust":
                    continue
                c = animated(item, t)
                tile = r.tile(dict(c), t, time_, w, h)
                if tile is None or c.get("opacity", 1) <= 0:
                    continue
                place = {k: round(float(c.get(k, usual)), 5) for k, usual in (("x", 0.5), ("y", 0.5), ("scale", 1), ("rotation", 0))}
                if edges(c, t):  # Drawn where it is now, but named by its own place
                    transition(tile.straight().img, c, t, w, h)
                H, W = tile.img.shape[:2]
                x, y = tile.x, tile.y
                mat = placement(c, w, h)
                quad = mat[:, :2] @ np.array([[x, x + W, x + W, x], [y, y, y + H, y + H]]) + mat[:, 2:]
                corners = [[round(float(u / w), 5), round(float(v / h), 5)] for u, v in quad.T]
                rows.append(dict(clip=name, corners=corners, **place))
            return dict(revision=rev, frame=n, clips=rows)


MONITOR = Monitor()
MEDIA = threading.Lock()  # One file at a time. The laptop has other things to do


def waveform(path, length):
    """Loudest sample of every step as 0..255, read as a stream so that long files fit."""
    rate = min(50.0, PEAKS / max(1.0, length))
    step, rows, rest = max(1, round(8000 / rate)), [], np.zeros(0, np.float32)
    command = [FF, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as run:
        while block := run.stdout.read(1 << 20):
            x = np.concatenate([rest, np.abs(np.frombuffer(block, "<f4"))])
            n = len(x) // step * step
            rows.append(x[:n].reshape(-1, step).max(axis=1))
            rest = x[n:]
    if len(rest):
        rows.append(rest.max(keepdims=True))
    x = np.concatenate(rows or [np.zeros(1)])
    return dict(rate=8000 / step, values=np.clip(x * 255, 0, 255).round().astype(int).tolist())


def pictures(path, info):
    """Evenly spread pictures of a film, each at most half a step away from its moment."""
    if info["still"]:
        a = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        return [] if a is None else [cv.resize(a, (max(1, round(HIGH * a.shape[1] / a.shape[0])), HIGH), interpolation=cv.INTER_AREA)]
    count = int(min(40, max(6, info["duration"] / 2)))
    step, out, stop = info["duration"] / count, [], time.monotonic() + BUDGET
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as f:
        s = f.streams.video[0]
        s.codec_context.thread_type, s.codec_context.thread_count = "AUTO", 3
        first, wide, last = s.start_time or 0, 0, None
        for i in range(count):
            t = (i + 0.5) * step
            if last is None or t - last > 1:
                f.seek(first + int(t / s.time_base), stream=s, backward=True)
            got = None
            try:
                for frame in f.decode(s):
                    got, last = frame, ((frame.pts or 0) - first) * float(s.time_base)
                    if last >= t - step / 2 or time.monotonic() > stop:
                        break
            except av.error.EOFError:  # A film of less than half a second is over before the last look at it
                pass
            if got is None and not out:
                break
            if got is None:
                out.append(out[-1])
                continue
            wide = wide or max(2, round(HIGH * got.width / got.height / 2) * 2)
            out.append(got.reformat(wide, HIGH, "bgr24").to_ndarray())
    return out


def media(name, root=None):
    """(facts, path of the strip or None) of a file in assets/. Remembered until it changes."""
    root = root or folder()
    path = safe(root / "assets", name)
    if not path.is_file() or path.parent != root / "assets":
        raise FileNotFoundError(name)
    info = path.stat()
    key = hashlib.sha256(f"1|{name}|{info.st_mtime_ns}|{info.st_size}".encode()).hexdigest()[:32]
    saved, strip = root / "cache" / f"strip-{key}.json", root / "cache" / f"strip-{key}.jpg"
    with MEDIA:
        if not saved.is_file():
            facts = {k: v for k, v in probe(path).items() if k in ("duration", "width", "height", "fps", "still", "audio")}
            tiles = pictures(path, facts) if facts["width"] else []
            facts.update(tiles=len(tiles), peaks=waveform(path, facts["duration"]) if facts["audio"] else None)
            with store.scratch(root / "cache") as tmp:
                if tiles:
                    facts["tile"] = [tiles[0].shape[1], HIGH]
                    a = cv.imencode(".jpg", np.hstack(tiles), [cv.IMWRITE_JPEG_QUALITY, 78])[1]
                    (Path(tmp) / "strip.jpg").write_bytes(a.tobytes())
                    store.replace(Path(tmp) / "strip.jpg", strip)
                (Path(tmp) / "facts.json").write_text(json.dumps(facts), encoding="utf8")
                store.replace(Path(tmp) / "facts.json", saved)
        facts = json.loads(saved.read_text(encoding="utf8"))
    return dict(name=name, version=key[:12], **facts), strip if facts["tiles"] else None
