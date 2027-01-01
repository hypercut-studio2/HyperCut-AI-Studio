"""Bounded lossless review cache. A miss always falls back to the original renderer."""
import hashlib
import json
import math
import os
import tempfile
import zlib

import numpy as np

from .model import duration, safe
from .draft import possible

LIMIT = 1024 * 1024
SLOTS = 256


def dependencies(p, root):
    """Include local fonts, scene-only images and nested media even without a clip ID."""
    from .parts import letters
    from perception.timeline import stamps

    clips = list(p["clips"].values())
    scenes = p.get("scenes", {})
    files = stamps(p, root, clips)
    files.update(letters(p, root, clips, scenes))

    def record(path):
        if path.is_file():
            stat = path.stat()
            files[str(path)] = [stat.st_mtime_ns, stat.st_size]

    for asset in p["assets"].values():
        record(safe(root, asset["path"]))
    for c in clips:
        if "sequence" in c:
            files.update(dependencies(c["sequence"], root))
    return files


class Review:
    def __init__(self, p, root):
        self.folder = None
        if (p.get("memory") or {}).get("workflow") != "fast" or not possible(p):
            return
        if any(c.get("cutout") or c.get("hold") or c.get("rife", "off") != "off" for c in p["clips"].values()):
            return
        try:
            from dsl.schema import VERSION

            # Keep a stable sample across long edits. Replaying sequentially must not
            # evict the end of the edit before the reader ever reaches it.
            self.rate = p["fps"]
            self.stride = max(1, math.ceil(duration(p) * self.rate / SLOTS))
            self.shape = (p["height"], p["width"], 4)
            self.size = p["width"] * p["height"] * 4
            if self.size > 16 * LIMIT:
                return
            state = json.dumps([VERSION, p, dependencies(p, root)], default=str, separators=(",", ":"))
            self.base = hashlib.sha256(state.encode())
            folder = root / "cache" / "review-v1"
            folder.mkdir(exist_ok=True)
            self.folder = folder
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def sample(self, renderer, t, fps):
        if self.folder is None:
            return renderer.sample(t, fps)
        index = round(t * self.rate)
        if index % self.stride:
            return renderer.sample(t, fps)
        h = self.base.copy()
        h.update(float(t).hex().encode())
        if renderer.p.get("samples", 1) > 1:
            h.update(float(fps).hex().encode())
        key = h.digest()
        path = self.folder / f"{(index // self.stride) % SLOTS}.bin"
        try:
            with path.open("rb") as f:
                if f.read(32) == key:
                    raw = zlib.decompressobj()
                    data = raw.decompress(f.read(LIMIT), self.size + 1)
                    if raw.eof and len(data) == self.size:
                        return np.frombuffer(data, dtype=np.uint8).reshape(self.shape)
        except (OSError, zlib.error):
            pass
        image = renderer.sample(t, fps)
        if image.shape != self.shape or image.dtype != np.uint8:
            return image
        if self.size > LIMIT:
            # Avoid compressing an entire noisy HD frame that cannot fit.
            strip = np.ascontiguousarray(image[::32])
            if len(zlib.compress(strip, 1)) * self.size > LIMIT * strip.nbytes * 1.2:
                return image
        data = zlib.compress(np.ascontiguousarray(image), 1)
        if len(data) + 32 <= LIMIT:
            try:
                with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as f:
                    temp = f.name
                    f.write(key + data)
                os.replace(temp, path)
            except OSError:
                if "temp" in locals():
                    try:
                        os.unlink(temp)
                    except OSError:
                        pass
        return image
