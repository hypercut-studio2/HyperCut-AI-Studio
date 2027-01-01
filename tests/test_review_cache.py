import numpy as np
import pytest

from engine import export
from engine.model import project
from tests.test_watch import ok, root  # noqa: F401


def test_lossless_reuse_and_invalidation(root, monkeypatch):
    from perception.visibility import Look

    p = project(size="160x90")
    p["memory"] = {"workflow": "fast"}
    original = export.Renderer.sample
    calls = []

    def count(self, t, fps):
        calls.append(t)
        return original(self, t, fps)

    monkeypatch.setattr(export.Renderer, "sample", count)

    def draw(review=True):
        return next(export.pictures(p, root, 0, 30, 1, 1, review=review))

    a = draw()
    assert np.array_equal(a, draw())
    with Look(p, root) as look:
        assert np.array_equal(look.frame(0), a[:, :, :3])
    assert len(calls) == 1
    assert np.array_equal(a, draw(False)) and len(calls) == 2
    file = next((root / "cache/review-v1").glob("*.bin"))
    file.write_bytes(file.read_bytes()[:35])
    assert np.array_equal(a, draw()) and len(calls) == 3
    p["background"] = "#ff0000"
    assert not np.array_equal(a, draw())
    p["assets"]["source"] = dict(path="assets/source.png")
    media = root / "assets/source.png"
    media.write_bytes(b"one")
    draw()
    draw()
    media.write_bytes(b"changed")
    draw()
    assert len(calls) == 6
    p["memory"].clear()
    draw()
    draw()
    assert len(calls) == 8


def test_worker_estimates(monkeypatch):
    p = {"clips": {}}
    monkeypatch.delenv("HC_RENDER_THREADS", raising=False)
    monkeypatch.setattr(export.os, "cpu_count", lambda: 12)
    for free, expected in ((None, 3), (8192, 3), (1664, 2), (256, 1)):
        monkeypatch.setattr(export, "available_memory", lambda: free and free * 1024**2)
        assert export.workers(p, 1920, 1080) == expected
    monkeypatch.setenv("HC_RENDER_THREADS", "4")
    assert export.workers(p, 1920, 1080) == 4


def test_opt_in_and_no_fake_approval(root, monkeypatch):
    from dsl import quick, versions
    from tests.test_preview import current

    monkeypatch.setattr(versions, "measured", lambda *a, **kw: pytest.fail("unsolicited analysis"))
    ok("PROJECT new Demo 320x180 30fps")
    ok("SHAPE add circle AS dot")
    ok("INSPECT workflow")
    ok("QUALITY")
    assert not (root / "cache/ab.json").exists()
    assert not list((root / "out").glob("*.mp4"))
    ok("MEMORY set workflow fast")
    ok("PREVIEW film 0 .5")
    assert not quick.known(root).get("good")
    assert quick.doubt(current(root), root) is None
    ok("MEMORY set workflow guided")
    assert quick.doubt(current(root), root)["code"] == "preview_not_approved"


def test_read_then_preview_shares_frames(root, monkeypatch):
    from engine import quick
    from tests.test_preview import current

    ok("PROJECT new Demo 1280x720 12fps")
    ok("MEMORY set workflow fast")
    ok(ok("INSPECT techniques ink")["results"][0]["script"])
    original = export.Renderer.sample
    calls = []

    def count(self, t, fps):
        calls.append((self.p["width"], t))
        return original(self, t, fps)

    monkeypatch.setattr(export.Renderer, "sample", count)
    ok("READ timeline 0 1")
    assert (640, 0) in calls
    calls.clear()
    ok("PREVIEW film 0 1")
    assert not calls
    p = current(root)
    q, _, fps, _ = quick.small(p)
    before = list(export.pictures(q, root, 0, fps, 12, 2, review=True))
    assert not calls
    after = list(export.pictures(q, root, 0, fps, 12, 2))
    assert len(calls) == 12
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert any(not np.array_equal(a, before[0]) for a in before)


def test_scene_image_invalidates_all_review_keys(root):
    from engine import parts
    from engine.review import Review
    from perception.timeline import chunk_key
    from tests.test_preview import current
    from PIL import Image

    path = root / "assets/plate.png"
    Image.new("RGB", (48, 48), "red").save(path)
    ok("PROJECT new Demo 320x180 30fps")
    ok("MEMORY set workflow fast")
    ok("""SCENE define art '{"layers":[{"type":"image","asset":"plate.png","w":48,"h":48}]}'
SCENE add art ON V1 AT 0 DUR 2s AS shot""")
    p = current(root)

    def keys():
        return (Review(p, root).base.digest(), chunk_key(p, root, 0, 2), parts.key(p, root, 0, 60, 30, {}))

    first = keys()
    Image.new("RGB", (51, 48), "green").save(path)
    assert all(a != b for a, b in zip(first, keys()))


