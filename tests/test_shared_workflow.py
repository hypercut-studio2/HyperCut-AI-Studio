from contextlib import closing

import numpy as np
import pytest

from dsl.runner import run
from tests.test_preview import current
from engine import export
from tests.test_preview import edit  # noqa: F401
from tests.test_watch import ok, root  # noqa: F401


@pytest.mark.parametrize("size", ["320x180", "180x320"])
def test_modes_and_techniques(root, size):
    ok(f"PROJECT new Demo {size} 30fps")
    assert ok("INSPECT workflow")["results"][0]["mode"] == "guided"
    assert run("MEMORY set workflow unknown")["status"] == "error"
    ok("MEMORY set workflow fast")
    w = ok("INSPECT workflow")["results"][0]
    assert w["mode"] == "fast" and not w["automatic_previews"]
    assert len(w["techniques"]) >= 4
    for name in w["techniques"]:
        script = ok("INSPECT techniques " + name)["results"][0]["script"]
        ok(script)
        ok("FRAME 0.33 " + name + ".png")
        with closing(export.Renderer(current(root), root)) as renderer:
            frames = [renderer.frame(t) for t in (0, .15, .32, .6, 1.1, 1.95)]
        for a in frames:
            assert a[:, :, :3].max() > 160
            assert a[:, [0, -1], :3].max() < 64
            assert a[[0, -1], :, :3].max() < 64
        assert not np.array_equal(frames[0], frames[-1])
        ok("UNDO")
    assert not list((root / "out").glob("*.mp4"))


def test_pressure(monkeypatch):
    monkeypatch.delenv("HC_RENDER_THREADS", raising=False)
    monkeypatch.setattr(export, "available_memory", lambda: 240 * 1024**2)
    assert export.workers({"clips": {}}, 1080, 1920) == 1


def test_limited_analysis(edit, monkeypatch):
    from engine import quick
    ok("MEMORY set workflow fast")
    calls = []
    original = quick.make

    def spy(p, root, path, *a, **kw):
        calls.append((kw.get("start"), kw.get("end")))
        return original(p, root, path, *a, **kw)

    monkeypatch.setattr(quick, "make", spy)
    result = run("AB make 2 4 ABOUT camera")
    assert result["status"] == "ok", result.get("error")
    r = result["results"][0]
    assert calls == [(2, 4)]
    assert abs(r["hit"] - 2.9) < .15
    ok("AB choose A")
    ok("PREVIEW film 1 2")
    assert (edit / "out/preview-1.mp4").is_file()
