import json, pytest
from dsl.runner import run
from engine.model import folder


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


@pytest.mark.parametrize(
    "goal",
    [
        {"story": [{"id": "too long", "from": 0, "to": 2}]},
        {"text": [{"text": "cat", "seconds": 0.4}]},
        {"uses": ["ghost"]},
    ],
)
def test_bad_cut(ws, goal):
    r = run(
        "PROJECT new x 320x180 29.97fps\nSHAPE add circle AS ghost DUR 1 OPACITY 0\nTEXT add Educate SIZE 24 BOX #000000 DUR 1 AS title\nBRIEF set '"
        + json.dumps(goal)
        + "'\nCHECK"
    )
    assert r["status"] == "ok", r
    assert not r["results"][-1]["passed"]


def test_covered_text(ws):
    r = run(
        'PROJECT new x 320x180 25fps\nTEXT add Hello SIZE 18 DUR 2 AS dim OPACITY 0\nTEXT add Hello SIZE 20 DUR 1 BOX #000000 AS bright\nBRIEF set \'{"text":[{"text":"Hello","seconds":0.7}]}\'\nCHECK'
    )
    assert r["status"] == "ok", r
    assert r["results"][-1]["passed"]


def test_tighten_threshold():
    import numpy as np
    from perception.words import tighten

    assert tighten([[0, 0.5, "ok"]], np.full(100, 0.001)) == [[0, 0.5, "ok"]]


def test_active_scratch(ws):
    import os, time
    from engine.jobs import tidy
    from filelock import FileLock

    path = ws / "cache/tmp-active"
    path.mkdir()
    (path / "render").write_text("active")
    with FileLock(str(path / ".active")):
        os.utime(path, (time.time() - 50000,) * 2)
        tidy(ws)
        assert path.is_dir() and (path / "render").exists()


def test_narrow_waveform(ws, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from engine import nodes, audio

    class Data:
        def __len__(self):
            return 2000000

        def __getitem__(self, k):
            assert k.stop - k.start <= 480000
            return np.ones((k.stop - k.start, 2), dtype=np.float32)

    monkeypatch.setattr(audio, "analyze_file", lambda path, fn: fn(Data()))
    r = SimpleNamespace(root=ws, p={"assets": {"a": {"path": "assets/test.wav"}}})
    (ws / "assets" / "test.wav").touch()
    assert nodes.graphic(r, dict(ref="a", kind="waveform", span=1), 0, 2, 32).any()


def cut(name, extra=""):
    """A 640x360 still placed as footage in a new wide project."""
    import cv2, numpy as np

    noise = np.random.default_rng(1).integers(60, 255, (360, 640, 3), np.uint8)
    cv2.imwrite(str(folder() / "assets/wide.png"), noise)
    r = run(
        "PROJECT new x 1280x720 30fps\nIMPORT wide.png AS wide\n"
        f"CLIP add wide ON V1 AT 0 DUR 3 AS {name}\n" + extra
    )
    assert r["status"] == "ok", r


def last(command):
    r = run(command)
    assert r["status"] == "ok", r
    return r["results"][-1]


def test_social_keeps_stricter_goals(ws):
    cut("a", 'BRIEF set \'{"duration":15,"safe_area":0.3,"loudness":-20}\'')
    r = last("SOCIAL short")
    assert r["replaced"] == {"loudness": {"old": -20, "new": -14}}
    b = last("BRIEF show")
    assert b["duration"] == 15 and b["safe_area"] == 0.3
    assert "duration" in r["failed"]  # 3 s is not the wanted 15 s
    last("BRIEF set '{\"duration\":{\"min\":20,\"max\":300}}'")
    last("SOCIAL short")
    assert last("BRIEF show")["duration"] == {"min": 20, "max": 60}
    last("BRIEF set '{\"duration\":90}'")
    assert last("SOCIAL short")["replaced"]["duration"]["new"] == {"max": 60}


def test_bars_are_found_and_fixed(ws):
    cut("a")
    assert "fill_frame" in last("SOCIAL reel")["failed"]
    assert "fill_frame" not in last("SET a COVER on\nCHECK")["failed"]
    last("SET a COVER off\nSOCIAL square")
    r = last("CHECK fix")
    assert "fill_frame" not in r["failed"]
    assert any(c["goal"] == "fill_frame" for c in r["changes"])
    # A coloured design behind smaller footage is a choice.
    r = last("PROJECT background #c02040\nSET a SCALE 0.5\nCHECK")
    assert "fill_frame" not in r["failed"]


def test_words_that_fade_do_not_count_while_hidden(ws):
    r = last(
        "PROJECT new x 320x180 30fps\nTEXT add Hello SIZE 30 DUR 3 BOX #000000 AS t\n"
        "KEYFRAME replace t.opacity AT 0 VALUE 0 -> AT 1.2 VALUE 0 -> AT 1.3 VALUE 1"
        " -> AT 1.7 VALUE 1 -> AT 1.8 VALUE 0\n"
        'BRIEF set \'{"text":[{"text":"Hello","seconds":1}]}\'\nCHECK'
    )
    assert not r["passed"] and r["goals"][0]["measured"]["seconds"] < 0.7


@pytest.mark.parametrize(
    "goal",
    [
        {"text": [{"text": "a", "from": "x"}]},
        {"text": [{"text": 5}]},
        {"uses": [4]},
        {"loudness": {"target": -14, "within": "a"}},
        {"protect": {"snapshot": "a", "clips": 5}},
        {"fill_frame": "yes"},
    ],
)
def test_malformed_goals_are_refused(ws, goal):
    r = run("BRIEF set '" + json.dumps(goal) + "'")
    assert r["status"] == "error" and r["code"] == "invalid_brief"


def test_scratch_of_a_killed_edit_is_removed(ws):
    import os, time
    from engine import store

    dead = ws / "cache/tmpdead"
    dead.mkdir()
    (dead / "mix.f32").write_bytes(b"x" * 100)
    with store.scratch(ws / "cache") as live:
        for path in (dead, live):
            os.utime(path, (time.time() - 90000,) * 2)
        store.sweep(ws / "cache")
        assert os.path.isdir(live) and not dead.exists()
    assert not os.path.isdir(live)
