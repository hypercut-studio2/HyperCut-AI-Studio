import numpy as np
import pytest
from engine import audio


@pytest.mark.parametrize("shift", [-874, 1521, 0])
def test_offset(shift):
    x = np.random.default_rng(29).normal(size=45000).astype("f")
    y = np.roll(x, shift) * 0.4 + np.random.default_rng(3).normal(0, 0.04, len(x))
    assert abs(audio.camera_offset(x, y) - shift / 8000) < 1 / 120


def test_ambiguous():
    x = np.tile(np.arange(200, dtype=float), 200)
    with pytest.raises(ValueError):
        audio.camera_offset(x, x)
    with pytest.raises(ValueError):
        audio.camera_offset(x * 0, x)


def test_sync_locates_correct_source(tmp_path):
    from engine.model import project, ff
    from engine.render import Renderer
    from dsl.edit import edit

    ff("-f", "lavfi", "-i", "anoisesrc=r=48000:d=3:seed=28", tmp_path / "a.wav")
    ff("-i", tmp_path / "a.wav", "-af", "adelay=230", tmp_path / "b.wav")
    p = project()
    p["assets"] = {
        k: dict(path=k + ".wav", width=320, duration=4, audio=True) for k in "ab"
    }
    c = p["clips"]["clip"] = dict(
        asset="a", kind="clip", track="V1", span=3, length=3, at=0, offset=0, dur=3
    )
    c["in"] = 0
    edit(p, "MULTICAM clip b AT 1 SYNC".split(), tmp_path)
    r = Renderer(p, tmp_path)
    r.readers = {tmp_path / "a.wav": "a", tmp_path / "b.wav": "b"}
    assert r._locate(c, 0.5)[:2] == ("a", 0.5)
    reader, t, _ = r._locate(c, 1.5)
    assert reader == "b" and abs(t - 1.73) < 1 / 120


def test_switch_survives_a_longer_clip(tmp_path, monkeypatch):
    from dsl.runner import run
    from engine.model import ff, folder

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    for name, d in (("a", 6), ("b", 6), ("short", 4.5)):
        ff(
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=160x90:r=25:d={d}",
            root / f"assets/{name}.mp4",
        )
    script = "PROJECT new t 160x90 25fps\nIMPORT a.mp4 AS a\nIMPORT b.mp4 AS b\nIMPORT short.mp4 AS s\nCLIP add a ON V1 AT 2 IN 1.5 OUT 4 AS cam\n"
    assert run(script + "MULTICAM cam b AT 3")["status"] == "ok"
    assert run("CLIP trim cam 1 5")["status"] == "ok"
    c = run("INSPECT timeline")["results"][0]["clips"]["cam"]
    assert abs(c["at"] + c["angles"][0][0] - c["offset"] - 3) < 1e-9
    assert run("UNDO")["status"] == "ok"
    assert run("UNDO")["status"] == "ok"
    assert run(script + "MULTICAM cam s AT 3")["status"] == "ok"
    assert "too short" in run("CLIP trim cam 1 5.5")["error"]
