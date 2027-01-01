"""The small window: settings, notes back to the AI, measured advice and the page's routes."""

import json

import pytest

from engine import mini
from engine.model import folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.delenv("HC_TOKEN", raising=False)
    return folder()


@pytest.fixture
def quiet(monkeypatch):
    """No drawing process in tests: remember the calls instead."""
    calls = []
    monkeypatch.setattr(mini, "draw", lambda root: calls.append(root) or True)
    return calls


def test_on_off_and_settings(root, quiet):
    from dsl.runner import run

    r = run("MINI on 320p EVERY 2m")
    assert r["status"] == "ok", r
    assert r["results"][0]["height"] == 320 and r["results"][0]["every"] == 120
    assert quiet, "MINI on draws a first preview"
    assert run("MINI on 333p")["status"] == "error"
    assert run("MINI on EVERY 5s")["status"] == "error"
    assert run("MINI off")["results"][0]["mini"] == "off"
    assert mini.read(root)["on"] is False


def test_notes_reach_the_ai_once(root, quiet):
    from dsl.runner import run

    assert run("PROJECT new N 320x180 30fps")["status"] == "ok"
    run("MINI on EVERY step")
    mini.note(root, "  Make the   second title red  ", 2.5)
    r = run("INSPECT timeline")
    notes = [w for w in r["warnings"] if w["code"] == "person_note"]
    assert notes and "at 2.50s: Make the second title red" in notes[0]["message"]
    again = run("INSPECT timeline")
    assert not [w for w in again["warnings"] if w["code"] == "person_note"]
    with pytest.raises(ValueError):
        mini.note(root, "   ")


def test_steps_and_drawing_follow_changes(root, quiet):
    from dsl.runner import run

    run("PROJECT new S 320x180 30fps")
    run("MINI on EVERY step")
    quiet.clear()
    r = run('TEXT add "HELLO" AT 0 DUR 2 AS t1')
    assert r["status"] == "ok", r
    s = mini.read(root)
    assert "HELLO" in s["step"] and s["steps"][-1]["revision"] == r["revision"]
    assert quiet, "a change draws a new preview when EVERY is step"
    quiet.clear()
    run("INSPECT timeline")
    assert not quiet, "reading draws nothing"
    run("MINI on EVERY 10m")
    s = mini.read(root)
    s["made"] = 9e18
    mini.write(root, s)
    quiet.clear()
    run('TEXT add "LATER" AT 2 DUR 1 AS t2')
    assert not quiet, "with EVERY 10m a new change waits"


def test_advice_is_measured():
    def clip(at, dur, into=None, **more):
        c = dict(kind="clip", track="V1", at=at, dur=dur, **more)
        if into:
            c["intro"] = [into, 0.3, "ease-in-out"]
        return c

    p = dict(
        tracks=dict(V1=dict(type="video"), T1=dict(type="text")),
        clips=dict(
            a=clip(0, 2), b=clip(2, 2, "blur"), c=clip(4, 2, "blur"), d=clip(6, 0.1, "blur"),
            t1=dict(kind="text", track="T1", at=0, dur=1, color="#fff", font="Inter"),
            t2=dict(kind="text", track="T1", at=1, dur=1, color="#fff", font="Inter"),
            t3=dict(kind="text", track="T1", at=2, dur=1, color="#fff", font="Inter"),
        ),
    )
    said = " ".join(a["text"] for a in mini.advice(p))
    assert "blur is used three times in a row" in said
    assert "only 0.10s long" in said
    assert "No colour grade" in said
    assert "one font and one colour" in said
    p["clips"]["a"]["fx"] = [dict(name="anime-pop")]
    p["clips"]["t3"]["color"] = "#e23a4f"
    said = " ".join(a["text"] for a in mini.advice(p))
    assert "No colour grade" not in said and "one font" not in said
    flashes = {k: clip(i * 0.2, 0.2, "flash") for i, k in enumerate("vwxyz")}
    p["clips"].update(flashes)
    assert "More than three flashes" in " ".join(a["text"] for a in mini.advice(p))


def test_page_routes(root, quiet):
    from fastapi.testclient import TestClient
    from interfaces.api_server import app
    from dsl.runner import run

    run("PROJECT new W 320x180 30fps")
    c = TestClient(app)
    s = c.get("/mini/state").json()
    assert {"on", "height", "cuts", "advice", "busy", "notes"} <= set(s)
    assert c.post("/mini/settings", json=dict(on=True, height=240, every="step")).json()["on"] is True
    assert c.post("/mini/settings", json=dict(height=999)).status_code == 400
    assert c.post("/mini/settings", json=dict(every=5)).status_code == 400
    assert c.post("/mini/note", json=dict(text="Cut later", at=1.5)).status_code == 200
    assert mini.read(root)["notes"][-1]["at"] == 1.5
    assert c.post("/mini/note", json=dict(text=" ")).status_code == 400
    assert c.get("/mini/video/../project.hcut").status_code == 404
    assert c.get("/mini/video/mini_1_240.mp4").status_code == 404
    (mini.home(root) / "mini_7_240.mp4").write_bytes(b"\x00" * 16)
    assert c.get("/mini/video/mini_7_240.mp4").status_code == 200
    assert c.post("/mini/now", json={}).json()["started"] is True
    page = c.get("/mini.html").text
    assert "mini.js" in page and "mini.css" in page
    assert "/mini/state" not in json.dumps(app.openapi()["paths"])
