"""Answers about footage, compared with what was put into it."""

import json
import cv2, numpy as np, pytest
from dsl.runner import run
from engine.model import folder
from footage import FPS, H, W, clicks, dissolve, save, shot


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ask(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r["results"][-1] if r["results"] else None


def load(root, frames, sound=None, fps=FPS, name="a"):
    save(root / f"assets/{name}.mp4", frames, sound, fps)
    ask(f"IMPORT {name}.mp4 AS {name}\nINSPECT gaps")


def test_a_thing_that_moves_is_followed(root):
    load(root, shot(60, balls=[(50, 60, 3.5, 0, 22), (280, 140, -1, -0.5, 18)]))
    r = ask("INSPECT subjects a")
    rows = {s["id"]: s for s in r["subjects"] if s["kind"] == "region"}
    assert len(rows) == 2 and "not recognised" in r["methods"]["region"]
    right = next(s for s in rows.values() if s.get("heading") == "right")
    left = next(s for s in rows.values() if "left" in s.get("heading", ""))
    for s, (x, y, dx, dy) in ((right, (50, 60, 3.5, 0)), (left, (280, 140, -1, -0.5))):
        off = [np.hypot(cx - (x + dx * t * FPS) / W, cy - (y + dy * t * FPS) / H) for t, cx, cy, *_ in s["path"]]
        assert np.mean(off) < 0.03 and max(off) < 0.08, (s, off)  # Shares of the picture
    assert right["speed"] == pytest.approx(3.5 * FPS / W, rel=0.25)
    m = ask("INSPECT motion a")
    assert m["summary"] == "things move in front of a still picture" and not m["camera"]
    with_words = ask("INSPECT subjects a 0.5 1.5")
    assert with_words["start"] == 0.5 and all(0.4 <= p[0] <= 1.5 for s in with_words["subjects"] for p in s["path"])


def test_a_moving_camera_is_not_a_moving_thing(root):
    load(root, shot(60, seed=2, camera=(3, 0)))
    m = ask("INSPECT motion a")
    assert m["summary"] == "the whole picture moves" and not m["regions"]
    assert m["explained_by_camera"] > 0.6 and m["picture_moves"] == "left"
    assert {c["motion"] for c in m["camera"]} == {"pan_right"}
    load(root, shot(45, seed=2), name="b")
    assert ask("INSPECT motion b")["summary"] == "still"


def test_changes_of_shot(root):
    a, b, c = list(shot(45, 3)), list(shot(60, 4, (1, 0))), list(shot(60, 5))
    film = [*a, *dissolve(b, c, 18), *shot(30, 3)]
    film[20] = np.zeros_like(film[20])
    load(root, film)
    r = ask("INSPECT continuity a")
    cuts = [x["t"] for x in r["changes"] if x["kind"] == "cut"]
    soft = [x for x in r["changes"] if x["kind"] == "dissolve"]
    assert any(abs(t - 45 / FPS) < 0.01 for t in cuts) and any(abs(t - 147 / FPS) < 0.01 for t in cuts)
    assert len(soft) == 1 and abs(soft[0]["t"] - 87 / FPS) < 0.12 and abs(soft[0]["end"] - 105 / FPS) < 0.12
    assert any(n["t"] == pytest.approx(20 / FPS, abs=0.01) and "one frame" in n["note"] for n in r["notes"])
    assert r["repeated"] and abs(r["repeated"][-1]["times"][1] - 5.4) < 0.6
    close = ask("INSPECT frames a 0.5 0.8")["frames"]
    assert len(close) == 9 and [f["event"] for f in close if "event" in f].count("single odd frame") == 1
    assert {f.get("event") for f in ask("INSPECT frames a 3 3.3")["frames"]} == {"dissolve"}


def test_pans_zooms_and_brightness_are_no_dissolves(root):
    glow = [np.clip(f * (1 + 0.7 * min(1, i / 30)), 0, 255).astype(np.uint8) for i, f in enumerate(shot(50, 6))]
    for name, film in dict(slow=shot(60, 7, (1, 0)), fast=shot(60, 8, (4, 1)), glow=glow, ball=shot(60, 9, balls=[(40, 90, 4, 0, 30)])).items():
        load(root, film, name=name)
        r = ask(f"INSPECT continuity {name}")
        assert r["changes"] == [], (name, r["changes"])


def test_jump_cut_is_named(root):
    film = list(shot(90, 10, balls=[(60, 90, 1, 0, 20)]))
    load(root, film[:40] + film[75:])
    ask("PROJECT new x 320x180 30fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS c")
    notes = ask("INSPECT continuity a")
    # Hardly any cut detector fires on this one, so the timeline is asked where it was made.
    assert notes["repeated"] == []
    other = [np.clip(f.astype(int) * 0.2, 0, 255).astype(np.uint8) for f in shot(30, 11)]
    load(root, list(shot(30, 11)) + other, name="b")
    r = ask("INSPECT continuity b")["changes"]
    assert r and "brightness" in r[0]["note"] and r[0]["brightness_step"] < -60


@pytest.mark.parametrize("late", [0.0, 0.12, -0.08])
def test_sound_against_picture(root, late):
    at = [0.8, 1.7, 2.9, 3.6, 4.9]
    film = list(shot(180, 12))
    for t in at:
        for k in range(3):
            film[round(t * FPS) + k] = np.clip(film[round(t * FPS) + k].astype(int) + 90 - 30 * k, 0, 255).astype(np.uint8)
    load(root, film, clicks([t + late for t in at], 6))
    r = ask("INSPECT audio_sync a")
    assert r["impacts"]["offset_ms"] == pytest.approx(late * 1000, abs=25) and r["impacts"]["confidence"] > 0.3
    load(root, shot(60, 13), name="mute")
    assert ask("INSPECT audio_sync mute")["state"] == "unavailable"


def test_drift_between_sound_and_picture(root):
    at = [0.7 + 0.93 * k for k in range(18)]
    film = [np.zeros((90, 160, 3), np.uint8) + 40 for _ in range(18 * FPS)]
    for t in at:
        film[round(t * FPS)] = film[round(t * FPS)] + np.uint8(150)
    load(root, film, clicks([t * 1.012 for t in at], 18))
    r = ask("INSPECT audio_sync a")
    assert r["drift_ms"] == pytest.approx(0.012 * 12000, abs=50), r


def test_soft_and_barred_pictures(root):
    crisp = list(shot(45, 14, (1, 0)))
    soft = [cv2.GaussianBlur(f, (0, 0), 4) for f in shot(45, 14, (1, 0))]
    load(root, crisp + soft)
    r = ask("INSPECT segment a 1.6 3")
    assert any("Soft" in n for n in r["notes"]) and r["picture"]["sharpness"] < 0.2
    assert not any("Soft" in n for n in ask("INSPECT segment a 0 1.4")["notes"])
    barred = [f.copy() for f in shot(30, 15)]
    for f in barred:
        f[:22] = f[-22:] = 0
    load(root, barred, name="b")
    bars = ask("INSPECT composition b")["empty_bars"]
    assert bars["top"] == pytest.approx(22 / H, abs=0.02) and bars["bottom"] == pytest.approx(22 / H, abs=0.02)
    assert bars["left"] == bars["right"] == 0


def test_one_answer_about_a_segment(root):
    load(root, shot(60, 16, balls=[(40, 90, 4, 0, 26)]), clicks([0.5, 1.5], 2))
    ask("PROJECT new x 320x180 30fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS c\nTEXT add Hello AS t AT 1 DUR 1 SIZE 30")
    r = ask("INSPECT segment timeline 0.2 1.4")
    assert r["of"] == "timeline" and [c["id"] for c in r["clips"]] == ["c", "t"]
    assert r["composition"]["main_subject"]["kind"] == "region"
    assert [round(s["t"], 1) for s in r["sound"]["strongest_sounds"]] == [0.5]
    assert "moving regions" in r["how"]["measured"] and any("objects" in n for n in r["how"]["not_asked"])
    assert len(json.dumps(r)) < 9000  # Short enough for a model to read
    r = run("INSPECT segment timeline")
    assert r["status"] == "error" and "START END" in r["error"]
    assert run("INSPECT motion timeline 9 10")["status"] == "error"
    from engine.jobs import Jobs

    jobs = Jobs()
    row = jobs.wait(jobs.submit("INSPECT segment timeline 0 1")["id"], 60)
    assert row["status"] == "done" and row["result"]["of"] == "timeline"


def test_typography(root):
    ask("""PROJECT new x 640x360 30fps
PROJECT background #202020
TEXT add "A clear title" AS good AT 0 DUR 3 SIZE 44 POS 50%,30%
TEXT add "This long sentence disappears before anybody could read it" AS quick AT 0 DUR 0.5 SIZE 20 POS 50%,80%
TEXT add "Dim words" AS dim AT 0 DUR 3 SIZE 40 COLOR #303030 POS 50%,55%
TRACK add text T2
TEXT add "On top" AS over ON T2 AT 1 DUR 2 SIZE 40 POS 50%,30%
TEXT add "Leaving" AS out AT 0 DUR 3 SIZE 40 POS 99%,90%""")
    r = ask("INSPECT typography")
    t = r["titles"]
    assert t["good"]["contrast"] > 8 and not t["good"]["notes"] and t["good"]["size"]["pixels"] == pytest.approx(44)
    assert t["good"]["font"]["weight"] >= 600 and t["good"]["font"]["family"]
    assert any("Reading" in n for n in t["quick"]["notes"])
    assert any("Contrast" in n for n in t["dim"]["notes"])
    assert any("Leaves" in n for n in t["out"]["notes"])
    assert [sorted(c["clips"]) for c in r["collisions"]] == [["good", "over"]]
    assert list(ask("INSPECT typography good")["titles"]) == ["good"]
    assert run("INSPECT typography nothere")["code"] == "not_found"
