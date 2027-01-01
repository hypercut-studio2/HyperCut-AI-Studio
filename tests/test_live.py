"""What the page asks for between two edits: quick frames, outlines, strips, waveforms."""

import io
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from dsl.runner import run
from engine.model import ff, folder
from footage import clicks, save, shot


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path / "studio"))
    monkeypatch.delenv("HC_TOKEN", raising=False)
    from interfaces import live
    from interfaces.api_server import app

    a = folder() / "assets"
    save(a / "walk.mp4", shot(120, 5, (1, 0), [(40, 80, 1.2, 0, 24)]), clicks([0.5, 1.5, 2.5, 3.5], 4))
    ok("""PROJECT new Desk 640x360 30fps
IMPORT walk.mp4 AS walk
CLIP add walk ON V1 AT 0 AS shot COVER on
TEXT add "HELLO" ON T1 AT 1 DUR 2 AS title SIZE 40 POS 50%,80%""")
    with TestClient(app) as client:
        yield client
    live.MONITOR.close()


def picture(r):
    assert r.status_code == 200, r.text
    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)


def test_quick_frames_show_what_frame_shows(desk):
    for n in (0, 45, 100):
        ok(f"FRAME f:{n} exact.png")
        exact = np.asarray(Image.open(folder() / "out/exact.png").convert("RGB")).astype(int)
        quick = picture(desk.get(f"/live/frame/{n}?width=640"))
        assert quick.shape == exact.shape and np.abs(quick - exact).mean() < 3
        small = picture(desk.get(f"/live/frame/{n}?width=320"))
        assert small.shape == (180, 320, 3)
        half = np.asarray(Image.fromarray(exact.astype(np.uint8)).resize((320, 180), Image.BOX)).astype(int)
        assert np.abs(small - half).mean() < 4


def test_quick_frames_follow_every_edit(desk):
    r = desk.get("/live/frame/45?width=640")
    before, rev = picture(r), int(r.headers["x-revision"])
    ok("SET title COLOR #ff0000 POS 50%,20%")
    r = desk.get("/live/frame/45?width=640")
    after = picture(r)
    assert int(r.headers["x-revision"]) == rev + 1
    assert np.abs(after - before)[250:320].max() > 80 and np.abs(after - before)[40:110].max() > 80
    ok("UNDO")
    assert np.array_equal(picture(desk.get("/live/frame/45?width=640")), before)
    assert picture(desk.get("/live/frame/99999?width=320")).any()  # The last frame, not an error


def test_quick_frames_let_go_of_the_files(desk):
    from interfaces import live

    picture(desk.get("/live/frame/10?width=320"))
    assert live.MONITOR.renderer.readers
    live.MONITOR.close()
    os.rename(folder() / "assets/walk.mp4", folder() / "assets/moved.mp4")
    r = desk.get("/live/frame/10?width=320")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "missing_file", r.text


def test_a_replaced_file_is_read_again(desk):
    first = picture(desk.get("/live/frame/0?width=320"))
    from interfaces import live

    with live.MONITOR.lock:  # Nobody may hold the file while it is replaced
        for x in live.MONITOR.renderer.readers.values():
            x.file.close()
        save(folder() / "assets/walk.mp4", shot(120, 77, (0, 1)))
    ok("MARKER now AT 1")
    assert np.abs(picture(desk.get("/live/frame/0?width=320")) - first).mean() > 10


@pytest.mark.parametrize("ending", ["jpg", "png", "webp"])
def test_a_photo_can_be_looked_at_anywhere_in_its_clip(desk, ending):
    """Nobody can wind forward in a single JPEG, so looking at it after two seconds used to fail."""
    y, x = np.mgrid[:90, :160]
    Image.fromarray(np.dstack([x, y * 2, 255 - x]).astype(np.uint8)).save(folder() / f"assets/photo.{ending}", quality=95)
    assert run(f"PROJECT new x 160x90 30fps\nIMPORT photo.{ending} AS photo\nCLIP add photo ON V1 AT 0 DUR 12 AS a")["status"] == "ok"
    seen = []
    for t in (11, 0.5, 3, 7.2):
        r = run(f"FRAME {t} look.png")
        assert r["status"] == "ok", r
        seen.append(np.asarray(Image.open(folder() / "out/look.png").convert("RGB"), int))
    assert all(np.abs(a - seen[0]).max() == 0 for a in seen) and seen[0].std() > 30


def test_a_film_may_end_between_two_pictures(desk):
    """Most music and many phone clips do not last a whole number of pictures. The page asks for all of them."""
    import av

    for length, count in ((1.01, 31), (1.0000009, 30), (1.0333, 31), (0.9999991, 30)):
        assert run(f"PROJECT new x 160x90 30fps\nSHAPE add circle ON V1 AT 0 DUR {length} AS a")["status"] == "ok"
        r = run(f"PREVIEW clip f:0 f:{count} 160x90")
        assert r["status"] == "ok", r
        with av.open(str(folder() / r["preview_url"][1:])) as f:
            assert len(list(f.decode(video=0))) == count, length
        assert run(f"PREVIEW clip f:0 f:{count + 2} 160x90")["status"] == "error"


def test_an_empty_timeline_gives_an_empty_picture(desk):
    ok("PROJECT new Empty 320x180 30fps")
    a = picture(desk.get("/live/frame/0?width=320"))
    assert a.reshape(-1, 3).std(axis=0).max() < 1


def test_outlines_lie_around_what_is_drawn(desk):
    d = desk.get("/live/outlines/45").json()
    assert [r["clip"] for r in d["clips"]] == ["shot", "title"]
    c = np.array(d["clips"][1]["corners"])
    assert d["clips"][1]["x"] == 0.5 and d["clips"][1]["y"] == 0.8
    with_it = picture(desk.get("/live/frame/45?width=640"))
    ok("SET title OPACITY 0")
    lit = np.abs(picture(desk.get("/live/frame/45?width=640")) - with_it).max(axis=2) > 60
    ys, xs = np.nonzero(lit)
    lo, hi = c.min(axis=0) * [640, 360], c.max(axis=0) * [640, 360]
    assert lo[0] - 2 <= xs.min() and xs.max() <= hi[0] + 2 and lo[1] - 2 <= ys.min() and ys.max() <= hi[1] + 2
    assert (hi - lo)[0] < 1.6 * (xs.max() - xs.min())  # Close to it, not the whole canvas
    assert [r["clip"] for r in desk.get("/live/outlines/45").json()["clips"]] == ["shot"]
    ok("SET title OPACITY 1 ROTATION 90")
    c = np.array(desk.get("/live/outlines/45").json()["clips"][1]["corners"])
    assert np.ptp(c[:, 0]) * 640 < np.ptp(c[:, 1]) * 360


def test_media_facts_strip_and_waveform(desk):
    d = desk.get("/media/walk.mp4").json()
    assert d["duration"] == pytest.approx(4, abs=0.1) and d["tiles"] >= 6 and d["tile"][1] == 54
    strip = Image.open(io.BytesIO(desk.get("/media/walk.mp4/strip").content))
    assert strip.size == (d["tile"][0] * d["tiles"], 54)
    tiles = np.split(np.asarray(strip.convert("L")).astype(int), d["tiles"], axis=1)
    assert np.abs(tiles[0] - tiles[-1]).mean() > 5  # The camera moves, so they differ
    x, rate = np.array(d["peaks"]["values"]), d["peaks"]["rate"]
    for t in (0.5, 1.5, 2.5, 3.5):
        around = x[round((t - 0.1) * rate) : round((t + 0.1) * rate)]
        assert around.max() > 60, t
    assert x[round(0.9 * rate) : round(1.3 * rate)].max() < 12
    assert len(list((folder() / "cache").glob("strip-*.json"))) == 1
    desk.get("/media/walk.mp4")
    assert len(list((folder() / "cache").glob("strip-*.json"))) == 1


def test_media_of_other_kinds(desk):
    a = folder() / "assets"
    Image.new("RGB", (400, 200), (200, 30, 30)).save(a / "card.png")
    d = desk.get("/media/card.png").json()
    assert d["still"] and d["tiles"] == 1 and d["tile"] == [108, 54] and d["peaks"] is None
    ff("-f", "lavfi", "-i", "sine=f=300:r=48000:d=1", a / "tone.wav")
    d = desk.get("/media/tone.wav").json()
    assert d["tiles"] == 0 and min(d["peaks"]["values"][5:40]) > 20
    assert desk.get("/media/tone.wav/strip").status_code == 404
    (a / "notes.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
    assert desk.get("/media/notes.srt").status_code == 422
    assert desk.get("/media/nothing.mp4").status_code == 404


@pytest.mark.parametrize("name", ["..%2Fproject.hcut", "..%5Cproject.hcut", "%2e%2e%2fproject.hcut", "C:%5Cx.mp4"])
def test_media_stays_inside_assets(desk, name):
    assert desk.get("/media/" + name).status_code in (404, 422)
    assert b"clips" not in desk.get("/media/" + name).content


def test_playlists_are_refused(desk):
    (folder() / "assets/list.mp4").write_text("ffconcat version 1.0\nfile ../project.hcut\n")
    assert desk.get("/media/list.mp4").status_code == 422


def test_the_quick_answers_need_the_token_too(desk, monkeypatch):
    monkeypatch.setenv("HC_TOKEN", "x" * 30)
    for path in ("/live/frame/0", "/live/outlines/0", "/media/walk.mp4", "/media/walk.mp4/strip", "/library?details=true"):
        assert desk.get(path).status_code == 401, path


def test_library_details_and_next_steps(desk):
    d = desk.get("/library?details=true").json()
    assert d["assets"][0]["name"] == "walk.mp4" and d["assets"][0]["bytes"] > 1000
    assert desk.get("/library").json()["assets"] == ["walk.mp4"]
    s = desk.get("/status").json()
    assert s["undo"].startswith("PROJECT new") and s["redo"] is None
    ok("MARKER hook AT 1")
    assert desk.get("/status").json()["undo"] == "MARKER hook AT 1"
    ok("UNDO")
    assert desk.get("/status").json()["redo"] == "MARKER hook AT 1"
    ok("SET shot VOLUME 60\nMARKER end AT 3")
    ok("QUALITY fix")
    assert desk.get("/status").json()["undo"] == "QUALITY fix"
    assert json.dumps(s)
