"""INSPECT scopes and COLOR balance."""

import base64

import cv2 as cv
import numpy as np
import pytest

from dsl.runner import run
from engine.store import load
from perception import scopes

W, H = 640, 360


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    (tmp_path / "assets").mkdir()
    return tmp_path


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def room(cast=(1.0, 1.0, 1.0)):
    """A picture with a grey wall, a white sheet, skin-coloured and blue things, under coloured light. RGB."""
    a = np.full((H, W, 3), 128, np.float32)
    a[:, : W // 2] *= np.linspace(0.25, 1.4, W // 2)[None, :, None]
    a[40:160, 380:560] = 222
    a[200:320, 360:460] = (205, 150, 122)
    a[200:320, 500:600] = (40, 80, 190)
    a[330:, :] = 6
    return np.uint8(np.clip(a * np.float32(cast), 0, 255))


def film(root, picture):
    cv.imwrite(str(root / "assets/a.png"), picture[..., ::-1])
    ok(f"PROJECT new t {W}x{H} 30fps\nIMPORT a.png AS a\nCLIP add a ON V1 AT 0 DUR 2 AS s1")


def test_numbers_and_sheet(root):
    film(root, room())
    r = ok("INSPECT scopes 1")["results"][0]
    assert r["black_point"] < 6 and 45 < r["middle"] < 55 and 80 < r["white_point"] < 92 and r["blown_percent"] == 0
    assert max(map(abs, r["cast"].values())) < 1.5 and abs(r["skin_like"]["degrees_from_the_line"]) < 6 and not r["remarks"]
    sheet = cv.imdecode(np.frombuffer(base64.b64decode(r["sheet"].split(",")[1]), np.uint8), cv.IMREAD_COLOR)
    assert sheet.shape[1] > 1300 and sheet.shape[0] > 500
    assert ok("INSPECT scopes 1 s1")["results"][0]["clip"] == "s1"
    assert "nobody" in run("INSPECT scopes 1 nobody")["error"]


def test_remarks_say_what_is_wrong():
    say = lambda a: " ".join(scopes.remarks(scopes.numbers(np.uint8(np.clip(a, 0, 255)))))  # noqa: E731
    fine = room().astype(float)
    assert "pure white" in say(fine * 2.4) and "flat" in say(fine * 0.45 + 60) and "dull" in say(fine * 0.5)
    assert "blue" in say(room((0.8, 0.95, 1.25))) and "yellow" in say(room((1.2, 1.05, 0.7))) and "green" in say(room((0.8, 1.2, 0.8)))
    assert "pure black" in say(np.maximum(0, fine - 130))


@pytest.mark.parametrize("cast", [(1.12, 1.0, 0.82), (0.86, 1.0, 1.15), (0.93, 1.08, 0.93)])
def test_pointing_at_something_grey_takes_the_cast_out(root, cast):
    film(root, room(cast))
    r = ok("COLOR balance s1 0.73,0.28 FRAME 0.5")
    assert r["affected_ids"] == ["s1"]
    ok("FRAME 0.5 a.png")
    got = cv.imread(str(root / "out/a.png")).astype(int)
    sheet = got[60:140, 400:540].reshape(-1, 3).mean(0)
    assert np.ptp(sheet) < 2.5, sheet
    c = load(root / "project.hcut")["current"]["clips"]["s1"]
    assert "temperature" in c or "tint" in c
    ok("SET s1 EXPOSURE 0.2 CONTRAST 15\nCOLOR balance s1 0.73,0.28")  # Also with other settings before it
    ok("FRAME 0.5 a.png")
    sheet = cv.imread(str(root / "out/a.png")).astype(int)[60:140, 400:540].reshape(-1, 3).mean(0)
    assert np.ptp(sheet) < 2.5, sheet


def test_what_is_not_grey_is_refused(root):
    film(root, room())
    for spot, word in (("0.86,0.72", "strong colour"), ("0.5,0.97", "pure black"), ("1.4,0.2", "0 to 1")):
        r = run(f"COLOR balance s1 {spot}")
        assert r["status"] == "error" and word in r["error"] + (r["hint"] or ""), r["error"]
    assert "not shown" in run("COLOR balance s1 0.5,0.5 FRAME 9")["error"]
