"""STABILIZE, measured on films whose shaking is known exactly."""

import math

import cv2 as cv
import numpy as np
import pytest

from dsl.runner import run
from engine import steady as hold
from engine.store import load
from footage import save, texture
from perception import steady

W, H, FPS = 480, 270, 30


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    (tmp_path / "assets").mkdir()
    return tmp_path


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def shaken(n=60, size=7.0, pan=0.0, walker=False, cut=None, seed=3):
    """(pictures, true way of the camera [x, y, turn]). The camera trembles while it pans."""
    q = np.random.default_rng(seed)
    big = [cv.resize(texture(k, 1500, 900, 6), (1500, 900)) for k in (4, 9)]
    t = np.arange(n) / FPS
    noise = lambda k: size * sum(q.uniform(0.4, 1) * np.sin(2 * np.pi * f * t + q.uniform(0, 6.3)) for f in (2.3, 4.1, 6.7)) / k  # noqa: E731
    way = np.stack([noise(1.6) + pan * t, noise(1.9), noise(2.2) * 0.0022], 1)
    out = []
    for i, (x, y, turn) in enumerate(way):
        wall = big[1 if cut and i >= cut else 0]
        c, s = math.cos(turn), math.sin(turn)
        # Content of the wall around its middle, turned and moved by the camera
        m = np.float32([[c, -s, W / 2 - c * 750 + s * 450 + x], [s, c, H / 2 - s * 750 - c * 450 + y]])
        a = cv.warpAffine(wall, m, (W, H), flags=cv.INTER_LINEAR)
        if walker:
            cv.ellipse(a, (int(60 + 7 * i), 160), (38, 90), 0, 0, 360, (40, 40, 200), -1)
        out.append(np.uint8(np.clip(a + q.normal(0, 1.5, a.shape), 0, 255)))
    return out, way


def film(root, pictures):
    save(root / "assets/a.mp4", pictures)
    ok(f"PROJECT new t {W}x{H} {FPS}fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS s1")


def clip(root, k="s1"):
    return load(root / "project.hcut")["current"]["clips"][k]


def pictures(root, n, start=0):
    out = []
    for i in range(start, start + n):
        ok(f"FRAME {i / FPS} f.png")
        out.append(cv.imread(str(root / "out/f.png")))
    return out


def trembling(rows):
    """What is left of the shaking in finished pictures, measured from the pictures themselves."""
    steps = np.array([steady.between(cv.cvtColor(a, cv.COLOR_BGR2GRAY), cv.cvtColor(b, cv.COLOR_BGR2GRAY)) for a, b in zip(rows, rows[1:])])
    path = np.cumsum(steps[:, :3] * [W, W, 1], 0)
    return steady.shake(path, FPS, W), path


def test_the_camera_is_measured_exactly():
    pics, way = shaken(20)
    gray = [cv.cvtColor(p, cv.COLOR_BGR2GRAY) for p in pics]
    steps = np.array([steady.between(a, b) for a, b in zip(gray, gray[1:])])
    true = np.diff(way, axis=0)
    assert np.abs(steps[:, 0] * W - true[:, 0]).max() < 0.25 and np.abs(steps[:, 1] * W - true[:, 1]).max() < 0.25
    assert np.abs(steps[:, 2] - true[:, 2]).max() < 0.0012 and steps[:, 4].min() > 0.7


def test_smooth_takes_the_shaking_out_and_keeps_the_pan(root):
    pics, way = shaken(60, pan=40.0, walker=True)
    film(root, pics)
    before, moved = trembling(pics)
    r = ok("STABILIZE s1")
    note = next(w for w in r["warnings"] if w["code"] == "steadied")
    assert note["shake_before"] == pytest.approx(before, rel=0.25) and note["shake_after"] < 0.12 * note["shake_before"]
    got = pictures(root, 60)
    after, path = trembling(got)
    assert after < 0.16 * before, (before, after)
    assert path[-1, 0] > 0.6 * 40 * 59 / 30  # It still pans
    c = clip(root)
    assert 1 < max(z for _, z in c["steady"]["zooms"]) < 1.13 and not c["keys"] and "scale" not in c
    ok("STABILIZE s1 off")
    assert "steady" not in clip(root)


def test_still_is_like_a_tripod(root):
    pics, _ = shaken(45, size=6.0)
    film(root, pics)
    ok("STABILIZE s1 MODE still CROP 15%")
    got = pictures(root, 45)
    _, path = trembling(got)
    assert np.ptp(path[:, 0]) < 0.8 and np.ptp(path[:, 1]) < 0.8, np.ptp(path, 0)
    first, last = got[2].astype(int), got[-3].astype(int)
    assert np.abs(first - last)[40:-40, 40:-40].mean() < 7
    assert min(p[y, x].max() for p in got for y, x in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1))) > 10  # No black edge


def test_no_more_is_cut_off_than_allowed(root):
    pics, _ = shaken(40, size=22.0)
    film(root, pics)
    ok("STABILIZE s1 AMOUNT 1 CROP 5%")
    assert max(z for _, z in clip(root)["steady"]["zooms"]) < 1.085
    got = pictures(root, 40)
    after, _ = trembling(got)
    assert after < 0.95 * trembling(pics)[0]


def test_it_belongs_to_the_file(root):
    """The clip can be cut, moved, slowed down and reversed. Each picture is still held in its own way."""
    pics, _ = shaken(40)
    film(root, pics)
    ok("STABILIZE s1")
    whole = pictures(root, 40)
    ok("CLIP trim s1 0.2 1.0\nCLIP move s1 AT 0")
    assert np.abs(pictures(root, 1, 6)[0].astype(int) - whole[12]).mean() < 0.6
    ok("SPEED set s1 0.5")
    assert np.abs(pictures(root, 1, 12)[0].astype(int) - whole[12]).mean() < 0.6
    ok("SPEED set s1 1\nSET s1 SCALE 0.5")  # Size and place are still free
    small = pictures(root, 1, 6)[0]
    assert np.abs(small[5, 5].astype(int) - small[H - 5, W - 5]).max() == 0 and np.abs(small[H // 4 : -H // 4, W // 4 : -W // 4].astype(int) - cv.resize(whole[12], None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)[: H // 2 + 1, : W // 2]).mean() < 6


def test_a_cut_out_follows(root):
    pics, _ = shaken(24, size=8.0)
    for i, p in enumerate(pics):
        cv.circle(p, (240 + 2 * i, 130), 40, (30, 220, 240), -1, cv.LINE_AA)
    film(root, pics)
    ok("CUTOUT find s1 circle 0.5,0.4815,0.083 AS ball\nSTABILIZE s1\nFX add s1 negative IN ball AMOUNT 1")
    ok("FRAME 0.5 f.png")
    got = cv.imread(str(root / "out/f.png")).astype(int)
    ball = np.abs(got - (225, 35, 15)).max(2) < 40
    n, _, stats, middle = cv.connectedComponentsWithStats(np.uint8(ball))
    k = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    zoom = clip(root)["steady"]["zooms"][0][1]
    assert abs(math.sqrt(stats[k, cv.CC_STAT_AREA] / math.pi) - 40 * zoom) < 1.5
    left = (np.abs(got - (30, 220, 240)).max(2) < 40).sum()
    assert left < 40  # Nothing of the ball is left out


def test_shots_are_steadied_one_by_one(root):
    pics, _ = shaken(50, cut=24)
    film(root, pics)
    ok("STABILIZE s1")
    zooms = clip(root)["steady"]["zooms"]
    assert len(zooms) == 2 and zooms[1][0] == pytest.approx(24 / FPS, abs=0.002)
    got = pictures(root, 50)
    assert trembling(got[:24])[0] < 0.25 * trembling(pics[:24])[0] and trembling(got[24:])[0] < 0.25 * trembling(pics[24:])[0]


def test_matrix_and_needed_zoom_agree():
    q = np.random.default_rng(2)
    for _ in range(40):
        x, y, turn = q.uniform(-14, 14), q.uniform(-14, 14), q.uniform(-0.03, 0.03)
        z = float(hold.needed(np.array([x]), np.array([y]), np.array([turn]), W, H)[0])
        m = hold.matrix(dict(times=[0, 1], x=[x / W] * 2, y=[y / W] * 2, turn=[math.degrees(turn)] * 2, zooms=[[0, z]]), 0.5, W, H)
        # The whole canvas shows the picture, and one corner just touches its edge
        back = np.linalg.inv(m) @ np.array([[-0.5, W - 0.5, -0.5, W - 0.5], [-0.5, -0.5, H - 0.5, H - 0.5], [1, 1, 1, 1]])
        far = np.maximum(np.abs(back[0] - (W - 1) / 2) / (W / 2), np.abs(back[1] - (H - 1) / 2) / (H / 2)).max()
        assert far == pytest.approx(1, abs=0.004)


def test_mistakes_are_explained(root):
    pics, _ = shaken(8)
    film(root, pics)
    ok('TEXT add "Hi" AS title ON T1 AT 0 DUR 1')
    for text, word in {"STABILIZE s1 AMOUNT 3": "setting", "STABILIZE s1 MODE wild": "setting", "STABILIZE s1 off": "not stabilised", "STABILIZE title": "no film", "STABILIZE nobody": "nobody", "STABILIZE s1 CROP 60%": "setting"}.items():
        r = run(text)
        assert r["status"] == "error" and word in r["error"] + (r["hint"] or ""), (text, r["error"])
