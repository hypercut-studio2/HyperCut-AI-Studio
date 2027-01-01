"""The effects of version 0.8: waves whose speed is a number, courses, openings and endings, and repairs."""

import cv2 as cv
import numpy as np
import pytest

from dsl.runner import run
from engine import fx
from engine.store import load
from footage import save, texture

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


def frame(root, t):
    ok(f"FRAME {t:.5f} f.png")
    return cv.imread(str(root / "out/f.png"))


def photo(root, a, more=""):
    cv.imwrite(str(root / "assets/a.png"), a)
    ok(f"PROJECT new t {W}x{H} {FPS}fps\nIMPORT a.png AS a\nCLIP add a ON V1 AT 0 DUR 4 AS s1{more}")


def line_at(root, t):
    """Where a level line lies in the middle column, in pixels."""
    a = frame(root, t)[:, W // 2, 0].astype(float)
    return float((a * np.arange(H)).sum() / a.sum())


def level(root):
    a = np.zeros((H, W, 3), np.uint8)
    a[H // 2 - 3 : H // 2 + 4] = 255
    photo(root, a)


# ---------------------------------------------------------------- waves


def swings(rows, step):
    """How often a line goes up and down in a second."""
    x = np.array(rows) - np.mean(rows)
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)), 4096))
    return float(np.fft.rfftfreq(4096, step)[f.argmax()])


@pytest.mark.parametrize("speed", [0.5, 1.5, 3])
def test_the_speed_of_a_wave_is_exact(root, speed):
    level(root)
    ok(f"FX add s1 wavy SPEED {speed} AMOUNT 0.6")
    rows = [line_at(root, i / FPS) for i in range(0, 116, 2)]
    assert np.ptp(rows) > 8 and swings(rows, 2 / FPS) == pytest.approx(speed, rel=0.12)


def test_waves_have_size_strength_and_direction(root):
    level(root)
    high = {}
    for amount in (0.3, 0.9):
        ok(f"FX add s1 wavy SPEED 1 AMOUNT {amount}")
        high[amount] = np.ptp([line_at(root, i / 12) for i in range(12)])
        ok("FX remove s1 wavy")
    assert high[0.9] == pytest.approx(3 * high[0.3], rel=0.15)

    def waves(size):  # How many hills there are across the picture
        ok(f"FX add s1 wavy SPEED 1 AMOUNT 0.6 SIZE {size}")
        a = frame(root, 0.4)[:, :, 0].astype(float)
        ok("FX remove s1 wavy")
        y = (a * np.arange(H)[:, None]).sum(0) / np.maximum(1, a.sum(0))
        return swings(y, 1 / W)

    assert waves(0.5) == pytest.approx(2 * waves(1), rel=0.2)
    ok("FX add s1 wavy SPEED 1 AMOUNT 0.6 ANGLE 90")  # Waves that run up move a level line not at all, but its columns
    assert np.ptp([line_at(root, i / 12) for i in range(12)]) < 0.35 * high[0.9]


def test_the_speed_can_change_on_the_way_without_a_jump(root):
    level(root)
    ok("FX add s1 wavy SPEED 0:0.5,2:3,4:3 AMOUNT 0.6")
    row = load(root / "project.hcut")["current"]["clips"]["s1"]["fx"][0]
    assert row["speed"] == [[0.0, 0.5], [2.0, 3.0], [4.0, 3.0]]
    rows = np.array([line_at(root, i / FPS) for i in range(118)])
    assert swings(rows[62:], 1 / FPS) == pytest.approx(3, rel=0.12)
    turns = lambda x: int((np.diff(np.sign(np.diff(x))) != 0).sum())  # noqa: E731
    assert turns(rows[:24]) <= 2 < 5 <= turns(rows[88:])
    assert np.abs(np.diff(rows)).max() < 1.35 * np.abs(np.diff(rows[62:])).max()  # Nothing jumps while it gets faster
    ok("FX remove s1 wavy\nFX add s1 wavy SPEED 0.5>3 AMOUNT 0>0.6")
    rows = np.array([line_at(root, i / 10) for i in range(39)])
    assert np.ptp(rows[:5]) < 0.35 * np.ptp(rows[-12:])


# ---------------------------------------------------------------- openings and endings


def test_openings_open_and_endings_close(root):
    photo(root, texture(3, W, H, 6))
    plain = frame(root, 2.0).astype(int)
    far = lambda t: np.abs(frame(root, t).astype(int) - plain).mean()  # noqa: E731
    names = [n for n, e in fx.ALL.items() if e.group == "opening"]
    assert len(names) == 18
    for n in names:
        ok(f"FX add s1 {n}")
        first, last = far(0.04), far(3.95)
        end = n.endswith(("close", "off", "out"))
        assert (last if end else first) > 6 and (first if end else last) < 0.5, (n, first, last)
        assert far(2.45 if not end else 1.0) < 0.5, n
        ok(f"FX remove s1 {n}")


# ---------------------------------------------------------------- repairs


def noisy(n=14, sigma=9.0):
    """A film with a still wall, a thing that moves, and noise: (noisy, clean) pictures."""
    wall, q = cv.GaussianBlur(texture(5, W, H, 8), (0, 0), 1.2), np.random.default_rng(1)
    clean = []
    for i in range(n):
        a = wall.copy()
        cv.rectangle(a, (60 + 9 * i, 90), (130 + 9 * i, 170), (40, 60, 220), -1)
        clean.append(a)
    return [np.uint8(np.clip(a + q.normal(0, sigma, a.shape), 0, 255)) for a in clean], clean


def test_clean_takes_out_noise_and_keeps_what_moves_sharp(root):
    dirty, clean = noisy()
    save(root / "assets/a.mp4", dirty)
    ok(f"PROJECT new t {W}x{H} {FPS}fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS s1")
    before = frame(root, 10 / FPS).astype(float)
    ok("FX add s1 clean AMOUNT 0.7")
    after, true = frame(root, 10 / FPS).astype(float), clean[10].astype(float)
    still = np.zeros((H, W), bool)
    still[200:260, 20:460] = True
    noise = lambda a: float(np.sqrt(((a - true)[still] ** 2).mean()))  # noqa: E731
    assert noise(after) < 0.62 * noise(before), (noise(before), noise(after))
    edge = 60 + 90  # The left edge of the thing. It must not drag a shadow behind it
    red = after[100:160, edge - 24 : edge - 3, 2].mean() - true[100:160, edge - 24 : edge - 3, 2].mean()
    assert abs(red) < 5


def test_crisp_sharpens_without_halo_and_noise():
    a = np.zeros((H, W), np.float32) + 90
    a[:, W // 2 :] = 170
    for k in range(20, 220, 12):
        cv.line(a, (30, k), (190, k + 3), 115, 1, cv.LINE_AA)
    soft = cv.GaussianBlur(a, (0, 0), 1.3)
    x = np.repeat(np.uint8(np.clip(soft + np.random.default_rng(3).normal(0, 1.4, soft.shape), 0, 255))[..., None], 3, 2)
    q = lambda name, amount: fx.tried(np.dstack([x, np.full((H, W), 255, np.uint8)]), name, amount)[:, :, 0].astype(float)  # noqa: E731
    got, usual = q("crisp", 0.8), q("sharpen", 0.8) if "sharpen" in fx.ALL else None
    steep = lambda v: np.abs(np.diff(v[100:120, W // 2 - 8 : W // 2 + 8], axis=1)).max(1).mean()  # noqa: E731
    assert steep(got) > 1.25 * steep(x[:, :, 0].astype(float))
    assert got[:, W // 2 + 4 : W // 2 + 30].max() < 188 and got[:, W // 2 - 30 : W // 2 - 4].min() > 72  # No bright or dark line beside the edge
    calm = (slice(20, 250), slice(W - 120, W - 20))
    assert got[calm].std() < 1.35 * x[:, :, 0][calm].std()
    assert usual is None or usual.shape == got.shape


def test_clear_air_and_light_up():
    a = texture(9, W, H, 6).astype(np.float32)
    far = np.linspace(0.75, 0.1, H)[:, None, None]
    fog = np.uint8(a * (1 - far) + 215 * far)
    wide = lambda name, pic, amount=0.7: fx.tried(np.dstack([pic, np.full((H, W), 255, np.uint8)]), name, amount)[:, :, :3].astype(float)  # noqa: E731
    got = wide("clear-air", fog)
    assert got[:90].std() > 1.35 * fog[:90].std() and np.abs(got - a).mean() < 0.9 * np.abs(fog - a).mean()
    dark = np.uint8(a * 0.25)
    dark[:, : W // 3] = np.uint8(np.clip(a * 1.0, 0, 255))[:, : W // 3]
    got = wide("light-up", dark)
    assert got[:, W // 2 :].mean() > 1.5 * dark[:, W // 2 :].mean() and got[:, : W // 4].mean() < 1.2 * dark[:, : W // 4].mean()


def test_no_bands_and_smooth_skin():
    ramp = np.repeat(np.linspace(60, 76, W)[None], H, 0)
    steps = np.repeat(np.uint8(np.floor(ramp / 4) * 4)[..., None], 3, 2)
    see = lambda name, pic: fx.tried(np.dstack([pic, np.full((H, W), 255, np.uint8)]), name, 0.7)[:, :, :3].astype(float)  # noqa: E731
    got = see("no-bands", steps)
    lit = cv.blur(got[:, :, 0], (9, 41))[H // 2]
    assert np.abs(np.diff(lit)).max() < 0.5 * np.abs(np.diff(cv.blur(steps[:, :, 0].astype(float), (9, 41))[H // 2])).max() + 0.4
    q = np.random.default_rng(2)
    face = np.full((H, W, 3), (205, 152, 126), np.float32)
    for _ in range(160):
        cv.circle(face, (int(q.uniform(0, W)), int(q.uniform(0, H))), 2, tuple(float(v) for v in face[0, 0] * q.uniform(0.88, 0.95)), -1, cv.LINE_AA)
    face[100:104, 100:380] = 30
    got = see("smooth-skin", np.uint8(face))
    skin = (slice(150, 260), slice(20, 460))
    assert got[skin].std((0, 1)).max() < 0.8 * face[skin].std((0, 1)).max() and got[101:103, 120:360].mean() < 60  # A line such as a lash stays


@pytest.mark.parametrize("speed", [1, 4, 10])
def test_no_new_effect_flashes_faster_than_three_times_a_second(speed):
    """On a quarter of the picture or more. Quicker flashing can cause seizures."""
    from test_fxmore import flashes

    names = [n for n, e in fx.ALL.items() if e.group in ("inside", "opening", "repair")]
    names += "signal-loss lightning-storm police-lights candle-light melt wavy jelly shockwave double-vision code-rain fire-frame shooting-stars".split()
    for n in names:
        assert flashes(dict(name=n, amount=1, speed=speed)) <= 3, n


def test_groups_are_listed():
    r = run("FX list repair")["results"][0]
    assert {"crisp", "clean", "clear-air", "light-up", "smooth-skin", "no-bands"} <= set(str(r).replace("'", " ").split())
    assert len(fx.ALL) == 272 and len(fx.GROUPS) == 12
