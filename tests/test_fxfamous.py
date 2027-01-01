"""Tests for the 58 famous effects, 16 hue-aware colour looks, and 40 new transitions."""

import cv2 as cv
import numpy as np
import pytest

from dsl.arrange import BOTH, TRANSITIONS
from dsl.runner import run
from engine import fx, fxfamous, fxlooks_new, store, transitions_new
from engine.render import ANIMS, Renderer
from test_fx import far, picture
from test_fxmore import flashes

FAMOUS = sorted(k for k, e in fx.ALL.items() if e.draw.__module__ == "engine.fxfamous")
NEW_LOOKS = sorted(fxlooks_new.NEW_LOOKS)
NEW_TR = list(transitions_new.NAMES)


def test_counts_and_short_descriptions():
    assert len(FAMOUS) == 58
    assert len(NEW_LOOKS) == 16
    assert len(NEW_TR) == 40
    assert len(fx.GROUPS) == 12
    assert set(NEW_LOOKS) <= set(fx.LOOKS)
    assert set(NEW_TR) <= set(TRANSITIONS)
    assert set(NEW_TR) <= set(ANIMS)
    assert set(NEW_TR) <= set(BOTH)
    for name in FAMOUS + NEW_LOOKS:
        about = fx.ALL[name].about
        assert about and len(about) < 70, (name, len(about), about)
    for name in NEW_TR:
        about = transitions_new.ABOUT[name]
        assert about and len(about) < 70, (name, len(about), about)


@pytest.mark.parametrize("name", NEW_LOOKS)
def test_each_new_look_balanced_and_skin_clean(name):
    fn = fxlooks_new.NEW_LOOKS[name][1]
    blk = fn(np.zeros((1, 1, 3), np.float32))
    wht = fn(np.ones((1, 1, 3), np.float32))
    assert np.isfinite(blk).all() and np.isfinite(wht).all()
    assert float(blk.mean()) >= 0.01  # No hard-crushed pure zero blacks
    assert float(wht.mean()) <= 0.995
    skin = np.float32([[[226 / 255, 178 / 255, 146 / 255]]])
    out = fn(skin)
    assert np.isfinite(out).all()
    assert 0.2 < float(out.mean()) < 0.95
    # Verify renders cleanly through fx.apply
    a = picture()
    b = fx.apply(a, dict(fx=[dict(name=name, amount=0.8)], offset=0, dur=3.0), 1.0)
    assert b.shape == a.shape and b.dtype == np.uint8 and far(a, b) > 1.0


def test_cube_generation_creates_valid_33_point_tables(tmp_path):
    written = fxlooks_new.write_cubes(tmp_path, size=33)
    assert len(written) == 16
    sample = (tmp_path / "amber-film.cube").read_text(encoding="utf8").splitlines()
    assert 'TITLE "HyperCut amber-film"' in sample
    assert "LUT_3D_SIZE 33" in sample
    data_lines = [ln for ln in sample if ln and ln[0].isdigit()]
    assert len(data_lines) == 33**3
    # Never overwrites existing files when overwrite=False
    (tmp_path / "amber-film.cube").write_text("KEEP", encoding="utf8")
    fxlooks_new.write_cubes(tmp_path, size=33, overwrite=False)
    assert (tmp_path / "amber-film.cube").read_text(encoding="utf8") == "KEEP"


@pytest.mark.parametrize("name", FAMOUS)
@pytest.mark.parametrize("speed", [1, 4, 10])
def test_new_effects_never_flash_past_three_per_second(name, speed):
    assert flashes(dict(name=name, amount=1, speed=speed)) <= 3, (name, speed)


@pytest.mark.parametrize("name", FAMOUS)
def test_new_effect_renders_on_rgb_and_rgba_and_changes_frame(name):
    a = picture()
    out = fx.apply(a, dict(fx=[dict(name=name, amount=0.8)], offset=0, dur=3.0), fx.SHOWN.get(name, 1.03))
    assert out.shape == a.shape and out.dtype == np.uint8
    assert far(a, out) > 0.25, name
    # Test transparent clip path when moves=True
    if fx.ALL[name].moves:
        semi = a.copy()
        semi[:40, :40, 3] = 0
        out2 = fx.apply(semi, dict(fx=[dict(name=name, amount=0.8)], offset=0, dur=3.0), fx.SHOWN.get(name, 1.03))
        assert out2.shape == semi.shape and out2.dtype == np.uint8


def _pair_clips(root):
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    for fname, bgr, label in (("ta.mp4", (40, 62, 185), "A"), ("tb.mp4", (195, 130, 32), "B")):
        w = cv.VideoWriter(str(assets / fname), fourcc, 30, (160, 90))
        for i in range(60):
            img = np.full((90, 160, 3), bgr, np.uint8)
            cv.circle(img, (40 + i, 45), 14, (235, 225, 120), -1, cv.LINE_AA)
            cv.putText(img, label, (10, 80), cv.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2, cv.LINE_AA)
            w.write(img)
        w.release()


def test_all_40_new_transitions_join_cleanly_without_black_or_corners(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    _pair_clips(tmp_path)
    r = run(
        "PROJECT new T 160x90 30fps\n"
        "IMPORT ta.mp4 AS a\n"
        "IMPORT tb.mp4 AS b\n"
        "CLIP add a ON V1 AT 0 IN 0.4 OUT 1.4 AS c1\n"
        "CLIP add b ON V1 AT 1.0 IN 0.4 OUT 1.4 AS c2"
    )
    assert r["status"] == "ok", r
    for name in NEW_TR:
        r = run(f"TRANSITION between c1 c2 {name} 0.3s")
        assert r["status"] == "ok", (name, r)
        p = store.load(tmp_path / "project.hcut")["current"]
        view = Renderer(p, tmp_path)
        try:
            fa = view.frame(0.78)[:, :, :3].copy()
            fb = view.frame(1.22)[:, :, :3].copy()
            mids = [view.frame(0.85 + k / 30.0)[:, :, :3].copy() for k in range(10)]
        finally:
            view.close()
        assert min(float(m.mean()) for m in mids) >= 18.0, (name, "dark frame")
        for m in mids:
            for y0, y1, x0, x1 in ((0, 5, 0, 5), (0, 5, -5, None), (-5, None, 0, 5), (-5, None, -5, None)):
                assert float(m[y0:y1, x0:x1].mean()) >= 8.0, (name, "exposed corner")
        assert float(np.abs(mids[0].astype(int) - fa.astype(int)).mean()) < 16.0, (name, "start mismatch")
        assert float(np.abs(mids[-1].astype(int) - fb.astype(int)).mean()) < 16.0, (name, "end mismatch")
        assert max(
            float(np.abs(mids[5].astype(int) - fa.astype(int)).mean()),
            float(np.abs(mids[5].astype(int) - fb.astype(int)).mean()),
        ) > 2.0, (name, "static middle")
        assert run("UNDO")["status"] == "ok"
