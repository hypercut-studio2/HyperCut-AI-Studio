"""The effects of dark ink edits: they are quiet where they should be, and end where they say."""

import numpy as np
import pytest

from engine import fx
from test_fx import far, picture
from test_fxmore import flashes

IN, OUT = ("whip-in", "red-burn"), ("whip-out", "burn-out", "dive-out", "slash-out")


def draw(name, t, a=None, **k):
    return fx.apply(picture() if a is None else a, dict(fx=[dict(name=name, amount=0.8, **k)], offset=0, dur=4), t)


@pytest.mark.parametrize("name", IN + OUT)
def test_only_at_its_end_of_the_clip(name):
    a, first, final = picture(), draw(name, 0.03), draw(name, 3.96)
    assert np.array_equal(draw(name, 2), a)
    busy, calm = (first, final) if name in IN else (final, first)
    assert far(busy, a) > 8 and np.array_equal(calm, a)


@pytest.mark.parametrize("name", ["red-burn", "burn-out", "dive-out"])
def test_one_colour_and_it_can_be_chosen(name):
    t = 0.2 if name in IN else 3.93
    red, blue = draw(name, t).astype(int), draw(name, t, color="#0a30ff").astype(int)
    assert red[:, :, 0].mean() > 3 * red[:, :, 2].mean() and blue[:, :, 2].mean() > 3 * blue[:, :, 0].mean()


def test_the_cut_leaves_black_between_the_halves():
    assert draw("slash-out", 3.85)[90, 160, :3].max() < 40 < draw("slash-out", 2)[90, 160, :3].max()


def test_ink_rises():
    a = np.full((180, 320, 4), 200, np.uint8)
    a[:, :, 3] = 255
    red = [(draw("ink-flood", t, a)[:, :, 1] < 100).mean() for t in (0.2, 1, 2, 3.5)]
    assert red == sorted(red) and red[0] < 0.1 and red[-1] > 0.7


def test_the_glint_finds_a_small_red_spot_beside_a_large_red_wall():
    a = np.full((180, 320, 4), 40, np.uint8)
    a[:, :90, 0], a[:, :, 3] = 150, 255
    a[58:64, 226:234, :3] = (255, 20, 20)
    got = draw("eye-flare", 1, a).astype(int) - a
    assert got[30, 230, 0] > 60 > 10 > got[30, 130, 0] and got[150, 230, 0] < 40


@pytest.mark.parametrize("name", [e.name for e in fx.ALL.values() if e.draw.__module__ == "engine.fxink"])
@pytest.mark.parametrize("speed", [1, 4, 10])
def test_no_quick_flashing(name, speed):
    assert flashes(dict(name=name, amount=1, speed=speed)) <= 3
