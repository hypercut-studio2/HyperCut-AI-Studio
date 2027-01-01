import json
import numpy as np, pytest
from dsl.runner import run
from engine import store
from engine.model import folder
from engine.render import Renderer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    return folder()


def place(size="640x360", **settings):
    params = json.dumps(dict(text="GLOW", color="#ff00ff", **settings))
    return run(
        [
            dict(command="PROJECT", args=["new", "x", size, "30fps"]),
            dict(command="PROJECT", args=["background", "#000000"]),
            dict(command="NODE", args=["add", "neon", "ON", "V1", "AT", "0", "DUR", "2", "AS", "n", "PARAMS", params]),
        ]
    )


def frames(root, *times):
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    try:
        return [r.frame(t)[:, :, :3].astype(int) for t in times]
    finally:
        r.close()


def middle(a):
    ys, xs = np.nonzero(a.max(axis=2) > 150)
    return (xs.min() + xs.max()) / 2, xs.max() - xs.min()


@pytest.mark.parametrize("size", ["640x360", "360x640", "400x400"])
def test_words_fit_and_glow(root, size):
    assert place(size)["status"] == "ok"
    a = frames(root, 1)[0]
    x, wide = middle(a)
    w = a.shape[1]
    assert abs(x - w / 2) < 0.06 * w and 0.3 * w < wide < 0.86 * w
    lit, core = (a.max(axis=2) > 12).sum(), (a.max(axis=2) > 200).sum()
    assert lit > 2.5 * core > 0  # Soft light reaches past the letters


def test_light_flows_and_letters_bend(root):
    place(enter="fade", exit="fade", angle=0)
    a, b = frames(root, 1.0, 1.2)
    white = lambda f: f.min(axis=2) > 120
    assert white(a).sum() > 20 and (white(a) != white(b)).sum() > 20
    place(enter="fade", exit="fade", angle=0, flow=0, wave=0)
    still = frames(root, 1.0)[0]
    assert (still.min(axis=2) > 120).sum() == 0
    place(enter="fade", exit="fade", angle=0, flow=0, wave=3)
    assert (np.abs(frames(root, 1.0)[0] - still).max(axis=2) > 100).sum() > 100


def test_light_moves_on_and_does_not_flicker(root):
    place(enter="fade", exit="fade", angle=0, wave=0)
    now = 0.8
    a, *later = [f.min(axis=2) for f in frames(root, *(now + n / 30 for n in (0, 1, 3, 9)))]
    inside = a > 40  # Coloured letters have a dark channel. White light fills it
    alike = [np.corrcoef(a[inside], b[inside])[0, 1] for b in later]
    assert alike[0] > 0.75 and alike[0] > alike[1] > alike[2] and alike[2] < 0.6, alike


def test_moves(root):
    place(enter="right", exit="left", exit_time=0.4)
    a, b, c = (middle(f)[0] for f in frames(root, 0.12, 1.0, 1.85))
    assert a > b + 30 and c < b - 30
    place()
    early, late = (middle(f)[1] for f in frames(root, 0.1, 1.0))
    assert early < 0.85 * late
    assert frames(root, 1.99)[0].max() < 60


def test_check_reads_the_words(root):
    place()
    r = run("""BRIEF set '{"text":[{"text":"glow","seconds":1.5}]}'\nCHECK""")
    assert r["results"][-1]["passed"]


def test_every_frame_stands_alone(root):
    place(bpm=100)
    one = frames(root, 0.05, 0.7, 1.9)
    two = frames(root, 1.9, 0.7, 0.05)[::-1]
    assert all(np.array_equal(a, b) for a, b in zip(one, two))


@pytest.mark.parametrize(
    "bad,word",
    [
        (dict(text=" "), "text"),
        (dict(wave=99), "wave"),
        (dict(enter="spin"), "enter"),
        (dict(sparkle=1), "sparkle"),
        (dict(color="blurple"), "blurple"),
        (dict(font="No Such Font"), "No Such Font"),
    ],
)
def test_mistakes_are_named(root, bad, word):
    r = run(
        [dict(command="NODE", args=["add", "neon", "AS", "n", "PARAMS", json.dumps({"text": "A", **bad})])]
    )
    assert r["status"] == "error" and word in r["error"], r
