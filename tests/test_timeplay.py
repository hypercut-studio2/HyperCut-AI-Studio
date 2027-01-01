"""Ready-made plays with time, on footage and on drawings."""

import numpy as np, pytest
from dsl.runner import run
from engine import store, timeplay
from engine.model import folder, source
from engine.render import Renderer
from footage import FPS, save, shot


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    r = folder()
    save(r / "assets/a.mp4", list(shot(150, 1, (1, 0), [(20, 90, 2, 0, 20)])))
    return r


HEAD = f"PROJECT new x 320x180 {FPS}fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 1 IN 0.5 OUT 4.5 AS c"


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def clip(root, k="c"):
    return store.load(root / "project.hcut")["current"]["clips"][k]


def at(c, t):
    """Which second of the file is shown t seconds after the clip begins."""
    return float(source(c, c["offset"] + t))


@pytest.mark.parametrize("name", list(timeplay.PLAYS))
def test_each_play(root, name):
    """The clip keeps its length and place. Outside the stretch nothing changes, inside something does."""
    ok(HEAD)
    before = clip(root)
    more = " HITS 0.5,1,1.5,2" if name == "velocity" else ""
    ok(f"TIME add c {name} AT 1 FOR 1.5{more}")
    c = clip(root)
    assert {k: c[k] for k in ("at", "dur", "in", "length", "span", "offset")} == {k: before[k] for k in ("at", "dur", "in", "length", "span", "offset")}
    x = [r[0] for r in c["remap"]]
    assert x == sorted(x) and x[0] >= 0 and x[-1] <= 1 and all(0 <= r[1] <= 1 for r in c["remap"])
    first, last = (0.25, 1.75) if name == "slow-hit" else (1.0, 2.5)
    for t in (0.0, first - 0.05):
        assert abs(at(c, t) - at(before, t)) < 1e-3
    if name != "freeze":  # Goes on from the frozen picture and catches up by the end
        assert all(abs(at(c, t) - at(before, t)) < 1e-3 for t in (last + 0.02, 3.5))
    assert max(abs(at(c, t) - at(before, t)) for t in np.arange(first, last, 0.02)) > 0.03
    ok("TIME off c")
    assert clip(root) == before


def test_rewind_runs_back_and_forward_again(root):
    ok(HEAD + "\nTIME add c rewind AT 1 FOR 1 BACK 0.8")
    c = clip(root)
    v = [at(c, t) for t in np.arange(1, 2.001, 0.01)]
    turn = int(np.argmin(v))
    assert 30 < turn < 65 and abs(min(v) - (at(c, 1.0) - 0.8)) < 0.01 and v == sorted(v[: turn + 1], reverse=True) + sorted(v[turn + 1 :])
    assert abs(v[-1] - (0.5 + 2.0)) < 1e-3  # As if nothing had happened


def test_a_stutter_repeats_the_same_pictures(root):
    ok(HEAD + "\nTIME add c stutter AT 1 FOR 0.8 TIMES 4")
    c = clip(root)
    for i in range(1, 4):
        assert all(abs(at(c, 1 + 0.2 * i + d) - at(c, 1 + d)) < 1e-3 for d in (0.0, 0.05, 0.15))


def test_velocity_bursts_on_every_beat(root):
    ok(HEAD + "\nTIME add c velocity HITS 0.5,1,1.5,2,2.5,3,3.5 AMOUNT 1")
    c = clip(root)
    speed = lambda t: (at(c, t + 0.04) - at(c, t)) / 0.04  # noqa: E731
    assert all(speed(b) > 2 and speed(b - 0.08) < 0.4 for b in (1, 1.5, 2, 2.5)) and all(abs(at(c, b) - (0.5 + b)) < 1e-3 for b in (1, 1.5, 2))


def test_several_on_one_clip_and_what_replaces_them(root):
    ok(HEAD + "\nTIME add c rewind AT 0.8 FOR 0.6\nTIME add c stutter AT 2 FOR 0.4")
    assert [r["name"] for r in clip(root)["plays"]] == ["rewind", "stutter"]
    ok("TIME add c rewind AT 0.9 FOR 0.6")  # The same again takes the place of the old one
    assert [(r["name"], r["at"]) for r in clip(root)["plays"]] == [("rewind", 0.9), ("stutter", 2.0)]
    ok("TIME off c rewind")
    assert [r["name"] for r in clip(root)["plays"]] == ["stutter"]
    ok("KEYFRAME set c.time AT 0 VALUE 0 -> AT 4 VALUE 1")
    c = clip(root)
    assert "plays" not in c and len(c["remap"]) == 2
    r = run("TIME add c rewind")
    assert r["status"] == "error" and "KEYFRAME clear c.time" in r["hint"]
    ok("KEYFRAME clear c.time\nTIME add c rewind AT 1\nSPEED set c 2")
    assert "plays" not in clip(root) and "remap" not in clip(root)


@pytest.mark.parametrize("line,word", [
    ("TIME add c warp", "warp"), ("TIME add c rewind AT 9", "outside"), ("TIME add c", "Name a play"), ("TIME dance c", "form"), ("TIME add c stutter WIDTH 2", "width"),
    ("TIME add c rewind TIMES 3", "TIMES"), ("TIME add c velocity", "beat"), ("TIME off c", "no play"), ("TIME add nobody rewind", "nobody"), ("TIME add c rewind BACK 99", "BACK"),
])  # fmt: skip
def test_mistakes(root, line, word):
    ok(HEAD)
    r = run(line)
    assert r["status"] == "error" and word in r["error"], r


def test_trimming_and_splitting_keep_the_play_in_its_place(root):
    ok(HEAD + "\nTIME add c rewind AT 2 FOR 0.8")
    want = [at(clip(root), t) for t in (2.1, 2.4, 2.7)]
    ok("CLIP trim c 1.7 5")
    assert np.allclose([at(clip(root), t - 0.7) for t in (2.1, 2.4, 2.7)], want)
    ok("CLIP split c AT 3.2 AS d")
    assert np.allclose([at(clip(root, "d"), t - 2.2) for t in (2.4, 2.7)], want[1:])


def test_drawn_scenes_run_back_too(root):
    """Both AI apps once had to calculate this by hand for every line of a scene."""
    ok(HEAD + """
SCENE define s '{"size":[320,180],"duration":3,"layers":[{"id":"o","type":"ellipse","x":{"keys":[[0,20],[3,300,"linear"]]},"y":90,"rx":10,"ry":10,"fill":"#ffffff"}]}'
SCENE add s ON V1 AT 6 DUR 3 AS sc
TIME add sc rewind AT 1 FOR 1""")
    p = store.load(root / "project.hcut")["current"]
    r = Renderer({**p, "background": "#000000"}, root)

    def ball(t):
        return float(np.nonzero(r.frame(6 + t)[:, :, 0].max(axis=0) > 128)[0].mean())

    path = [ball(t) for t in (0.5, 1.0, 1.2, 1.4, 1.99, 2.4)]
    still = r.identity(p["clips"]["sc"], 0.5, 6.5, 320, 180) != r.identity(p["clips"]["sc"], 1.3, 7.3, 320, 180)
    r.close()
    assert path[1] > path[2] > path[3] and path[3] < path[0] + 5 and abs(path[4] - (20 + 280 * 1.99 / 3)) < 6 and path[5] > path[4] and still


def test_words_and_photos(root):
    ok(HEAD + '\nTEXT add "HELLO" ON T1 AT 0 DUR 2 AS t STYLE typewriter CPS 4\nTIME add t reverse')
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    a = [int((r.frame(t)[:, :, :3].min(axis=2) > 200).sum()) for t in (0.1, 1.9)]
    r.close()
    assert a[0] > a[1]  # The letters go away
    for line in ("SHAPE add circle ON V1 AT 6 DUR 1 AS dot\nTIME add dot rewind",):
        assert run(line)["status"] == "error"


def test_the_list_shows_curves(root):
    rows = ok("TIME list")["results"][0]["plays"]
    assert {r["name"] for r in rows} == set(timeplay.PLAYS) and all(len(r["curve"]) == 41 and r["about"] and "AT" in r["settings"] for r in rows)


def test_sound_note(root):
    save(root / "assets/loud.mp4", list(shot(60, 2)), 0.2 * np.sin(np.arange(96000) / 9))
    ok(HEAD)
    r = ok("IMPORT loud.mp4 AS l\nCLIP add l ON V1 AT 6 AS q\nTIME add q rewind AT 0.6 FOR 0.6")
    assert any(w["code"] == "sound_bent" and "MUTE on" in w["message"] for w in r["warnings"])
