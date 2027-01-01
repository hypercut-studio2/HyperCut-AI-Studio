"""The exact ear: hits to the millisecond, and one beat through a whole piece."""

import json
import numpy as np, pytest
from dsl.runner import run
from engine.audio import metrics
from engine.model import folder
from perception import ear
from music import RATE, distance, song, store


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


@pytest.mark.parametrize("bpm,more", [(93, {}), (128.37, {}), (71.3, {}), (101.77, dict(swing=0.12)), (140, dict(noise=0.03)), (110, dict(thin=0.25)), (96, dict(kick="soft"))])
def test_a_machine_plays(bpm, more):
    """Every hit within 2.5 ms, no invented ones, and the tempo to a hundredth."""
    x, truth, beats = song(bpm, seed=int(bpm), **more)
    d = ear.study(x)
    wanted = sorted({t for t, _ in truth})
    got = [h[0] for h in d["hits"]]
    assert distance(got, wanted).max() < 2.5 and np.median(distance(got, wanted)) < 0.5
    assert sum(distance(wanted, got) > 20) <= 0.02 * len(got)
    q = d["pulse"]
    assert q["steady"] and abs(q["bpm"] - bpm) < 0.01 and q["exact_ms"] < 0.5 and q["jumps"] == []
    assert distance(q["beats"], beats).max() < 1 and distance(beats, q["bars"]).max() < 1
    assert all(0 < h[1] <= 1 and h[2] in ("low", "mid", "high") for h in d["hits"])


@pytest.mark.parametrize("bpm,more", [(90.39, dict(swing=0.05)), (115.26, dict(swing=0.08)), (81.6, dict(swing=0.04, kick="soft", seconds=24)), (99.4, dict(swing=0.1, thin=0.1)), (124, dict(swing=1 / 6)), (135.32, dict(swing=0.08))])
def test_music_that_swings(bpm, more):
    """The small notes come late, as in hip-hop and shuffle. One in ten songs got a wrong tempo from that."""
    x, _, beats = song(bpm, seed=int(bpm), **more)
    q = ear.study(x)["pulse"]
    assert abs(q["bpm"] - bpm) < 0.02 and np.percentile(distance(q["beats"], beats), 95) < 2


@pytest.mark.parametrize("bpm,wander", [(104, 0.04), (88, 0.1), (124, 0.02)])
def test_people_play(bpm, wander):
    """The tempo goes up and down, and the beat goes along."""
    x, _, beats = song(bpm, seconds=45, seed=3, wander=wander)
    q = ear.study(x)["pulse"]
    assert not q["steady"] and np.median(distance(q["beats"], beats)) < 0.5 and distance(q["beats"], beats).max() < 12


def test_music_that_somebody_has_cut():
    """After the cut the same beat goes on at another place."""
    x, _, beats = song(120, seconds=60, seed=4)
    a, b = int(24.0 * RATE), int(31.37 * RATE)  # 7.37 s are gone, which is no whole number of beats
    y = np.concatenate([x[:a], x[b:]])
    q = ear.study(y)["pulse"]
    truth = [t for t in beats if t < 23.9] + [t - 7.37 for t in beats if t > 31.47]
    assert q["steady"] and abs(q["bpm"] - 120) < 0.02 and len(q["jumps"]) == 1 and abs(q["jumps"][0] - 24) < 1.1
    assert np.percentile(distance(q["beats"], truth), 95) < 2


@pytest.mark.parametrize("kind", ["noise", "chord", "random", "silence", "short"])
def test_no_beat_where_there_is_none(kind):
    r, n = np.random.default_rng(5), 30 * RATE
    t = np.arange(n) / RATE
    if kind == "noise":
        y = r.normal(0, 0.1, n)
    elif kind == "chord":
        y = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (220, 277.2, 329.6, 440))
    elif kind == "random":  # Hits at times that nobody can tap to
        y = r.normal(0, 0.002, n)
        for at in np.sort(r.random(70)) * 29:
            i = int(at * RATE)
            y[i : i + 4800] += 0.6 * np.sin(2 * np.pi * 200 * t[:4800]) * np.exp(-t[:4800] * 40)
    else:
        y = np.zeros(n if kind == "silence" else 900)
    x = np.column_stack([y, y]).astype(np.float32)
    assert ear.study(x)["pulse"] is None


def test_files_are_studied_once_and_a_late_sound_counts(root, monkeypatch):
    x, _, beats = song(118.6, seconds=12, seed=6)
    store(root / "assets/a.wav", x)
    info = dict(path="assets/a.wav", audio_start=0.0)
    first = ear.listen(root, info)
    calls = []
    monkeypatch.setattr(ear, "study", lambda x: calls.append(1))
    assert ear.listen(root, info) == json.loads(json.dumps(first)) and not calls
    monkeypatch.undo()
    monkeypatch.setenv("HC_HOME", str(root))
    late = ear.listen(root, dict(info, audio_start=0.25))
    assert abs(late["pulse"]["beats"][0] - first["pulse"]["beats"][0] - 0.25) < 1e-6 and abs(late["hits"][3][0] - first["hits"][3][0] - 0.25) < 1e-6


def test_tempo_of_the_quick_look_does_not_drift():
    """INSPECT gives the tempo of a whole song. A small error there once grew to a second in 90."""
    for bpm in (93, 128.37, 101.77):
        x, _, _ = song(bpm, seconds=60, seed=2)
        got = metrics(x)["tempo"]["bpm"]
        assert min(abs(got - bpm * k) / k for k in (0.5, 1, 2)) < 0.06, (bpm, got)


def test_beats_command_keeps_its_list_and_places_it_exactly(root):
    x, truth, _ = song(100, seconds=10, seed=8)
    store(root / "assets/a.wav", x)
    from engine.audio import analyze_file
    from engine.store import load

    old = analyze_file(root / "assets/a.wav", metrics)["beats"]
    r = run("PROJECT new x 320x180 30fps\nIMPORT a.wav AS a\nBEATS a", root)
    assert r["status"] == "ok", r
    new = load(root / "project.hcut")["current"]["beats"]
    assert len(new) == len(old) and distance(new, old).max() < 25
    main = [t for t, name in truth if name in ("kick", "snare")]
    assert np.median(distance(new, main)) < 0.5 < np.median(distance(old, main))
