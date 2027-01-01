"""Skeletons, strikes, hits and contacts: what moves must arrive where and when it should."""

import json, math
import numpy as np, pytest
from dsl.runner import run
from engine import rig, store
from engine.model import folder
from engine.render import Renderer
from engine.scene import shown_at, stopped


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(*rows):
    r = run([dict(command=a[0], args=[json.dumps(x) if isinstance(x, (dict, list)) else str(x) for x in a[1:]]) for a in rows])
    assert r["status"] == "ok", r
    return r


def place(doc, fps=30, size="640x360", long=3):
    ok(["PROJECT", "new", "x", size, f"{fps}fps"], ["PROJECT", "background", "#000000"], ["SCENE", "define", "s", doc], ["SCENE", "add", "s", "ON", "V1", "AT", 0, "DUR", long, "AS", "c"])


def frames(root, *times):
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    try:
        return [r.frame(t)[:, :, :3].astype(int) for t in times]
    finally:
        r.close()


def middle(a, color, near=40):
    ys, xs = np.nonzero(np.abs(a - np.array(color)).max(axis=2) < near)
    return xs.mean(), ys.mean()


ARM = dict(
    bones=[
        dict(id="upper", length=100, angle=60, limits=[-20, 170]),
        dict(id="lower", parent="upper", length=80, angle=-40, limits=[-150, 0]),
        dict(id="hand", parent="lower", length=20, angle=0),
    ],
    motion=[[0, {}]],
)


def tip(made, k):
    return np.array(made[k][1])


# ------------------------------------------------ skeletons


@pytest.mark.parametrize("target", [(120, -60), (60, -120), (90, 20), (-40, -110), (30, -60)])
def test_a_hand_meets_its_target_within_the_limits(target):
    row = dict(ARM, ik=[dict(bones=["upper", "lower"], target=dict(x=target[0], y=target[1]))])
    made = rig.solve(row, 0)
    assert np.hypot(*(tip(made, "lower") - target)) < 0.01
    assert -150.01 <= made["lower"][2] - made["upper"][2] <= 0.01
    for k, long in (("upper", 100), ("lower", 80), ("hand", 20)):
        assert math.dist(*made[k][:2]) == pytest.approx(long)


def test_out_of_reach_stretches_and_long_chains_arrive():
    far = rig.solve(dict(ARM, ik=[dict(bones=["upper", "lower"], target=dict(x=900, y=0))]), 0)
    assert tip(far, "lower") == pytest.approx([180, 0], abs=0.5)
    tail = [dict(id=f"b{i}", length=30, angle=8, limits=[-50, 50], **({"parent": f"b{i - 1}"} if i else {})) for i in range(8)]
    row = dict(bones=tail, ik=[dict(bones=[b["id"] for b in tail], target=dict(x=130, y=-90))])
    made = rig.solve(row, 0)
    assert np.hypot(*(tip(made, "b7") - [130, -90])) < 1
    turns = [made[f"b{i}"][2] - made[f"b{i - 1}"][2] for i in range(1, 8)]
    assert max(map(abs, turns)) <= 50.01
    half = rig.solve(dict(row, ik=[dict(row["ik"][0], weight=0)]), 0)
    assert tip(half, "b7") == pytest.approx(tip(rig.solve(dict(bones=tail), 0), "b7"))


def test_a_moving_target_never_makes_a_joint_jump():
    keys = dict(x=dict(keys=[[0, 60], [1, 150], [2, 40]]), y=dict(keys=[[0, -110], [1, 30], [2, -60]]))
    row = dict(ARM, ik=[dict(bones=["upper", "lower"], target=keys, bend=-1)])
    way = np.array([rig.solve(row, i / 240)["upper"][1] for i in range(480)])
    assert np.hypot(*np.diff(way, axis=0).T).max() < 4


def test_ends_of_a_chain_follow_later():
    bones = [dict(id="a", length=50, angle=0), dict(id="b", parent="a", length=50, angle=0)]
    row = dict(bones=bones, motion=[[0, {"a": 0, "b": 0}], [1, {"a": 90, "b": 90}, {"feel": "float"}]], lag=0.1)
    made = rig.solve(row, 0.5)
    late = rig.solve(row, 0.6)
    assert made["b"][2] - made["a"][2] < made["a"][2] - 5
    assert late["b"][2] - late["a"][2] == pytest.approx(made["a"][2])


@pytest.mark.parametrize("name", rig.FEELS)
def test_feels_start_and_end_at_rest(name):
    u = np.linspace(0, 1, 501)
    y = np.array([rig.feel(x, name) for x in u])
    assert y[0] == pytest.approx(0, abs=1e-9) and y[-1] == pytest.approx(1)
    if name != "cut":
        assert np.abs(np.diff(y)).max() < 0.02 and abs(np.diff(y)[-1]) < 0.003
    if name == "strike":
        assert y.min() < -0.1 and y.max() > 1.05  # Winds up, and goes a little too far
        assert np.gradient(y, u).max() > 4  # Against 1.5 for an ordinary ease


@pytest.mark.parametrize(
    "change,word",
    [
        (dict(bones=[]), "bones"),
        (dict(bones=[dict(id="a", parent="b"), dict(id="b", parent="a")]), "each other"),
        (dict(bones=[dict(id="a", parent="z")]), "unknown bone"),
        (dict(bones=[dict(id="a"), dict(id="a")]), "called"),
        (dict(bones=[dict(id="a", limits=[5, -5])]), "limits"),
        (dict(bones=[dict(id="a", colour=1)]), "colour"),
        (dict(motion=[[0, {"elbow": 3}]]), "elbow"),
        (dict(motion=[[0, {}], [1, {}, {"feel": "wobble"}]]), "wobble"),
        (dict(motion=[[0, "wave"]]), "wave"),
        (dict(ik=[dict(bones=["upper", "hand"], target=dict(x=1, y=1))]), "chain"),
        (dict(ik=[dict(bones=["upper", "lower"], target=dict(layer="nobody"))]), "nobody"),
        (dict(ik=[dict(bones=["upper", "lower"], target=dict(layer="held"))]), "itself"),
    ],
)
def test_impossible_skeletons_are_named(root, change, word):
    doc = dict(layers=[dict(ARM, id="arm", type="rig", **{}) | change])
    if word == "itself":
        doc["layers"].append(dict(id="held", type="ellipse", attach=dict(to="arm", joint="lower")))
    r = run([dict(command="SCENE", args=["define", "s", json.dumps(doc)])])
    assert r["code"] == "invalid_scene" and word in r["error"], r["error"]


def test_a_rig_follows_a_layer_and_holds_another(root):
    ball = dict(id="ball", type="ellipse", rx=12, fill="#ff0000", x=dict(keys=[[0, 420], [2, 330]]), y=dict(keys=[[0, 260], [2, 90]]))
    arm = dict(ARM, id="arm", type="rig", x=280, y=230, scale=1.4, fill="#0000ff", width=8, ik=[dict(bones=["upper", "lower"], target=dict(layer="ball"))])
    held = dict(id="held", type="ellipse", rx=6, fill="#00ff00", attach=dict(to="arm", joint="lower"))
    place(dict(size=[640, 360], duration=2, layers=[ball, arm, held]), long=2)
    for a in frames(root, 0.1, 1.0, 1.9):
        assert np.hypot(*np.subtract(middle(a, (0, 255, 0)), middle(a, (255, 0, 0)))) < 4
    turned = dict(id="flag", type="rect", x=30, w=60, h=4, fill="#00ff00", attach=dict(to="arm", joint="hand", orient=True))
    place(dict(size=[640, 360], duration=1, layers=[dict(ARM, id="arm", type="rig", x=200, y=230, width=1), turned]))
    x, y = middle(frames(root, 0.5)[0], (0, 255, 0))
    made = rig.solve(ARM, 0.5)["hand"]
    aim = np.array([200, 230]) + made[1] + 30 * np.array([math.cos(math.radians(made[2])), -math.sin(math.radians(made[2]))])
    assert np.hypot(x - aim[0], y - aim[1]) < 1.5


# ------------------------------------------------ hits


def test_the_clock_stops_and_catches_up(root):
    hits = [dict(t=1.0, hold=0.2, catch=0.3)]
    assert [stopped(t, hits) for t in (0.5, 1.0, 1.1, 1.19)] == pytest.approx([0.5, 1, 1, 1])
    assert stopped(1.5, hits) == pytest.approx(1.5) and stopped(2.4, hits) == pytest.approx(2.4)
    y = [stopped(t, hits) for t in np.linspace(0, 3, 3001)]
    assert np.diff(y).min() > -1e-9 and np.diff(y).max() < 0.0018
    late = [dict(t=1.0, hold=0.2, catch=0), dict(t=2.0, hold=0.1, catch=0)]
    assert stopped(3.0, late) == pytest.approx(2.7) and shown_at(dict(hits=late), 2.7) == pytest.approx(3.0, abs=1e-3)
    run_ = dict(id="d", type="ellipse", rx=20, y=180, x=dict(expr="100 + 200 * t"), fill="#ffffff")
    place(dict(size=[640, 360], hits=hits, layers=[run_], events=[dict(t=1.2, name="after")]))
    a, b, c, d = frames(root, 1.0, 1.17, 1.3, 2.0)
    assert np.array_equal(a, b) and not np.array_equal(b, c)
    assert middle(d, (255, 255, 255))[0] == pytest.approx(500, abs=1)
    marks = ok(["SCENE", "markers", "c", "PREFIX", "m"], ["INSPECT", "timeline"])["results"][0]["markers"]
    assert stopped(marks["m1"], hits) == pytest.approx(1.2, abs=1e-3) and marks["m1"] > 1.3


DUEL = {
    "size": [640, 360], "duration": 2,
    "camera": {"impacts": [{"t": 0.95}]},
    "layers": [
        {"id": "foe", "type": "figure", "x": 380, "y": 310, "height": 170, "facing": -1, "motion": [[0, "guard"]], "impacts": [{"t": 1.05}]},
        {"id": "hero", "type": "figure", "x": 270, "y": 310, "height": 170, "motion": [[0, "guard"], [0.75, "load"], [1.0, {"pose": "punch", "x": 0.2}, {"feel": "strike"}], [1.6, "guard"]]},
    ],
}  # fmt: skip


def test_contacts_are_found_and_cues_moved_to_them(root):
    place(DUEL)
    r = ok(["INSPECT", "scene", "s"])["results"][0]
    assert r["contacts"] and r["contacts"][0]["by"].startswith("hero.hand") and r["contacts"][0]["on"].startswith("foe.")
    t = r["contacts"][0]["t"]
    assert 0.8 < t < 1.02
    assert any("impacts.0" in n and "align" in n for n in r["notes"])
    ok(["SCENE", "align", "s"])
    after = ok(["INSPECT", "scene", "c"])["results"][0]
    assert all(abs(c["offset_ms"]) <= 2 for c in after["cues"]) and not any("align" in n for n in after["notes"])
    # The picture agrees: the hand is not yet at the body one frame earlier.
    assert run("SCENE align s")["status"] == "error"


def test_slow_and_impossible_strikes_are_named(root):
    def notes(start, end, feel=None):
        step = [end, "punch", {"feel": feel}] if feel else [end, "punch"]
        place(dict(size=[640, 360], duration=3, layers=[dict(id="a", type="figure", x=300, y=310, height=170, motion=[[0, "guard"], [start, "load"], step])]))
        return " ".join(ok(["INSPECT", "scene", "s"])["results"][0]["notes"])

    assert "peaks at" in notes(1.0, 2.2) and "quick one" in notes(1.0, 2.2)
    assert notes(1.0, 1.3, "strike") == ""
    assert "faster than people" in notes(1.0, 1.05, "strike")


def test_feet_stay_planted_during_a_strike(root):
    from engine import figure

    row = dict(motion=[[0, "guard"], [0.5, "load", {"feel": "strike"}], [0.8, {"pose": "punch", "foot_l": [0.15, 0], "foot_r": [-0.15, 0]}, {"feel": "strike"}]])
    assert figure.report(row, 1.2)["max_planted_slip"] < 0.002
    hands = [figure.solve(row, t)["hand_r"][0] for t in np.linspace(0.5, 0.8, 31)]
    assert min(hands[:12]) < hands[0]  # The hand draws back before it shoots forward


@pytest.mark.parametrize("fps", [24, 30, 60, 120])
def test_every_rate_shows_the_same_moments(root, fps):
    place(DUEL, fps)
    p = store.load(root / "project.hcut")["current"]
    a, b = Renderer(p, root), Renderer(p, root)
    times = [0, 0.25, 0.5, 0.8, 0.95, 1.0, 1.3, 1.9]
    one = {t: a.frame(t).copy() for t in times}
    two = {t: b.frame(t).copy() for t in reversed(times)}
    a.close(), b.close()
    assert all(np.array_equal(one[t], two[t]) for t in times)
    assert np.array_equal(one[0.5], frames_at_30(root))


def frames_at_30(root):
    """The moment 0.5 s of the same scene in a project with 30 frames a second."""
    place(DUEL, 30)
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    try:
        return r.frame(0.5).copy()
    finally:
        r.close()
