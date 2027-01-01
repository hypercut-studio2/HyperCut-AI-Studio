"""Mattes, masks, repeats, nested scenes, entrances and letters."""

import json
import cv2, numpy as np, pytest
from dsl.runner import run
from engine import scene, store
from engine.model import folder
from test_action import frames, middle, ok, place


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def doc(*layers, **more):
    return dict(size=[640, 360], duration=2, layers=list(layers), **more)


RED = dict(id="red", type="rect", x=320, y=180, w=600, h=300, fill="#ff0000")
HOLE = dict(id="hole", type="ellipse", x=200, y=180, rx=60, fill="#ffffff")


def lit(a, level=100):
    return a.max(axis=2) > level


def test_a_matte_cuts_out_and_is_not_shown(root):
    place(doc(HOLE, dict(RED, matte=dict(layer="hole"))))
    a = frames(root, 0.5)[0]
    want = np.zeros((360, 640), np.uint8)
    cv2.circle(want, (200, 180), 60, 255, -1)
    assert np.mean(lit(a) != (want > 0)) < 0.002 and a[180, 200].tolist() == [255, 0, 0]
    place(doc(HOLE, dict(RED, matte=dict(layer="hole", invert=True))))
    b = frames(root, 0.5)[0]
    assert b[180, 200].tolist() == [0, 0, 0] and b[180, 400].tolist() == [255, 0, 0]
    grey = dict(HOLE, fill="#808080")
    place(doc(grey, dict(RED, matte=dict(layer="hole", mode="luma"))))
    assert 110 < frames(root, 0.5)[0][180, 200, 0] < 145


def test_a_group_is_cut_out_as_a_whole(root):
    two = [dict(id="l", type="rect", x=170, y=180, w=120, h=200, fill="#ff0000"), dict(id="r", type="rect", x=230, y=180, w=60, h=200, fill="#0000ff")]
    place(doc(HOLE, dict(id="g", type="group", matte=dict(layer="hole"), children=two), dict(id="top", type="rect", x=600, y=20, w=40, h=20)))
    a = frames(root, 0.5)[0]
    assert a[180, 180].tolist() == [255, 0, 0] and a[180, 225].tolist() == [0, 0, 255]
    assert a[90, 180].max() == 0 and a[20, 600].min() == 255  # Outside the matte, and a layer after the group
    # A matte inside a group is hidden there as well.
    place(doc(dict(id="g", type="group", children=[HOLE, dict(RED, matte=dict(layer="hole"))])))
    assert lit(frames(root, 0.5)[0]).mean() == pytest.approx(np.pi * 3600 / (640 * 360), rel=0.03)


def test_a_mask_moves_with_its_layer(root):
    way = dict(keys=[[0, 200], [1, 400, "linear"]])
    row = dict(RED, x=way, w=200, h=200, mask=dict(type="ellipse", rx=50, feather=0))
    place(doc(row))
    a, b = frames(root, 0, 1)
    assert middle(a, (255, 0, 0))[0] == pytest.approx(200, abs=1) and middle(b, (255, 0, 0))[0] == pytest.approx(400, abs=1)
    assert lit(a).sum() == pytest.approx(np.pi * 2500, rel=0.03)
    place(doc(dict(row, mask=dict(type="ellipse", rx=50, invert=True))))
    assert lit(frames(root, 0)[0]).sum() == pytest.approx(200 * 200 - np.pi * 2500, rel=0.03)
    place(doc(dict(row, x=320, mask=dict(type="ellipse", rx=dict(keys=[[0, 10], [1, 80]]), feather=8))))
    a, b = frames(root, 0.05, 0.95)
    assert lit(b, 30).sum() > 8 * lit(a, 30).sum()
    edge = b[180, 320:460, 0]
    assert ((edge > 20) & (edge < 235)).sum() > 15  # Soft


def test_repeats(root):
    dot = dict(id="d", type="ellipse", x=100, y=100, rx=8, fill="#ffffff")
    place(doc(dict(dot, repeat=dict(count=5, x=60, y=10))))
    a = lit(frames(root, 0)[0]).astype(np.uint8)
    n, _, _, centres = cv2.connectedComponentsWithStats(a)
    assert n == 6 and sorted(np.round(c).tolist() for c in centres[1:]) == [[100 + 60 * i, 100 + 10 * i] for i in range(5)]
    place(doc(dict(dot, x=320, y=180, repeat=dict(count=8, circle=100, opacity=0.8))))
    a = frames(root, 0)[0]
    n, _, _, centres = cv2.connectedComponentsWithStats(lit(a, 30).astype(np.uint8))
    far = np.hypot(*(centres[1:] - [320, 180]).T)
    assert n == 9 and np.allclose(far, 100, atol=1) and a[180, 420, 0] == 255 and a[180, 220, 0] == pytest.approx(255 * 0.8**4, abs=1)
    rise = dict(dot, y=dict(keys=[[0, 300], [1, 100, "linear"]]), repeat=dict(count=3, x=80, delay=0.2))
    place(doc(rise))
    n, _, _, centres = cv2.connectedComponentsWithStats(lit(frames(root, 0.7)[0]).astype(np.uint8))
    assert [round(y) for _, y in sorted(centres[1:].tolist())] == pytest.approx([160, 200, 240], abs=1)


def test_scenes_inside_scenes(root):
    inner = dict(size=[200, 100], duration=1, background="#003366", layers=[dict(id="d", type="ellipse", x=dict(keys=[[0, 20], [1, 180, "linear"]]), y=50, rx=10, fill="#ffffff")])
    ok(["PROJECT", "background", "#000000"], ["SCENE", "define", "inner", inner])
    outer = doc(dict(id="card", type="scene", scene="inner", x=320, y=180, scale=1.5, start=0.5, speed=2))
    ok(["SCENE", "define", "s", outer])
    ok(["SCENE", "add", "s", "ON", "V1", "AT", 0, "DUR", 2, "AS", "c"], ["PROJECT", "resize", "640x360"])
    before, during, after = frames(root, 0.2, 0.75, 1.8)
    assert before.max() == 0
    ys, xs = np.nonzero(during.max(axis=2) > 40)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == pytest.approx((170, 469, 105, 254), abs=1)
    assert middle(during, (255, 255, 255))[0] == pytest.approx(320, abs=1.5)  # Halfway at double speed
    assert middle(after, (255, 255, 255))[0] == pytest.approx(320 + 80 * 1.5, abs=1.5)
    # What it shows depends on the inner scene, and every cache must know that.
    from perception.timeline import chunk_key

    p = store.load(root / "project.hcut")["current"]
    key = chunk_key(p, root, 0, 2)
    ok(["SCENE", "set", "inner", "layers.d.fill", '"#ff0000"'])
    assert chunk_key(store.load(root / "project.hcut")["current"], root, 0, 2) != key
    r = run("SCENE drop inner")
    assert r["code"] == "in_use" and "scene s" in r["error"]
    r = run([dict(command="SCENE", args=["set", "inner", "layers.+", json.dumps(dict(id="loop", type="scene", scene="s"))])])
    assert r["code"] == "invalid_scene" and "contains itself" in r["error"]
    r = run([dict(command="SCENE", args=["define", "t", json.dumps(doc(dict(id="x", type="scene", scene="nothere")))])])
    assert "nothere" in r["error"]


def test_words_inside_nested_scenes_count(root):
    ok(["SCENE", "define", "inner", dict(size=[400, 100], duration=2, layers=[dict(id="w", type="text", x=200, y=50, text="Hidden words", size=40)])])
    ok(["SCENE", "define", "s", doc(dict(id="card", type="scene", scene="inner", x=320, y=180, **{"in": 0.5}))], ["SCENE", "add", "s", "ON", "V1", "AT", 0, "DUR", 2, "AS", "c"])
    r = run([dict(command="BRIEF", args=["set", json.dumps(dict(text=[dict(text="hidden words", seconds=1.4)]))]), dict(command="CHECK", args=[])])
    assert r["results"][-1]["passed"], r["results"][-1]


def test_entrances_and_exits(root):
    box = dict(id="b", type="rect", x=320, y=180, w=60, h=60, fill="#ffffff")
    for how in scene.HOW:
        place(doc(dict(box, enter=dict(how=how, at=0.2, time=0.5), leave=dict(how=how, at=1.4, time=0.4))))
        none, coming, here, going, gone = frames(root, 0.1, 0.32, 1.0, 1.6, 1.9)
        assert none.max() == 0 and gone.max() == 0, how
        assert lit(here).sum() == pytest.approx(3600, rel=0.02) and middle(here, (255, 255, 255)) == pytest.approx((319.5, 179.5), abs=0.5)
        assert not np.array_equal(coming, here) and not np.array_equal(going, here), how


def test_letters_come_one_by_one_and_end_as_ordinary_text(root):
    word = dict(id="w", type="text", x=320, y=180, text="Landing now", size=70, fill="#ffffff", strokes=[["#ff0000", 4]], shadow="0,6,6,#0000ffcc")
    place(doc(word))
    plain = frames(root, 1.9)[0]
    for unit, order in (("char", "forward"), ("word", "backward"), ("char", "random"), ("line", "forward"), ("char", "middle")):
        place(doc(dict(word, letters=dict(unit=unit, order=order, each=0.06, time=0.4, **{"from": dict(y=-60, rotation=30, scale=1.5, opacity=0)}))))
        a, b, end = frames(root, 0.12, 0.35, 1.9)
        assert np.array_equal(end, plain), (unit, order)
        assert not np.array_equal(b, plain) and 0 < lit(b, 60).sum() < 1.6 * lit(plain, 60).sum()
        if unit == "char":  # Few letters first, then more
            assert lit(a, 60).sum() < lit(b, 60).sum()
    left = dict(word, letters=dict(each=0.1, time=0.2))
    place(doc(left))
    xs = np.nonzero(lit(frames(root, 0.3)[0], 60))[1]
    assert xs.max() < 320  # The end of the line is still missing


def test_joined_scripts_move_word_by_word(root):
    from engine.type import typography_tile

    for text, count in (("नमस्ते दुनिया", 2), ("مرحبا بالعالم", 2), ("Hello you", 8)):
        c = dict(kind="text", text=text, size=60, span=1, wrap=1e6)
        tile = typography_tile(root, c, 0, 4096, 4096)
        cut = scene.pieces(root, c, tile, "char")
        assert len(cut) == count, text
        assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in cut) == pytest.approx(tile.img.shape[0] * tile.img.shape[1], rel=0.01)


@pytest.mark.parametrize("spec", [dict(gradient=["#ff0000", "#0000ff"], angle=90), dict(gradient=["#ff8800ff", "#00114400"], angle=25), dict(gradient=["#ffffff", "#113355"], radial=True)])
def test_gradients_follow_their_formula(root, spec):
    canvas = np.zeros((120, 200, 4), np.float32)
    canvas[:] = [0.2, 0.3, 0.4, 1]
    mask = np.zeros((90, 260), np.uint8)
    cv2.circle(mask, (130, 45), 44, 255, -1, cv2.LINE_AA)
    group = [np.array([[-30.0, 10], [230, 10], [230, 100], [-30, 100]])]
    got = canvas.copy()
    scene.USED.box = 200, 120, 0, 0
    scene.put_gradient(got, spec, mask, -30, 10, group, 0.7, "normal")
    a, b = map(scene.color, spec["gradient"])
    Y, X = np.mgrid[10:100, -30:230].astype(float)
    if spec.get("radial"):
        u = np.sqrt((X - 100) ** 2 + (Y - 55) ** 2) / 130
    else:
        r = np.radians(spec["angle"])
        s = group[0] @ [np.cos(r), np.sin(r)]
        u = (X * np.cos(r) + Y * np.sin(r) - s.min()) / np.ptp(s)
    ink = a + (b - a) * np.clip(u, 0, 1)[..., None]
    cover = mask / 255 * ink[..., 3] * 0.7
    want = canvas.copy()
    want[10:100] = (want[10:100] * (1 - cover[:, 30:230, None]) + np.dstack([ink[..., :3] * cover[..., None], cover])[:, 30:230])
    assert np.abs(got - want).max() < 2e-3


@pytest.mark.parametrize(
    "change,word",
    [
        (dict(matte=dict(layer="nothere")), "matte"),
        (dict(matte=dict(layer="red")), "itself"),
        (dict(matte=dict(layer="hole", mode="chroma")), "matte"),
        (dict(mask=dict(type="blob")), "mask"),
        (dict(repeat=dict(count=0)), "repeat"),
        (dict(repeat=dict(count=9999)), "repeat"),
        (dict(enter=dict(how="teleport")), "enter"),
        (dict(enter=dict(how="rise", feel="wobble")), "wobble"),
        (dict(attach=dict(to="hole", joint="hand_r")), "attach"),
        (dict(attach=dict(to="nobody", joint="x")), "nobody"),
        (dict(hits=1), "hits"),
    ],
)
def test_mistakes_are_named(root, change, word):
    r = run([dict(command="SCENE", args=["define", "s", json.dumps(doc(HOLE, {**RED, **change}))])])
    assert r["code"] == "invalid_scene" and word in r["error"], r
