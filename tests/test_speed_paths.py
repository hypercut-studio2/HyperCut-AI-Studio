"""The fast ways of drawing must show the same picture as the careful ones."""

import json, os
import av, cv2, freetype, numpy as np, pytest
from dsl.runner import run
from engine import fonts, neon, store
from engine import type as typography
from engine.export import CODECS, encoder, export, pictures
from engine.model import folder
from engine.render import Canvas, Renderer, lay, multiplied
from engine.type import Drawn, Tile


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    yield folder()
    fonts.SHELVES.clear()


def ok(rows):
    r = run([dict(command=a[0], args=[str(x) for x in a[1:]]) for a in rows])
    assert r["status"] == "ok", r
    return r


def project(root):
    return store.load(root / "project.hcut")["current"]


def frame(root, t=1.0, careful=False, monkeypatch=None):
    """careful turns every quickly drawn tile into an ordinary one first."""
    r = Renderer(project(root), root)
    try:
        if careful:
            make = r.tile
            r.tile = lambda *a: (x := make(*a)) and x.straight()
        return r.frame(t)[:, :, :3].astype(int)
    finally:
        r.close()


GLOW = dict(text="GLOW", color="#ff14e4", exit_time=0.3)
SCENE = {
    "layers": [
        {"id": "a", "type": "rect", "x": 700, "y": 500, "w": 700, "h": 400, "fill": "#ff000080"},
        {"id": "b", "type": "ellipse", "x": 1100, "y": 600, "rx": 260, "fill": "#00ff0090", "glow": {"radius": 40}},
        {"id": "p", "type": "particles", "x": 960, "y": 540, "burst": [{"t": 0.8, "count": 60}], "speed": [200, 900]},
        {"id": "t", "type": "text", "x": 960, "y": 200, "text": "See through", "size": 120},
    ]
}


def place(background, *more, kind="neon"):
    rows = [["PROJECT", "new", "x", "640x360", "25fps"], ["PROJECT", "background", *background]]
    if kind == "neon":
        rows.append(["NODE", "add", "neon", "ON", "V1", "AT", 0, "DUR", 2, "AS", "n", "PARAMS", json.dumps(GLOW)])
    else:
        rows += [["SCENE", "define", "s", json.dumps(SCENE)], ["SCENE", "add", "s", "ON", "V1", "AT", 0, "DUR", 2, "AS", "n"]]
    ok(rows + [list(m) for m in more])


@pytest.mark.parametrize("kind", ["neon", "scene"])
@pytest.mark.parametrize(
    "background,more",
    [
        (["#000000"], []),
        (["#2050a0"], []),
        (["gradient", "#ff8800", "#001133"], []),
        (["#2050a0"], [["SET", "n", "OPACITY", 0.4]]),
        (["#2050a0"], [["SET", "n", "SCALE", 0.7, "ROTATION", 20]]),
        (["#2050a0"], [["SET", "n", "BLEND", "screen"]]),
        (["#2050a0"], [["MASK", "add", "n", "SHAPE", "circle", "RADIUS", 0.3, "FEATHER", 8]]),
        (["#2050a0"], [["FX", "add", "n", "wave"]]),
        (["#00000000"], []),
    ],
)
def test_same_picture_either_way(root, kind, background, more):
    place(background, *more, kind=kind)
    quick, careful = frame(root), frame(root, careful=True)
    d = np.abs(quick - careful)
    # Colour under nearly invisible pixels can be off by more when it is divided again.
    assert d.mean() < 0.6 and np.percentile(d, 99.5) <= 3, (d.mean(), d.max())
    assert patch(d) <= 4, patch(d)
    assert quick.max() > 60


def patch(d, n=8):
    """The mean difference of the worst small square. Averages of a whole picture hide it."""
    return float(cv2.blur(d.max(axis=2).astype(np.float32), (n, n)).max())


def test_a_small_wrong_patch_is_noticed():
    d = np.zeros((360, 640, 3))
    d[100:110, 200:210] = 40
    assert d.mean() < 0.6 and np.percentile(d, 99.5) <= 3 and patch(d) > 4


def test_layers_are_exact():
    rng = np.random.default_rng(3)
    under = rng.integers(0, 256, (90, 120, 4), np.uint8)
    under[:, :, 3] = 255
    layer = rng.integers(0, 256, (70, 100, 4), np.uint8)
    layer[:20, :, 3], layer[20:40, :, 3] = 0, 255
    for opacity in (1.0, 0.35):
        a = layer[:, :, 3:] / 255 * opacity
        want = under.astype(float)
        want[5:75, 8:108] = layer * a + want[5:75, 8:108] * (1 - a)
        # Each step in 8 bits rounds by up to a half.
        for flat, tolerance in ((False, 0.51), (True, 1.51 if opacity == 1 else 2.01)):
            given = multiplied(layer) if flat else layer
            before = under.copy()
            got = lay(Canvas(under, opaque=True), given, 8, 5, opacity, flat)
            assert np.abs(got.u8[:, :, :3] - want[:, :, :3]).max() <= tolerance
            assert got.u8[:, :, 3].min() == 255 and np.array_equal(under, before)


def test_shared_pictures_are_never_edited():
    a = np.full((8, 8, 4), 255, np.uint8)
    first = lay(Canvas(a, opaque=True), np.full((4, 4, 4), 128, np.uint8), 0, 0)
    kept = first.copy()
    before = kept.u8.copy()
    lay(first, np.full((4, 4, 4), 60, np.uint8), 2, 2)
    assert np.array_equal(kept.u8, before)


def test_straight_undoes_multiplying():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (40, 40, 4), np.uint8)
    a[:, :, 3] = rng.integers(60, 256, (40, 40))
    b = Tile(multiplied(a), flat=True).straight()
    assert not b.flat and np.abs(b.img.astype(int) - a).max() <= 3


def test_rows_and_whole_picture_agree(root):
    place(["#000000"])
    r = Renderer(project(root), root)
    tile = r.tile(project(root)["clips"]["n"], 1.0, 1.0, 640, 360)
    r.close()
    assert isinstance(tile, Drawn) and tile.size == tile.img.shape[:2]
    top = np.vstack([tile.rows(y, min(tile.step, tile.size[0] - y), False) for y in range(0, tile.size[0], tile.step)])
    assert np.array_equal(top, tile.img)
    assert (tile.img[:, :, :3].max(axis=2).astype(int) <= tile.img[:, :, 3].astype(int) + 1).all()


def test_number_of_workers_changes_nothing(root):
    rows = [["NODE", "add", "neon", "ON", "T1", "AT", 0.5, "DUR", 1, "AS", "m", "PARAMS", json.dumps({**GLOW, "text": "TWO", "enter": "left"})]]
    place(["#000000"], *rows)
    p = project(root)
    one, three = (list(pictures(p, root, 0.4, 25, 12, n)) for n in (1, 3))
    assert all(np.array_equal(a, b) for a, b in zip(one, three))


def test_smear_has_no_ghosts(root):
    """A word sliding in fast is a smooth streak. Separate copies would show as steps."""
    place(["#000000"])
    word = dict(text="I", color="#ffffff", enter="right", enter_time=0.5, glow=0, wave=0, skew=0, angle=0)
    ok([["NODE", "add", "neon", "ON", "T1", "AT", 0, "DUR", 2, "AS", "q", "PARAMS", json.dumps(word)], ["CLIP", "lift", "n"]])
    a = frame(root, 0.10)
    row = a[a.max(axis=2).max(axis=1).argmax()].max(axis=1)
    lit = np.flatnonzero(row > 20)
    middle = row[lit[0] : lit[-1] + 1]
    # One rise and one fall, apart from noise of a few steps
    rough = np.convolve(middle, np.ones(3) / 3, "valid")
    turns = np.diff(np.sign(np.where(np.abs(np.diff(rough)) < 4, 0, np.diff(rough))))
    assert len(lit) > 30 and np.count_nonzero(turns) <= 6


def test_lines_of_light_are_not_dotted():
    x, y = np.meshgrid(np.arange(500, dtype=np.float32) / 145, np.arange(170, dtype=np.float32) / 145)
    around = np.ones((3, 3), np.uint8)
    around[1, 1] = 0
    for seed in range(5):
        a = neon.veins(x, y, 0.7, seed)
        lonely = (a > 0.4) & (cv2.dilate(a, around) < 0.6 * a)
        assert (a > 0.4).sum() > 300 and lonely.sum() == 0


def test_letters_stay_without_a_glow(root):
    ok(
        [
            ["PROJECT", "new", "x", "640x360", "25fps"],
            ["PROJECT", "background", "#000000"],
            ["NODE", "add", "neon", "ON", "V1", "DUR", 2, "AS", "n", "PARAMS", json.dumps({**GLOW, "glow": 0})],
        ]
    )
    a = frame(root).max(axis=2)
    assert (a > 200).sum() > 1500 and (a > 8).sum() < 1.6 * (a > 200).sum()


MOVING = {
    "duration": 4,
    "vars": {"k": {"keys": [[0, 0], [1, 1]]}},
    "layers": [
        {"id": "box", "type": "rect", "x": {"spring": {"from": 200, "to": 900, "start": 0.2}}, "y": 400, "w": 300, "h": 200, "fill": "#ff8800"},
        {"id": "dot", "type": "ellipse", "x": {"expr": "500 + 300*k"}, "y": 800, "rx": 60, "fill": "#00ccff", "in": 0.5, "out": 3.4},
        {"id": "word", "type": "text", "x": 960, "y": 200, "text": "Hold", "size": 120, "style": "rise", "stagger": 0.1},
        {"id": "form", "type": "path", "x": 1400, "y": 500, "keys": [[0, "M 0 0 L 200 0 L 200 200 L 0 200 Z"], [1.2, "M 0 50 L 260 0 L 200 260 L 0 200 Z"]], "fill": "#ffffff"},
    ],
}


@pytest.mark.parametrize("samples", [1, 3])
def test_a_scene_is_drawn_only_while_it_moves(root, monkeypatch, samples):
    from engine import scene

    doc = dict(MOVING, samples=samples, shutter=200)
    ok(
        [
            ["PROJECT", "new", "x", "320x180", "25fps"],
            ["SCENE", "define", "s", json.dumps(doc)],
            ["SHAPE", "add", "circle", "ON", "V1", "AS", "under", "DUR", 4, "COLOR", "#335577"],
            ["KEYFRAME", "set", "under.x", "AT", 0, "VALUE", 0.2, "->", "AT", 4, "VALUE", 0.8],
            ["SCENE", "add", "s", "ON", "T1", "AT", 0, "DUR", 4, "AS", "n"],
        ]
    )
    drawn, make = [], scene.paint
    monkeypatch.setattr(scene, "paint", lambda *a: (drawn.append(a[2]), make(*a))[1])
    p, times = project(root), [i / 25 for i in range(100)]
    quick = Renderer(p, root)
    got = [quick.frame(t).copy() for t in times]
    quick.close()
    used = len(drawn) / samples
    assert used < 80  # It holds still for the rest
    monkeypatch.setattr(scene, "identity", lambda ctx: None)
    slow = Renderer(p, root)
    want = [slow.frame(t).copy() for t in times]
    slow.close()
    assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_soft_glow_in_strips(root):
    rng = np.random.default_rng(2)
    a = cv2.resize(rng.integers(0, 256, (9, 16, 3), np.uint8), (640, 368), interpolation=cv2.INTER_CUBIC)
    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    from engine import visual

    for extra in ({}, dict(contrast=20, saturation=-30), dict(vignette=0.5, grain=0.02)):
        for radius in (9, 20, 60):
            c = dict(glow=radius, **extra)
            x = visual.grade(np.float32(a[:, :, :3]) / 255, c, 0.4, root)
            d = np.abs(visual.picture(a, c, 0.4, root)[:, :, :3] - x * 255)
            assert d.max() <= 1.01, (radius, extra, d.max())


def test_glyphs_are_copied_whole(root):
    name = next(f for f in typography.DEFAULT_FONTS if _found(root, f))
    face = freetype.Face(str(_found(root, name)))
    face.set_pixel_sizes(0, 47)
    for letter in "gW.":
        face.load_char(letter, freetype.FT_LOAD_RENDER)
        bitmap = face.glyph.bitmap
        assert np.asarray(typography.grey(bitmap)).tobytes() == bytes(bitmap.buffer)


def _found(root, name):
    for kind, place_ in fonts.libraries(root):
        if (place_ / name).is_file():
            return place_ / name


def test_chip_respects_quality(root):
    if encoder("h264", 640, 360) == CODECS["h264"]:
        pytest.skip("This computer has no video chip that works here")
    place(["gradient", "#ff8800", "#001133"], kind="scene")
    p, sizes = project(root), []
    for crf in (12, 36):
        path = root / f"out/{crf}.mp4"
        assert export(p, root, path, 0, 1, crf=crf, hw=True, audio=False) == 25
        with av.open(str(path)) as f:
            assert sum(1 for _ in f.decode(video=0)) == 25
        sizes.append(os.path.getsize(path))
    assert sizes[0] > 1.3 * sizes[1]


def test_an_idle_program_leaves_the_project_alone(tmp_path, monkeypatch):
    """It read and unpacked the whole file every two seconds, which kept a laptop busy with a large project."""
    import threading
    import time

    from dsl.runner import run
    from engine import store
    from engine.model import folder
    from perception import background

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    assert run("PROJECT new x 320x180 30fps\nMARKER here AT 1")["status"] == "ok"
    real, loads, done = store.load, [], []
    monkeypatch.setattr(background.store, "load", lambda p: loads.append(1) or real(p))
    monkeypatch.setattr("dsl.runner.inspect_video", lambda p, a, *rest: done.append(a))

    class Quick(threading.Event):
        def wait(self, seconds):
            return super().wait(seconds / 40)

    stop = Quick()
    t = threading.Thread(target=background.watch, args=(root, stop), daemon=True)
    t.start()
    time.sleep(1.5)
    first = len(loads)
    assert run("SHAPE add circle ON V1 AT 0 DUR 1 AS c")["status"] == "ok"
    time.sleep(1.0)
    stop.set()
    t.join(5)
    assert first <= 3 and first < len(loads) <= first + 4 and any(a[-1] == "timeline" for a in done)


def test_the_open_page_does_not_make_the_program_read_the_project_again(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from dsl.runner import run
    from engine import store
    from interfaces import api_server

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.delenv("HC_TOKEN", raising=False)
    web, real, loads = TestClient(api_server.app), store.load, []
    monkeypatch.setattr(api_server, "load_state", lambda p: loads.append(1) or real(p))
    assert web.get("/status").json()["revision"] == 0  # There is no file yet
    assert run("PROJECT new Harbour 320x180 30fps\nMARKER here AT 1")["status"] == "ok"
    loads.clear()
    first = [web.get("/status").json() for _ in range(5)]
    assert len(loads) == 1 and all(a == first[0] for a in first) and first[0]["project"] == "Harbour"
    for i in range(6):  # Every edit is seen at once
        run(f"MARKER m{i} AT {i}")
        assert web.get("/status").json()["revision"] == first[0]["revision"] + i + 1
    run("TEAM join titles AS Claude")
    assert web.get("/status").json()["team"] > first[0]["team"] and len(loads) == 7
    monkeypatch.setenv("HC_HOME", str(tmp_path / "other"))
    assert web.get("/status").json()["revision"] == 0


@pytest.mark.parametrize("backdrop", ["#000000", "blur 24"])
def test_a_clip_that_covers_everything_has_no_faint_line_at_its_edge(root, backdrop):
    """The last row and column of a clip in another shape were a little see-through. That was a faint line, and
    over a blurred background every picture took the slow way for see-through pictures, ten times as long."""
    from footage import save

    light = np.full((136, 320, 3), 200, np.uint8)
    light[:, ::8] = 190
    save(root / "assets/wide.mp4", [light] * 12)
    assert run(f"PROJECT new x 640x360 30fps\nPROJECT background {backdrop}\nIMPORT wide.mp4 AS w\nCLIP add w ON V1 AT 0 AS c COVER on")["status"] == "ok"
    p = store.load(root / "project.hcut")["current"]
    r = Renderer(p, root)
    a = r.frame(0.2)[:, :, :3].astype(int)
    assert abs(a[-1].mean() - a[-3].mean()) < 2 and abs(a[0].mean() - a[2].mean()) < 2 and abs(a[:, -1].mean() - a[:, -9].mean()) < 9
    assert r._background(0.2, 640, 360).opaque and r.tile(dict(p["clips"]["c"]), 0.2, 0.2, 640, 360).opaque
    r.close()
