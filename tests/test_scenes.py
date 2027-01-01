"""Structured animation: determinism, transforms, rig constraints, safe expressions."""

import json, math
import cv2 as cv, numpy as np, pytest
from dsl.runner import run
from engine import figure, motion, store
from engine.expr import evaluate
from engine.model import folder
from engine.render import Renderer
from engine.scene import validate


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def place(root, layers, size=(320, 180), **more):
    doc = dict(size=list(size), duration=2, layers=layers, **more)
    ok(
        [
            dict(command="PROJECT", args=["new", "S", f"{size[0]}x{size[1]}", "60fps"]),
            dict(command="PROJECT", args=["background", "#000000"]),
            dict(command="SCENE", args=["define", "s", json.dumps(doc)]),
            dict(command="SCENE", args=["add", "s", "AS", "c"]),
        ]
    )
    return Renderer(store.load(root / "project.hcut")["current"], root)


def center(im, channel=0):
    a = im[:, :, channel].astype(float)
    y, x = np.indices(a.shape)
    return (a * x).sum() / a.sum(), (a * y).sum() / a.sum()


def test_expressions_cannot_reach_python():
    assert evaluate("sin(pi/2)*2 + max(1,3)", t=0) == pytest.approx(5)
    for bad in (
        "__import__('os')",
        "(1).__class__",
        "open('x')",
        "[x for x in (1,)]",
        "lambda: 1",
        "'a'*9",
        "9**9**9**9",
        "t.real",
        "f'{t}'",
    ):
        with pytest.raises(ValueError):
            evaluate(bad, t=1.0)


def test_transform_hierarchy_position(root):
    r = place(
        root,
        [
            dict(id="arm", type="group", x=160, y=90, rotation=90),
            dict(id="hand", type="ellipse", parent="arm", x=50, rx=6, fill="#ff0000"),
        ],
    )
    # Counterclockwise quarter turn sends +x to screen up.
    x, y = center(r.frame(0))
    assert abs(x - 159.5) < 0.2 and abs(y - 39.5) < 0.2


def test_random_access_is_deterministic(root):
    layers = [
        dict(
            id="p",
            type="particles",
            x=160,
            y=90,
            rate=80,
            life=[0.2, 0.8],
            speed=[20, 90],
            gravity=60,
            color=["#ffffff", "#ff8800"],
        ),
        dict(
            id="b",
            type="rect",
            w=30,
            h=30,
            x={"spring": {"from": 20, "to": 250, "start": 0.2}},
            y=40,
            rotation={"expr": "t*90"},
            fill="#00ff88",
        ),
    ]
    r = place(root, layers)
    forward = [np.array(r.frame(i / 10)) for i in range(12)]
    fresh = Renderer(r.p, root)
    for i in (11, 3, 7, 0):
        assert np.array_equal(forward[i], fresh.frame(i / 10))
    assert not np.array_equal(forward[3], forward[4])


def test_smooth_keys_have_no_velocity_jump():
    spec = dict(keys=[[0, 0], [0.5, 80], [1.0, 100], [2.0, 300]], interp="smooth")
    t = np.linspace(0.02, 1.98, 1961)
    v = np.gradient([motion.value(spec, x, {}) for x in t], t)
    assert np.abs(np.diff(v)).max() < 3  # Linear keys jump by about 120 per second here
    for a, b in spec["keys"]:
        assert motion.value(spec, a, {}) == pytest.approx(b, abs=1e-6)


def test_spring_settles_and_overshoots():
    spec = dict(spring={"from": 0, "to": 1, "start": 0})
    rows = [motion.value(spec, t, {}) for t in np.linspace(0, 6, 600)]
    assert (
        rows[0] == pytest.approx(0)
        and rows[-1] == pytest.approx(1, abs=0.01)
        and max(rows) > 1.0
    )


@pytest.mark.parametrize(
    "extra",
    [
        dict(
            motion=[
                [0, dict(pose="guard", x=0)],
                [0.8, dict(pose="load", x=0.05)],
                [1.0, dict(pose="punch", x=0.3)],
                [1.6, dict(pose="guard", x=0.2)],
            ]
        ),
        dict(gait={"from": 0, "to": 1.4, "start": 0, "end": 2.6}),
    ],
)
def test_planted_feet_and_joints(extra):
    layer = dict(type="figure", id="f", height=400, **extra)
    r = figure.report(layer, 3)
    assert r["max_planted_slip"] < 0.004  # body heights per frame
    rows = figure.keyframes(layer)
    before = None
    for i in range(180):
        j = figure.solve(layer, i / 60, rows)
        for side in "lr":
            hip, knee, foot = (
                np.array(j[k + side]) for k in ("pelvis_", "knee_", "foot_")
            )
            assert np.linalg.norm(knee - hip) == pytest.approx(figure.THIGH, abs=0.01)
            assert np.linalg.norm(foot - knee) == pytest.approx(figure.SHIN, abs=0.01)
        head = np.array(j["head"])
        assert before is None or np.linalg.norm(head - before) < 0.06  # no teleporting
        before = head


def test_validation_rejects_bad_scenes(root):
    bad = [
        dict(layers=[dict(type="blob")]),
        dict(
            layers=[
                dict(id="a", type="rect", parent="b"),
                dict(id="b", type="rect", parent="a"),
            ]
        ),
        dict(layers=[dict(type="rect", wdith=3)]),
        dict(layers=[dict(type="rect", x=dict(expr="__import__('os')"))]),
        dict(layers=[dict(type="path", d="M 0 0 L")]),
        dict(layers=[dict(type="particles", rate=1e6)]),
        dict(layers=[dict(type="trail", of="nobody")]),
        dict(layers=[dict(type="rect", fill="notacolor")]),
        dict(size=[90000, 10], layers=[]),
    ]
    for doc in bad:
        with pytest.raises(ValueError):
            validate(doc)
        assert (
            run([dict(command="SCENE", args=["define", "x", json.dumps(doc)])])["code"]
            == "invalid_scene"
        )
    assert not store.load(root / "project.hcut")["current"].get("scenes")


def test_edit_scene_in_place(root):
    place(
        root,
        [dict(id="box", type="rect", w=20, h=20, x=50, y=50)],
        events=[dict(t=0.5, name="hit")],
    )
    ok("SCENE set s layers.box.x 200\nSCENE markers c PREFIX hit")
    p = store.load(root / "project.hcut")["current"]
    assert p["scenes"]["s"]["layers"][0]["x"] == 200 and p["markers"] == {"hit1": 0.5}
    assert run("SCENE drop s")["code"] == "in_use"
    assert run("SCENE set s layers.bix.x 2")["suggestions"] == ["box"]
    ok("UNDO")
    assert (
        store.load(root / "project.hcut")["current"]["scenes"]["s"]["layers"][0]["x"]
        == 50
    )


def test_scene_scales_and_keeps_transparency(root):
    r = place(root, [dict(id="dot", type="ellipse", x=80, y=45, rx=20, fill="#ff0000")])
    p = r.p
    p["background"] = "#0000ff"
    small = Renderer(p, root).frame(0)
    p.update(width=1280, height=720)
    big = Renderer(p, root).frame(0)
    assert tuple(small[170, 300][:3]) == (0, 0, 255) and tuple(big[180, 320][:3]) == (
        255,
        0,
        0,
    )
    assert (
        np.abs(
            cv.resize(big, (320, 180), interpolation=cv.INTER_AREA).astype(int) - small
        ).max()
        < 40
    )


def test_motion_blur_and_parallax(root):
    fast = [
        dict(
            id="d", type="rect", w=10, h=40, x=dict(expr="t*1200"), y=90, fill="#ffffff"
        )
    ]
    sharp = np.array(place(root, fast).frame(0.1))
    soft = np.array(place(root, fast, samples=8, shutter=360).frame(0.1))
    assert (soft[90, :, 0] > 10).sum() > (sharp[90, :, 0] > 10).sum() + 10
    cam = dict(x=dict(expr="160+t*50"))
    r = place(
        root,
        [
            dict(id="n", type="ellipse", x=160, y=60, rx=5, fill="#ff0000"),
            dict(id="f", type="ellipse", x=160, y=120, rx=5, z=1000, fill="#00ff00"),
        ],
        camera=cam,
    )
    a, b = np.array(r.frame(0)), np.array(r.frame(1))
    near, far = (center(a, c)[0] - center(b, c)[0] for c in (0, 1))
    assert near == pytest.approx(50, abs=0.5) and far == pytest.approx(25, abs=0.5)


def test_duel_and_node_registry(root, monkeypatch):
    from engine import registry

    assert {"duel", "gauge", "scene"} <= set(registry.nodes())
    with pytest.raises(ValueError):
        registry.register("text", lambda c: None)
    registry.register(
        "testdot",
        lambda c: np.full(
            (c.h, c.w, 4), (int(c.clip["params"]["v"]), 0, 0, 255), np.uint8
        ),
    )
    try:
        ok(
            "PROJECT new N 64x36 24fps\nNODE add testdot AS n DUR 1 PARAMS '{\"v\": 90}'"
        )
        r = Renderer(store.load(root / "project.hcut")["current"], root)
        assert tuple(r.frame(0)[5, 5][:3]) == (90, 0, 0)
    finally:
        del registry.NODES["testdot"]
    assert run("NODE add nothere AS q DUR 1")["status"] == "error"


def test_exact_coverage():
    """Filled and stroked areas must equal geometry, not include extra boundary pixels."""
    from engine.raster import coverage, disc, stroke

    for r in (2.0, 5.3, 20.0):
        a = coverage(
            [
                disc([30.3, 30.1], r)
                if r > 9
                else np.column_stack(
                    [
                        30.3
                        + r
                        * np.cos(q := np.linspace(0, 2 * math.pi, 200, endpoint=False)),
                        30.1 + r * np.sin(q),
                    ]
                )
            ],
            60,
            60,
        )
        assert a.sum() / 255 == pytest.approx(math.pi * r * r, rel=0.02)
    line = coverage(stroke([[10, 30], [50, 30]], 3.5), 60, 60, evenodd=False)
    assert line[:, 30].sum() / 255 == pytest.approx(3.5, abs=0.03)
    q = np.linspace(0, math.pi, 60)
    arc = coverage(
        stroke(np.column_stack([30 + 20 * np.cos(q), 40 - 20 * np.sin(q)]), 4),
        60,
        60,
        evenodd=False,
    )
    assert arc[:, 30].sum() / 255 == pytest.approx(4, abs=0.1)


def test_layer_panel(tmp_path, monkeypatch):
    import os, shutil, socket

    if not os.getenv("HC_BROWSER"):
        pytest.skip("Set HC_BROWSER to a Chromium executable")
    from playwright.sync_api import sync_playwright
    from test_interfaces import service

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    shutil.copyfile("examples/scene.json", root / "assets/scene.json")
    assert (
        run(
            "PROJECT new t 320x180 24fps\nSCENE load scene.json AS impact\nSCENE add impact ON V1 AS shot"
        )["status"]
        == "ok"
    )
    before = run("INSPECT timeline")["results"][0]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (
        service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)),
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(
            executable_path=os.environ["HC_BROWSER"], headless=True
        )
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()
        page.locator(".clip.scene").click()
        page.click("#layerEdit")
        page.select_option("#layerName", label="hero")
        page.fill("#layerX", "520")
        page.fill("#layerIn", "0.5")
        with page.expect_response(
            lambda r: r.url.endswith("/exec") and "SCENE" in (r.request.post_data or "")
        ) as reply:
            page.click("#layerSave")
        result = reply.value.json()
        assert result["status"] == "ok", result
        after = run("INSPECT timeline")["results"][0]["scenes"]["impact"]["layers"][1]
        assert after["in"] == 0.5 and after["x"] == 520
        assert (
            run("UNDO")["status"] == "ok"
            and run("INSPECT timeline")["results"][0] == before
        )
        browser.close()


def test_nearly_level_edges():
    """FreeType's cell pool overflowed on long edges tilted by a fraction of a pixel."""
    from engine import raster

    for w, dy in ((860, 0.2), (860, 1), (3840, 0.4), (7680, 3)):
        box = np.array(
            [[10, 10], [w - 20, 10 + dy], [w - 20, 14 + dy], [10, 14]], float
        )
        a = raster.coverage([box], w, 40, False) / 255
        x = np.arange(10, w - 20) + 0.5
        # Every full column holds exactly four pixels of area.
        assert np.abs(a[:, 10 : w - 20].sum(axis=0) - 4).max() < 0.02
        middle = (a * (np.arange(40)[:, None] + 0.5)).sum(axis=0)[10 : w - 20] / 4
        assert np.abs(middle - (12 + dy * (x - 10) / (w - 30))).max() < 0.05
