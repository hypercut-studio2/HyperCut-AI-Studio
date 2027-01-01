"""Curve commands: exact splitting, smoothing, measurement and stored presets."""

import os, socket
from pathlib import Path
import numpy as np, pytest
from dsl.runner import run
from engine import curves
from engine.model import CURVES, ease, evaluate, folder

BASE = """PROJECT new t 320x180 24fps
SHAPE add circle ON V1 AT 1 DUR 4s AS dot
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def clip():
    return ok("INSPECT timeline")["results"][0]["clips"]["dot"]


def sampled(rows, n=400):
    return np.array([evaluate(rows, t) for t in np.linspace(-0.2, 4.2, n)])


@pytest.mark.parametrize("name", list(curves.CUBIC))
def test_cubic_forms_are_exact(name):
    form = curves.bezier(*curves.CUBIC[name])
    for x in np.linspace(0, 1, 41):
        assert abs(ease(x, name) - ease(x, form)) < 2e-6


@pytest.mark.parametrize(
    "name", [*curves.CUBIC, *CURVES, "hold", "bezier(0.2,0.9,0.8,-0.4)"]
)
def test_insert_keeps_the_shape(name):
    rows = [[0, 0.2, "linear"], [4, 1.7, name]]
    before = sampled(rows)
    for t in (0.3, 1.1, 2.6, 3.8):
        rows = curves.insert(rows, t)
    assert [r[0] for r in rows] == [0, 0.3, 1.1, 2.6, 3.8, 4]
    assert np.abs(sampled(rows) - before).max() < 1e-4


def test_insert_refuses_what_it_cannot_keep():
    with pytest.raises(ValueError, match="cannot be split"):
        curves.insert([[0, 0, "linear"], [1, 1, "bounce"]], 0.5)
    with pytest.raises(ValueError, match="already"):
        curves.insert([[0, 0, "linear"], [1, 1, "linear"]], 1)


def test_smooth_removes_speed_jumps(root):
    ok(
        BASE
        + "KEYFRAME set dot.x AT 0 VALUE .1 -> AT 1 VALUE .7 -> AT 3 VALUE .8 -> AT 4 VALUE .2"
    )
    r = ok("INSPECT curve dot.x")["results"][0]
    assert [n["time"] for n in r["notes"]] == [1, 3]
    assert r["samples"][0] == [0, 0.1] and len(r["samples"]) == 25
    ok("KEYFRAME smooth dot.x")
    r = ok("INSPECT curve dot.x")["results"][0]
    assert not r["notes"] and "overshoot" not in r
    assert [k["value"] for k in r["keys"]] == [0.1, 0.7, 0.8, 0.2]
    rows = clip()["keys"]["x"]
    assert abs(evaluate(rows, 0.001) - 0.1) < 1e-5


def test_edit_commands(root):
    ok(BASE + "KEYFRAME insert dot.scale AT 1")
    assert clip()["keys"]["scale"] == [[1, 1, "linear"]]
    ok("KEYFRAME set dot.scale AT 3 VALUE 2 EASE overshoot")
    r = ok("INSPECT curve dot.scale")["results"][0]
    assert r["overshoot"]["above"] > 0.05 and r["keys"][1]["bezier"][1] == 1.56
    ok("KEYFRAME replace dot.scale AT 0 VALUE 1 -> AT 2 VALUE 3 EASE snappy")
    assert [k[0] for k in clip()["keys"]["scale"]] == [0, 2]
    ok("KEYFRAME remove dot.scale AT 2")
    ok("KEYFRAME remove dot.scale AT 0")
    assert "scale" not in clip()["keys"]
    for bad in (
        "remove dot.x AT 1",
        "smooth dot.x",
        "insert dot.x AT",
        "wiggle dot.x",
        "set dot.x AT 1",
        "clear dot",
    ):
        r = run("KEYFRAME " + bad)
        assert r["status"] == "error" and r["error"], bad
    assert "KEYFRAME" in run("KEYFRAME wiggle dot.x")["error"]


def test_keys_follow_a_trimmed_clip(root):
    ok(BASE + "KEYFRAME set dot.x AT 0 VALUE 0 -> AT 4 VALUE 1\nCLIP trim dot 2 5")
    ok("KEYFRAME insert dot.x AT 1")
    r = ok("INSPECT curve dot.x")["results"][0]
    assert [k["time"] for k in r["keys"]] == [-1, 1, 3]
    assert abs(r["keys"][1]["value"] - 0.5) < 1e-9


def test_masks_and_speed(root):
    ok(BASE + "MASK stack dot union SHAPE circle RADIUS .3")
    ok(
        "KEYFRAME set dot.mask0.mx AT 0 VALUE .2 -> AT 2 VALUE .8\nKEYFRAME insert dot.mask0.mx AT 1\nKEYFRAME smooth dot.mask0.mx"
    )
    assert len(ok("INSPECT curve dot.mask0.mx")["results"][0]["keys"]) == 3
    ok("KEYFRAME insert dot.time AT 2")
    assert [round(v, 6) for _, v, _ in clip()["remap"]] == [0, 0.5, 1]
    ok("KEYFRAME clear dot.time")
    assert "remap" not in clip()


def test_curve_editor(root, tmp_path):
    if not os.getenv("HC_BROWSER"):
        pytest.skip("Set HC_BROWSER to a Chromium executable")
    from playwright.sync_api import sync_playwright
    from test_interfaces import service

    shots = Path(os.getenv("HC_SHOTS", tmp_path))
    ok(BASE + "TEXT add Hello ON T1 AT 0 DUR 4s AS title SIZE 40")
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
        errors = []
        page = browser.new_page(
            viewport={"width": 1360, "height": 1000}, has_touch=True
        )
        page.set_default_timeout(10000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()

        def wait_js(expr, timeout=10000):
            import time

            until = time.monotonic() + timeout / 1000
            while not page.evaluate("Boolean(" + expr + ")"):
                assert time.monotonic() < until, expr
                page.wait_for_timeout(50)

        def saved(expression):
            wait_js(f"!busy && ({expression})", timeout=20000)

        def drag(selector, dx, dy):
            b = page.locator(selector).bounding_box()
            x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + dx, y + dy, steps=6)
            page.mouse.up()

        def seek(frame):
            page.evaluate(f"seek.value={frame};seek.oninput()")

        page.locator(".clip.shape, .clip").filter(has_text="dot").click()
        page.click("#curve")
        page.wait_for_selector("#graph .curve", state="attached")
        page.screenshot(path=shots / "curves-empty.png")
        # Two keys through the page, then lift the second one.
        page.select_option("#prop", "scale")
        for frame, count in ((24, 1), (96, 2)):
            seek(frame)
            page.click("#addkey")
            saved(f"p.clips.dot.keys.scale?.length==={count}")
        assert [k[0] for k in clip()["keys"]["scale"]] == [0, 3]
        drag('[data-key="1"]', 0, -60)
        saved("p.clips.dot.keys.scale[1][1]>1.05")
        top = clip()["keys"]["scale"][1]
        assert top[0] == 3
        # Bend it with a handle. One drag is one undo step.
        drag('[data-grip="2"]', -120, 5)
        saved("p.clips.dot.keys.scale[1][2].startsWith('bezier')")
        bent = clip()["keys"]["scale"]
        assert bent[1][:2] == top[:2]
        page.screenshot(path=shots / "curves.png")
        page.click("#undo")
        saved("p.clips.dot.keys.scale[1][2]==='linear'")
        page.click("#redo")
        saved("p.clips.dot.keys.scale[1][2].startsWith('bezier')")
        assert clip()["keys"]["scale"] == bent
        # Exact entry, a named feel, a key on the curve, then keyboard removal.
        page.locator('[data-key="1"]').click()
        page.fill("#keyvalue", "2")
        page.press("#keyvalue", "Tab")
        saved("p.clips.dot.keys.scale[1][1]===2")
        page.select_option("#feel", "overshoot")
        saved("p.clips.dot.keys.scale[1][2]==='overshoot'")
        page.screenshot(path=shots / "curves-overshoot.png")
        seek(48)
        page.click("#addkey")
        saved("p.clips.dot.keys.scale.length===3")
        page.click("#smooth")
        saved("p.clips.dot.keys.scale[2][2].startsWith('bezier(0.333')")
        page.locator('[data-key="1"]').click()
        page.keyboard.press("Delete")
        saved("p.clips.dot.keys.scale.length===2")
        assert "dot" in ok("INSPECT timeline")["results"][0]["clips"]
        # The page and the engine must agree on every easing.
        names = [
            *curves.CUBIC,
            *CURVES,
            "hold",
            "spring",
            "elastic",
            "bounce",
            "spring-in",
            "elastic-in",
            "bounce-in",
            "steps",
            "bezier(0.2,0.9,0.8,-0.4)",
        ]
        xs = np.linspace(0, 1, 33).tolist()
        drawn = page.evaluate("([n,x])=>n.map(k=>x.map(v=>easing(v,k)))", [names, xs])
        assert (
            np.abs(np.array(drawn) - [[ease(x, n) for x in xs] for n in names]).max()
            < 1e-6
        )
        # An agent's edit appears while the panel is open.
        ok("KEYFRAME replace dot.x AT 0 VALUE .2 -> AT 2 VALUE .8 EASE snappy")
        wait_js("p.clips.dot.keys.x", timeout=15000)
        page.select_option("#prop", "x")
        page.wait_for_selector('[data-key="1"]')
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(400)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("#curves").screenshot(path=shots / "curves-mobile.png")
        page.locator('[data-key="1"]').tap()
        # A second editor has saved since this page loaded its keys.
        page.evaluate("busy++")
        ok("KEYFRAME replace dot.x AT 0 VALUE .33 -> AT 2 VALUE .72")
        page.click("#clearkeys")
        page.evaluate("busy--")
        saved("p.clips.dot.keys.x?.[0][1]===.33")
        assert clip()["keys"]["x"][0][1] == 0.33
        page.click("#clearkeys")
        saved("!p.clips.dot.keys.x")
        # Switching clips keeps the panel usable.
        page.locator(".clip.text").click()
        wait_js("document.querySelector('#curvename').textContent==='Hello'")
        assert not errors
        browser.close()


def test_sdk_curves(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    from hypercut_sdk import HyperCut

    with HyperCut(workspace=tmp_path / "w") as editor:
        editor.create_project("c", 320, 180, 24)
        editor.add_shape("circle", id="dot", duration=4)
        editor.animate("dot", "x", [(0, 0.1), (1, 0.7), (4, 0.9)])
        assert editor.curve("dot", "x")["notes"]
        editor.smooth("dot", "x")
        assert not editor.curve("dot", "x", samples=5)["notes"]


def test_short_volume_history_lock(root):
    ok(
        BASE.replace("4s", "0.02s")
        + "KEYFRAME replace dot.volume AT 0 VALUE .1 -> AT .019 VALUE .9"
    )
    old = clip()
    ok("KEYFRAME insert dot.volume AT .009")
    ok("KEYFRAME smooth dot.volume")
    new = clip()
    ok("UNDO")
    ok("UNDO")
    assert clip() == old
    ok("REDO")
    ok("REDO")
    assert clip() == new
    ok("TRACK lock V1 on")
    assert run("KEYFRAME clear dot.volume")["status"] == "error"
    assert clip() == new
