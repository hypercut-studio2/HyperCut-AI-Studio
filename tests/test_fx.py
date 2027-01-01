import base64, os, socket
from pathlib import Path
import cv2, numpy as np, pytest
from dsl.runner import run
from engine import fx, store
from engine.draft import shrink
from engine.model import folder
from engine.render import Renderer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    r = folder()
    y, x = np.mgrid[:180, :320]
    a = np.dstack([x * 0.7, y * 1.2, 255 - x * 0.6]).astype(np.uint8)
    cv2.circle(a, (110, 80), 34, (255, 255, 255), -1)
    cv2.imwrite(str(r / "assets/p.png"), a)
    return r


HEAD = "PROJECT new x 320x180 25fps\nIMPORT p.png AS p\nCLIP add p ON V1 AT 0 DUR 4 AS c"


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def frames(root, *times, change=None):
    p = store.load(root / "project.hcut")["current"]
    r = Renderer(change(p) if change else p, root)
    try:
        return [r.frame(t).copy() for t in times]
    finally:
        r.close()


def far(a, b):
    return np.abs(a[:, :, :3].astype(int) - b[:, :, :3]).mean()


def picture():
    y, x = np.mgrid[:180, :320]
    a = np.dstack([255 - x * 0.6, y * 1.2, x * 0.7, np.full_like(x, 255)]).astype(np.uint8)
    cv2.circle(a, (110, 80), 34, (255, 255, 255, 255), -1)
    cv2.rectangle(a, (180, 60), (300, 165), (205, 152, 126, 255), -1)  # Something with the colour of skin, and spots on it
    for i in range(150):
        cv2.circle(a, (185 + i * 37 % 110, 64 + i * 53 % 98), 2, (180, 128, 104, 255), -1)
    return a


@pytest.mark.parametrize("name", sorted(fx.ALL))
def test_each_effect(name):
    examine(name)


def examine(name):
    a, e = picture(), fx.ALL[name]
    a.setflags(write=False)
    c = lambda **k: dict(fx=[dict(name=name, amount=0.8, **k)], offset=0, dur=4)
    times = [0.3, 0.77, 1.4, 1.95, 2.6, 3.7]  # The last one is for effects that end a clip
    out = [fx.apply(a, c(), t) for t in times]
    for b in out:
        assert b.shape == a.shape and b.dtype == np.uint8 and b[:, :, 3].min() == 255
    assert max(far(a, b) for b in out) > 0.25, "does nothing"
    moved = max(far(out[0], b) for b in out[1:])
    assert moved == 0 if e.still else moved > 0.03
    again = [fx.apply(a, c(), t) for t in reversed(times)][::-1]
    assert all(np.array_equal(x, y) for x, y in zip(out, again)), "depends on order"
    faint = fx.apply(a, dict(fx=[dict(name=name, amount=0)], offset=0, dur=4), 1.4)
    assert np.array_equal(faint, a)
    small = fx.apply(a[:90, :50].copy(), c(), 1.0)  # Tall and tiny
    assert small.shape == (90, 50, 4)


@pytest.mark.parametrize("name", ["old-tv", "noir", "rain"])
def test_the_examination_notices_broken_effects(name, monkeypatch):
    draw = fx.ALL[name].draw
    faults = dict(
        smaller=lambda a, q: draw(a, q)[:90, :160],
        decimal=lambda a, q: draw(a, q).astype(np.float32) / 255,
        nothing=lambda a, q: a,
    )
    for fault, broken in faults.items():
        with monkeypatch.context() as m, pytest.raises((AssertionError, cv2.error, ValueError)):
            m.setattr(fx.ALL[name], "draw", broken)
            examine(name)
        examine(name)  # The intact one still passes


def test_on_a_clip_and_on_everything(root):
    ok(HEAD)
    plain = frames(root, 1)[0]
    ok("FX add c noir AMOUNT 1")
    grey = frames(root, 1)[0].astype(int)
    assert np.abs(grey[:, :, 0] - grey[:, :, 2]).max() <= 2
    ok("FX remove c noir\nFX add all rain")
    a, b = frames(root, 1, 1.2)
    assert far(a, plain) > 0.5 and far(a, b) > 0.3
    ok("CLIP add p ON V1 AT 4 DUR 2 AS d\nFX add all rain AMOUNT .9")
    c = ok("INSPECT timeline")["results"][0]["clips"]["fx-all"]
    assert c["dur"] == 6 and len(c["fx"]) == 1
    ok("FX remove all all")
    assert "fx-all" not in ok("INSPECT timeline")["results"][0]["clips"]
    assert np.array_equal(frames(root, 1)[0], plain)


def test_range_and_strength(root):
    ok(HEAD + "\nFX add c negative AMOUNT 1 FROM 1 TO 3")
    before, start, middle, after = frames(root, 0.5, 1.12, 2, 3.5)
    assert np.array_equal(before, after)
    assert 0 < far(before, start) < far(before, middle)


def test_text_keeps_its_shape(root):
    ok('PROJECT new x 320x180 25fps\nPROJECT background #000000\nTEXT add HELLO AS t SIZE 70 DUR 2')
    plain = frames(root, 1)[0]
    ok("FX add t cyberpunk AMOUNT 1")
    colour = frames(root, 1)[0]
    assert (colour[:, :, :3].max(2) > 20).sum() <= (plain[:, :, :3].max(2) > 8).sum()
    ok("FX remove t all\nFX add t wave AMOUNT 1")
    waved = frames(root, 1)[0]
    lit = lambda a: (a[:, :, 0] > 128).sum()
    assert far(waved, plain) > 3 and 0.8 < lit(waved) / lit(plain) < 1.2


@pytest.mark.parametrize(
    "line,word",
    [
        ("FX add c rian", "rian"),
        ("FX add nothere rain", "nothere"),
        ("FX add c rain AMOUNT 7", "amount"),
        ("FX add c rain COLOR #ff0000", "colour"),
        ("FX add c rain FROM 3 TO 1", "from"),
        ("FX add c rain SIZE 3", "size"),
        ("FX remove c rain", "rain"),
        ("FX list food", "Groups"),
        ("FX add", "Use FX"),
    ],
)
def test_mistakes(root, line, word):
    ok(HEAD)
    r = run(line)
    assert r["status"] == "error" and word in r["error"], r


def test_help_lists_them(root):
    r = ok("FX list light")["results"][0]["effects"]
    assert {"bloom", "lens-flare"} <= {e["name"] for e in r} and all(e["about"] for e in r)
    assert "rain" in ok("HELP enums")["results"][0]["fx"]


def test_see_effects_on_the_own_frame(root):
    ok(HEAD + "\nFX add all negative AMOUNT 1")
    rows = ok("FX list film --thumbs --at 1")["results"][0]["effects"]
    data = [base64.b64decode(e["picture"].split(",")[1]) for e in rows]
    pictures = [cv2.imdecode(np.frombuffer(d, np.uint8), 1) for d in data]
    assert len(pictures) == len(fx.listing("film")) and pictures[0].shape == (112, 200, 3)
    # The effect on trial replaces what lies over the whole picture.
    plain = cv2.resize(cv2.imread(str(root / "assets/p.png")), (200, 112))
    bars = pictures[[e["name"] for e in rows].index("letterbox")]
    assert np.abs(bars[30:80].astype(int) - plain[30:80]).mean() < 8 and bars[0].max() < 30
    sheet = ok("FX list light --sheet")["results"][0]["sheet"]
    a = cv2.imdecode(np.frombuffer(base64.b64decode(sheet.split(",")[1]), np.uint8), 1)
    assert a.shape[1] == 5 * 204
    assert run("PROJECT new empty 320x180 25fps\nFX list --thumbs")["status"] == "error"


def test_quick_preview_looks_the_same(root):
    ok(
        HEAD.replace("320x180", "640x360")
        + """
SET c BLUR 5 SCALE 1.1
MASK add c SHAPE circle RADIUS .4 FEATHER 14
TEXT add "Soft words" AS t SIZE 60 DUR 4 BOX #11223399 STROKE #ff0000 4 SHADOWS '["4,4,9,#00ff00ff"]'
SHAPE add star AS s ON T1 AT 0 DUR 4 COLOR #ffcc00 SCALE .3 X .8
FX add c bloom"""
    )
    full = frames(root, 1)[0]
    half = frames(root, 1, change=lambda p: shrink(p, 0.5))[0]
    assert half.shape[:2] == (180, 320)
    assert far(cv2.resize(full, (320, 180), interpolation=cv2.INTER_AREA), half) < 2.2
    from engine.export import export

    p = store.load(root / "project.hcut")["current"]
    n = export(p, root, root / "out/a.mp4", 0, 0.4, size=(320, 180), draft=True, audio=False)
    assert n == 10


def test_page(root, tmp_path):
    if not os.getenv("HC_BROWSER"):
        pytest.skip("Set HC_BROWSER to a Chromium executable")
    from playwright.sync_api import sync_playwright
    from test_interfaces import service

    ok(HEAD)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (
        service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)),
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(executable_path=os.environ["HC_BROWSER"], headless=True)
        page, errors = browser.new_page(viewport={"width": 1360, "height": 850}), []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()
        page.wait_for_selector(".clip")
        page.click("#effects")
        page.wait_for_selector(".fx img", timeout=30000)
        page.fill("#fxSearch", "snow")
        page.locator(".fx").first.click()
        page.wait_for_selector("#fxOn button", timeout=20000)
        page.fill("#fxSearch", "")
        page.screenshot(path=Path(os.getenv("HC_SHOTS", tmp_path)) / "effects.png")
        assert ok("INSPECT timeline")["results"][0]["clips"]["fx-all"]["fx"][0]["name"] == "snow"
        page.locator("#fxOn button").click()
        page.wait_for_selector("#fxOn button", state="detached", timeout=20000)
        assert "fx-all" not in ok("INSPECT timeline")["results"][0]["clips"]
        assert not errors, errors
        browser.close()
