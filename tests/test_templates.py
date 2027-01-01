import json
import numpy as np, pytest
from PIL import ImageColor
from dsl.runner import run
from engine import fonts, store, template
from engine.model import folder
from engine.render import Renderer

SIZES = ["1920x1080", "1080x1920", "1080x1080", "640x360"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    yield folder()
    fonts.SHELVES.clear()


def ok(command, **k):
    r = run(command, **k)
    assert r["status"] == "ok", r
    return r


def state(root):
    return store.load(root / "project.hcut")["current"]


def picture(root, t):
    r = Renderer(state(root), root)
    try:
        return r.frame(t)[:, :, :3].copy()
    finally:
        r.close()


def ink(a):
    """Box of the pixels that differ from the corner."""
    ys, xs = np.nonzero(np.abs(a.astype(int) - a[0, 0]).max(axis=2) > 60)
    return xs.min(), ys.min(), xs.max(), ys.max()


@pytest.mark.parametrize("size", SIZES)
def test_every_design_fits_every_canvas(root, size):
    w, h = map(int, size.split("x"))
    long = "A rather long line of words that nobody shortened"
    s = f"PROJECT new x {size} 25fps\n"
    for i, (name, doc) in enumerate(template.builtin().items()):
        words = {k: long for k, f in doc["fields"].items() if f["type"] == "text"}
        words.pop("price", None)
        s += f"TEMPLATE add {name} ON V1 AT {i * 4} DUR 4 AS c{i} WITH '{json.dumps(words)}'\n"
    ok(s)
    for i, name in enumerate(template.builtin()):
        a = picture(root, i * 4 + 2.6)
        x0, y0, x1, y1 = ink(a)
        assert x0 > 0.03 * w and x1 < 0.97 * w and y0 > 0.03 * h and y1 < 0.97 * h, name


INK = "#101114"  # The words, on light paper


def like(a, color, near=14):
    """Pixels that have this colour."""
    return np.abs(a.astype(int) - ImageColor.getrgb(color)).max(axis=2) < near


def branded(a, accent, others):
    """The title at 640 x 360 as this brand must look: its line, its tint and the words."""
    h, w = a.shape[:2]
    line = like(a, accent)[215:223, 260:380]  # Under the headline
    assert line.sum() > 120, "accent line"
    for other in others:
        if other != INK:
            assert like(a, other).sum() == 0, "colour of another brand"
    words = like(a, INK)[158:200]
    ys, xs = np.nonzero(words)
    assert words.mean() > 0.08 and xs.min() < 0.27 * w and xs.max() > 0.72 * w, "headline"
    # The soft light behind the words leans towards the accent. The corners stay paper.
    middle, tone = a[100:140, 200:440].reshape(-1, 3).mean(axis=0), np.array(ImageColor.getrgb(accent))
    want = 255 - 0.13 * (255 - tone)
    assert np.abs(middle - want).max() < 8, ("tint", middle, want)
    assert a[:4, :4].min() > 250, "paper"


def test_brand_check_is_not_satisfied_by_a_pixel(root):
    ok("""PROJECT new x 640x360 25fps
BRAND set a '{"accent":"#ff5a3c","paper":"#ffffff"}'
TEMPLATE add title ON V1 AT 0 DUR 4 AS t BRAND a""")
    a = picture(root, 2)
    branded(a, "#ff5a3c", ["#2a6cff"])
    for change in ("pixel", "words", "line", "wrong"):
        b = a.copy()
        if change == "pixel":
            b[3, 3, 0] ^= 61
        if change == "words":
            b[158:200] = a[150:151]
        if change == "line":
            b[214:224] = a[205:206]
        accent = "#ff5a3c" if change in ("words", "line") else "#2a6cff"
        with pytest.raises(AssertionError):
            branded(b, accent, ["#ff5a3c"] if accent != "#ff5a3c" else [])


def test_one_design_three_brands(root):
    looks = dict(a="#ff5a3c", b="#2a6cff", c="#101114")
    s = "PROJECT new x 640x360 25fps\n"
    for k, accent in looks.items():
        s += f"""BRAND set {k} '{{"accent":"{accent}","paper":"#ffffff"}}'\n"""
    ok(s + "TEMPLATE add title ON V1 AT 0 DUR 4 AS t BRAND a")
    seen = [picture(root, 2)]
    for k in "bc":
        ok(f"TEMPLATE fill t BRAND {k}")
        seen.append(picture(root, 2))
    for k, a in zip(looks, seen):
        branded(a, looks[k], [v for v in looks.values() if v != looks[k]])
    ok("""BRAND set c '{"accent":"#00aa55","paper":"#ffffff"}'""")  # The design follows its brand
    branded(picture(root, 2), "#00aa55", looks.values())
    ok("UNDO")
    assert np.array_equal(picture(root, 2), seen[-1])
    r = run("BRAND drop c")
    assert r["code"] == "in_use"


def test_accent_like_the_paper_stays_readable(root):
    assert template.over("#fefefe", "#ffffff") == "#101114"
    assert template.over("#ff0000", "#ffffff") == "#ff0000"


def test_design_follows_canvas_and_length(root):
    ok(
        "PROJECT new x 640x360 25fps\nTEMPLATE add title ON V1 AT 0 DUR 4 AS t "
        """WITH '{"headline":"Seven words that need a second line"}'"""
    )
    wide = ink(picture(root, 2))
    ok("PROJECT resize 360x640")
    tall = ink(picture(root, 2))
    assert tall[3] - tall[1] > 1.4 * (wide[3] - wide[1])
    assert state(root)["scenes"]["t"]["size"] == [1080, 1920]
    ok("BRIEF set '{\"safe_area\":0.2}'\nSOCIAL reel")
    x0, _, x1, _ = ink(picture(root, 2))
    assert x0 >= 0.19 * 1080 and x1 <= 0.81 * 1080


def test_copies_and_splits_are_independent(root):
    ok("PROJECT new x 640x360 25fps\nTEMPLATE add title ON V1 AT 0 DUR 4 AS t")
    before = picture(root, 3)
    ok("CLIP split t AT 2 AS u")
    assert np.array_equal(picture(root, 3), before)
    ok("""TEMPLATE fill u '{"headline":"Other words"}'""")
    p = state(root)
    assert p["clips"]["t"]["scene"] != p["clips"]["u"]["scene"]
    assert np.array_equal(picture(root, 1.9), picture(root, 1.9))
    texts = {k: json.dumps(p["scenes"][p["clips"][k]["scene"]]) for k in "tu"}
    assert "Other words" in texts["u"] and "Other words" not in texts["t"]
    ok("CLIP lift u")
    ok("MARKER m AT 1")
    assert len(state(root)["scenes"]) == 1


def test_trimmed_design_still_closes(root):
    ok("PROJECT new x 640x360 25fps\nTEMPLATE add quote ON V1 AT 1 DUR 6 AS t")
    ok("CLIP trim t 2 5")
    assert state(root)["scenes"]["t"]["duration"] == 3
    shown = lambda t: np.abs(picture(root, t).astype(int) - picture(root, t)[0, 0]).max()
    assert shown(4) > 100 and shown(4.96) < 40


def test_grouped_designs_keep_working(root):
    ok(
        """PROJECT new x 640x360 25fps
BRAND set a '{"accent":"#ff0000"}'
TEMPLATE add title ON V1 AT 0 DUR 4 AS t BRAND a"""
    )
    alone = picture(root, 2)
    ok("COMPOUND box ON V1 t")
    assert np.array_equal(picture(root, 2), alone)
    ok("""BRAND set a '{"accent":"#0000ff"}'""")
    assert np.abs(picture(root, 2).astype(int) - alone).max() > 60
    ok("""NESTED box TEMPLATE fill t '{"headline":"Inside"}'""")
    inner = state(root)["clips"]["box"]["sequence"]
    assert "Inside" in json.dumps(inner["scenes"])


def test_extreme_canvas(root):
    ok("TEMPLATE add title ON V1 AT 0 DUR 4 AS t\nPROJECT resize 2000x200")
    x0, y0, x1, y1 = ink(picture(root, 2))
    assert 0 < y0 and y1 < 199


def test_words_are_taken_literally(root):
    words = """{accent} {"=":"W"} <b> "quoted" """.strip()
    args = ["add", "title", "ON", "V1", "AS", "t", "WITH", json.dumps(dict(headline=words))]
    ok([dict(command="TEMPLATE", args=args)])
    assert words in json.dumps(state(root)["scenes"]["t"], ensure_ascii=False).replace('\\"', '"')


def test_check_reads_the_words(root):
    r = ok(
        """TEMPLATE add title ON V1 AT 0 DUR 4 AS t WITH '{"headline":"Big sale"}'
BRIEF set '{"text":[{"text":"big sale"}]}'
CHECK"""
    )
    assert r["results"][-1]["passed"]


@pytest.mark.parametrize(
    "command,word",
    [
        ("TEMPLATE add titel ON V1 AS t", "titel"),
        ("""TEMPLATE add title ON V1 AS t WITH '{"headlin":"x"}'""", "headlin"),
        ("""TEMPLATE add title ON V1 AS t WITH '{"accent":"blurple"}'""", "accent"),
        ("""TEMPLATE add offer ON V1 AS t WITH '{"picture":"gone"}'""", "picture"),
        ("""TEMPLATE add title ON V1 AS t WITH '{"headline":5}'""", "headline"),
        ("TEMPLATE add title ON V1 AS t BRAND none", "none"),
        ("""TEMPLATE add title ON V1 AS t WITH '["x"]'""", "object"),
        (
            """TEMPLATE add lower-third ON V1 AS t WITH '{"name":"%s"}'""" % ("long " * 60),
            "too long",
        ),
        ("""BRAND set a '{"accent":"blurple"}'""", "accent"),
        ("TEMPLATE fill x", "x"),
    ],
)
def test_mistakes_name_the_culprit(root, command, word):
    r = run(command)
    assert r["status"] == "error" and word in r["error"], r


def test_own_template(root):
    doc = dict(
        about="A badge",
        fields=dict(label=dict(type="text", default="New"), size=dict(type="number", default=90)),
        scene=dict(
            layers=[
                dict(id="disc", type="ellipse", x={"=": "W/2"}, y={"=": "H/2"}, rx={"=": "label_w/2+40"}, fill="#ffffff"),
                dict(id="label", type="text", text="{label}", size={"=": "size"}, fit=[600, 200], x={"=": "W/2"}, y={"=": "H/2"}, fill="#000000"),
            ]
        ),
    )
    (root / "assets/badge.json").write_text(json.dumps(doc))
    ok("PROJECT new x 640x360 25fps\nTEMPLATE load badge.json AS badge\nTEMPLATE add badge ON V1 AS b")
    small = ink(picture(root, 1))
    ok("""TEMPLATE fill b '{"label":"Much wider"}'""")
    wide = ink(picture(root, 1))
    assert wide[2] - wide[0] > 1.5 * (small[2] - small[0])
    assert run("TEMPLATE drop badge")["code"] == "in_use"
    assert any(t["name"] == "badge" for t in ok("TEMPLATE list")["results"][0]["templates"])
    doc["scene"]["layers"][0]["x"] = {"=": "nowhere"}
    r = run([dict(command="TEMPLATE", args=["define", "bad", json.dumps(doc)])])
    assert r["code"] == "invalid_template" and "nowhere" in r["error"]
