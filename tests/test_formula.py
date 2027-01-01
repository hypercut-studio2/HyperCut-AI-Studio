"""Formulas from text, and lines that are drawn partly or in thousands."""

import json
import cv2, numpy as np, pytest
from dsl.runner import run
from engine import formula, scene, store
from engine.model import folder
from engine.render import Renderer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


def draw(root, *times, p=None):
    r = Renderer(p or now(root), root)
    try:
        return [r.frame(t).copy() for t in times]
    finally:
        r.close()


def boxes(root, tex, size=100):
    """[left, top, right, bottom] of every sign, y downwards."""
    parts, box = formula.outlines(root, tex, size)
    rows = [np.vstack([p for p, _ in scene.flatten(d)]) for d in parts]
    return [(*p.min(0), *p.max(0)) for p in rows], box


def middle(b):
    return (b[1] + b[3]) / 2


def tall(b):
    return b[3] - b[1]


def test_powers_and_indices(root):
    (x, two, i), _ = boxes(root, "x^2_i")
    assert two[3] < middle(x) and tall(two) < 0.85 * tall(boxes(root, "2")[0][0]) and two[0] > x[0] and middle(i) > middle(x)
    (e, top, up), _ = boxes(root, "e^{x^2}")
    assert middle(up) < middle(top) < middle(e) and tall(up) < tall(boxes(root, "x^2")[0][1])
    same = [boxes(root, t)[1] for t in ("x_i^2", "x^2_i", "x_{i}^{2}")]
    assert same[0] == same[1] == same[2]


def test_fractions_and_roots(root):
    (a, b, line), _ = boxes(root, r"\frac{a}{b}")
    assert a[3] < line[1] < line[3] < b[1] and line[0] <= min(a[0], b[0]) and line[2] >= max(a[2], b[2]) and tall(line) < 8
    rows, _ = boxes(root, r"\sqrt{x}")
    sign, x = max(rows, key=tall), min(rows, key=tall)
    assert sign[1] < x[1] and sign[3] > x[3] - 2 and sign[0] < x[0] and sign[2] >= x[2]
    small, large = (max(tall(b) for b in boxes(root, t)[0]) for t in (r"\left( x \right)", r"\left( \frac{a}{b} \right)"))
    assert large > 1.5 * small


def test_limits(root):
    rows, _ = boxes(root, r"\sum_{n}^{N} x")
    total, x = rows[0], rows[-1]
    above, below = min(rows[1:3], key=middle), max(rows[1:3], key=middle)
    assert above[3] <= total[1] and below[1] >= total[3] and abs((above[0] + above[2]) - (total[0] + total[2])) < 60 and tall(total) > 1.5 * tall(x)
    rows, _ = boxes(root, r"\int_0^1 x")
    assert rows[1][0] > middle((0, rows[0][0], 0, rows[0][2])) and tall(rows[0]) > 1.6 * tall(rows[1])


def test_minus_is_a_sign_or_an_operation(root):
    wide = lambda t: boxes(root, t)[1][2] - boxes(root, t)[1][0]  # noqa: E731
    assert wide("a - b") > wide("a") + wide("b") + wide("-") + 30 and wide("-b") < wide("a - b") - wide("a") - 10


@pytest.mark.parametrize("tex", [
    r"e^{i\pi} + 1 = 0", r"\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}", r"\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}", r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
    r"\lim_{x \to 0} \frac{\sin x}{x} = 1", r"\nabla \times \vec{B} = \mu_0 \vec{J} + \mu_0\varepsilon_0 \frac{\partial \vec{E}}{\partial t}", r"i\hbar\frac{\partial}{\partial t}\psi = \hat{H}\psi",
    r"\sqrt[3]{x} \neq \dot{x} \leq \bar{x} \in \mathrm{abc} \cup \tilde{y}, \ddot{z} \; \underline{q}", r"f'(x) = \left\{ a \right| \quad \text{for } x > 0", "π r² ≈ 3·r²", r"a \\ b",
])  # fmt: skip
def test_everything_is_drawn(root, tex):
    parts, box = formula.outlines(root, tex, 60)
    assert len(parts) > 1 and box[0] < 0 < box[2] and box[1] < 0 < box[3] and all(d.startswith("M") and d.endswith("Z") for d in parts)


@pytest.mark.parametrize("tex,word", [
    (r"\frc{a}{b}", r"\frac"), ("x^{2", "'}' is missing"), ("a}b", "too many"), (r"\left( x", r"\right"), ("x^2^3", "Two powers"), ("", "empty"), (r"\sqrt", "missing"), (r"\alhpa", r"\alpha"), ("x" * 700, "600"), (r"\left x \right)", "bracket"),
])  # fmt: skip
def test_mistakes_say_what_and_where(root, tex, word):
    with pytest.raises(ValueError) as e:
        formula.outlines(root, tex, 60)
    assert word in str(e.value)


def test_a_formula_as_a_clip_that_writes_itself(root):
    ok('PROJECT new x 640x360 30fps\nPROJECT background #000000\n' + r'FORMULA add "e^{i\pi} + 1 = 0" ON T1 AT 0 DUR 3 AS f SIZE 70 WRITE 1.2 BACK 0.6')
    ink = lambda a: int((a[:, :, :3].max(axis=2) > 100).sum())  # noqa: E731
    at = [ink(a) for a in draw(root, 0, 0.3, 0.7, 1.3, 2.2, 2.7, 2.98)]
    assert at[0] < 40 and at[0] < at[1] < at[2] < at[3] == at[4] > at[5] > at[6]
    r = Renderer(now(root), root)
    c = now(root)["clips"]["f"]
    keys = [r.identity(c, t, t, 640, 360) for t in (0.5, 0.6, 1.5, 2.0)]
    r.close()
    assert keys[0] != keys[1] and keys[2] == keys[3]  # While it stands still it is drawn once
    ok(r'FORMULA set f "a^2 + b^2 = c^2" COLOR #ffcc00 WRITE 0')
    a, b = draw(root, 0, 1)
    assert ink(a) == ink(b) > 0 and a[:, :, 2].max() < 80
    seen = ok("INSPECT timeline")["results"][0]["clips"]["f"]["formula"]
    assert seen["tex"] == "a^2 + b^2 = c^2" and seen["fill"] == "#ffcc00"
    ok("UNDO")
    assert now(root)["scenes"]["f"]["layers"][0]["tex"].startswith("e^")


def test_a_wide_formula_fits_and_wrong_ones_are_refused(root):
    ok("PROJECT new x 640x360 30fps")
    r = ok(r'FORMULA add "a + b + c + d + e + f + g + h + i + j + k + l = 0" AS f SIZE 90')
    assert any(w["code"] == "fitted" for w in r["warnings"])
    d = now(root)["scenes"]["f"]["layers"][0]
    assert d["box"][2] - d["box"][0] <= 0.91 * 640
    for line, word in ((r'FORMULA add "\frac{1}{2" AS g', "missing"), ('FORMULA dance f', "form"), ('FORMULA set nobody "x"', "nobody"), ('FORMULA add "x" AS h ALIGN up', "ALIGN")):
        e = run(line)
        assert e["status"] == "error" and word in e["error"], e


def test_a_formula_inside_a_scene(root):
    doc = {"size": [640, 360], "layers": [{"id": "g", "type": "group", "children": [{"id": "f", "type": "formula", "tex": r"\frac{1}{2}", "size": 90, "x": 320, "y": 180, "fill": "#ffffff", "stroke": "#ff0000", "width": 2, "trim": {"keys": [[0, 0], [1, 1]]}}]}]}
    r = run([dict(command="PROJECT", args=["new", "x", "640x360", "30fps"]), dict(command="PROJECT", args=["background", "#000000"]), dict(command="SCENE", args=["define", "s", json.dumps(doc)]), dict(command="SCENE", args=["add", "s", "ON", "V1", "AT", "0", "DUR", "2", "AS", "c"])])
    assert r["status"] == "ok", r
    first = now(root)["scenes"]["s"]["layers"][0]["children"][0]["parts"]
    assert len(first) == 3 and far(*draw(root, 0.1, 0.9)) > 0.1  # The outline draws itself
    ok('SCENE set s layers.g.children.f.tex "x^2"')
    assert len(now(root)["scenes"]["s"]["layers"][0]["children"][0]["parts"]) == 2
    e = run('SCENE set s layers.g.children.f.tex "x^"')
    assert e["status"] == "error" and "missing" in e["error"]


def far(a, b):
    return float(np.abs(a[:, :, :3].astype(int) - b[:, :, :3]).mean())


# ---------------------------------------------------------------- lines


def one_line(trim, width=6):
    return {"size": [320, 180], "layers": [{"id": "l", "type": "path", "d": "M20 90 L300 90", "stroke": "#ffffff", "width": width, "trim": trim}]}


@pytest.mark.parametrize("trim,end", [(0.5, 160), ([0, 0.5], 160), ({"keys": [[0, 0], [1, 0.5, "linear"]]}, 160), ({"keys": [[0, [0, 0]], [1, [0, 0.5], "linear"]]}, 160), ({"expr": "t*0.5"}, 160), ([0.25, 0.75], 230)])
def test_part_of_a_line_as_one_number_or_two(root, trim, end):
    """Both AI apps ran into this: one number was refused only when a picture was drawn."""
    r = run([dict(command="PROJECT", args=["new", "x", "320x180", "30fps"]), dict(command="PROJECT", args=["background", "#000000"]), dict(command="SCENE", args=["define", "s", json.dumps(one_line(trim))]), dict(command="SCENE", args=["add", "s", "ON", "V1", "AT", "0", "DUR", "2", "AS", "c"])])
    assert r["status"] == "ok", r
    x = np.nonzero(draw(root, 1.0)[0][:, :, 0].max(axis=0) > 128)[0]
    assert abs(x.max() - end) < 6


@pytest.mark.parametrize("trim", ["half", [0, 1, 2], True, {"keys": [[0, 0], [1, [0, 1]]]}, ["a", "b"]])
def test_a_wrong_part_is_refused_at_once(root, trim):
    r = run([dict(command="SCENE", args=["define", "s", json.dumps(one_line(trim))])])
    assert r["status"] == "error" and "trim" in r["error"], r


def test_thousands_of_corners(root):
    """A dragon curve of order 12 has 4097 points and turns at each of them."""
    way, p, at = [1], [(0, 0)], np.array([0.0, 0.0])
    for _ in range(12):
        way = way + [1] + [-w for w in reversed(way)] if len(way) > 1 or way == [1] else way
    d = np.array([1.0, 0.0])
    for w in way[:4096]:
        at = at + d
        p.append(tuple(at))
        d = np.array([-w * d[1], w * d[0]])
    p = np.array(p)
    p = (p - p.min(0)) / np.ptp(p, axis=0).max() * 300 + 10
    doc = {"size": [320, 320], "layers": [{"id": "l", "type": "path", "d": "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in p), "stroke": "#ffffff", "width": 2.4}]}
    r = run([dict(command="PROJECT", args=["new", "x", "320x320", "30fps"]), dict(command="PROJECT", args=["background", "#000000"]), dict(command="SCENE", args=["define", "s", json.dumps(doc)]), dict(command="SCENE", args=["add", "s", "ON", "V1", "AT", "0", "DUR", "1", "AS", "c"])])
    assert r["status"] == "ok", r
    assert draw(root, 0.5)[0][:, :, 0].mean() > 20


def fan(n=180, width=1.8):
    """The times table of three on a circle: many thin lines in one shape."""
    a = np.arange(n) * 2 * np.pi / n
    x, y = 960 + 480 * np.cos(a), 540 + 480 * np.sin(a)
    d = " ".join(f"M{x[k]:.1f} {y[k]:.1f} L{x[3 * k % n]:.1f} {y[3 * k % n]:.1f}" for k in range(1, n) if 3 * k % n != k)
    return {"size": [1920, 1080], "layers": [{"id": "l", "type": "path", "d": d, "stroke": "#ffffff", "width": width}]}


def test_many_thin_lines_look_the_same_when_drawn_small(root):
    """They turned into a flat grey area, in previews and in VERIFY, which then called good films damaged."""
    from engine.draft import shrink

    r = run([dict(command="PROJECT", args=["new", "x", "1920x1080", "30fps"]), dict(command="PROJECT", args=["background", "#000000"]), dict(command="SCENE", args=["define", "s", json.dumps(fan())]), dict(command="SCENE", args=["add", "s", "ON", "V1", "AT", "0", "DUR", "1", "AS", "c"])])
    assert r["status"] == "ok", r
    p = now(root)
    full = cv2.resize(draw(root, 0.5)[0], (360, 202), interpolation=cv2.INTER_AREA)
    small = draw(root, 0.5, p=shrink(p, 360 / 1920))[0]
    blocks = lambda a: cv2.blur(a[:, :, 0].astype(np.float32), (14, 14))  # noqa: E731
    assert np.abs(blocks(full) - blocks(small)).max() < 34 and abs(full[:, :, 0].mean() - small[:, :, 0].mean()) < 2


def test_verify_believes_a_good_file_and_still_finds_a_wrong_one(root):
    script = [dict(command="PROJECT", args=["new", "x", "1920x1080", "30fps"]), dict(command="PROJECT", args=["background", "#000000"]), dict(command="SCENE", args=["define", "s", json.dumps(fan(width=1.2))]), dict(command="SCENE", args=["add", "s", "ON", "V1", "AT", "0", "DUR", "0.4", "AS", "c"]), dict(command="EXPORT", args=["a.mp4"])]
    assert run(script)["status"] == "ok"
    row = next(c for c in ok("VERIFY a.mp4")["results"][0]["checks"] if c["check"] == "pictures_match")
    assert row["status"] == "PASS" and row["evidence"]["largest_difference"]["area"] < 45, row
    ok("SET c ROTATION 45")
    row = next(c for c in ok("VERIFY a.mp4")["results"][0]["checks"] if c["check"] == "pictures_match")
    assert row["status"] == "FAIL" and row["evidence"]["drawn_again_in_full_size"] > 0, row
