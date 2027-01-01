"""CHART, numbers that count, and the newer motion and speed curves."""

import json

import cv2 as cv
import numpy as np
import pytest

from dsl.charts import KINDS, nice, read
from dsl.runner import run
from engine import curves, model, scene
from engine.store import load

NEW = "PROJECT new g 640x360 30fps\n"
DATA = {
    "column": '{"Mon":3,"Tue":5,"Wed":8}',
    "bar": '{"Walking":42,"Cycling":31,"Car":9}',
    "line": '{"Jan":12,"Feb":18,"Mar":15,"Apr":27}',
    "area": '{"2021":1.2,"2022":2.8,"2023":2.1}',
    "pie": '{"Rent":45,"Food":25,"Other":30}',
    "donut": '{"Solar":320,"Wind":410}',
    "number": '{"steps":3650000}',
    "progress": '{"done":73}',
    "race": '{"2021":{"A":3,"B":6},"2022":{"A":9,"B":7}}',
}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return tmp_path


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def project(root):
    return load(root / "project.hcut")["current"]


def picture(root, t, name="x.png"):
    ok(f"FRAME {t} {name}")
    return cv.imread(str(root / "out" / name)).astype(int)


def layers(root, k):
    return project(root)["scenes"][k]["layers"]


def test_every_kind_of_chart_draws_itself(root):
    assert set(DATA) == set(KINDS)
    ok(NEW + "\n".join(f"CHART add {k} '{v}' ON T1 AT {i * 4} DUR 4 AS c{i} TITLE \"A title\"" for i, (k, v) in enumerate(DATA.items())))
    for i, k in enumerate(DATA):
        a, b, c = (picture(root, i * 4 + u) for u in (0.3, 1.0, 3.4))
        assert np.abs(b - a).max() > 60 and np.abs(c - b).max() > 40, k
        assert (c.max(2) > 180).mean() > 0.002, k


def test_the_length_of_a_column_is_its_number(root):
    ok(NEW + "CHART add column '{\"a\":2,\"b\":4,\"c\":8}' ON T1 AT 0 DUR 4 AS c COLOR #00ff00 BACK #000000")
    got = picture(root, 3.5)
    green = (got[..., 1] > 200) & (got[..., 0] < 60) & (got[..., 2] < 60)
    n, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(green))
    high = [h for x, y, w, h, area in sorted(stats[1:].tolist()) if area > 60]
    assert len(high) == 3 and abs(high[2] / high[0] - 4) < 0.12 and abs(high[1] / high[0] - 2) < 0.08


def test_the_share_of_a_pie_is_its_number(root):
    ok(NEW + "CHART add pie '{\"a\":25,\"b\":75}' ON T1 AT 0 DUR 4 AS c COLOR #00ff00 HIGHLIGHT a BACK #000000 INK #ff0000")
    got = picture(root, 3.5)
    green = ((got[..., 1] > 200) & (got[..., 2] < 60)).sum()
    quiet = ((got[..., 2] > 50) & (got[..., 2] < 110) & (got[..., 1] < 40)).sum()
    assert abs(green / (green + quiet) - 0.25) < 0.02


def test_numbers_count(root):
    count = scene.counted
    assert count(dict(to=1234567.8, time=1), 9) == "1,234,568"
    assert count(dict(to=1234.5, decimals=1, group=".", point=","), 9, "{} €") == "1.234,5 €"
    assert count(dict([("from", 10), ("to", 20), ("time", 2), ("feel", "linear")]), 1.0) == "15"
    assert count(dict(to=-0.4), 9) == "0" and count(dict(to=-4), 9) == "-4"
    assert count(dict(keys=[[0, 0], [1, 10], [2, 0]]), 1.5) == "5"
    doc = dict(size=[640, 360], duration=2, layers=[dict(id="n", type="text", text="{} km", x=320, y=180, size=90, count=dict(to=80, time=1))])
    ok(NEW + f"SCENE define s '{json.dumps(doc)}'\nSCENE add s ON V1 AT 0 DUR 2 AS s1")
    a, b, c = (picture(root, t) for t in (0.2, 1.2, 1.8))
    assert np.abs(a - b).max() > 100 and np.array_equal(b, c)
    for bad in (dict(to="a"), dict(at=0), dict(to=4, decimals=9), dict(keys=[[1, 0], [0, 4]]), dict(to=4, feel="odd"), dict(to=4, colour="red"), dict(to=True)):
        doc["layers"][0]["count"] = bad
        assert run(f"SCENE define s '{json.dumps(doc)}'")["status"] == "error", bad


def test_numbers_come_from_a_file(root):
    (root / "assets").mkdir(exist_ok=True)
    (root / "assets/a.csv").write_text("name,sales\nAnna,3\nBen,4.5\n", encoding="utf-8")
    (root / "assets/b.csv").write_text("Name;2021;2022\nAnna;3,5;4\nBen;1;9,25\n", encoding="utf-8-sig")
    (root / "assets/c.csv").write_text("Anna,3\nBen,4%\n", encoding="utf-8")
    assert read("a.csv", root) == ([("Anna", 3.0), ("Ben", 4.5)], None)
    assert read("assets/b.csv", root) == ([("Anna", [3.5, 4.0]), ("Ben", [1.0, 9.25])], ["2021", "2022"])
    assert read("c.csv", root) == ([("Anna", 3.0), ("Ben", 4.0)], None)
    ok(NEW + "CHART add race b.csv ON T1 AT 0 DUR 3 AS r\nCHART add bar a.csv ON T1 AT 3 DUR 3 AS b")
    a, b = picture(root, 0.4), picture(root, 2.8)
    assert np.abs(a - b).max() > 100


def test_mistakes_are_explained(root):
    ok(NEW)
    for text, word in {
        "CHART": "form",
        "CHART add colum '{\"a\":1}'": "colum",
        "CHART add bar nothing.csv": "nothing.csv",
        "CHART add bar 'abc'": "understood",
        "CHART add bar '{}'": "no numbers",
        "CHART add bar '{\"a\":-3}'": "below 0",
        "CHART add pie '{\"a\":0}'": "above 0",
        "CHART add progress '{\"a\":140}'": "100",
        "CHART add race '{\"a\":1}'": "moments",
        "CHART add bar '{\"2021\":{\"A\":3}}'": "race",
        "CHART add bar '{\"a\":1}' HIGHLIGHT b": "'b'",
        "CHART add bar ../../secret.csv": "",
        "CHART add number '{\"a\":1,\"b\":2}'": "at most",
        "CHART add bar '{\"a\":1}' COLOR nocolour": "",
    }.items():
        r = run(text)
        assert r["status"] == "error" and word in r["error"], (text, r["error"])
    assert not project(root)["clips"]


def test_round_numbers_for_the_lines():
    for top, want in ((8, (8, 2)), (41, (60, 20)), (8.3, (10, 2.5)), (1, (1, 0.25)), (0.7, (0.8, 0.2)), (999, (1000, 250)), (0, (1, 0.25))):
        assert nice(top) == pytest.approx(want), top
    for top in np.random.default_rng(1).uniform(0.001, 1e6, 300):
        high, step = nice(top)
        assert high >= top - 1e-6 * top and 1 <= high / step <= 6


def test_a_chart_on_any_canvas_stays_inside(root):
    for size in ("1080x1920", "1080x1080", "640x360", "1920x800"):
        ok(f"PROJECT new g {size} 30fps\nCHART add bar '{{\"A rather long name\":4,\"B\":12000}}' ON T1 AT 0 DUR 4 AS c TITLE \"A title that is long enough to need the whole width of it\" UNIT \" km\"")
        w, h = map(int, size.split("x"))
        got = picture(root, 3.5)
        bright = np.argwhere(got.max(2) > 130)
        (y0, x0), (y1, x1) = bright.min(0), bright.max(0)
        assert x0 > 0.03 * w and x1 < 0.97 * w and y0 > 0.02 * h and y1 < 0.98 * h, size


def test_speed_curves_never_stand_still(root):
    for name, values in model.RAMPS.items():
        rows = curves.smooth([[i / (len(values) - 1), v, "linear"] for i, v in enumerate(values)], "flow")
        y = np.array([model.evaluate(rows, u) for u in np.linspace(0, 1, 2001)])
        speed = np.diff(y) * 2000
        assert y[0] == 0 and y[-1] == 1 and speed.min() > 0.02, name
        assert np.abs(np.diff(speed)).max() < 0.12 * speed.max(), name  # No jump in speed


def test_new_motion_curves():
    for n in [*model.CURVES, *model.FORMS]:
        assert model.ease(0, n) == 0 and model.ease(1, n) == 1
        assert all(-0.5 < model.ease(x, n) < 1.5 for x in np.linspace(0, 1, 101)), n
    assert model.ease(0.5, "linger") == pytest.approx(0.5, abs=1e-6)
    assert [model.ease(x, "steps") for x in (0.1, 0.2, 0.5, 0.99)] == pytest.approx([0, 1 / 6, 0.5, 5 / 6])
    assert model.ease(0.3, "bounce-in") == pytest.approx(1 - model.ease(0.7, "bounce"))
