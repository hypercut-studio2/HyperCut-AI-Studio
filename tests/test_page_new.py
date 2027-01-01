"""The very small timeline, effects on the beat, plays with time, measured colour and formulas, on the page."""

import os

import numpy as np
import pytest

from dsl.runner import run
from engine.model import folder
from footage import save, shot
from music import distance, song, store as keep
from test_page import now, opened, studio  # noqa: F401  The same server and browser

pytestmark = pytest.mark.skipif(not os.getenv("HC_BROWSER"), reason="Set HC_BROWSER to a Chromium executable")
FILM = """PROJECT new "Beats" 640x360 30fps
IMPORT walk.mp4 AS walk
IMPORT wall.mp4 AS wall
IMPORT beats.wav AS beats
CLIP add walk ON V1 AT 0 IN 1 OUT {a} AS a
CLIP add wall ON V1 AT {b} IN 1 OUT 3 AS b
CLIP add beats ON A1 AT 0 OUT 6 AS music"""


@pytest.fixture(scope="module")
def beats(studio):  # noqa: F811
    x, _, truth = song(121.0, start=0.27, seconds=9, seed=3)
    keep(folder() / "assets/beats.wav", x)
    save(folder() / "assets/dim.mp4", [np.uint8(f * 0.28) for f in shot(120, 21, (1, 0))])
    return truth


@pytest.fixture
def desk(studio, beats):  # noqa: F811
    cut = round((beats[4] + 0.07) * 30) / 30  # A little too late
    d = opened(studio, FILM.format(a=1 + cut, b=cut))
    d.cut = cut
    yield d
    assert not d.errors, d.errors
    d.page.context.close()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def go(d, t):
    d.page.evaluate(f"goTo({t})")
    d.quiet()


def looked(d):
    d.until("!!fine&&!fineBusy&&fine.revision===revision", 60)


def test_the_very_small_timeline(desk, beats):
    d, page = desk, desk.page
    go(d, d.cut)
    page.click("#fineOpen")
    looked(d)
    assert page.evaluate("fine.pictures.length") >= 29 and "one picture lasts 33.3 ms, 121 beats a minute" in page.inner_text("#fineSpan")
    chip = page.locator("#fineEdges .edge")
    assert chip.count() == 1 and chip.first.inner_text().startswith("+") and "good" not in chip.first.get_attribute("class")
    assert page.is_disabled("#fineMore")
    chip.first.click()
    assert "b begins at" in page.inner_text("#fineEdge") and "after the beat" in page.inner_text("#fineEdge") and page.is_enabled("#fineMore")
    page.click("#fineMore")
    p = d.sees(lambda p: abs(p["clips"]["b"]["at"] - d.cut - 0.01) < 1e-6)
    assert p["clips"]["a"]["dur"] == pytest.approx(d.cut + 0.01), "No hole"
    d.until("$('status').textContent.includes('Sound is exact')")
    looked(d)
    page.click("#fineBack")
    d.sees(lambda p: abs(p["clips"]["b"]["at"] - d.cut - 0.01 + 1 / 30) < 1e-6)
    looked(d)
    page.click("#fineSnap")
    p = d.sees(lambda p: distance(beats, [p["clips"]["b"]["at"]])[0] < 17)
    looked(d)
    d.until("document.querySelector('#fineEdges .edge').classList.contains('good')")
    box = chip.first.bounding_box()  # Pulled by hand, in steps of 0.01 s
    d.pull((box["x"] + 8, box["y"] + 8), (box["x"] + 8 + page.evaluate("$('fineView').clientWidth/(fine.end-fine.start)") * 0.1, box["y"] + 8))
    q = d.sees(lambda q: abs(q["clips"]["b"]["at"] - p["clips"]["b"]["at"] - 0.1) < 0.011)
    assert round(100 * (q["clips"]["b"]["at"] - p["clips"]["b"]["at"]), 4) % 1 == 0
    looked(d)
    page.locator("#fineNote .line", has_text="after the beat").get_by_role("button", name="Do it").click()
    d.sees(lambda p: distance(beats, [p["clips"]["b"]["at"]])[0] < 17)
    looked(d)
    go(d, 0.4)
    d.until("fine.start<=.4&&fine.end>=.4&&!fineBusy")
    page.click("#fineClose")
    assert not page.is_visible("#fine")
    page.locator("body").press("d")
    d.until("!$('fine').hidden")
    page.locator("body").press("d")
    d.until("$('fine').hidden")


def test_everything_on_the_beat_in_one_step(desk, beats):
    d, page = desk, desk.page
    ok('TEXT add "Hi" ON T1 AT 0.36 DUR 1 AS t')
    d.until("!!p.clips.t")
    page.click("#fineOpen")
    looked(d)
    page.click("#fineAll")
    p = d.sees(lambda p: distance(beats, [p["clips"]["b"]["at"], p["clips"]["t"]["at"]]).max() < 17)
    d.until("$('status').textContent.includes('edges moved')")
    page.click("#undo")
    q = d.sees(lambda q: q["clips"]["b"]["at"] != p["clips"]["b"]["at"])
    assert q["clips"]["b"]["at"] == pytest.approx(d.cut) and q["clips"]["t"]["at"] == pytest.approx(0.36)


def test_dragging_snaps_to_the_beats(desk, beats):
    d, page = desk, desk.page
    ok('SYNC beats\nTEXT add "Here" ON T1 AT 3 DUR 1 AS t')
    d.until("!!p.clips.t&&p.beats.length>5")
    box, scale = d.box("t"), page.evaluate("pps()")
    goal = beats[9]
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    d.pull((x, y), (x + (goal - 3) * scale + 4, y))  # Four pixels beside it
    p = d.sees(lambda p: p["clips"]["t"]["at"] != 3)
    assert abs(p["clips"]["t"]["at"] - goal) < 0.002


def test_effects_on_the_beat_and_plays_with_time(desk, beats):
    d, page = desk, desk.page
    d.clip("b").click()
    go(d, d.cut + 1)
    page.click("#effects")
    d.until("$('fxDialog').open", 60)
    page.locator("#fxGroups").get_by_role("button", name="On the beat").click()
    assert page.locator("#fxList .fx").count() >= 15
    page.locator("#fxList .fx", has_text="Punch").first.click()
    p = d.sees(lambda p: p["clips"]["b"].get("fx"))
    row = p["clips"]["b"]["fx"][0]
    assert row["name"] == "punch" and row["on"] == "beat" and distance(beats, np.array(row["hits"]) + p["clips"]["b"]["at"]).max() < 2
    page.locator("#fxGroups").get_by_role("button", name="Play with time").click()
    assert page.locator("#fxList .fx").count() == 12 and page.locator("#fxList .fx svg.bent").count() == 12
    page.locator("#fxList .fx", has_text="Rewind").first.click()
    p = d.sees(lambda p: p["clips"]["b"].get("plays"))
    play = p["clips"]["b"]["plays"][0]
    assert play["name"] == "rewind" and play["at"] == pytest.approx(1, abs=0.04)
    page.locator("#fxOn").get_by_role("button", name="rewind").click()
    d.sees(lambda p: not p["clips"]["b"].get("plays") and "remap" not in p["clips"]["b"])
    page.select_option("#fxWhere", "all")
    page.locator("#fxList .fx", has_text="Freeze").first.click()
    d.until("$('fxTarget').textContent.includes('Choose one clip')")
    page.click("#fxClose")
    page.click("#tab-clip")
    page.get_by_label("Play with time").select_option("velocity")
    d.sees(lambda p: p["clips"]["b"].get("plays", [{}])[0].get("name") == "velocity")
    page.get_by_label("Play with time").select_option("")
    d.sees(lambda p: not p["clips"]["b"].get("plays"))


def test_colour_is_measured_and_corrected(desk):
    d, page = desk, desk.page
    end = now()["clips"]["b"]["at"] + 2
    ok(f"IMPORT dim.mp4 AS dim\nCLIP add dim ON V1 AT {end} OUT 2 AS c")
    d.until("!!p.clips.c")
    d.clip("c").click()
    page.click("#tab-look")
    page.get_by_role("button", name="Correct automatically").click()
    p = d.sees(lambda p: p["clips"]["c"].get("exposure", 0) > 0.3)
    d.until("$('status').textContent.includes('too dark')")
    page.get_by_label("Make it look like another shot").select_option("b")
    d.sees(lambda q: q["clips"]["c"]["exposure"] != p["clips"]["c"]["exposure"])


def test_a_formula_from_the_page(desk):
    d, page = desk, desk.page
    go(d, 1)
    page.click("#designs")
    d.until("$('designDialog').open", 60)
    page.select_option("#designName", "formula")
    page.locator("#designFields [name=formula]").fill(r"\frac{a}{b}")
    page.locator("#designFields [name=writes_itself_in]").fill("0.7")
    page.click("#designSave")
    p = d.sees(lambda p: "formula" in p["clips"])
    layer = p["scenes"][p["clips"]["formula"]["scene"]]["layers"][0]
    assert layer["tex"] == r"\frac{a}{b}" and layer["write"]["time"] == 0.7
    d.until("!$('designDialog').open")
    assert d.clip("formula").bounding_box()["height"] > 20 and r"\frac{a}{b}" in d.clip("formula").inner_text()
    d.clip("formula").click()
    page.locator("#tex").fill(r"\sqrt{2")
    page.locator("#tex").press("Tab")
    d.until("$('status').textContent.includes('missing')")
    assert now()["scenes"][p["clips"]["formula"]["scene"]]["layers"][0]["tex"] == r"\frac{a}{b}"
    d.errors.clear()
    page.locator("#tex").fill(r"\sqrt{2}")
    page.locator("#tex").press("Tab")
    d.sees(lambda p: p["scenes"][p["clips"]["formula"]["scene"]]["layers"][0]["tex"] == r"\sqrt{2}")


def test_the_very_small_timeline_fits_a_phone(studio, beats):  # noqa: F811
    cut = round((beats[4] + 0.07) * 30) / 30
    d = opened(studio, FILM.format(a=1 + cut, b=cut), size=(390, 844), has_touch=True, is_mobile=True)
    d.page.evaluate(f"goTo({cut})")
    d.page.locator("#fineOpen").scroll_into_view_if_needed()
    d.page.tap("#fineOpen")
    looked(d)
    assert d.page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    d.page.locator("#fineEdges .edge").first.tap()
    d.page.tap("#fineSnap")
    d.sees(lambda p: distance(beats, [p["clips"]["b"]["at"]])[0] < 17)
    assert not d.errors, d.errors
    d.page.context.close()
