"""Exact cut-outs, steady pictures, scopes, white balance, moving graphs and export in parts, on the page."""

import os

import cv2 as cv
import numpy as np
import pytest

from dsl.runner import run
from engine.model import folder
from footage import save, shot
from known import Face
from test_cutouts import moving
from test_page import now, opened, studio  # noqa: F401  The same server and browser

pytestmark = pytest.mark.skipif(not os.getenv("HC_BROWSER"), reason="Set HC_BROWSER to a Chromium executable")


@pytest.fixture(scope="module")
def films(studio):  # noqa: F811
    root = folder()
    im, al, at = moving(n=18)
    save(root / "assets/star.mp4", im)
    f = Face(1, 480, 270, 58.0)
    save(root / "assets/face.mp4", [f.draw(0.6 + i / 30)[0][:, :, ::-1] for i in range(14)])
    q = np.random.default_rng(4)
    save(root / "assets/shaky.mp4", list(shot(40, 6, (0, 0))) and [cv.warpAffine(a, np.float32([[1, 0, q.uniform(-6, 6)], [0, 1, q.uniform(-6, 6)]]), (320, 180), borderMode=cv.BORDER_REFLECT) for a in shot(40, 6, (0, 0))])
    return al, at


def desk(studio, film, size="480x270"):  # noqa: F811
    d = opened(studio, f'PROJECT new "Cut" {size} 30fps\nIMPORT {film} AS a\nCLIP add a ON V1 AT 0 AS s1')
    d.page.locator(".clip").first.click()
    d.until("selected==='s1'")
    d.page.evaluate("tab('clip',true)")
    return d


def done(d):
    assert not d.errors, d.errors
    d.page.context.close()


def at_picture(d, x, y):
    """Click on a place of the finished picture."""
    box = d.page.locator(".aim").bounding_box()
    d.page.mouse.move(box["x"] + 5, box["y"] + 5)
    d.page.mouse.click(box["x"] + x * box["width"], box["y"] + y * box["height"])


def test_click_on_a_thing_and_use_it(studio, films):  # noqa: F811
    al, at = films
    d = desk(studio, "star.mp4")
    page = d.page
    page.evaluate("goTo(4/30)")
    d.quiet()
    page.get_by_role("button", name="A thing…").click()
    page.keyboard.press("Escape")
    d.until("!document.querySelector('.aim')")
    page.get_by_role("button", name="A thing…").click()
    at_picture(d, *at[4])
    p = d.sees(lambda p: p.get("cuts"), 60)
    name = next(iter(p["cuts"]))
    assert p["cuts"][name]["spot"] == pytest.approx(at[4], abs=0.01) and p["cuts"][name]["at"] == pytest.approx(4 / 30, abs=0.002)
    page.locator(".cut").get_by_role("button", name="Look at the edge").click()
    d.until("$('sheetDialog').open&&$('sheetPicture').naturalWidth>300")
    page.click("#sheetClose")
    page.locator(".cut").get_by_role("button", name="Alone").click()
    d.sees(lambda p: p["clips"]["s1"].get("cutout") == name)
    page.locator(".cut").get_by_role("button", name="Alone").click()
    d.sees(lambda p: "cutout" not in p["clips"]["s1"])
    page.locator(".cut").get_by_role("button", name="Effect…").click()
    d.until("$('fxDialog').open", 60)
    assert page.input_value("#fxWhere") == "s1" and page.input_value("#fxInto") == "in " + name
    page.locator("#fxList .fx").filter(has_text="darkness").first.click()
    d.sees(lambda p: p["clips"]["s1"].get("fx", [{}])[0].get("in") == name)
    page.click("#fxClose")
    done(d)


def test_fire_in_the_eyes_with_two_clicks(studio, films):  # noqa: F811
    d = desk(studio, "face.mp4")
    page = d.page
    page.click("#effects")
    d.until("$('fxDialog').open", 60)
    page.select_option("#fxWhere", "s1")
    page.select_option("#fxInto", "in whites")
    page.evaluate("$('fxSpeed').value=1;$('fxSpeed').oninput()")
    assert page.inner_text("#fxPace") == "2"
    page.locator("#fxList .fx").filter(has_text="flames").first.click()
    p = d.sees(lambda p: p["clips"]["s1"].get("fx"), 90)
    row = p["clips"]["s1"]["fx"][0]
    assert row["name"] == "flames" and row["in"] == "whites" and row["speed"] == 2 and p["cuts"]["whites"]["what"] == "whites"
    page.click("#fxClose")
    done(d)


def test_steady_scopes_and_white_balance(studio, films):  # noqa: F811
    d = desk(studio, "shaky.mp4", "320x180")
    page = d.page
    page.get_by_label("Steady", exact=True).select_option("smooth")
    p = d.sees(lambda p: p["clips"]["s1"].get("steady"), 60)
    assert p["clips"]["s1"]["steady"]["mode"] == "smooth"
    d.until("$('status').textContent.includes('trembled')")
    page.get_by_label("Steady", exact=True).select_option("")
    d.sees(lambda p: "steady" not in p["clips"]["s1"])
    page.click("#tab-look")
    page.locator("summary", has_text="Measuring screens").click()
    d.until("document.querySelector('.scopes')?.naturalWidth>1000", 30)
    page.get_by_role("button", name="White balance").click()
    at_picture(d, 0.4, 0.5)
    d.until("/colour of the light|grey in reality|pure/.test($('status').textContent)", 30)
    done(d)


def test_a_moving_graph(studio, films):  # noqa: F811
    d = desk(studio, "star.mp4")
    page = d.page
    page.evaluate("selected=undefined;draw()")
    page.click("#designs")
    d.until("$('designDialog').open")
    page.select_option("#designName", "graph")
    page.fill("#designFields textarea", "Mon 3\nTue: 4,5\nWed 1200")
    page.select_option("#designFields select", "bar")
    page.locator("#designFields input[name=stands_out]").fill("Wed")
    page.click("#designSave")
    p = d.sees(lambda p: any(c["kind"] == "scene" for c in p["clips"].values()))
    k = next(k for k, c in p["clips"].items() if c["kind"] == "scene")
    counts = [r["count"]["to"] for r in p["scenes"][p["clips"][k]["scene"]]["layers"] if "count" in r]
    assert counts == [3, 4.5, 1200]
    done(d)


def test_export_in_parts(studio, films):  # noqa: F811
    d = desk(studio, "star.mp4")
    page = d.page
    page.click("#export")
    page.fill("#filename", "pieces.mp4")
    page.uncheck("#chip")
    page.check("#inParts")
    page.click("#save")
    d.until("!$('parts').hidden&&document.querySelectorAll('.pieces i').length>=1", 30)
    page.get_by_role("button", name="Finish the film").click()
    d.until("[...jobs.values()].some(j=>j.status==='done'&&j.url?.includes('pieces'))", 90)
    assert (folder() / "out/pieces.mp4").is_file() and page.locator("#parts").is_hidden()
    assert run("PARTS show")["results"][0] == dict(on=False)
    done(d)


def test_seven_seats_on_the_page(studio, films):  # noqa: F811
    d = desk(studio, "star.mp4")
    assert d.page.locator(".pips i").count() == 7
    d.page.click("#team")
    d.until("document.querySelectorAll('.seat[data-seat]').length===7")
    assert "Cutout" in d.page.inner_text("#crewSeats")
    done(d)
