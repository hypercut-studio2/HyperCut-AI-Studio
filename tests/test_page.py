"""What people do on the page, in a real browser and under the page's real security policy."""

import json
import os
import socket
import time

import pytest

from dsl.runner import run
from engine.model import ff, folder
from engine.store import steady
from footage import clicks, save, shot

pytestmark = pytest.mark.skipif(not os.getenv("HC_BROWSER"), reason="Set HC_BROWSER to a Chromium executable")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """One server and one browser for all tests of this file. Each test starts a new project."""
    from playwright.sync_api import sync_playwright
    from test_interfaces import service

    old = os.environ.get("HC_HOME")
    os.environ["HC_HOME"] = str(tmp_path_factory.mktemp("page") / "studio")
    os.environ.pop("HC_TOKEN", None)
    a = folder() / "assets"
    save(a / "walk.mp4", shot(180, 5, (1, 0), [(40, 80, 1.2, 0, 24)]), clicks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 6))
    save(a / "wall.mp4", shot(150, 9, (0, 1)), clicks([1, 2, 3, 4], 5))
    ff("-f", "lavfi", "-i", "sine=f=220:r=48000:d=12", "-af", "volume=0.4", a / "song.wav")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)), sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["HC_BROWSER"], headless=True)
        yield browser, f"http://127.0.0.1:{port}"
        browser.close()
    if old is None:
        os.environ.pop("HC_HOME", None)
    else:
        os.environ["HC_HOME"] = old


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def now():
    return json.loads(steady(folder() / "project.hcut"))["current"]  # The app may be saving at this moment


FILM = """PROJECT new "Desk" 640x360 30fps
IMPORT walk.mp4 AS walk
IMPORT wall.mp4 AS wall
IMPORT song.wav AS song
CLIP add walk ON V1 AT 0 IN 1 OUT 3 AS a
CLIP add wall ON V1 AT 2 IN 1 OUT 3 AS b
CLIP add walk ON V1 AT 4 IN 3 OUT 5 AS c
CLIP add song ON A1 AT 0 OUT 6 AS music VOLUME .5
TEXT add "On b" ON T1 AT 2.5 DUR 1 AS tb SIZE 60 POS 50%,30%"""


class Desk:
    """A page with helpers. Expressions are evaluated from outside, as the policy forbids eval inside."""

    def __init__(self, page):
        self.page, self.errors = page, []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)

    def until(self, expression, wait=25):
        stop = time.monotonic() + wait
        while True:
            value = self.page.evaluate(expression)
            if value:
                return value
            assert time.monotonic() < stop, f"{expression} | status: {self.page.inner_text('#status')}"
            self.page.wait_for_timeout(60)

    def quiet(self):
        self.until("busy===0&&!drawing")

    def clip(self, k):
        return self.page.locator(f'[data-clip="{k}"]')

    def box(self, k):
        return self.clip(k).bounding_box()

    def pull(self, start, end, steps=8):
        m = self.page.mouse
        m.move(*start)
        m.down()
        m.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=steps)
        m.move(*end, steps=steps)
        m.up()

    def sees(self, check, wait=25):
        """The saved project fulfils something."""
        stop = time.monotonic() + wait
        while True:
            p = now()
            try:
                if check(p):
                    return p
            except (KeyError, IndexError):
                pass
            assert time.monotonic() < stop, (self.page.inner_text("#status"), p["clips"])
            self.page.wait_for_timeout(60)


def opened(studio, script=FILM, size=(1366, 768), **context):
    browser, url = studio
    ok(script)
    ctx = browser.new_context(viewport=dict(width=size[0], height=size[1]), service_workers="block", **context)
    d = Desk(ctx.new_page())
    d.page.goto(url)
    d.page.get_by_text("Connected").wait_for(timeout=60000)
    d.quiet()
    return d


@pytest.fixture
def desk(studio):
    d = opened(studio)
    yield d
    assert not d.errors, d.errors
    d.page.context.close()


def starts(p, *names):
    return [round(p["clips"][k]["at"], 3) for k in names]


def test_drag_a_file_from_the_library_into_the_film(desk):
    desk.page.locator('.asset[data-file="wall.mp4"]').drag_to(desk.page.locator('[data-track="V1"] .lane'), target_position=dict(x=desk.box("c")["x"] + desk.box("c")["width"] + 30 - desk.page.locator('[data-track="V1"] .lane').bounding_box()["x"], y=20))
    p = desk.sees(lambda p: "wall" in p["clips"])
    assert p["clips"]["wall"]["track"] == "V1" and 6 <= p["clips"]["wall"]["at"] < 7
    # Music never lands among the pictures
    desk.page.locator('.asset[data-file="song.wav"]').drag_to(desk.page.locator('[data-track="V1"] .lane'), target_position=dict(x=300, y=20))
    p = desk.sees(lambda p: "song" in p["clips"])
    assert p["clips"]["song"]["track"] == "A1"


def test_with_close_gaps_a_file_goes_between_two_shots(desk):
    desk.page.click("#ripple")
    b, lane = desk.box("b"), desk.page.locator('[data-track="V1"] .lane')
    desk.page.locator('.asset[data-file="wall.mp4"]').drag_to(lane, target_position=dict(x=b["x"] - lane.bounding_box()["x"] + 12, y=20))
    p = desk.sees(lambda p: "wall" in p["clips"])
    assert starts(p, "a", "wall", "b", "c", "tb", "music") == [0, 2, 7, 9, 7.5, 0]


def test_import_from_the_computer_and_shape_of_the_canvas(studio, tmp_path):
    d = opened(studio, 'PROJECT new "Fresh" 1280x720 30fps')
    try:
        film = tmp_path / "Tall #1 film.mp4"
        ff("-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=2", "-pix_fmt", "yuv420p", film)
        with d.page.expect_file_chooser() as chooser:
            d.page.click("#firstImport")  # In the middle of the empty page
        chooser.value.set_files(str(film))
        card = d.page.locator('.asset[data-file="Tall -1 film.mp4"]')
        card.wait_for()
        card.get_by_role("button").click()
        p = d.sees(lambda p: p["clips"])
        assert (p["width"], p["height"]) == (180, 320) and "Tall-1-film" in p["clips"]
        d.quiet()
        # The same file again is recognised, another file under the same name gets a new one
        with d.page.expect_file_chooser() as chooser:
            d.page.click("#import")
        chooser.value.set_files(str(film))
        d.until("$('status').textContent.includes('here already')")
        assert not d.errors
    finally:
        d.page.context.close()


def test_a_chosen_shape_stays_when_the_first_film_comes(studio):
    d = opened(studio, 'PROJECT new "Tall on purpose" 360x640 30fps')
    try:
        d.page.locator('.asset[data-file="walk.mp4"]').get_by_role("button").click()  # A wide film
        p = d.sees(lambda p: p["clips"])
        assert (p["width"], p["height"]) == (360, 640) and not d.errors
    finally:
        d.page.context.close()


def test_moving_snaps_to_cuts_and_to_the_playhead(desk):
    b = desk.box("tb")
    scale = desk.page.evaluate("pps()")
    desk.pull((b["x"] + b["width"] / 2, b["y"] + 10), (b["x"] + b["width"] / 2 + 0.47 * scale, b["y"] + 12))
    p = desk.sees(lambda p: p["clips"]["tb"]["at"] != 2.5)
    assert p["clips"]["tb"]["at"] == pytest.approx(3.0, abs=1e-6)  # Its end met the cut at 4
    desk.quiet()
    desk.page.click("#snap")
    b = desk.box("tb")
    desk.pull((b["x"] + b["width"] / 2, b["y"] + 10), (b["x"] + b["width"] / 2 + 0.07 * scale, b["y"] + 10))
    p = desk.sees(lambda p: p["clips"]["tb"]["at"] != 3.0)
    assert p["clips"]["tb"]["at"] == pytest.approx(3.0667, abs=0.034)  # Moves freely now, by whole frames


def test_trim_with_and_without_closing_gaps(desk):
    scale = desk.page.evaluate("pps()")
    b = desk.box("b")
    edge = (b["x"] + b["width"] - 4, b["y"] + 20)
    desk.pull(edge, (edge[0] - 0.5 * scale, edge[1]))
    p = desk.sees(lambda p: p["clips"]["b"]["dur"] < 1.9)
    assert p["clips"]["b"]["dur"] == pytest.approx(1.5, abs=0.07) and starts(p, "c") == [4]
    desk.page.keyboard.press("Control+z")
    desk.sees(lambda p: p["clips"]["b"]["dur"] == 2)
    desk.quiet()
    desk.page.keyboard.press("r")
    b = desk.box("b")
    edge = (b["x"] + 4, b["y"] + 20)
    desk.pull(edge, (edge[0] + 1 * scale, edge[1]))
    p = desk.sees(lambda p: p["clips"]["b"]["dur"] < 1.9)
    size = p["clips"]["b"]["dur"]
    assert starts(p, "b") == [2] and p["clips"]["c"]["at"] == pytest.approx(2 + size, abs=1e-6)
    # A clip cannot grow beyond its file
    desk.quiet()
    desk.page.keyboard.press("r")
    desk.page.click("#zoomFit")
    c = desk.box("c")
    edge = (c["x"] + c["width"] - 4, c["y"] + 20)
    desk.pull(edge, (edge[0] + 2.5 * desk.page.evaluate("pps()"), edge[1]))
    p = desk.sees(lambda p: p["clips"]["c"]["dur"] != 2)
    assert p["clips"]["c"]["dur"] == pytest.approx(3, abs=0.05)


def test_dragging_a_shot_reorders_the_main_row(desk):
    desk.page.click("#ripple")
    b, a = desk.box("b"), desk.box("a")
    desk.pull((b["x"] + b["width"] / 2, b["y"] + 20), (a["x"] + 8, a["y"] + 20))
    p = desk.sees(lambda p: p["clips"]["b"]["at"] == 0)
    assert starts(p, "b", "a", "c", "tb", "music") == [0, 2, 4, 0.5, 0]


def test_a_clip_can_change_its_row(desk):
    desk.page.select_option("#track", "video")
    desk.sees(lambda p: "V2" in p["tracks"])
    desk.quiet()
    c, row = desk.box("c"), desk.page.locator('[data-track="V2"] .lane').bounding_box()
    x = c["x"] + c["width"] / 2
    desk.pull((x, c["y"] + 20), (x, row["y"] + 10))
    p = desk.sees(lambda p: p["clips"]["c"]["track"] == "V2")
    assert starts(p, "c") == [4]
    desk.quiet()
    # Pictures do not go to a row for sound
    c, row = desk.box("c"), desk.page.locator('[data-track="A1"] .lane').bounding_box()
    desk.pull((x, c["y"] + 10), (x + 30, row["y"] + 10))
    p = desk.sees(lambda p: p["clips"]["c"]["at"] != 4)
    assert p["clips"]["c"]["track"] == "V2"


def test_several_clips_move_and_go_together(desk):
    desk.clip("tb").click()
    desk.clip("c").click(modifiers=["Shift"])
    assert desk.page.locator(".clip.selected").count() == 2
    b, scale = desk.box("c"), desk.page.evaluate("pps()")
    desk.pull((b["x"] + b["width"] / 2, b["y"] + 20), (b["x"] + b["width"] / 2 + 1 * scale, b["y"] + 20))
    p = desk.sees(lambda p: p["clips"]["c"]["at"] > 4.5)
    assert p["clips"]["c"]["at"] - 4 == pytest.approx(p["clips"]["tb"]["at"] - 2.5, abs=1e-5)
    desk.quiet()
    desk.page.keyboard.press("Delete")
    desk.sees(lambda p: set(p["clips"]) == {"a", "b", "music"})
    desk.quiet()
    desk.page.click("#undo")
    desk.sees(lambda p: len(p["clips"]) == 5)


def test_split_and_keys(desk):
    desk.page.evaluate("goTo(2.8)")
    desk.quiet()
    desk.page.keyboard.press("s")  # Nothing chosen: the shot on the main row is cut
    p = desk.sees(lambda p: "b-2" in p["clips"])
    assert p["clips"]["b-2"]["at"] == pytest.approx(2.8, abs=0.001) and "tb-2" not in p["clips"]
    desk.quiet()
    desk.page.keyboard.press("ArrowUp")
    desk.until("$('clock').textContent==='00:00:02:15'")  # The title begins at 2.5
    desk.page.keyboard.press("Shift+ArrowRight")
    desk.until("$('clock').textContent==='00:00:03:15'")
    desk.quiet()
    desk.clip("b-2").click()
    desk.quiet()
    desk.page.keyboard.press("w")  # Cut off what comes after the playhead
    p = desk.sees(lambda p: p["clips"]["b-2"]["dur"] < 1)
    assert p["clips"]["b-2"]["dur"] == pytest.approx(0.7, abs=0.001)
    desk.quiet()
    desk.page.keyboard.press("Control+d")
    p = desk.sees(lambda p: "b-3" in p["clips"])
    desk.quiet()
    desk.page.keyboard.press("m")
    p = desk.sees(lambda p: p["markers"])
    assert list(p["markers"].values()) == [pytest.approx(3.5)]
    desk.quiet()
    desk.page.locator(".marker").dblclick()
    desk.sees(lambda p: not p["markers"])


def test_a_title_is_moved_and_sized_on_the_picture(desk):
    desk.page.evaluate("goTo(3)")
    desk.quiet()
    desk.clip("tb").click()
    desk.quiet()
    frame = desk.page.locator("#outline .chosen")
    frame.wait_for()
    b, cell = frame.bounding_box(), desk.page.locator("#overlay").bounding_box()
    x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    desk.pull((x, y), (x + 0.2 * cell["width"], y + 0.3 * cell["height"]))
    p = desk.sees(lambda p: p["clips"]["tb"]["y"] > 0.5)
    assert p["clips"]["tb"]["x"] == pytest.approx(0.7, abs=0.01) and p["clips"]["tb"]["y"] == pytest.approx(0.6, abs=0.01)
    desk.quiet()
    desk.until("shown.find(r=>r.clip==='tb')?.x>.6")
    grip = desk.page.locator("#outline .grip").nth(2).bounding_box()
    b = frame.bounding_box()
    middle = (b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    at = (grip["x"] + 6, grip["y"] + 6)
    desk.pull(at, (middle[0] + 1.5 * (at[0] - middle[0]), middle[1] + 1.5 * (at[1] - middle[1])))
    p = desk.sees(lambda p: p["clips"]["tb"].get("scale", 1) > 1.1)
    assert p["clips"]["tb"]["scale"] == pytest.approx(1.5, abs=0.06)
    desk.quiet()
    # Clicking another clip on the picture chooses it
    desk.page.mouse.click(cell["x"] + 20, cell["y"] + 20)
    desk.until("selected==='b'")


def test_numbers_and_movement_in_the_panel(desk):
    page = desk.page
    page.evaluate("goTo(2.5)")
    desk.clip("tb").click()
    page.fill("#opacity", "50")
    page.press("#opacity", "Tab")
    desk.sees(lambda p: p["clips"]["tb"]["opacity"] == 0.5)
    desk.quiet()
    assert page.evaluate("document.activeElement.closest('.dial')!==null")  # Nobody loses the place
    key = page.locator(".dial:has(#scale) .dot")
    key.click()
    desk.sees(lambda p: len(p["clips"]["tb"]["keys"]["scale"]) == 1)
    desk.quiet()
    page.evaluate("goTo(3.4)")
    desk.quiet()
    page.fill("#scale", "180")
    page.press("#scale", "Enter")
    p = desk.sees(lambda p: len(p["clips"]["tb"]["keys"]["scale"]) == 2)
    assert [round(k[0], 3) for k in p["clips"]["tb"]["keys"]["scale"]] == [0, 0.9] and p["clips"]["tb"]["keys"]["scale"][1][1] == 1.8
    desk.quiet()
    page.evaluate("goTo(2.5)")
    desk.quiet()
    assert page.input_value("#scale") == "100"  # The value under the playhead
    page.fill("#words", "Good morning")
    page.press("#words", "Tab")
    desk.sees(lambda p: p["clips"]["tb"]["text"] == "Good morning")
    desk.quiet()
    box = page.locator(".dial:has([aria-label=Box])")
    box.get_by_role("button").click()
    desk.sees(lambda p: p["clips"]["tb"]["box"] == "#0b0e11b8")
    desk.quiet()
    box.get_by_role("button").click()
    desk.sees(lambda p: "box" not in p["clips"]["tb"])


def test_colour_of_a_clip_and_of_the_whole_film(desk):
    page = desk.page
    desk.clip("b").click()
    page.click("#tab-look")
    page.fill("#contrast", "20")
    page.press("#contrast", "Enter")
    desk.sees(lambda p: p["clips"]["b"]["contrast"] == 20)
    desk.quiet()
    wheel = page.locator(".wheel").nth(2)
    wheel.scroll_into_view_if_needed()
    b = wheel.bounding_box()
    desk.pull((b["x"] + b["width"] / 2, b["y"] + b["height"] / 2), (b["x"] + b["width"] / 2, b["y"] + 12))
    p = desk.sees(lambda p: "wheels" in p["clips"]["b"])
    lift, gamma, gain = p["clips"]["b"]["wheels"]
    assert lift == [0, 0, 0] and gain[0] > 1.1 > gain[1]  # Up is red
    desk.quiet()
    page.get_by_role("button", name="Use on all shots").click()
    desk.sees(lambda p: p["clips"]["a"]["contrast"] == 20 and p["clips"]["c"]["wheels"][2] == gain)
    desk.quiet()
    page.get_by_role("button", name="Whole film", exact=True).click()
    page.fill("#saturation", "-100")
    page.press("#saturation", "Enter")
    p = desk.sees(lambda p: p["clips"]["fx-all"]["saturation"] == -100)
    assert p["clips"]["fx-all"]["follow"] and p["clips"]["fx-all"]["dur"] == 6
    desk.quiet()
    page.get_by_role("button", name="Reset").click()
    desk.sees(lambda p: p["clips"]["fx-all"]["saturation"] == 0)


def test_mixer_and_measured_loudness(desk):
    page = desk.page
    page.click("#tab-sound")
    volume = page.get_by_label("Volume of A1 in percent")
    volume.fill("40")
    volume.press("Enter")
    desk.sees(lambda p: p["tracks"]["A1"]["volume"] == 0.4)
    desk.quiet()
    page.get_by_role("button", name="Measure").click()
    page.get_by_text("LUFS, highest peak").wait_for(timeout=40000)
    desk.quiet()
    page.locator(".strip-row", has_text="V1").get_by_role("button", name="Only this").click()
    desk.sees(lambda p: p["tracks"]["V1"]["solo"])
    desk.quiet()
    page.get_by_text("before the last change").wait_for()
    page.get_by_label("Loudness").select_option("-14")
    desk.sees(lambda p: p["master"]["lufs"] == -14)
    desk.quiet()
    desk.clip("music").click()
    page.get_by_label("Quieter under").select_option("b")
    desk.sees(lambda p: p["clips"]["music"]["duck"][0] == "b")
    desk.quiet()
    page.get_by_label("Quieter under").select_option("")
    desk.sees(lambda p: "duck" not in p["clips"]["music"])


def test_a_transition_between_two_shots(desk):
    page = desk.page
    desk.clip("b").click()
    page.click("#transitions")
    page.locator("#swapList .fx img").first.wait_for(timeout=60000)
    assert page.locator("#swapWhere option").first.inner_text() == "Between a and b"
    page.locator('#swapList [data-name="dissolve"]').click()
    p = desk.sees(lambda p: "intro" in p["clips"]["b"])
    assert p["clips"]["b"]["intro"][0] == "fade" and p["clips"]["b"]["at"] < 2 < p["clips"]["a"]["at"] + p["clips"]["a"]["dur"]
    desk.quiet()
    desk.until("document.querySelector('#swapList [data-name=dissolve]').getAttribute('aria-pressed')==='true'")
    page.click("#swapOff")
    p = desk.sees(lambda p: "intro" not in p["clips"]["b"])
    assert p["clips"]["b"]["at"] == pytest.approx(2, abs=0.02)
    desk.quiet()
    page.click("#swapClose")


def test_versions_and_history(desk):
    page = desk.page
    page.click("#project")
    page.get_by_label("Name of this version").fill("Before the cut")
    page.get_by_role("button", name="Save version").click()
    page.get_by_text("Before the cut").wait_for()
    desk.quiet()
    desk.clip("c").click()
    desk.page.keyboard.press("Delete")
    desk.sees(lambda p: "c" not in p["clips"])
    desk.quiet()
    page.get_by_role("button", name="Compare").click()
    page.locator("#quality[open]").wait_for(timeout=60000)
    assert "What differs" in page.inner_text("#qsummary") and "Picture, 0:04" in page.inner_text("#issues")
    page.click("#qclose")
    desk.quiet()
    page.locator("div.item", has_text="Before the cut").get_by_role("button", name="Open").click()
    desk.sees(lambda p: "c" in p["clips"])
    desk.quiet()
    steps = page.locator("button.item")
    assert "Open version" in steps.first.inner_text()
    steps.nth(1).click()  # Back to before the clip was deleted
    desk.sees(lambda p: "c" in p["clips"])
    desk.quiet()
    page.get_by_text("Undone").first.wait_for()
    page.once("dialog", lambda d: d.accept())
    page.get_by_label("Delete version Before the cut").click()
    page.locator("div.item", has_text="Before the cut").wait_for(state="detached")
    name = page.locator("#panel-film").get_by_label("Name", exact=True)
    name.fill("Sunday walk")
    name.press("Enter")
    desk.sees(lambda p: p["name"] == "Sunday walk")


def test_play_prepares_the_film_once_and_again_after_a_change(desk):
    page = desk.page
    page.click("#render")
    desk.until("!video.hidden&&!video.paused&&video.currentTime>.2", 60)
    page.keyboard.press("Space")
    desk.until("video.paused")
    first = page.evaluate("film.url")
    page.keyboard.press("Space")
    desk.until("!video.paused")
    assert page.evaluate("film.url") == first
    page.keyboard.press("Space")
    desk.until("video.paused")
    desk.clip("tb").click()
    desk.quiet()
    desk.page.keyboard.press("Delete")
    desk.sees(lambda p: "tb" not in p["clips"])
    desk.quiet()
    page.click("#render")
    desk.until("!video.hidden&&!video.paused&&film.url!==%s" % json.dumps(first), 60)
    page.click("#render")


def test_check_and_fix_and_go_back(desk):
    page = desk.page
    ok("SET music VOLUME 60")
    desk.until("p.clips.music.volume===60")
    page.click("#check")
    page.locator("#quality[open]").wait_for(timeout=60000)
    page.click("#fix")
    desk.sees(lambda p: 5 < p["clips"]["music"]["volume"] < 30)  # As loud as it can be without clipping
    desk.quiet()
    page.click("#qclose")
    assert page.get_attribute("#undo", "title") == "Undo: Fix technical problems"
    page.click("#undo")
    desk.sees(lambda p: p["clips"]["music"]["volume"] == 60)


def test_errors_stay_until_they_are_closed(desk):
    page = desk.page
    page.click("#tab-code")
    page.fill("#script", "MARKER x AT 1\nCLIP trm a 0 1")
    page.click("#run")
    page.locator("#toast").wait_for()
    assert "Line 2" in page.inner_text("#toast")
    page.get_by_label("Close message").click()
    assert not page.is_visible("#toast")
    page.fill("#script", "CLIP delete a")
    page.click("#test")
    desk.until("$('status').textContent.includes('would change 1 thing')")
    assert "a" in now()["clips"] and "x" not in now()["markers"]


def renamed(old, new):
    """The page lets go of a file a few seconds after it was looked at."""
    for _ in range(75):
        try:
            return (folder() / "assets" / old).rename(folder() / "assets" / new)
        except PermissionError:
            time.sleep(0.2)
    raise AssertionError(f"{old} is still held after 15 s")


def test_a_damaged_project_offers_its_newest_copy(desk):
    page, path = desk.page, folder() / "project.hcut"
    for old in (folder() / "backups").glob("*.hcut"):  # The next edit keeps a copy again
        old.unlink()
    ok("MARKER before AT 1")
    path.write_text('{"current": {"cli', encoding="utf8")
    button = page.get_by_role("button", name="Open the newest copy")
    button.wait_for(timeout=20000)
    assert "Connection lost" not in page.inner_text("#status")
    page.wait_for_timeout(1700)  # Longer than one look of the page at the engine
    assert button.is_visible()
    button.click()
    desk.until("$('status').textContent.includes('newest copy')")
    p = now()
    assert set(p["clips"]) == {"a", "b", "c", "music", "tb"} and list(folder().glob("project-damaged-*.hcut"))
    assert not page.is_visible("#toast")
    desk.errors.clear()  # The browser reports the refused question


def test_the_page_waits_for_the_engine_and_connects_again(studio, tmp_path, monkeypatch):
    from test_interfaces import service

    browser, _ = studio
    monkeypatch.setenv("HC_HOME", str(tmp_path / "own"))
    ok('PROJECT new "Own" 320x180 30fps\nSHAPE add circle ON V1 AT 0 DUR 2 AS dot')
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    page = browser.new_page(service_workers="block")
    d = Desk(page)
    with service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)):
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for(timeout=60000)
        d.quiet()
    d.until("$('status').textContent.includes('Connection lost')")
    ok("MARKER meanwhile AT 1")
    with service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)):
        page.locator('.marker[data-name="meanwhile"]').wait_for(timeout=60000)
        d.quiet()
        assert page.evaluate("p.name") == "Own"
    page.close()


def test_a_missing_file_can_be_replaced(desk):
    page = desk.page
    renamed("walk.mp4", "moved.mp4")
    try:
        ok("MARKER later AT 1")
        page.locator(".missing").wait_for(timeout=15000)
        page.locator(".missing select").select_option("moved.mp4")
        desk.sees(lambda p: p["assets"]["walk"]["path"] == "assets/moved.mp4")
        desk.quiet()
        page.locator(".missing").wait_for(state="detached")
    finally:
        renamed("moved.mp4", "walk.mp4")
    desk.errors.clear()  # The browser reports the frame that could not be drawn


def test_the_browser_remembers_how_the_page_was_left(desk):
    page = desk.page
    page.click("#tab-sound")
    page.click("#ripple")
    page.click("#safe")
    page.locator("#splitter").focus()
    page.keyboard.press("ArrowUp")
    height = page.evaluate("$('timeline').clientHeight")
    page.reload()
    page.get_by_text("Connected").wait_for(timeout=30000)
    desk.quiet()
    assert page.get_attribute("#tab-sound", "aria-selected") == "true" and page.get_attribute("#ripple", "aria-pressed") == "true"
    assert page.is_visible("#margins") and abs(page.evaluate("$('timeline').clientHeight") - height) <= 1


def test_plan_goals_and_memory(desk):
    page = desk.page
    page.click("#tab-plan")
    page.get_by_role("button", name="Draft a plan").click()
    page.locator(".scene").first.wait_for(timeout=120000)
    desk.quiet()
    page.get_by_role("button", name="Build the film").click()
    p = desk.sees(lambda p: any("-shot" in k for k in p["clips"]), 60)
    assert {"a", "b", "c"} <= set(p["clips"])  # Your own clips stay
    desk.quiet()
    page.get_by_label("What to remember").fill("No red text")
    page.get_by_role("button", name="Remember").click()
    desk.sees(lambda p: p["memory"]["restrictions"] == ["No red text"])


def test_tabs_and_names_for_screen_readers(desk):
    page = desk.page
    page.locator("#tab-clip").focus()
    page.keyboard.press("ArrowRight")
    assert page.evaluate("document.activeElement.id") == "tab-look"
    unnamed = page.evaluate("""[...document.querySelectorAll('button,input:not([type=file]),select,textarea')].filter(e=>e.offsetParent).filter(e=>{
      const label=e.getAttribute('aria-label')||e.title||e.textContent.trim()||(e.labels&&[...e.labels].map(l=>l.textContent).join('').trim())||e.placeholder;return !label}).map(e=>e.outerHTML.slice(0,120))""")
    assert unnamed == []
    for k in ("a", "tb", "music"):  # The panels differ by the kind of clip
        desk.clip(k).click()
        for t in ("clip", "look", "sound", "plan", "film"):
            page.click("#tab-" + t)
            twice = page.evaluate("(()=>{const n={};for(const e of document.querySelectorAll('[id]'))n[e.id]=(n[e.id]||0)+1;return Object.keys(n).filter(k=>n[k]>1)})()")
            assert twice == [], (k, t)
    page.evaluate("seek.focus()")
    before = page.evaluate("+seek.value")
    page.keyboard.press("ArrowRight")
    desk.until(f"+seek.value==={before + 1}")
    assert "seconds" in page.evaluate("seek.getAttribute('aria-valuetext')")


def test_on_a_phone(studio):
    d = opened(studio, size=(390, 844), has_touch=True, is_mobile=True)
    page = d.page
    try:
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        cdp = page.context.new_cdp_session(page)

        def finger(kind, *points):
            cdp.send("Input.dispatchTouchEvent", dict(type=kind, touchPoints=[dict(x=x, y=y) for x, y in points]))

        b, scale = d.box("tb"), page.evaluate("pps()")
        x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        finger("touchStart", (x, y))  # A quick swipe does not move the clip
        for i in range(1, 6):
            finger("touchMove", (x + 8 * i, y))
        finger("touchEnd")
        page.wait_for_timeout(400)
        assert now()["clips"]["tb"]["at"] == 2.5
        b = d.box("tb")
        x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        finger("touchStart", (x, y))  # Holding still lifts it
        page.wait_for_timeout(420)
        for i in range(1, 9):
            finger("touchMove", (x + i * scale / 8, y))
        finger("touchEnd")
        p = d.sees(lambda p: p["clips"]["tb"]["at"] > 3)
        assert p["clips"]["tb"]["at"] == pytest.approx(3.5, abs=0.25)
        d.quiet()
        page.tap("#tab-bin")
        assert page.is_visible("#library") and not page.is_visible("#side")
        page.tap("#tab-clip")
        assert page.is_visible("#side") and not page.is_visible("#bin")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not d.errors, d.errors
    finally:
        page.context.close()
