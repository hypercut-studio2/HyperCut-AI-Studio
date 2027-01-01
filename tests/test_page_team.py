"""The team on the page: cursors to watch, orders to give, and a person who edits at the same time."""

import os
import threading
import time

import pytest

from dsl.runner import run
from engine import store, team
from engine.model import duration, folder
from test_page import FILM, now, opened, studio  # noqa: F401  The same server and browser

pytestmark = pytest.mark.skipif(not os.getenv("HC_BROWSER"), reason="Set HC_BROWSER to a Chromium executable")
EMPTY = 'PROJECT new "Untitled" 640x360 30fps'
CURSORS = "[...document.querySelectorAll('.hand:not(.gone)')].map(h=>h.dataset.seat)"


def ok(script, **more):
    r = run(script, **more)
    assert r["status"] == "ok", r
    return r


@pytest.fixture
def desk(studio):  # noqa: F811
    team.path(folder()).unlink(missing_ok=True)
    made = []

    def start(script=EMPTY, **more):
        made.append(opened(studio, script, **more))
        return made[-1]

    yield start
    ok("TEAM stop")
    for d in made:
        d.page.context.close()
        assert not d.errors, d.errors
    stop = time.monotonic() + 20
    while team.view(folder())["working"] and time.monotonic() < stop:
        time.sleep(0.1)


def finished(d, wait=90):
    d.until("!!board&&!board.working&&!!board.run&&!Object.values(later).some(q=>q.length)", wait)
    d.quiet()


def test_watch_the_cursors_make_a_film(desk):
    d = desk()
    page = d.page
    page.click("#team")
    page.fill("#wish", '8 seconds, title "Hello there"')
    d.until("$('crewFiles').textContent==='With 2 films and 1 sound'")
    page.click("#crewGo")
    d.until(f"{CURSORS}.length>=6", 30)  # Cutout goes at once when there is nothing to cut out
    assert not page.is_visible("#wish") and page.is_visible("#crewPause")
    places, words = {}, set()
    stop = time.monotonic() + 80
    while page.evaluate("teamOn()") and time.monotonic() < stop:
        for k, place, text in page.evaluate("[...document.querySelectorAll('.hand')].map(h=>[h.dataset.seat,h.style.transform,h.textContent])"):
            places.setdefault(k, set()).add(place)
            words.add(text)
        page.wait_for_timeout(60)
    assert len(places["shots"]) >= 3 and all(len(v) >= 2 for k, v in places.items() if k != "cutout") and len(places) >= 6, places
    assert any(w.startswith("Shots: ") for w in words) and any("Check" in w for w in words)
    finished(d)
    p = now()
    assert duration(p) == pytest.approx(8, abs=0.05) and {c["by"] for c in p["clips"].values()} == {"shots", "titles", "sound"}
    assert "Finished in" in page.inner_text("#crewSum") and "checks passed" in page.inner_text("#crewSum")
    assert page.evaluate(CURSORS) == [] and page.locator(".clip.coming").count() == 0
    assert page.locator('.clip[data-seat="shots"]').count() == len([c for c in p["clips"].values() if c["by"] == "shots"])
    assert "Made by Shots" in page.locator('.clip[data-seat="shots"]').first.get_attribute("title")
    assert page.locator(".says").count() >= 5
    d.until("!making&&film?.revision===revision", 90)  # It is ready before anybody presses Play
    assert page.evaluate("here()") > 0.5 and page.evaluate("rewind")
    page.click("#render")
    d.until("!video.hidden&&!video.paused")
    assert page.evaluate("video.currentTime") < 1.5, "Play begins at the beginning"
    page.click("#render")


def test_the_empty_page_leads_to_the_team_and_new_files_appear_there(desk, tmp_path):
    from engine.model import ff

    d = desk()
    page = d.page
    assert page.inner_text("#emptyTitle") == "Your files are here" and not page.is_visible("#demo")
    page.click("#askTeam")
    d.until("document.activeElement===$('wish')")
    d.until("$('crewFiles').textContent==='With 2 films and 1 sound'")
    film = tmp_path / "late.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=1", "-pix_fmt", "yuv420p", film)
    try:
        with page.expect_file_chooser() as chooser:
            page.click("#import")
        chooser.value.set_files(str(film))
        d.until("$('crewFiles').textContent==='With 3 films and 1 sound'")
        page.click("#crewChoose")
        page.get_by_role("checkbox", name="late.mp4").uncheck()
        d.until("$('crewFiles').textContent==='With 2 films and 1 sound'")
        d.until("!!media.get('late.mp4')?.image", 60)  # Its small pictures are here before the file goes
    finally:
        (folder() / "assets/late.mp4").unlink(missing_ok=True)


def test_undo_while_they_work_ends_only_the_helpers(desk):
    d = desk()
    page = d.page
    ok("TEAM join titles AS Claude")
    page.click("#team")
    page.fill("#wish", "9 seconds")
    page.click("#crewGo")
    d.sees(lambda p: any(c.get("by") == "shots" for c in p["clips"].values()), 60)
    d.until("!$('undo').disabled&&p&&Object.keys(p.clips).length>0")
    page.click("#undo")
    d.until("!!board&&!board.working", 30)
    d.sees(lambda p: not any(c.get("by") == "shots" for c in p["clips"].values()), 30)
    assert not team.read(folder())["seats"]["titles"]["shut"], "The app of the person keeps its seat"


def test_undo_takes_the_whole_work_back_at_once(desk):
    d = desk()
    page = d.page
    page.click("#team")
    page.fill("#wish", '6 seconds, "Up"')
    page.click("#crewGo")
    finished(d)
    d.until("!making", 60)
    assert "the work of the team" in page.get_attribute("#undo", "title")
    page.click("#tab-film")
    row = page.get_by_role("button", name="The work of the team").first
    row.wait_for(timeout=15000)
    page.click("#undo")
    d.sees(lambda p: p["clips"] == {})
    page.click("#redo")
    d.sees(lambda p: len(p["clips"]) > 3)
    d.quiet()
    page.click("#tab-plan")
    page.get_by_role("button", name="Take back what Titles made").click()
    d.sees(lambda p: "titles" not in {c.get("by") for c in p["clips"].values()} and len(p["clips"]) > 2)


def test_dragging_is_not_disturbed_while_they_work(desk):
    d = desk(FILM + '\nTEXT add "Mine" ON T1 AT 0 DUR 1 AS mine')
    page = d.page
    ok("TEAM join shots AS Claude")
    d.until(f"{CURSORS}.includes('shots')")
    b, scale = d.box("mine"), page.evaluate("pps()")
    x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 1.2 * scale, y, steps=4)
    d.until("!!holding")
    stop = time.monotonic() + 5
    while not team.read(folder())["hold"] and time.monotonic() < stop:
        time.sleep(0.02)
    late = []
    t = threading.Thread(target=lambda: late.append((run("SET a OPACITY .5\nMARKER here AT 1", by="shots"), time.monotonic())))
    t.start()
    for i in range(12):  # Longer than one answer of the board takes
        page.mouse.move(x + (1.2 + i / 60) * scale, y)
        page.wait_for_timeout(120)
    assert page.locator('[data-clip="mine"].lifted').count() == 1 and not late, "Nothing was drawn again under the hand, and the app waits"
    page.mouse.move(x + 3 * scale, y, steps=5)
    page.keyboard.down("Alt")
    page.mouse.move(x + 3 * scale + 1, y)
    dropped = time.monotonic()
    page.mouse.up()
    page.keyboard.up("Alt")
    p = d.sees(lambda p: p["clips"]["mine"]["at"] > 2.5)
    assert p["clips"]["mine"]["at"] == pytest.approx(3, abs=0.1)
    t.join(12)
    assert late[0][0]["status"] == "ok" and late[0][1] > dropped
    d.until("!!p.markers.here&&p.clips.a.opacity===.5")  # And then its edit appears here


def test_both_edits_stay_unless_it_is_the_same_clip(desk):
    d = desk(FILM)
    page = d.page
    page.evaluate("clearTimeout(0);window.keepOld=revision")
    d.clip("a").click()
    page.evaluate("busy++")  # The page does not notice what happens meanwhile
    ok("SET b OPACITY .5", by="shots")
    page.evaluate("busy--;void run([{command:'SET',args:['a','OPACITY','.6']}],keepOld)")
    p = d.sees(lambda p: p["clips"]["a"].get("opacity") == 0.6)
    assert p["clips"]["b"]["opacity"] == 0.5
    d.quiet()
    page.evaluate("window.keepOld=revision;busy++")
    ok("CLIP move c AT 9", by="shots")
    page.evaluate("busy--;void run([{command:'CLIP',args:['trim','c','4','5']}],keepOld)")
    page.locator("#toast").get_by_text("at the same moment").wait_for(timeout=15000)
    assert "AI app, Shots changed “c”" in page.inner_text("#toast") and now()["clips"]["c"]["at"] == 9
    d.errors.clear()


def test_pause_stop_and_rest(desk):
    d = desk()
    page = d.page
    page.click("#team")
    page.get_by_label("Titles takes part").uncheck()
    page.fill("#wish", "10 seconds")
    page.click("#crewGo")
    d.until("teamOn()")
    page.click("#crewPause")
    d.until("board.seats.filter(s=>s.state==='paused').length>=3")
    d.until("$('crewPause').textContent==='Go on'&&$('crewState').textContent==='Paused'")
    still = store.load(folder() / "project.hcut")["revision"]
    page.wait_for_timeout(900)
    assert store.load(folder() / "project.hcut")["revision"] == still
    page.click("#crewPause")
    d.until("$('crewPause').textContent==='Pause'")
    d.sees(lambda p: any(c.get("by") == "shots" for c in p["clips"].values()), 60)
    if page.evaluate("teamOn()"):
        page.click("#crewStop")
    finished(d)
    assert not any(c.get("by") == "titles" for c in now()["clips"].values())
    page.reload()
    page.get_by_text("Connected to the engine").wait_for(timeout=30000)
    page.click("#team")
    assert not page.get_by_label("Titles takes part").is_checked(), "The page remembers who rests"
    page.get_by_label("Titles takes part").check()


def test_a_suggestion_for_your_own_clip_waits_for_your_yes(desk):
    d = desk(FILM + '\nTEXT add "Far too quick to read" ON T1 AT 0 DUR 0.4 AS quick')
    page = d.page
    page.click("#team")
    for k in ("Shots", "Titles", "Sound"):
        page.get_by_label(k + " takes part").uncheck()
    page.click("#crewGo")
    finished(d)
    offer = page.locator(".offer", has_text="Trim quick").first
    offer.wait_for(timeout=10000)
    assert now()["clips"]["quick"]["dur"] == pytest.approx(0.4)
    offer.get_by_role("button", name="Do it").click()
    d.sees(lambda p: p["clips"]["quick"]["dur"] > 1)
    d.until("[...document.querySelectorAll('.offer button')].some(b=>b.textContent==='Done')")
    for k in ("Shots", "Titles", "Sound"):
        page.get_by_label(k + " takes part").check()


def test_an_app_in_a_seat_is_seen_with_its_name_and_can_be_stopped(desk):
    d = desk(FILM)
    page = d.page
    page.click("#team")
    ok("TEAM join titles AS Claude")
    ok('TEAM at titles TIME 3 ROW T1 DOING "Reads the title"')
    d.until("document.querySelector('.hand[data-seat=titles] span')?.textContent==='Claude: reads the title'")
    ok("CLIP move tb AT 5", by="titles")
    d.until("p.clips.tb.at===5")
    # Compared with where the clip is now. It lands with a short movement, and a box from before that is elsewhere
    d.until("Math.abs(new DOMMatrix(document.querySelector('.hand[data-seat=titles]').style.transform).e-tracks.querySelector('[data-clip=tb]').getBoundingClientRect().left-16)<8")
    assert "Titles, Claude" in page.inner_text('.seat[data-seat="titles"]')
    ok('TEAM say titles "Shall I <b>shorten</b> it?" TO you')
    page.locator(".says", has_text="Shall I <b>shorten</b> it?").wait_for(timeout=10000)
    page.get_by_role("button", name="Stop Titles").click()
    page.get_by_role("button", name="Open the seat").wait_for(timeout=10000)
    assert run("SET tb SIZE 20", by="titles")["code"] == "stopped" and page.evaluate(CURSORS) == []
    page.get_by_role("button", name="Open the seat").click()
    d.until("!board.seats[1].shut")
    ok("SET tb SIZE 21", by="titles")
    d.until("p.clips.tb.size===21")


def test_the_cursors_follow_scrolling_and_zoom(desk):
    d = desk(FILM)
    page = d.page
    ok("TEAM join shots AS Claude\nTEAM at shots CLIP c DOING Looks")
    d.until(f"{CURSORS}.includes('shots')")
    where = "(()=>{const h=new DOMMatrix(document.querySelector('.hand[data-seat=shots]').style.transform),r=tracks.querySelector('[data-clip=c]').getBoundingClientRect(),b=scroller.getBoundingClientRect(),l=b.left+$('ruler').offsetLeft;return [h.e,Math.min(b.right-12,Math.max(l+2,r.left+Math.min(16,r.width/2)))]})()"
    for act in ("0", "zoomTo(50,5)", "scroller.scrollLeft+=300", "zoomTo(0)"):
        page.evaluate(act)
        page.wait_for_timeout(300)
        x, want = page.evaluate(where)
        assert abs(x - want) < 2, act


def test_on_a_phone_the_team_has_its_own_place(desk):
    d = desk(EMPTY, size=(390, 844), has_touch=True, is_mobile=True)
    page = d.page
    assert not page.is_visible("#team")
    page.tap("#tab-plan")
    page.fill("#wish", "5 seconds, no titles")
    page.tap("#crewGo")
    d.until("teamOn()")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    finished(d)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth") and "Finished in" in page.inner_text("#crewSum")
    small = page.evaluate("[...document.querySelectorAll('.crew button,.crew input')].filter(e=>e.offsetParent&&e.type!=='checkbox').filter(e=>e.getBoundingClientRect().height<28).map(e=>e.outerHTML.slice(0,80))")
    assert small == []


def test_less_motion_when_somebody_asks_for_it(desk):
    d = desk(FILM, reduced_motion="reduce")
    ok("TEAM join shots AS Claude\nTEAM at shots CLIP c DOING Looks")
    d.until(f"{CURSORS}.includes('shots')")
    assert d.page.evaluate("getComputedStyle(document.querySelector('.hand')).transitionDuration") == "0s"
