"""The helpers: what they make of footage, how they work together, and that the person comes first."""

import shutil
import time

import cv2
import numpy as np
import pytest

from dsl import outline, wishes
from dsl.crew import Crew, material, shelf
from dsl.runner import run
from engine import store, team
from engine.model import duration, ff, folder
from footage import clicks, save, shot

SONG = 16


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    """Three films, a picture and music. Parts of the films are spoiled, and one flash lasts a single picture."""
    root = tmp_path_factory.mktemp("stock")
    (root / "assets").mkdir()
    (root / "cache").mkdir()
    a = list(shot(270, 31, (1, 0), [(40, 80, 1, 0, 24)]))
    a[:90] = [np.uint8(f * 0.04) for f in a[:90]]  # The first three seconds are black
    save(root / "assets/walk.mp4", a, clicks([4, 6, 8], 9))
    b = list(shot(240, 32, (0, 0.6)))
    b[150:] = [cv2.GaussianBlur(f, (0, 0), 6) for f in b[150:]]  # Soft from second five on
    save(root / "assets/wall.mp4", b)
    save(root / "assets/lane.mp4", shot(210, 36, (-0.7, 0), [(250, 90, -0.6, 0, 20)]))
    cv2.imwrite(str(root / "assets/photo.jpg"), next(shot(1, 40)))
    t = np.arange(48000 * SONG) / 48000
    beat = t % 0.5
    loud = np.where(t > 6, 1.0, 0.35)
    np.asarray(0.7 * loud * np.exp(-beat * 40) * np.sin(2 * np.pi * 90 * beat) + 0.03 * np.sin(2 * np.pi * 220 * t), "<f4").tofile(root / "m.f32")
    ff("-f", "f32le", "-ar", 48000, "-ac", 1, "-i", root / "m.f32", root / "assets/song.wav")
    return root


@pytest.fixture
def root(tmp_path, monkeypatch, stock):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import perception.words

    monkeypatch.setattr(perception.words, "spoken", lambda root, path: [])  # Nobody speaks, unless a test says so
    import dsl.crew

    monkeypatch.setattr(dsl.crew, "seeing", lambda root: False)  # The large search model is asked for only where it is meant
    root = folder()
    for d in ("assets", "cache"):  # What was measured once travels with the copy
        shutil.copytree(stock / d, root / d, dirs_exist_ok=True, copy_function=shutil.copy2)
    yield root
    crew = Crew.here.get(str(root))
    if crew:
        crew.halt("The test is over")
        assert crew.join(30)
    for f in (root / "cache").glob("glance-*.json"):
        if not (stock / "cache" / f.name).exists():
            shutil.copy2(f, stock / "cache" / f.name)


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


def go(*args, wait=90):
    """Start the team and wait for its end."""
    answer = ok([dict(command="TEAM", args=["start", *args])])["results"][0]
    crew = Crew.here.get(str(folder()))
    if crew and wait:
        assert crew.join(wait), team.view(folder())
    return answer


def by(p, name):
    return {k: c for k, c in p["clips"].items() if c.get("by") == name}


def notes(root, frm=None, to=None):
    return [n["text"] for n in team.read(root)["notes"] if frm in (None, n["by"]) and to in (None, n.get("to"))]


NEW = 'PROJECT new "Harbour walk" 320x180 30fps'


# ---------------------------------------------------------------- a whole film


def test_the_helpers_make_a_film(root):
    ok(NEW)
    a = go("10 seconds, title 'Come along'")
    assert a["seats"] == ["shots", "titles", "sound", "effects", "cutout", "precision", "check"] and "10 seconds" in a["understood"]
    b, p = team.read(root), now(root)
    assert b["run"]["state"] == "done" and {s["state"] for s in b["seats"].values()} == {"done"}, b
    shots = sorted(by(p, "shots").values(), key=lambda c: c["at"])
    assert shots[0]["at"] == 0 and all(abs(x["at"] + x["dur"] - y["at"]) < 1e-6 for x, y in zip(shots, shots[1:])), "No holes"
    assert duration(p) == pytest.approx(10, abs=0.04)
    assert {p["assets"][c["asset"]]["path"].split("/")[1] for c in shots} == {"walk.mp4", "wall.mp4", "lane.mp4", "photo.jpg"}, "Every file is seen"
    for c in shots:  # Nothing of the spoiled parts
        if c["asset"] == "walk":
            assert c["in"] >= 2.99
        if c["asset"] == "wall":
            assert c["in"] + c["length"] <= 5.05
    title = next(iter(by(p, "titles").values()))
    assert title["text"] == "Come along" and title["dur"] >= 2.3
    music = next(iter(by(p, "sound").values()))
    assert music["at"] == 0 and music["dur"] == pytest.approx(10, abs=0.05) and music["fadeout"] > 0.5
    assert p["master"]["lufs"] == -14 and p["brief"]["duration"] == 10
    done = b["run"]["summary"]
    assert done["goals"]["met"] == done["goals"]["total"] and done["checks"]["FAIL"] == 0 and done["shots"] == len(shots)
    db = store.load(root / "project.hcut")
    assert {s.get("by") for s in db["undo"][1:]} == set(team.SEATS) - {"cutout"} and len({s["session"] for s in db["undo"][1:]}) == 1
    cuts = [c["at"] for c in shots[1:]]
    grid = [abs((t + music["in"]) % 0.5 - 0.5 * round(((t + music["in"]) % 0.5) / 0.5)) for t in cuts]
    assert sum(g < 0.05 for g in grid) >= 0.7 * len(grid), "Cuts lie on the beat"


def test_the_same_files_and_the_same_wish_give_the_same_film(root):
    films = []
    for _ in range(2):
        ok(NEW)
        go("8 seconds, calm")
        p = now(root)
        films.append({k: [c["track"], round(c["at"], 4), round(c["dur"], 4), round(c["in"], 4), c.get("asset"), c.get("text")] for k, c in p["clips"].items()})
    assert films[0] == films[1] and len(films[0]) == 6, "Four shots, a title and music"


def test_undo_takes_the_whole_run_back_and_one_seat_alone(root):
    ok(NEW)
    go("8 seconds")
    before = now(root)
    ok("UNDO by titles")
    p = now(root)
    assert not by(p, "titles") and set(by(p, "shots")) == set(by(before, "shots")) and set(by(p, "sound")) == set(by(before, "sound"))
    ok("UNDO")
    from engine.merge import stretch

    n = stretch(store.load(root / "project.hcut")["undo"])
    assert n > 6
    ok(f"UNDO {n}")
    assert now(root)["clips"] == {}


def test_a_second_wish_replaces_the_first_version_but_not_what_the_person_changed(root):
    ok(NEW)
    go("10 seconds, title 'One'")
    p = now(root)
    title = next(iter(by(p, "titles")))
    ok(f'SET {title} TEXT "My own words"', by="you")
    ok('TEXT add "Mine" ON T1 AT 6 DUR 1 AS mine', by="you")
    a = go("make it shorter")
    assert "shorter, so 7 seconds" in a["understood"]
    q = now(root)
    assert q["clips"][title]["text"] == "My own words" and q["clips"]["mine"]["text"] == "Mine"
    assert max(c["at"] + c["dur"] for c in by(q, "shots").values()) == pytest.approx(7, abs=0.05)
    assert len(by(q, "sound")) == 1, "The old music is gone"
    assert any(v.startswith("Before the team") for v in store.load(root / "project.hcut")["snapshots"])


def test_new_words_replace_those_of_the_last_wish(root):
    ok(NEW)
    ok("""BRIEF set '{"text":[{"text":"Always here","from":3,"to":6}]}'""", by="you")
    go("8 seconds, title 'One'")
    go("8 seconds, title 'Two'")
    p = now(root)
    assert sorted(r["text"] for r in p["brief"]["text"]) == ["Always here", "Two"]
    assert sorted(c["text"] for c in by(p, "titles").values()) == ["Always here", "Two"]
    go("calm")
    assert sorted(c["text"] for c in by(now(root), "titles").values()) == ["Always here", "Two"], "Without new words the old ones stay"


def test_a_storyboard_decides_what_is_seen(root):
    ok(f"{NEW}\nIMPORT walk.mp4 AS w\nIMPORT lane.mp4 AS l\nIMPORT photo.jpg AS f")
    ok("""BRIEF set '{"duration":7,"story":[{"id":"start","from":0,"to":2,"uses":["l"]},{"id":"rest","from":2,"to":4,"uses":["f"]},{"id":"end","from":4,"to":7,"uses":["w"]}]}'""")
    go("no titles, no music")
    p = now(root)
    assert [(round(c["at"], 2), c["asset"]) for c in sorted(by(p, "shots").values(), key=lambda c: c["at"])] == [(0, "l"), (2, "f"), (4, "w")]
    assert team.read(root)["run"]["summary"]["goals"]["failed"] == []


def test_words_that_no_rule_knows_steer_the_shots_when_the_model_is_there(root, monkeypatch):
    from perception import vision

    asked = []

    def find(p, root, query, where=None, limit=5, **k):
        asked.append(query)
        return dict(results=[dict(asset=next(k for k, a in p["assets"].items() if "lane" in a["path"]), start=2.0, end=6.0, score=0.2)])

    monkeypatch.setattr(vision, "find", find)
    monkeypatch.setattr(vision, "home", lambda root=None: root)
    monkeypatch.setattr("dsl.crew.seeing", lambda root: vision.home(root) is not None)
    ok(NEW)
    a = go("4 seconds, calm, a boat in 7 storms, no titles", "files", "walk.mp4,lane.mp4,wall.mp4")
    assert "Shots that look like “boat storms” are preferred" in a["understood"] and asked == ["boat storms"]
    first = min(by(now(root), "shots").values(), key=lambda c: c["at"])
    assert first["asset"] == "lane" and first["in"] >= 1.9
    monkeypatch.setattr(vision, "home", lambda root=None: None)
    a = go("4 seconds, calm, a boat in 7 storms, no titles", "files", "walk.mp4,lane.mp4,wall.mp4")
    assert "Not used: boat, 7, storms" in a["understood"] and len(asked) == 1


def test_locked_and_hidden_rows_are_left_alone(root):
    ok(f"{NEW}\nTRACK lock V1 on\nTRACK lock T1 on\nTRACK mute A1 on")
    go("6 seconds, 'Hello'")
    p = now(root)
    assert not [k for k, c in p["clips"].items() if c["track"] in ("V1", "T1", "A1")]
    assert "The row V1 is locked, so I leave it as it is" in notes(root, "shots", "you") and team.read(root)["run"]["state"] == "done"


def test_the_film_of_a_person_is_completed_and_not_changed(root):
    ok(f"""{NEW}
IMPORT walk.mp4 AS mywalk
IMPORT wall.mp4 AS mywall
CLIP add mywalk ON V1 AT 0 IN 3 OUT 5 AS one
CLIP add mywall ON V1 AT 5 IN 0 OUT 2 AS two
TEXT add "white on bright" ON T1 AT 0.2 DUR 0.3 AS words""")
    before = now(root)["clips"]
    go("no titles")
    p = now(root)
    for k in ("one", "two", "words"):
        same = {f: v for f, v in p["clips"][k].items() if f not in ("volume", "fadein", "fadeout", "ends")}
        assert same == {f: v for f, v in before[k].items() if f != "ends"}, k
    fills = sorted(by(p, "shots").values(), key=lambda c: c["at"])
    assert fills[0]["at"] == 2 and fills[-1]["at"] + fills[-1]["dur"] == pytest.approx(5, abs=0.04), "The empty place is filled"
    assert "stay as they are" in " ".join(notes(root, "shots", "you"))
    ideas = [n for n in team.read(root)["notes"] if n["by"] == "check" and n.get("clip") == "words" and "script" in n]
    assert ideas and ideas[0]["script"].startswith("CLIP trim words 0.2"), "Suggested, not done"
    ok(ideas[0]["script"], by="you")


def test_the_music_of_a_person_leads_and_is_not_cut(root):
    ok(f"{NEW}\nIMPORT song.wav AS mysong\nCLIP add mysong ON A1 AT 0 IN 0.7 OUT 15.7 AS tune VOLUME .5")
    go("9 seconds, no titles")
    p = now(root)
    assert not by(p, "sound") and p["clips"]["tune"]["dur"] == pytest.approx(15) and p["clips"]["tune"]["volume"] == 0.5
    shots = sorted(by(p, "shots").values(), key=lambda c: c["at"])
    assert shots[-1]["at"] + shots[-1]["dur"] == pytest.approx(9, abs=0.05)
    off = [abs((c["at"] - 0.3 + 0.25) % 0.5 - 0.25) for c in shots[1:]]  # The first beat is heard at 0.3 s
    assert sum(x < 0.05 for x in off) >= 0.7 * len(off), off
    idea = next(n for n in team.read(root)["notes"] if n.get("clip") == "tune" and "script" in n)
    assert "goes on for 6.0 s after the last picture" in idea["text"]
    ok(idea["script"], by="you")
    assert duration(now(root)) == pytest.approx(9, abs=0.05) and now(root)["clips"]["tune"]["fadeout"] == pytest.approx(1.8)


def test_the_shape_follows_the_footage_unless_somebody_chose_one(root):
    for f in (root / "assets").iterdir():
        f.unlink()
    save(root / "assets/tall.mp4", (cv2.resize(f, (270, 480)) for f in shot(150, 38, (0, 0.5))))
    for size, want in (("640x360", (270, 480)), ("360x640", (360, 640)), ("400x400", (400, 400))):
        ok(f"PROJECT new Film {size} 30fps")
        go("4 seconds, no titles")
        p = now(root)
        assert (p["width"], p["height"]) == want
    ok("PROJECT new Film 640x360 30fps")
    go("4 seconds, no titles, square")
    p = now(root)
    assert (p["width"], p["height"]) == (1080, 1080) and p["backdrop"][0] == "blur" and team.read(root)["run"]["summary"]["goals"]["failed"] == []


def test_only_some_seats(root):
    ok(f"{NEW}\nIMPORT walk.mp4 AS mywalk\nCLIP add mywalk ON V1 AT 0 IN 3 OUT 8 AS one")
    go("seats", "sound")
    p = now(root)
    assert set(by(p, "sound")) == {"music"} and not by(p, "shots") and not by(p, "titles") and p["clips"]["music"]["dur"] == pytest.approx(5, abs=0.05)
    assert p["clips"]["one"]["volume"] == pytest.approx(0.22) and team.read(root)["seats"]["shots"]["state"] == "free"


# ---------------------------------------------------------------- working together


def speech(monkeypatch, name, words):
    import perception.subject
    import perception.words

    monkeypatch.setattr(perception.words, "spoken", lambda root, path: [[[a, b, w] for a, b, w in words]] if path.name == name else [])
    monkeypatch.setattr(perception.subject, "model_path", lambda *a, **k: "there")


SAID = [(3.2 + 0.4 * i, 3.5 + 0.4 * i, w) for i, w in enumerate("Good morning. We walk along the wall today and look at it.".split())]


def test_when_somebody_speaks_the_words_lead(root, monkeypatch):
    speech(monkeypatch, "walk.mp4", SAID)
    ok(NEW)
    go("title 'Morning'")
    p = now(root)
    talk = [c for c in p["clips"].values() if c.get("asset") == "walk" and not c.get("mute")]
    assert talk and talk[0]["in"] <= 3.2 and talk[0]["in"] + talk[0]["length"] >= SAID[-1][1], "No word is cut off"
    captions = [c for c in by(p, "titles").values() if c["track"] == "Captions"]
    assert " ".join(c["text"] for c in captions) == "Good morning. We walk along the wall today and look at it."
    assert list(p["tracks"]).index("Captions") > list(p["tracks"]).index("V1")
    over = [c for c in by(p, "shots").values() if c.get("mute")]
    assert all(c["track"] != "V1" for c in over)
    keys = p["clips"]["music"]["keys"]["volume"]
    low = [t for t, v, _ in keys if v < 0.7]
    assert low and min(low) < talk[0]["at"] + 0.5 and max(v for _, v, _ in keys) == pytest.approx(0.8), "Music makes room for the voice"
    order = [k for k, t in p["tracks"].items() if t["type"] == "text"]
    pictures = [k for k, t in p["tracks"].items() if t["type"] in ("video", "overlay")]
    assert min(map(list(p["tracks"]).index, order)) > max(map(list(p["tracks"]).index, pictures)), "Words lie over all pictures"


def test_check_finds_a_flash_and_shots_moves_the_stretch(root, monkeypatch):
    for f in (root / "assets").iterdir():
        f.unlink()
    rows = list(shot(240, 33, (0.5, 0), [(60, 90, 0.5, 0, 26)]))
    rows[62] = 255 - rows[62]
    save(root / "assets/one.mp4", rows)
    from perception.index import closer, glance

    assert glance(root / "assets/one.mp4")["odd_frames"] == [] and closer(root / "assets/one.mp4", 1, 3)["odd"] == [pytest.approx(62 / 30, abs=0.01)]
    real = outline.pick
    monkeypatch.setattr(outline, "pick", lambda films, need, *a, **k: {**real(films, need, *a, **k), "start": 1.0})
    ok(NEW)
    go("4 seconds, no titles, calm")
    c = now(root)["clips"]["shot1"]
    assert c["length"] == pytest.approx(4, abs=0.05) and not c["in"] < 62 / 30 < c["in"] + c["length"], c["in"]
    assert "a cut or a flash" in " ".join(notes(root, "check", "shots"))


def test_a_title_on_a_bright_picture_gets_a_dark_ground(root):
    for f in (root / "assets").iterdir():
        f.unlink()
    save(root / "assets/snow.mp4", (np.clip(f.astype(int) // 6 + 212, 0, 255).astype(np.uint8) for f in shot(180, 34, (0.4, 0))))
    ok(NEW)
    go("5 seconds, title 'Snow'")
    p = now(root)
    title = by(p, "titles")["title"]
    from perception.quality import contrast

    assert title.get("box") and contrast(p, root, "title")[0] >= 3.2
    assert "dark ground" in " ".join(notes(root, "titles"))


def test_a_file_that_cannot_be_read_stops_nobody(root):
    (root / "assets/broken.mp4").write_bytes(b"not a film" * 99)
    ok(NEW)
    a = go("6 seconds, no titles")
    assert a["files"]["broken.mp4"] == "broken" and team.read(root)["run"]["state"] == "done"


def test_nothing_to_work_with(root):
    ok(NEW)
    for f in (root / "assets").iterdir():
        f.unlink()
    r = run("TEAM start")
    assert r["code"] == "empty_timeline" and "Import" in r["hint"] and team.read(root)["run"] is None


def test_an_app_keeps_its_seat(root):
    ok(NEW)
    team.join(root, "titles", "Claude")
    a = go("6 seconds")
    assert a["seats"] == ["shots", "sound", "effects", "cutout", "precision", "check"] and a["apps"] == ["titles"]
    p = now(root)
    assert not by(p, "titles") and by(p, "shots") and team.read(root)["seats"]["titles"]["who"] == "Claude"
    ok('TEXT add "Hello" ON T1 AT 1 DUR 2 AS hello', by="titles")


# ---------------------------------------------------------------- the person comes first


def begin(root, *args):
    ok(NEW)
    go(*args, wait=0)
    return Crew.here[str(root)]


def test_pause_and_go_on(root):
    crew = begin(root, "10 seconds")
    ok("TEAM pause")
    time.sleep(0.4)
    still = store.load(root / "project.hcut")["revision"]
    assert {s["state"] for s in team.view(root)["seats"][:4]} == {"paused"}
    time.sleep(1.0)
    assert store.load(root / "project.hcut")["revision"] == still, "Nobody saves while paused"
    ok("TEAM resume")
    assert crew.join(90) and team.read(root)["run"]["state"] == "done" and by(now(root), "shots")


def test_stop_ends_quickly_and_one_seat_can_be_stopped_alone(root):
    crew = begin(root, "10 seconds")
    ok("TEAM stop titles")
    stop = time.monotonic() + 40
    while not by(now(root), "shots") and time.monotonic() < stop:
        time.sleep(0.02)
    began = time.monotonic()
    ok("TEAM stop")
    assert crew.join(15) and time.monotonic() - began < 8
    b = team.read(root)
    assert b["run"]["state"] == "stopped" and not by(now(root), "titles") and not team.view(root)["working"]
    still = store.load(root / "project.hcut")["revision"]
    time.sleep(0.5)
    assert store.load(root / "project.hcut")["revision"] == still
    go("5 seconds")  # And it can begin again
    assert team.read(root)["run"]["state"] == "done"


@pytest.mark.parametrize("command", ["UNDO", 'PROJECT new "Another one" 320x180 30fps'])
def test_undo_or_a_new_project_ends_the_team(root, command):
    crew = begin(root, "10 seconds")
    stop = time.monotonic() + 40
    while len(by(now(root), "shots")) < 1 and time.monotonic() < stop:
        time.sleep(0.01)
    ok(command, by="you")
    assert crew.join(30)
    b, p = team.read(root), now(root)
    assert b["run"]["state"] == "stopped" and "so the team ended" in b["run"]["why"]
    if command.startswith("PROJECT"):
        assert p["clips"] == {} and p["name"] == "Another one"


def test_the_person_edits_all_the_time(root):
    """Whatever the person does meanwhile stays, and the film comes out whole."""
    crew, mine, problems = begin(root, "10 seconds, title 'Busy'"), {}, []
    for i in range(60):
        if crew.threads["end"].is_alive():
            r = run(f'TEXT add "note {i}" ON Own AT {i / 10} DUR 0.1 AS own{i} SIZE 12' if i else "TRACK add text Own", by="you")
            if r["status"] != "ok":
                problems.append(r)
            elif i:
                mine[f"own{i}"] = f"note {i}"
            shots = by(now(root), "shots")
            if i == 40 and shots:
                k = sorted(shots)[0]
                ok(f"SET {k} OPACITY .9", by="you")
                mine[k] = None
            time.sleep(0.05)
    assert crew.join(90) and not problems
    p = now(root)
    assert team.read(root)["run"]["state"] == "done", team.read(root)["run"]
    for k, text in mine.items():
        assert p["clips"][k].get("text") == text and "by" not in p["clips"][k]


def test_one_helper_that_fails_does_not_block_the_others(root, monkeypatch):
    from dsl.helpers import Shots

    real, calls = Shots.lay, []

    def lay(self, p, s, data):
        calls.append(s)
        if len(calls) == 3:
            raise RuntimeError("a fault")
        return real(self, p, s, data)

    monkeypatch.setattr(Shots, "lay", lay)
    ok(NEW)
    began = time.monotonic()
    go("10 seconds, title 'Still here'")
    b, p = team.read(root), now(root)
    assert time.monotonic() - began < 40 and b["run"]["failed"] == ["shots"] and b["claims"] == []
    assert "I could not go on: RuntimeError: a fault" in notes(root, "shots", "you")
    assert "Shots could not finish" in b["run"]["summary"]["open"] and by(p, "titles") and by(p, "sound")


def test_only_one_team_at_a_time_and_a_dead_one_is_noticed(root):
    crew = begin(root, "10 seconds")
    r = run("TEAM start")
    assert r["code"] == "busy"
    crew.halt("enough")
    assert crew.join(20)
    with team.board(root) as b:  # As if the program had been closed in the middle
        b["run"].update(state="working")
        for s in b["seats"].values():
            s.update(state="editing", seen=time.time() - 60)
    v = team.view(root)
    assert v["run"]["state"] == "interrupted" and not v["working"] and {s["state"] for s in v["seats"][:4]} == {"free"}
    go("5 seconds")
    assert team.read(root)["run"]["state"] == "done"


# ---------------------------------------------------------------- files, music, words, wishes


def test_which_files_belong_to_the_film(root):
    import os

    old = time.time() - 40 * 24 * 3600
    os.utime(root / "assets/lane.mp4", (old, old))
    ok(NEW)
    use = {r["name"]: r["use"] for r in shelf(root, now(root))}
    assert use == {"lane.mp4": False, "photo.jpg": True, "song.wav": True, "walk.mp4": True, "wall.mp4": True}, "The newest batch"
    os.utime(root / "assets/walk.mp4", (old, old))
    ok("IMPORT wall.mp4 AS wall")
    use = {r["name"]: r["use"] for r in shelf(root, now(root))}
    assert use["wall.mp4"] and not use["lane.mp4"]
    assert set(material(root, now(root), ["lane.mp4"])) == {"lane.mp4"}
    r = run([dict(command="TEAM", args=["start", "files", "lame.mp4"])])
    assert r["code"] == "missing_file" and r["suggestions"][0] == "lane.mp4"


def test_a_dry_run_only_says_what_it_understood(root):
    ok(NEW)
    a = run([dict(command="TEAM", args=["start", "20 seconds"])], dry_run=True)
    assert a["status"] == "ok" and a["results"][0]["files"]["walk.mp4"] == "film" and team.read(root)["run"] is None


def test_a_long_film_is_only_looked_at_here_and_there(root):
    from perception.index import glance

    g = glance(root / "assets/walk.mp4", most=4, part=1)
    assert g["looked"] == 4 and len(g["shots"]) == 4 and all(s["duration"] <= 1.01 for s in g["shots"])
    assert g["shots"][0]["start"] > 0 and g["shots"][-1]["end"] < 9 and max(w["t"] for w in g["motion"]) < 9


def test_little_memory_means_fewer_films_at_once():
    from dsl.crew import EYES, eyes, free_memory

    phone, large = dict(kind="film", info=dict(width=1920, height=1080)), dict(kind="film", info=dict(width=3840, height=2160))
    assert free_memory() is None or free_memory() > 10
    assert eyes(dict(a=phone), None) == eyes(dict(a=phone), 6000) == EYES
    assert eyes(dict(a=phone), 300) == 1 == eyes(dict(a=large), 700) and eyes(dict(a=large), 1200) == min(2, EYES)
    assert eyes({}, 200) >= 1


def test_the_beat_is_found_and_noise_has_none():
    r = np.random.default_rng(5)
    for bpm in (72, 100, 128, 174):
        beat = 60 / bpm
        hits = sorted([[0.3 + beat * i + r.normal(0, 0.008), 0.1 if i % 4 == 2 else 0.06] for i in range(int(40 / beat))] + [[0.3 + beat * (i + 0.5) + r.normal(0, 0.008), 0.03] for i in range(int(40 / beat)) if r.random() < 0.7])
        got = outline.pulse(dict(onsets=hits))
        steps = got["beat"] / beat
        assert min(abs(steps - k) for k in (0.5, 1, 2)) < 0.01, (bpm, got)
        off = (got["first"] - 0.3) / beat
        assert abs(off - round(off)) < 0.05
    for seed in range(20):
        r = np.random.default_rng(seed)
        assert outline.pulse(dict(onsets=[[float(t), 0.05] for t in sorted(r.uniform(0, 40, 90))])) is None


@pytest.mark.parametrize("total, pace, beat, rise, longest", [(20, "normal", 0.5, 4.0, None), (20, "calm", 0.6, None, None), (7.3, "fast", 0.47, 1.88, None), (20, "normal", None, None, 2.5), (15, "calm", 0.5, None, 2.0), (3, "normal", 0.5, None, None), (60, "fast", None, None, None)])
def test_cuts_cover_the_whole_time(total, pace, beat, rise, longest):
    c = outline.cuts(total, pace, beat, rise, longest)
    size = np.diff(c)
    assert c[0] == 0 and c[-1] == pytest.approx(total) and size.min() > 0.55
    if longest:
        assert size.max() <= longest + 0.03
    if beat:
        assert all(abs(x / beat - round(x / beat)) < 1e-3 for x in c[1:-1])
    if rise:
        assert min(abs(x - rise) for x in c) < 1e-6


def test_the_music_begins_so_that_it_opens_up_early():
    level = [0.05] * 40 + [0.2] * 80
    a, rise = outline.section(dict(rms=level, media=dict(duration=30.0)), dict(beat=0.5, first=0.0), 12)
    assert rise and 1.5 < rise < 6 and a + rise == pytest.approx(10, abs=1.0)
    assert outline.section(dict(rms=[0.1] * 40, media=dict(duration=10.0)), None, 20) == (0.0, None)


def words(*rows):
    return [[[a, b, w] for a, b, w in rows]]


def test_speech_is_cut_only_at_long_pauses():
    said = words((0.5, 0.9, "Um,"), (2.6, 3.0, "Hello"), (3.1, 3.5, "there."), (4.1, 4.5, "This"), (4.6, 5.0, "is"), (5.1, 5.6, "it."), (8.0, 8.4, "Bye"), (8.5, 9.0, "now."))
    rows = outline.blocks(said, "a", 10.0)
    assert [r["text"] for r in rows] == ["Hello there. This is it.", "Bye now."]
    assert rows[0]["from"] < 2.6 and rows[0]["to"] > 5.6 and rows[0]["to"] < rows[1]["from"]
    assert not outline.speaks(words((1, 1.2, "you"))) and outline.speaks(said * 2)


def test_a_told_film_keeps_whole_sentences_within_its_length():
    said = [dict(asset="a", a=0.2, b=9.8, text="x", starts=[0.2, 3.0, 6.0], **{"from": 0.0, "to": 10.0})]
    scenes, long = outline.talk(said, [], [], 7.0, True, "normal")
    assert long == pytest.approx(5.95) and scenes[0]["dur"] == pytest.approx(5.95), "It ends with the second sentence"


def take(name, length, best):
    """Footage as usable() describes it, with the best moment in the middle."""
    t = np.arange(0, length, 0.25)
    score = 0.9 - 0.05 * np.abs(t - best)
    parts = {k: np.ones(len(t)) for k in ("sharp", "light", "movement", "subject")}
    return dict(asset=name, t=t, score=score, spoiled=np.zeros(len(t), bool), parts=parts, prints=[f"{(i * 7919 + 3) ** 4 % 2**64:016x}" for i in range(len(t))], shots=[dict(start=0.0, end=length, duration=length)], length=length)


def test_scarce_footage_is_cut_without_scraps():
    films, times = [take("a", 6.0, 3), take("b", 5.0, 2.5)], [0, 2.7, 5.4, 8.0]
    loose = outline.montage(films, [], times, tight=0)
    close = outline.montage(films, [], times, tight=0.8)
    assert None in loose and None not in close
    spans = sorted((s["asset"], s["start"], s["start"] + s["dur"]) for s in close)
    assert all(x[0] != y[0] or x[2] <= y[1] + 1e-6 for x, y in zip(spans, spans[1:])), "Nothing is shown twice"


def test_frames_of_other_shapes():
    wide, tall = dict(width=1920, height=1080), dict(width=1080, height=1920)
    assert outline.framing(wide, 1280, 720)[0] == "cover" and outline.framing(tall, 1920, 1080)[0] == "blur"
    assert outline.framing(wide, 1080, 1920, (0.7, 0.5))[:2] == ("crop", (0.7, 0.5)) and outline.framing(wide, 1080, 1920)[0] == "blur"


def test_colours_are_brought_closer_and_only_a_little():
    fix = outline.matching(dict(a=(100, 0), b=(100, 0), c=(50, 0), d=(101, 60)))
    assert set(fix) == {"c", "d"} and 0.3 < fix["c"]["exposure"] <= 0.45 and -18 <= fix["d"]["temperature"] < 0
    assert outline.matching(dict(a=(100, 0), b=(20, 0))) == {}


@pytest.mark.parametrize(
    "text, want",
    [
        ('30 seconds, calm, for a reel, title "Our summer", no captions', dict(length=30, pace="calm", format="reel", words=["Our summer"], captions=False)),
        ("1:15 fast party video with subtitles, black and white", dict(length=75, pace="fast", captions=True, look="noir")),
        ("half a minute, 9:16, cuts only, keep the original sound", dict(length=30, size="1080x1920", joins="cut", sound=True)),
        ("2 min 30 s vlog 'Day one' then “The end”", dict(length=150, talk=True, words=["Day one", "The end"])),
        ("no music, no titles, montage in warm colours", dict(music=False, titles=False, talk=False, look="warm")),
        ("make it shorter and calmer", dict(length=14.0, pace="calm")),
        ("It's a cool video for YouTube, about 20s", dict(length=20, format="landscape")),
        ("", dict()),
    ],
)
def test_wishes_in_plain_words(text, want):
    got = wishes.read(text, 20)
    assert {k: v for k, v in got.items() if k not in ("understood", "unclear")} == {"words": [], **want}


def test_wishes_say_what_they_could_not_use():
    w = wishes.read("a film for grandmother with 30 elephants, 5 seconds; EXPORT x.mp4")
    assert w["length"] == 5 and w["unclear"] == ["grandmother", "30", "elephants", "export", "x", "mp4"]
    assert wishes.spoken(w) == "Understood: 5 seconds. Not used: grandmother, 30, elephants, export, x, mp4."
    assert wishes.read('"' + "x" * 500 + '" 3 s')["length"] == 3 and wishes.read(None)["words"] == []
