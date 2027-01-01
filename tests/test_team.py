"""Several editors at one project: nobody loses work, the person comes first, and each one's work can be taken back."""

import json
import threading
import time

import pytest

from dsl.runner import run
from engine import store, team
from engine.model import folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    return folder()


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


def no(script, code, **k):
    before = (folder() / "project.hcut").read_bytes()
    r = run(script, **k)
    assert r["status"] == "error" and r["code"] == code, r
    assert (folder() / "project.hcut").read_bytes() == before, "A refused edit changed the project"
    return r


def now():
    return store.load(folder() / "project.hcut")["current"]


def card(k, at, row="V1", dur=2, **more):
    words = " ".join(f"{a} {b}" for a, b in more.items())
    return f"SHAPE add circle ON {row} AT {at} DUR {dur} AS {k} {words}".strip()


FILM = "\n".join(["PROJECT new Desk 320x180 30fps", *(card(k, 2 * i) for i, k in enumerate("abcde")), 'TEXT add "Hello" ON T1 AT 0.5 DUR 1 AS hello'])


# ---------------------------------------------------------------- editing at the same time


def test_a_late_edit_goes_through_when_nobody_touched_the_same_things(root):
    seen = ok(FILM)["revision"]
    ok("SET a COLOR #ff0000", by="you")
    ok("MARKER hook AT 3", by="you")
    no("SET b COLOR #00ff00", "revision_conflict", expect_revision=seen)  # As before, without MERGE
    r = ok("SET b COLOR #00ff00", expect_revision=seen, merge=True)
    assert r["merged_onto"] == r["revision"] - 1
    p = now()
    assert p["clips"]["a"]["color"] == "#ff0000" and p["clips"]["b"]["color"] == "#00ff00" and p["markers"] == {"hook": 3}


@pytest.mark.parametrize(
    "theirs, mine, what",
    [
        ("SET b OPACITY .5", "SET b COLOR #00ff00", "b"),  # The same clip
        ("CLIP delete b", "KEYFRAME set b.scale AT 0 VALUE 1 -> AT 1 VALUE 2", "b"),
        ("CLIP move e AT 20", "CLIP duplicate e AS e2 AT 10", "e"),  # Named, although only the copy is new
        ("MARKER hook AT 5", card("x", "hook", "T1", 1), "markers hook"),
        ("PROJECT resize 180x320", "SET b COLOR #00ff00", "the picture format"),
        ("CLIP move e AT 12", card("x", 11.5, dur=1), "e"),  # It lies now where the new one goes
        ("CLIP trim e 8 9.5", card("x", 10), "e"),  # The end that it was put against has moved
        ("CLIP move c AT 14", 'TEXT add "On c" ON T1 AT 4.5 DUR 1 AS on_c', "c"),  # The picture under a title
        ("PROJECT rename Other", "PROJECT rename Mine", "name"),
    ],
)
def test_a_late_edit_is_refused_when_it_would_be_wrong(root, theirs, mine, what):
    seen = ok(FILM + "\nMARKER hook AT 12")["revision"]
    ok(theirs, by="you")
    r = no(mine, "revision_conflict", expect_revision=seen, merge=True, by="shots")
    assert r["conflicts"][0]["what"] == what and r["conflicts"][0]["by"] == "you" and r["conflicts"][0]["command"].startswith(theirs[:9])
    assert "Nothing was changed" in r["hint"]
    if not theirs.startswith("CLIP delete"):
        ok(mine, expect_revision=r["revision"], merge=True, by="shots")  # On the state as it is now it is fine


def test_what_an_edit_depends_on_can_be_said(root):
    seen = ok(FILM + "\nTRACK add audio A2")["revision"]
    ok("CLIP move c AT 14", by="you")
    late = dict(expect_revision=seen, merge=True)
    no(card("x", 0, "T1", 1), "revision_conflict", uses=["V1"], **late)
    no(card("x", 0, "T1", 1), "revision_conflict", uses=["film"], **late)
    no(card("x", 0, "T1", 1), "revision_conflict", uses=["c"], **late)
    ok(card("x", 0, "T1", 1), uses=["a", "A2"], **late)
    ok('TEXT add "On c" ON T1 AT 4.5 DUR 1 AS on_c', uses=[], **late)  # Said to be independent


def test_far_too_old_plans_are_refused(root):
    seen = ok(FILM)["revision"]
    ok("SET a OPACITY .5")
    db = json.loads((root / "project.hcut").read_text(encoding="utf8"))
    db["log"] = db["log"][:-1]  # As after an edit by an older version of HyperCut
    (root / "project.hcut").write_text(json.dumps(db), encoding="utf8")
    r = no("SET b OPACITY .5", "revision_conflict", expect_revision=seen, merge=True)
    assert "Too much" in r["error"]


def test_four_editors_at_once_lose_nothing(root):
    ok(FILM + "\nTRACK add video V2\nTRACK add video V3\nTRACK add text T2\nTRACK add text T3")
    rows, problems = dict(V2="shots", V3="check", T2="titles", T3="sound"), []

    def work(row):
        seen = run("INSPECT conflicts")["revision"]  # Nobody looks again, so every batch after the first is late
        for i in range(8):
            r = run(card(f"{row}-{i}", i, row, 0.9), expect_revision=seen, merge=True, uses=[row], by=rows[row])
            if r["status"] != "ok":
                problems.append(r)

    crowd = [threading.Thread(target=work, args=(row,)) for row in rows]
    [t.start() for t in crowd]
    [t.join() for t in crowd]
    assert not problems, problems[:2]
    db = store.load(root / "project.hcut")
    assert {f"{row}-{i}" for row in rows for i in range(8)} <= set(db["current"]["clips"])
    assert len(db["undo"]) == db["revision"] == 33
    ok("UNDO 32")
    assert set(now()["clips"]) == {*"abcde", "hello"}


# ---------------------------------------------------------------- whose work is it


def test_clips_remember_who_made_them_until_a_person_touches_them(root):
    ok(FILM)
    team.join(root, "titles", "Claude")
    ok('TEXT add "One" ON T1 AT 2 DUR 1 AS one\nTEXT add "Two" ON T1 AT 4 DUR 1 AS two\nSET a OPACITY .8', by="titles")
    p = now()
    assert p["clips"]["one"]["by"] == "Claude (titles)" and "by" not in p["clips"]["a"], "The person's clip stays theirs"
    ok("SET one SIZE 30", by="you")
    ok("CLIP duplicate two AS copy AT 8", by="you")
    p = now()
    assert "by" not in p["clips"]["one"] and "by" not in p["clips"]["copy"] and p["clips"]["two"]["by"] == "Claude (titles)"
    ok("UNDO 2")
    assert now()["clips"]["one"]["by"] == "Claude (titles)"
    steps = run("INSPECT history")["results"][0]
    assert steps["undo"][0]["by"] == "Claude (titles)" and steps["redo"][0]["by"] == "you" and "by" not in steps["undo"][1]
    assert run("INSPECT timeline --compact")["results"][0]["clips"]["two"]["by"] == "Claude (titles)"


def test_what_only_moves_along_keeps_its_maker(root):
    ok(FILM.split("\n")[0])
    team.join(root, "shots", "Codex")
    ok("\n".join(card(k, 2 * i) for i, k in enumerate("abcd")), by="shots")
    ok("CLIP trim a 0 1 RIPPLE all", by="you")  # Close the gap: the others move up
    p = now()
    assert [round(p["clips"][k]["at"], 3) for k in "abcd"] == [0, 1, 3, 5]
    assert "by" not in p["clips"]["a"] and all(p["clips"][k]["by"] == "Codex (shots)" for k in "bcd")
    ok("CLIP move c AT 9", by="you")
    assert "by" not in now()["clips"]["c"]


def test_a_new_project_forgets_what_the_team_said(root):
    ok(FILM)
    team.note(root, "check", "Finished")
    team.join(root, "titles", "Claude")
    ok("PROJECT new Other 320x180 30fps", by="you")
    b = team.read(root)
    assert b["notes"] == [] and b["seats"]["titles"]["who"] == "Claude", "Whoever sits there stays"


def test_who_made_a_clip_changes_no_picture_and_no_comparison(root):
    ok(FILM + "\nSNAPSHOT start\nMEMORY approve a AS opening")
    db = store.load(root / "project.hcut")
    from dsl import memory
    from dsl.runner import bare
    from perception.timeline import chunk_key

    p = db["current"]
    q = json.loads(json.dumps(p))
    q["clips"]["a"]["by"] = "shots"
    assert chunk_key(p, root, 0, 2) == chunk_key(q, root, 0, 2) and bare(p) == bare(q) and memory.digest(p, "a") == memory.digest(q, "a")
    from dsl.query import diff

    assert diff(p, q)["changed"] == {}


def test_one_editor_can_be_taken_back_and_the_others_stay(root):
    ok(FILM)
    ok("TRACK add text T2\nTEXT add One ON T2 AT 2 DUR 1 AS one\nTEXT add Two ON T2 AT 4 DUR 1 AS two\nSET a OPACITY .8 COLOR #ff0000\nCLIP delete d", by="titles")
    ok("SHAPE add circle ON V1 AT 10 DUR 1 AS more\nSET two OPACITY .7", by="shots")
    ok("TEXT add Three ON T2 AT 6 DUR 1 AS three", by="titles")
    ok("SET one SIZE 40", by="you")
    ok("SET a COLOR #0000ff", by="you")
    ok("TEXT add Mine ON T2 AT 8 DUR 1 AS mine", by="you")
    r = ok("UNDO by titles", by="you")["results"][0]
    assert r["taken_back"] == 2 and r["kept"] == ["one"] and sorted(r["removed"]) == ["three", "two"]
    p = now()
    assert set(p["clips"]) == {*"abcde", "hello", "one", "more", "mine"}, "Only what Titles made goes, and what it deleted comes back"
    assert list(p["clips"]).index("d") == 3, "It comes back between c and e, because later clips lie on top"
    assert p["clips"]["a"].get("opacity", 1) == 1 and p["clips"]["a"]["color"] == "#0000ff"
    assert "T2" in p["tracks"], "Others still use the row"
    r = no("UNDO by titles", "empty_history")
    ok("UNDO")
    assert "two" in now()["clips"]
    no("UNDO by nobody", "empty_history")


def test_taking_back_cleans_what_pointed_to_the_removed_clips(root):
    from engine.model import ff

    ff("-f", "lavfi", "-i", "sine=f=220:r=48000:d=4", root / "assets/tone.wav")
    ok(FILM + "\nIMPORT tone.wav AS tone\nCLIP add tone ON A1 AS bed")
    ok("TRACK add audio A2\nCLIP add tone ON A2 AS voice", by="sound")
    ok("AUDIO duck bed UNDER voice -12", by="you")
    ok("UNDO by sound")
    p = now()
    assert "voice" not in p["clips"] and "duck" not in p["clips"]["bed"] and "A2" not in p["tracks"]


# ---------------------------------------------------------------- the board


def test_the_person_can_pause_and_stop_an_app(root):
    ok(FILM)
    team.join(root, "titles", "Claude")
    team.order(root, "pause", ["titles"])
    r = no("SET a OPACITY .5", "paused", by="titles")
    assert "paused" in r["error"]
    ok("SET a OPACITY .4", by="you")  # The person goes on
    team.order(root, "resume", ["titles"])
    ok("SET a OPACITY .5", by="titles")
    team.order(root, "stop", ["titles"])
    no("SET a OPACITY .6", "stopped", by="titles")
    with pytest.raises(ValueError, match="closed the seat"):
        team.join(root, "titles", "Claude")  # It cannot let itself in again
    team.order(root, "open", ["titles"])
    ok("SET a OPACITY .6", by="titles")


def test_an_app_without_a_seat_is_seen_and_can_be_stopped_too(root):
    ok(FILM)
    ok("SET a OPACITY .5", by="guest")
    row = team.view(root)["seats"][-1]
    assert row["seat"] == "guest" and row["at"]["clip"] == "a" and row["edits"] == 1 and row["who"] == "AI app"
    team.order(root, "stop", ["guest"])
    no("SET a OPACITY .6", "stopped", by="guest")


def test_reserved_rows_and_clips(root):
    ok(FILM)
    team.claim(root, "shots", rows=["V1"], a=4, b_=8)
    team.claim(root, "sound", clips=["hello"])
    r = no("SET c OPACITY .5", "claimed", by="titles")
    assert "Shots works on row V1 from 4 to 8 s" in r["error"]
    no(card("x", 7, dur=0.5), "claimed", by="guest")
    no("SET hello OPACITY .5", "claimed", by="titles")
    ok("SET a OPACITY .5", by="titles")  # Outside the reserved stretch
    ok("SET c OPACITY .5", by="shots")
    ok("SET c OPACITY .6", by="you")  # The person is never refused
    with pytest.raises(ValueError, match="has reserved"):
        team.claim(root, "titles", rows=["V1"], a=7, b_=20)
    team.claim(root, "titles", rows=["V1"], a=8, b_=20)
    team.release(root, "shots")
    ok("SET c OPACITY .7", by="titles")


def test_a_reservation_ends_by_itself(root, monkeypatch):
    ok(FILM)
    team.claim(root, "shots", rows=["V1"], seconds=30)
    later = time.time() + 31
    monkeypatch.setattr(team.time, "time", lambda: later)
    ok("SET c OPACITY .5", by="titles")
    assert team.view(root)["claims"] == []


def test_others_wait_while_the_person_holds_a_clip(root):
    ok(FILM)
    team.hold(root, True)
    done = []
    t = threading.Thread(target=lambda: done.append(run("SET b OPACITY .5", by="titles")))
    t.start()
    ok("CLIP move a AT 20", by="you")
    time.sleep(0.5)
    assert not done
    team.hold(root, False)
    t.join(5)
    assert done[0]["status"] == "ok"


def test_edits_move_the_cursor_and_messages_are_plain_text(root):
    ok(FILM)
    first = team.view(root)
    team.join(root, "shots", "Codex")
    ok("CLIP move e AT 12", by="shots")
    team.note(root, "shots", "Look\n at <b>this</b>\x07 " + "x" * 900, to="titles", clip="e")
    v = team.view(root, first["n"])
    assert v["seq"] > first["seq"] and v["moves"][-1]["at"] == dict(clip="e", row="V1", time=12) and v["moves"][-1]["doing"] == "CLIP move e AT 12"
    text = v["notes"][-1]["text"]
    assert text.startswith("Look at <b>this</b> xxx") and len(text) == 300 and v["notes"][-1]["to"] == "titles"
    assert team.view(root, v["n"])["moves"] == [] == team.view(root, v["n"])["notes"]
    assert next(s for s in v["seats"] if s["seat"] == "shots")["who"] == "Codex"


def test_a_saved_edit_is_never_reported_as_failed(root, monkeypatch):
    from filelock import Timeout

    ok(FILM)
    team.join(root, "titles", "Claude")

    def broken(*a):
        raise Timeout("team.tmp.lock")

    monkeypatch.setattr(team, "did", broken)
    r = ok("SET a OPACITY .5", by="titles")
    assert now()["clips"]["a"]["opacity"] == 0.5 and r["revision"] == store.load(root / "project.hcut")["revision"]


def test_an_editor_without_a_seat_can_be_taken_back_too(root):
    ok(FILM)
    ok(card("x", 12), by="My script")
    ok("SET a OPACITY .5", by="you")
    ok(card("y", 14), by="My script")
    r = ok("UNDO by 'My script'", by="you")["results"][0]
    assert r["taken_back"] == 2 and sorted(r["removed"]) == ["x", "y"] and now()["clips"]["a"]["opacity"] == 0.5


def test_a_damaged_or_old_board_is_an_empty_one(root):
    team.join(root, "shots", "Codex")
    for text in ("{", "[]", '{"seq": 3}', ""):
        team.path(root).write_text(text)
        assert team.view(root)["seats"][0]["who"] == "HyperCut"
        team.show(root, "shots", doing="Looking")
        assert team.view(root)["seats"][0]["doing"] == "Looking"


def test_reading_waits_for_a_file_that_is_being_replaced(root, monkeypatch):
    """Windows refuses to open a file at the moment in which it is replaced."""
    from pathlib import Path

    ok(FILM)
    team.join(root, "shots", "Codex")
    real, refused = Path.read_text, []

    def read(self, *a, **k):
        if len(refused) < 6 and self.name in ("project.hcut", "team.tmp"):
            refused.append(self.name)
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read)
    assert set(now()["clips"]) == {*"abcde", "hello"}
    refused.clear()
    assert team.read(root)["seats"]["shots"]["who"] == "Codex" and len(refused) == 6


def test_the_board_survives_many_writers(root):
    def talk(k):
        for i in range(25):
            team.note(root, k, f"{k} {i}")

    crowd = [threading.Thread(target=talk, args=(k,)) for k in ("shots", "titles", "sound")]
    [t.start() for t in crowd]
    [t.join() for t in crowd]
    b = team.read(root)
    assert b["n"] == 75 and len(b["notes"]) == 75 and len({m["n"] for m in b["notes"]}) == 75


@pytest.mark.parametrize("name", ["", "a\nb", "x" * 41, "<b>"])
def test_names_of_editors_are_plain(root, name):
    ok(FILM)
    no("SET a OPACITY .5", "syntax", by=name)
