"""Every check must notice the fault it is named after, pass a sound edit, and admit what it cannot see."""

import numpy as np, pytest
from dsl.runner import run
from engine.model import ff, folder
from footage import FPS, clicks, save, shot


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def verify(script="", level="sampled"):
    r = ok(f"{script}\nVERIFY timeline {level}")["results"][-1]
    return r, {c["check"]: c for c in r["checks"]}


GOOD = """PROJECT new v 320x180 30fps
IMPORT a.mp4 AS a
CLIP add a ON V1 AT 0 AS shot
TEXT add "A clear title" ON T1 AT 0.5 DUR 2 AS t SIZE 26 BOX #101010 ANIM_IN fade"""


@pytest.fixture
def film(root):
    save(root / "assets/a.mp4", shot(90, 21, (1, 0)), clicks([0.4, 1.1, 2.2], 3))
    ok(GOOD)
    return root


def test_a_sound_edit_passes_every_level(film):
    for level, count in (("structural", 5), ("sampled", 12), ("full", 19)):
        r, rows = verify(level=level)
        assert r["verdict"] == "PASS" and len(rows) == count, [c for c in r["checks"] if c["status"] != "PASS"]
        assert all(c["method"] and "evidence" in c for c in rows.values())
        assert not set(r["not_covered"]) & set(rows)
    assert r["not_covered"] == []


@pytest.mark.parametrize(
    "fault,check,status",
    [
        ("CLIP trim shot 0 1.5\nCLIP trim t 2 2.5", "timeline", "WARNING"),
        ("SET t POS 99%,50%", "titles_on_canvas", "FAIL"),
        ("SET t TEXT \"ᚠ\"", "fonts", None),
        ("CLIP trim t 0.5 0.6", "reading_time", "FAIL"),
        ("SHAPE add circle ON V1 AT 0 DUR 1 AS far POS 300%,50%", "every_clip_seen", "WARNING"),
        ("TRACK add overlay V3\nSHAPE add rectangle ON V3 AT 0 DUR 3 AS lid MW .5 MH .5", "every_clip_seen", "FAIL"),
        ("SET t COLOR #111111", "contrast", "FAIL"),
        ("TRACK add text T2\nTEXT add Another ON T2 AT 1 DUR 1 AS u SIZE 30", "title_collisions", "FAIL"),
        ("SET shot SCALE 0.5", "borders", "WARNING"),
        ("PROJECT background #00000000\nCLIP trim shot 0 1", "transparency", "WARNING"),
        ("KEYFRAME set t.x AT 0 VALUE .5 -> AT 1 VALUE 1.4", "moving_titles", "WARNING"),
        ("SHAPE add circle ON T1 AT 0 DUR 2 AS dot RADIUS .2\nTRANSITION dot in fade 1ms", "transitions", None),
        ("SHAPE add circle ON V1 AT 0 DUR 2 AS dot POS 300%,50%\nTRANSITION dot in fade 0.5", "transitions", "WARNING"),
    ],
)
def test_faults_are_noticed(film, fault, check, status):
    r, rows = verify(fault)
    if status:
        assert rows[check]["status"] == status, rows[check]
        assert rows[check]["problems"][0]["message"]
    assert r["counts"]["UNCHECKED"] == 0


def test_faults_in_every_frame(root):
    frames = list(shot(150, 22))
    frames[40] = np.zeros_like(frames[40])
    for i in range(60, 75):
        frames[i] = np.zeros_like(frames[i])
    frames[100:130] = [frames[100]] * 30
    save(root / "assets/a.mp4", frames, np.r_[clicks([0.4], 1), np.zeros(4 * 48000)])
    ok("PROJECT new v 320x180 30fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS shot")
    r, rows = verify(level="full")
    for name in ("black_frames", "frozen_frames", "odd_frames", "silence"):
        assert rows[name]["status"] == "WARNING", rows[name]
    assert rows["odd_frames"]["problems"][0]["start"] == pytest.approx(40 / FPS, abs=0.02)
    assert rows["sound"]["status"] == "PASS"
    _, rows = verify("SET shot VOLUME 4", "full")
    assert rows["sound"]["status"] == "FAIL"
    _, rows = verify("SET shot VOLUME 0", "full")
    assert rows["sound"]["status"] == "FAIL"  # Audible clips that make no sound


def test_what_cannot_be_measured_is_not_passed(film, monkeypatch):
    from perception import quality

    (film / "assets/a.mp4").unlink()
    r, rows = verify(level="full")
    assert rows["media"]["status"] == "FAIL"
    for name in ("every_clip_seen", "contrast", "black_frames", "odd_frames", "sound"):
        assert rows[name]["status"] == "UNCHECKED" and rows[name]["why"], rows[name]
    monkeypatch.setattr(quality, "text_box", lambda *a: 1 / 0)
    _, rows = verify("KEYFRAME set t.x AT 0 VALUE .4 -> AT 1 VALUE .6")
    assert rows["titles_on_canvas"]["status"] == rows["moving_titles"]["status"] == "UNCHECKED"
    ok("PROJECT new empty 320x180 30fps")
    assert verify()[0]["verdict"] == "FAIL"


def test_a_finished_file(film):
    r = ok("EXPORT a.mp4\nVERIFY a.mp4")["results"][-1]
    rows = {c["check"]: c for c in r["checks"]}
    assert r["ok"] and r["verdict"] == "PASS", [c for c in r["checks"] if c["status"] != "PASS"]
    assert rows["pictures_match"]["evidence"]["compared"] == 24
    assert rows["sound_matches"]["evidence"]["likeness"] > 0.97
    every = ok("VERIFY a.mp4 full")["results"][-1]
    assert next(c for c in every["checks"] if c["check"] == "pictures_match")["evidence"]["compared"] == 90
    # The timeline goes on, the file stays behind.
    for change, check in (
        ("SET t POS 50%,20%", "pictures_match"),
        ("CLIP slip shot 0.4\nCLIP trim shot 0 2.6", "duration"),
        ("SET shot VOLUME .3", "sound_matches"),
        ("BRIEF set '{\"size\":\"640x360\",\"fps\":60,\"max_megabytes\":0.001}'", "size"),
    ):
        r = run(change + "\nVERIFY a.mp4")
        if r["status"] != "ok":  # The slip needs room at the end of the source
            r = run("CLIP trim shot 0 2.6\nVERIFY a.mp4")
        rows = {c["check"]: c for c in r["results"][-1]["checks"]}
        assert rows[check]["status"] in ("FAIL", "WARNING"), (check, rows[check])
        ok("UNDO")
    assert {"frame_rate", "file_size"} <= {c["check"] for c in r["results"][-1]["checks"] if c["status"] == "FAIL"}


def test_damaged_and_odd_files(film):
    ok("EXPORT a.mp4")
    data = bytearray((film / "out/a.mp4").read_bytes())
    save(film / "out/other.mp4", shot(90, 99), clicks([0.9, 1.9], 3))
    rows = {c["check"]: c for c in ok("VERIFY other.mp4")["results"][-1]["checks"]}
    assert rows["pictures_match"]["status"] == rows["sound_matches"]["status"] == "FAIL"
    ff("-i", film / "out/a.mp4", "-an", "-vf", "scale=240:240,setsar=1", film / "out/square.mp4")
    rows = {c["check"]: c for c in ok("VERIFY square.mp4")["results"][-1]["checks"]}
    assert rows["size"]["status"] == rows["streams"]["status"] == "FAIL"
    assert rows["pictures_match"]["status"] == rows["sound_matches"]["status"] == "UNCHECKED"
    for i in range(len(data) // 2, len(data) // 2 + 4000):
        data[i] ^= 0x5A
    (film / "out/bad.mp4").write_bytes(data)
    r = run("VERIFY bad.mp4")
    assert r["status"] == "error" or r["results"][-1]["verdict"] == "FAIL"
    (film / "out/late.mp4").write_bytes((film / "out/a.mp4").read_bytes())
    ff("-i", film / "out/a.mp4", "-itsoffset", "0.15", "-i", film / "out/a.mp4", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "adelay=150|150,atrim=0:3", film / "out/late2.mp4")
    rows = {c["check"]: c for c in ok("VERIFY late2.mp4")["results"][-1]["checks"]}
    assert rows["sound_matches"]["status"] == "FAIL" or rows["sound_and_picture_length"]["status"] == "FAIL"


def test_brief_can_ask_for_a_level(film):
    r = ok("BRIEF set '{\"verified\":\"sampled\"}'\nCHECK")["results"][-1]
    assert r["passed"]
    r = ok("SET t COLOR #111111\nCHECK")["results"][-1]
    assert r["failed"] == ["verified"] and r["goals"][0]["measured"]["open"][0]["check"] == "contrast"
    (film / "assets/a.mp4").unlink()
    ok("CLIP lift t")
    r = ok("CHECK")["results"][-1]
    assert not r["passed"]
    assert run("BRIEF set '{\"verified\":\"deeply\"}'")["code"] == "invalid_brief"


def test_differences_between_versions(film):
    ok("SNAPSHOT first\nCLIP trim t 0.5 1.8\nSHAPE add circle ON T1 AT 2 DUR 0.7 AS dot POS 85%,20% RADIUS .08")
    r = ok("INSPECT differences first")["results"][0]
    assert r["edits"]["added"] == ["dot"] and "t" in r["edits"]["changed"]
    a = next(d for d in r["picture"] if d["start"] <= 2.0 <= d["end"])
    assert a["start"] == pytest.approx(1.8, abs=0.05) and a["end"] == pytest.approx(2.7, abs=0.05)
    assert a["box"][2] > 0.85 and a["box"][1] < 0.15
    assert r["same_sound"] and not r["same_picture"]
    same = ok("INSPECT differences now now")["results"][0]
    assert same["same_picture"] and same["same_sound"]
    r = ok("SET shot VOLUME 0.2\nINSPECT differences first now 0 1")["results"][0]
    assert not r["same_sound"]
    r = ok("EXPORT a.mp4\nINSPECT gaps")
    r = ok("INSPECT differences a.mp4")["results"][0]
    assert r["same_picture"], r
    ok("SET t POS 50%,20%")
    assert not ok("INSPECT differences a.mp4 now")["results"][0]["same_picture"]
    assert run("INSPECT differences nothing.mp4")["status"] == "error"
