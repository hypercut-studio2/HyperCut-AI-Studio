"""Faults found by the inspection of 25 December 2026, and what came to light while fixing them."""

import json
import av, cv2, numpy as np, pytest
from dsl.runner import run
from engine import export, store
from engine.model import ff, folder
from engine.render import Renderer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


def last(script):
    return ok(script)["results"][-1]


def clips():
    return last("INSPECT timeline")["clips"]


def frame(root, t):
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    try:
        return r.frame(t)[:, :, :3].astype(int)
    finally:
        r.close()


# ------------------------------------------------ 1. an effect on everything


RED = "SHAPE add rectangle ON {on} AT {at} DUR 1 AS {id} MW .5 MH .5 COLOR #ff0000\n"
START = "PROJECT new x 320x180 30fps\n" + RED.format(on="V1", at=0, id="a")


def cyan(root, t):
    """The effect negative turns red into cyan."""
    r, g, b = frame(root, t)[90, 160]
    return r < 40 and g > 200 and b > 200


def test_effect_on_everything_follows_the_edit(root):
    ok(START + "FX add all negative AMOUNT 1")
    assert cyan(root, 0.5)
    ok(RED.format(on="V1", at=1, id="b") + RED.format(on="V1", at=2, id="c"))
    assert clips()["fx-all"]["dur"] == pytest.approx(3)
    assert cyan(root, 0.5) and cyan(root, 1.5) and cyan(root, 2.5)
    ok("CLIP lift c")
    assert clips()["fx-all"]["dur"] == pytest.approx(2)
    ok("UNDO")
    assert clips()["fx-all"]["dur"] == pytest.approx(3)
    r = ok(RED.format(on="V1", at=3, id="d"), dry_run=True)
    assert r["new_duration"] == pytest.approx(4)
    assert clips()["fx-all"]["dur"] == pytest.approx(3)


def test_effect_on_everything_covers_new_tracks(root):
    ok(START + "FX add all negative AMOUNT 1\nTRACK add overlay V9\n" + RED.format(on="V9", at=0, id="b"))
    assert cyan(root, 0.5)
    # Somebody who raises a track above the effect wants it there.
    ok("TRACK raise V9\nTRACK add overlay V10")
    assert not cyan(root, 0.5)


def test_effect_on_everything_can_keep_its_length(root):
    ok(START + "FX add all negative AMOUNT 1 FOLLOW off\n" + RED.format(on="V1", at=1, id="b"))
    assert clips()["fx-all"]["dur"] == pytest.approx(1) and not cyan(root, 1.5)
    ok("FX add all negative AMOUNT 1")
    assert clips()["fx-all"]["dur"] == pytest.approx(2) and cyan(root, 1.5)
    ok("CLIP trim fx-all 0 0.5\n" + RED.format(on="V1", at=2, id="c"))  # Cut by hand
    assert clips()["fx-all"]["dur"] == pytest.approx(0.5)
    r = run("FX add a rain FOLLOW off")
    assert r["status"] == "error" and "all" in r["error"]


def test_saved_projects_keep_their_effect_length(root):
    ok(START + "FX add all negative AMOUNT 1")
    db = store.load(root / "project.hcut")
    db["current"]["clips"]["fx-all"].pop("follow", None)  # As version 0.4 stored it
    store.write(root / "project.hcut", db)
    ok(RED.format(on="V1", at=1, id="b"))
    assert clips()["fx-all"]["dur"] == pytest.approx(1)


def test_speech_cuts_do_not_split_the_effect(root):
    from copy import deepcopy
    from dsl import effects
    from dsl.edit import ripple_words

    ok(START + RED.format(on="V1", at=1, id="b") + "FX add all negative AMOUNT 1")
    p = deepcopy(store.load(root / "project.hcut")["current"])
    ripple_words(p, [[0.5, 0.8]])
    effects.settle(p)
    layers = [k for k, c in p["clips"].items() if c.get("fx")]
    assert layers == ["fx-all"] and p["clips"]["fx-all"]["dur"] == pytest.approx(1.7)


# ------------------------------------------------ 2. quality of the video chip


@pytest.fixture
def chip(monkeypatch):
    """A video chip that works, but refuses to be told a quality."""
    seen, real = [], export.ff

    def ff(*args):
        seen.append(list(map(str, args)))
        name = next((a for a in seen[-1] if a.endswith(("_nvenc", "_qsv", "_videotoolbox"))), None)
        if name and not name.endswith("_qsv"):
            raise ValueError("no such device")
        if name and set(seen[-1]) & {"-global_quality", "-cq", "-q:v"}:
            raise ValueError("Option not found")
        return b"" if name else real(*args)

    monkeypatch.setattr(export, "ff", ff)
    for f in (export.encoder, export.accepted):
        f.cache_clear()
    yield seen
    for f in (export.encoder, export.accepted):
        f.cache_clear()


def test_refused_quality_is_not_lost(root, chip):
    r = ok(START + "EXPORT a.mp4 HW CRF 30\nEXPORT b.mp4 HW CRF 12\nEXPORT c.mp4 CRF 30")
    a, b, c = r["results"]
    assert a["encoder"] == b["encoder"] == c["encoder"] == "libx264"
    said = [w for w in r["warnings"] if w["code"] == "software_encoder"]
    assert len(said) == 2 and "h264_qsv" in said[0]["message"] and "CRF 30" in said[0]["message"]
    files = [(root / "out" / n).read_bytes() for n in ("a.mp4", "c.mp4")]
    assert files[0] == files[1]  # Exactly what the software makes at this quality


def test_a_chip_that_fails_later_is_replaced(root, monkeypatch):
    monkeypatch.setattr(export, "encoder", lambda codec, w, h: "h264_nosuchchip")
    monkeypatch.setattr(export, "accepted", lambda *a: ["-global_quality", "14"])
    r = ok(START + "EXPORT a.mp4 HW CRF 16")
    assert r["results"][0]["encoder"] == "libx264" and r["results"][0]["frames"] == 30
    assert r["warnings"][0]["code"] == "software_encoder"
    with av.open(str(root / "out/a.mp4")) as f:
        assert len(list(f.decode(video=0))) == 30


def test_background_exports_report_the_encoder(root, chip):
    from engine.jobs import Jobs

    ok(START)
    jobs = Jobs()
    row = jobs.wait(jobs.submit("EXPORT j.mp4 HW CRF 20")["id"], 60)
    assert row["status"] == "done" and row["encoder"] == "libx264"
    assert "h264_qsv" in row["warnings"][0]["message"]


# ------------------------------------------------ 3. things that must appear


def uses(extra, *names, goal="uses", value=None):
    goal = {goal: value if value is not None else list(names)}
    r = last(f"PROJECT new p 320x180 30fps\n{extra}\nBRIEF set '{json.dumps(goal)}'\nCHECK")
    return r["passed"], r["goals"][0]


BALL = "SHAPE add circle AS ghost DUR 2 "
WALL = "TRACK add overlay V2\nSHAPE add rectangle ON V2 AS wall AT 0 DUR 2 MW .5 MH .5 COLOR #224466"


@pytest.mark.parametrize(
    "extra,why",
    [
        (BALL + "POS 500%,50%", "outside"),
        (BALL + "OPACITY 0", "transparent"),
        (BALL + "\n" + WALL, "behind wall"),
        ("PROJECT background #ff8800\n" + BALL + "COLOR #ff8800", "looks like"),
        ("TRACK hide V1 on\n" + BALL, "visible track"),
        ("TEXT add other AS t DUR 2", "visible track"),
    ],
)
def test_required_things_must_be_seen(root, extra, why):
    passed, goal = uses(extra, "ghost")
    assert not passed and goal["ok"] is False
    assert why in json.dumps(goal["measured"]), goal


def test_things_that_are_seen_pass(root):
    passed, goal = uses(BALL, "ghost")
    assert passed and goal["measured"]["seen"]["ghost"]["share"] > 0.05
    # It crosses the picture for a tenth of a second only.
    fly = BALL.replace("2 ", "6 ") + "RADIUS .1\nKEYFRAME set ghost.x AT 0 VALUE -3 -> AT 6 VALUE 60"
    assert uses(fly, "ghost")[0]
    assert uses(BALL + "\n" + WALL.replace("DUR 2", "DUR 1"), "ghost")[0]  # Covered at first only
    assert uses("SHAPE add circle AS dot DUR 2 RADIUS 5%\nCOMPOUND box ON V1 dot", "dot")[0]


def test_a_single_pixel_is_not_enough(root):
    passed, goal = uses("SHAPE add rectangle AS ghost DUR 2 MW .0005 MH .0005 COLOR #ffffff", "ghost")
    assert not passed, goal


def test_story_looks_inside_its_own_time(root):
    story = [{"id": "end", "from": 2, "to": 4, "uses": ["ghost"]}]
    move = "SHAPE add circle AS ghost DUR 4\nKEYFRAME set ghost.x AT 0 VALUE .5 -> AT 2 VALUE .5 -> AT 2.05 VALUE 5"
    passed, goal = uses(move, goal="story", value=story)
    assert not passed and "outside" in json.dumps(goal["measured"])
    story[0].update({"from": 0, "to": 2})
    assert uses(move, goal="story", value=story)[0]


def test_sound_must_be_heard(root):
    ff("-f", "lavfi", "-i", "sine=440:d=2", root / "assets/tone.wav")
    ff("-f", "lavfi", "-i", "anullsrc=d=2", "-t", "2", root / "assets/none.wav")
    ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2", "-f", "lavfi", "-i", "sine=300:d=2", "-shortest", root / "assets/talk.mp4")
    bed = "IMPORT {0} AS bed\nCLIP add bed ON A1 AT 0 AS music "
    assert uses(bed.format("tone.wav"), "bed", "music")[0]
    for change in ("MUTE on", "VOLUME 0"):
        passed, goal = uses(bed.format("tone.wav") + change, "bed")
        assert not passed and ("muted" in str(goal) or "silent" in str(goal)), goal
    assert not uses(bed.format("none.wav"), "bed")[0]
    # A speaker under cutaway pictures is still in the film, by voice.
    passed, goal = uses("IMPORT talk.mp4 AS talk\nCLIP add talk ON V1 AT 0 AS said\n" + WALL, "said")
    assert passed and goal["measured"]["seen"]["said"]["how"] == "heard only"


def test_what_cannot_be_drawn_is_unchecked(root):
    cv2.imwrite(str(root / "assets/a.png"), np.full((90, 160, 3), 200, np.uint8))
    ok("PROJECT new p 320x180 30fps\nIMPORT a.png AS pic\nCLIP add pic ON V1 AT 0 AS shot\nBRIEF set '{\"uses\":[\"shot\"]}'")
    assert last("CHECK")["passed"]
    (root / "assets/a.png").unlink()
    r = last("CHECK")
    assert not r["passed"] and r["unchecked"] == ["uses"]


def test_a_share_of_something_must_be_visible(root):
    half = "SHAPE add rectangle AS logo DUR 2 MW .1 MH .1 POS 0%,50%"
    want = [{"id": "logo", "part": 0.9}]
    passed, goal = uses(half, goal="visible", value=want)
    assert not passed and 0.4 < goal["measured"]["logo"]["part"] < 0.6
    assert uses(half, goal="visible", value=[{"id": "logo", "part": 0.4}])[0]
    middle = half.replace("0%,50%", "50%,50%")
    assert uses(middle, goal="visible", value=["logo"])[0]
    assert not uses(middle, goal="visible", value=[{"id": "logo", "area": 0.2}])[0]
    late = middle + "\nTEXT add x AS t AT 0 DUR 4"
    assert not uses(late, goal="visible", value=[{"id": "logo", "from": 1, "to": 3}])[0]
    for bad in ('[{"part":1}]', '[{"id":"logo","part":2}]', '["logo",3]', '[{"id":"logo","size":1}]'):
        assert run("BRIEF set '{\"visible\":%s}'" % bad)["code"] == "invalid_brief"


def test_inspect_visibility(root):
    ok("PROJECT new p 320x180 30fps\n" + BALL + "RADIUS .3\n" + WALL + "\nSET wall MW .25 MX .25")
    r = last("INSPECT visibility")
    assert r["clips"]["wall"]["state"] == "visible"
    ball = r["clips"]["ghost"]
    assert 0.3 < ball["least_visible"] < 0.7 and ball["covered_by"] == ["wall"]
    assert ball["least_inside"] == 1
    r = last("SET ghost X 1.5\nINSPECT visibility ghost")
    assert list(r["clips"]) == ["ghost"] and "outside" in r["clips"]["ghost"]["why"]


# ------------------------------------------------ found while testing the above


def test_a_briefly_locked_folder_does_not_lose_an_edit(root, monkeypatch):
    """A virus scanner or a sync client can hold a new file open for a moment."""
    import os
    from engine import revisions

    real, refused = os.replace, {}

    def busy(src, dst):
        refused[str(dst)] = refused.get(str(dst), 0) + 1
        if refused[str(dst)] < 3:
            raise PermissionError(13, "The process cannot access the file")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", busy)
    r = ok(START + "FRAME 0 still.png")  # Two files, so they are staged in a folder
    assert (root / "out/still.png").is_file() and clips()["a"]
    assert not (root / ".publish").exists() and r["revision"] == 1
    assert revisions.replace is store.replace


def test_remembered_results_have_short_names(root, monkeypatch):
    """Windows refuses paths above 260 characters, so a deep workspace leaves little room."""
    from perception import index, words

    names, write = [], store.write
    monkeypatch.setattr(store, "write", lambda path, data: (names.append(path.name), write(path, data)))
    monkeypatch.setattr(index, "transcript", lambda *a: [dict(words=[[0.1, 0.4, "hello"]])])
    ff("-f", "lavfi", "-i", "sine=440:d=1", root / "assets/voice.wav")
    assert words.spoken(root, root / "assets/voice.wav")[0][0][2] == "hello"
    ok("IMPORT voice.wav AS v\nINSPECT video v")
    names += [f.name for f in (root / "cache").iterdir()]
    assert names and max(map(len, names)) <= 60, sorted(names, key=len)[-3:]


def test_a_held_scratch_file_does_not_turn_success_into_failure(root, monkeypatch):
    """The edit is saved. Only tidying up is late, and sweep() does that another time."""
    held, write = [], store.write

    def hold(path, data):
        write(path, data)
        held.append((path.parent / "held.bin").open("wb"))

    monkeypatch.setattr(store, "write", hold)
    try:
        r = run("TEXT add Hi AS t DUR 1")
        assert r["status"] == "ok", r["error"]
        assert "t" in clips()
    finally:
        for f in held:
            f.close()


def test_a_file_in_use_is_named(root, monkeypatch):
    def refuse(*_):
        raise PermissionError(13, "Access is denied", str(root / "project.hcut"))

    monkeypatch.setattr(store, "write", refuse)
    r = run("TEXT add Hi AS t DUR 1")
    assert r["code"] == "busy" and "project.hcut" in r["error"] and "again" in r["hint"]
