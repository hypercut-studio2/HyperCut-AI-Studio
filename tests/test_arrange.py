"""Edges of clips, ripple editing, transitions between shots, tracks, history and versions."""

import json

import numpy as np
import pytest

from dsl.runner import run
from engine.audio import mix
from engine.model import ff, folder
from engine.render import Renderer


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


def bad(script, words):
    r = run(script)
    assert r["status"] == "error" and words in r["error"] + str(r.get("hint")), r
    return r


def now():
    return json.loads((folder() / "project.hcut").read_text(encoding="utf8"))["current"]


def picture(t, p=None):
    r = Renderer(p or now(), folder())
    try:
        return r.frame(t)[:, :, :3].astype(int).copy()
    finally:
        r.close()


def loud(t, p=None, width=0.02):
    """Largest sample in the moment before t."""
    p = p or now()
    y = mix(p, folder(), 0, max(c["at"] + c["dur"] for c in p["clips"].values()))
    return float(np.abs(y[max(0, round((t - width) * 48000)) : round(t * 48000)]).max())


def starts(*names):
    c = now()["clips"]
    return [round(c[k]["at"], 4) for k in names]


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """Two plain coloured films with a tone, and a longer song."""
    monkeypatch.setenv("HC_HOME", str(tmp_path / "studio"))
    a = folder() / "assets"
    for name, color, hz, length in (("red", "red", 300, 6), ("blue", "blue", 900, 6)):
        ff("-f", "lavfi", "-i", f"color=c={color}:s=160x90:r=30:d={length}", "-f", "lavfi", "-i", f"sine=f={hz}:r=48000:d={length}", "-shortest", "-pix_fmt", "yuv420p", a / f"{name}.mp4")
    ff("-f", "lavfi", "-i", "sine=f=120:r=48000:d=20", a / "song.wav")
    ok('PROJECT new "Desk" 160x90 30fps\nIMPORT red.mp4 AS red\nIMPORT blue.mp4 AS blue\nIMPORT song.wav AS song')


FADE = "\nTRANSITION c out fade 1\nSET c FADEOUT 1"


@pytest.mark.parametrize(
    "script",
    [
        "CLIP add red ON V1 AT 0 OUT 3 AS c" + FADE,
        "CLIP add red ON V1 AT 0 OUT 6 AS c\nCLIP trim c 0 3" + FADE,
        "CLIP add red ON V1 AT 0 OUT 6 AS c" + FADE + "\nCLIP trim c 0 3",
        "CLIP add red ON V1 AT 0 OUT 6 AS c\nCLIP split c AT 3 AS d\nCLIP delete d" + FADE,
        "CLIP add red ON V1 AT 0 OUT 3 AS c" + FADE + "\nCLIP trim c 0 2\nCLIP trim c 0 3",
    ],
    ids=["untouched", "trimmed first", "trimmed later", "split first", "shorter and longer"],
)
def test_a_fade_out_ends_where_the_clip_ends(desk, script):
    ok(script)
    assert picture(1.5)[:, :, 0].mean() > 240
    assert 90 < picture(2.5)[:, :, 0].mean() < 170
    assert picture(2.966)[:, :, 0].mean() < 40
    assert loud(1.5) > 0.08 and loud(2.6) < 0.06 and loud(3.0) < 0.01


def test_a_fade_in_starts_where_the_clip_starts(desk):
    ok("CLIP add red ON V1 AT 0 OUT 6 AS c\nCLIP trim c 2 6\nTRANSITION c in fade 1\nSET c FADEIN 1")
    assert picture(2.0)[:, :, 0].mean() < 40 and 90 < picture(2.5)[:, :, 0].mean() < 170
    assert loud(2.03) < 0.01 and loud(4) > 0.08


def test_a_split_leaves_the_entrance_left_and_the_exit_right(desk):
    ok("CLIP add red ON V1 AT 0 OUT 4 AS c\nTRANSITION c in fade 1\nTRANSITION c out fade 1\nSET c FADEIN 1 FADEOUT 1")
    whole = [picture(t) for t in (0.5, 1.9, 2.1, 3.5)]
    ok("CLIP split c AT 2 AS d")
    c = now()["clips"]
    assert "outro" not in c["c"] and "fadeout" not in c["c"] and "intro" not in c["d"] and "fadein" not in c["d"]
    for t, before in zip((0.5, 1.9, 2.1, 3.5), whole):
        assert np.abs(picture(t) - before).max() <= 1
    assert loud(1.99) > 0.08 and loud(2.05) > 0.08
    ok("CLIP trim d 2 3")  # The exit comes along with the new end
    assert picture(2.966)[:, :, 0].mean() < 40


def test_projects_from_before_draw_the_same_until_somebody_edits_the_clip(desk):
    ok("CLIP add red ON V1 AT 0 OUT 6 AS c\nCLIP trim c 0 3" + FADE)
    path = folder() / "project.hcut"
    db = json.loads(path.read_text(encoding="utf8"))
    del db["current"]["clips"]["c"]["ends"]  # As version 0.4 saved it
    path.write_text(json.dumps(db), encoding="utf8")
    assert picture(2.966)[:, :, 0].mean() > 240 and loud(3.0) > 0.08
    ok("SET c SCALE 1")
    assert picture(2.966)[:, :, 0].mean() > 240
    ok("CLIP trim c 0 2.5")  # What was hidden stays hidden
    c = now()["clips"]["c"]
    assert "outro" not in c and "fadeout" not in c
    ok("TRANSITION c out fade 1")
    assert picture(2.466)[:, :, 0].mean() < 40


def test_words_cut_out_of_speech_keep_the_fades_at_the_ends(desk):
    from dsl.edit import ripple_words

    ok("CLIP add red ON V1 AT 0 OUT 5 AS c\nSET c FADEIN 1 FADEOUT 1")
    p = now()
    ripple_words(p, [(2.0, 3.0)])
    parts = sorted(p["clips"].values(), key=lambda c: c["at"])
    assert [("fadein" in c, "fadeout" in c) for c in parts] == [(True, False), (False, True)]
    # Both sides of the cut meet at silence, within 6 ms
    assert loud(2.0, p, 0.002) < 0.04 and loud(1.9, p) > 0.08 and loud(2.1, p) > 0.08
    assert loud(4.0, p, 0.01) < 0.01


def test_a_neon_word_leaves_at_its_new_end(desk):
    ok("""NODE add neon ON V1 AT 0 DUR 3 AS w PARAMS '{"text":"HI","exit":"fade","exit_time":0.3}'\nCLIP trim w 0 1.5""")
    c = now()["clips"]["w"]
    assert (c["offset"], c["span"], c["dur"]) == (0, 1.5, 1.5)
    assert picture(1.0).max() > 200 > picture(1.466).max()


# ---------------------------------------------------------------- ripple

THREE = """CLIP add red ON V1 AT 0 OUT 2 AS a
CLIP add blue ON V1 AT 2 OUT 2 AS b
CLIP add red ON V1 AT 4 IN 3 OUT 5 AS c
CLIP add song ON A1 AT 0 OUT 6 AS music
TEXT add "On b" ON T1 AT 2.5 DUR 1 AS tb
TEXT add "On c" ON T1 AT 4.5 DUR 1 AS tc
MARKER end AT 5"""


def test_ripple_trim_closes_the_gap(desk):
    ok(THREE)
    ok("CLIP trim b 2 3 RIPPLE on")
    assert starts("a", "b", "c", "tb", "tc", "music") == [0, 2, 3, 2.5, 4.5, 0]
    ok("UNDO")
    ok("CLIP trim b 2.5 4 RIPPLE all")  # The first half second goes. What follows moves up
    c = now()["clips"]["b"]
    assert (round(c["at"], 4), round(c["dur"], 4), round(c["in"] + c["offset"], 4)) == (2, 1.5, 0.5)
    assert starts("c", "tb", "tc", "music") == [3.5, 2.0, 4.0, 0] and now()["markers"]["end"] == pytest.approx(4.5)
    ok("CLIP trim b 2 4.5 RIPPLE all")  # And longer again
    assert starts("c", "tc") == [4.5, 5.0]


def test_ripple_moves_linked_sound_along(desk):
    ok(THREE + "\nCLIP extract c AS voice ON A1\nCLIP trim a 0 1 RIPPLE on")
    assert starts("b", "c", "voice", "tc") == [1, 3, 3, 4.5]


def test_ripple_delete_can_take_titles_along(desk):
    ok(THREE)
    r = ok("CLIP ripple b all")
    assert starts("c", "tc", "tb", "music") == [2, 2.5, 2.5, 0]
    note = [w for w in r["warnings"] if w["code"] == "left_behind"]
    assert note and note[0]["clip"] == "tb"  # Its shot is gone, so somebody has to look
    ok("UNDO")
    ok("CLIP ripple b")
    assert starts("c", "tc") == [2, 4.5]


def test_a_locked_track_stays(desk):
    ok(THREE + "\nTRACK lock T1 on\nCLIP ripple a all")
    assert starts("b", "c", "tb", "tc") == [0, 2, 2.5, 4.5]
    bad("TRACK lock V1 on\nCLIP ripple b all", "locked")


def test_insert_makes_room_at_the_nearest_cut(desk):
    ok(THREE + "\nCLIP add blue ON V1 AT 2.3 OUT 1 AS new INSERT all")
    assert starts("a", "new", "b", "c", "tb", "tc", "music") == [0, 2, 3, 5, 3.5, 5.5, 0]
    ok("UNDO")


def test_moving_with_insert_reorders_shots_and_their_titles(desk):
    ok(THREE)
    ok("CLIP move c AT 0 INSERT all")
    assert starts("c", "a", "b", "tc", "tb", "music") == [0, 2, 4, 0.5, 4.5, 0]
    ok("CLIP move c AT 99 INSERT all")
    assert starts("a", "b", "c", "tb", "tc", "music") == [0, 2, 4, 2.5, 4.5, 0]
    ok("CLIP move a AT 3.8 INSERT on")
    assert starts("b", "a", "c", "tb") == [0, 2, 4, 2.5]
    total = sum(c["dur"] for k, c in now()["clips"].items() if k in "abc")
    assert total == pytest.approx(6)


# ---------------------------------------------------------------- transitions between shots


def test_a_dissolve_between_neighbours_uses_spare_footage(desk):
    ok("CLIP add red ON V1 AT 0 IN 1 OUT 3 AS a\nCLIP add blue ON V1 AT 2 IN 2 OUT 4 AS b")
    r = ok("TRANSITION between a b dissolve 1")
    c = now()["clips"]
    assert r["new_duration"] == pytest.approx(4)
    assert c["a"]["at"] + c["a"]["dur"] == pytest.approx(2.5) and c["b"]["at"] == pytest.approx(1.5)
    mid = picture(2.0).mean(axis=(0, 1))
    assert 100 < mid[0] < 160 and 100 < mid[2] < 160 and mid[1] < 20
    assert picture(1.4).mean(axis=(0, 1))[0] > 240 and picture(2.6).mean(axis=(0, 1))[2] > 240
    remarks = ok("QUALITY --static")["results"][0]["issues"]
    assert not [i for i in remarks if i["code"] == "hidden_overlap"]  # It is meant to overlap
    # Both sounds are there, and together they are not louder than one was
    assert 0.05 < loud(2.0) < 0.14 and loud(1.0) > 0.08


def test_a_dissolve_takes_what_there_is_and_says_so(desk):
    ok("CLIP add red ON V1 AT 0 IN 4 OUT 6 AS a\nCLIP add blue ON V1 AT 2 IN 0.3 OUT 2 AS b")
    r = ok("TRANSITION between a b dissolve 1")
    assert [w["code"] for w in r["warnings"]] == ["short_transition"]
    assert now()["clips"]["b"]["intro"][1] == pytest.approx(0.3)
    ok("PROJECT new D 160x90 30fps\nIMPORT red.mp4 AS red\nIMPORT blue.mp4 AS blue")
    bad("CLIP add red ON V1 AT 0 IN 4 OUT 6 AS a\nCLIP add blue ON V1 AT 2 IN 0 OUT 2 AS b\nTRANSITION between a b dissolve 1", "spare")


def test_through_black_needs_no_spare_footage(desk):
    ok("CLIP add red ON V1 AT 0 IN 4 OUT 6 AS a\nCLIP add blue ON V1 AT 2 IN 0 OUT 2 AS b\nTRANSITION between a b black 1")
    assert picture(1.966).max() < 30 and picture(2.0).max() < 30 and picture(1.4)[:, :, 0].mean() > 240 and picture(2.6)[:, :, 2].mean() > 240


def test_the_incoming_shot_is_painted_above(desk):
    """Within a track later clips lie on top. b was added first here."""
    ok("CLIP add blue ON V1 AT 2 IN 2 OUT 4 AS b\nCLIP add red ON V1 AT 0 IN 1 OUT 3 AS a\nTRANSITION between a b push 1")
    assert picture(2.6).mean(axis=(0, 1))[2] > 240
    mid = picture(2.0)
    assert mid[:, :, 0].mean() > 60 and mid[:, :, 2].mean() > 60
    assert mid.max(axis=2).min() > 150  # No hole between the two


def test_between_wants_neighbours(desk):
    ok("CLIP add red ON V1 AT 0 OUT 2 AS a\nCLIP add blue ON V1 AT 3 OUT 2 AS b")
    bad("TRANSITION between a b dissolve 1", "gap")
    bad("TRANSITION between a b nonsense 1", "nonsense")


# ---------------------------------------------------------------- tracks, markers, versions, history


def test_track_volume_pan_and_solo(desk):
    ok("CLIP add song ON A1 AT 0 OUT 2 AS music\nTRACK add audio A2\nCLIP add red ON A2 AT 0 OUT 2 AS talk")
    p = now()
    both = mix(p, folder(), 0, 2)
    ok("TRACK volume A1 0.5\nTRACK volume A2 0")
    half = mix(now(), folder(), 0, 2)
    ok("TRACK volume A1 1")
    alone = mix(now(), folder(), 0, 2)
    assert np.abs(half - alone * 0.5).max() < 1e-4
    ok("TRACK volume A2 1\nTRACK solo A1 on")
    assert np.abs(mix(now(), folder(), 0, 2) - alone).max() < 1e-6
    ok("TRACK solo A1 off\nTRACK pan A1 -1\nTRACK pan A2 1")
    y = mix(now(), folder(), 0, 2)
    f = np.abs(np.fft.rfft(y, axis=0))
    assert f[240, 0] > 20 * f[240, 1] and f[600, 1] > 20 * f[600, 0]  # 120 Hz left, 300 Hz right
    ok("TRACK pan A1 0\nTRACK pan A2 0")
    assert np.abs(mix(now(), folder(), 0, 2) - both).max() < 1e-6
    bad("TRACK volume A1 -1", "0")
    bad("TRACK pan A1 3", "-1")


def test_a_muted_neighbour_does_not_come_back_through_solo(desk):
    ok("CLIP add song ON A1 AT 0 OUT 2 AS music\nTRACK mute A1 on\nTRACK solo A1 on")
    assert loud(1) == 0


def test_tracks_and_markers_can_be_removed(desk):
    ok("TRACK add video V2\nCLIP add red ON V2 AT 0 OUT 1 AS a\nMARKER hook AT 1")
    bad("TRACK drop V2", "a")
    ok("CLIP delete a\nTRACK drop V2\nMARKER drop hook")
    p = now()
    assert "V2" not in p["tracks"] and p["markers"] == {}
    bad("MARKER drop hook", "hook")


def test_versions_have_a_time_and_can_be_dropped(desk):
    ok("CLIP add red ON V1 AT 0 OUT 2 AS a")
    ok("SNAPSHOT first")
    ok("CLIP trim a 0 1")
    ok('SNAPSHOT "Second try"')
    rows = ok("INSPECT versions")["results"][0]["versions"]
    assert [(r["name"], r["duration"], r["clips"]) for r in rows] == [("first", 2, 1), ("Second try", 1, 1)]
    assert all(r["saved"].startswith("20") for r in rows)
    ok("SNAPSHOT drop first")
    assert [r["name"] for r in ok("INSPECT versions")["results"][0]["versions"]] == ["Second try"]
    bad("SNAPSHOT drop first", "first")
    bad("RESTORE first", "first")


def test_history_says_what_can_be_undone(desk):
    ok("CLIP add red ON V1 AT 0 OUT 2 AS a\nTRACK add video V2")
    ok('TEXT add "Hello" ON T1 AT 0 DUR 1 AS t')
    h = ok("INSPECT history")["results"][0]
    assert [r["commands"][0].split()[0] for r in h["undo"][:2]] == ["TEXT", "CLIP"] and h["undo"][1]["count"] == 2
    assert h["redo"] == [] and h["undo"][0]["at"].startswith("20")
    r = ok("UNDO")
    assert r["results"][0]["undone"][0].startswith("TEXT add") and "t" not in now()["clips"]
    h = ok("INSPECT history")["results"][0]
    assert h["redo"][0]["commands"][0].startswith("TEXT add")
    ok("REDO")
    assert "t" in now()["clips"]
    ok("UNDO 2")
    assert now()["clips"] == {}
    ok("REDO 2")
    assert set(now()["clips"]) == {"a", "t"}
    bad("UNDO 99", "99")
    bad("UNDO 0", "UNDO")


def test_repairs_have_a_name_in_the_history(desk):
    """CHECK and QUALITY only read, but with fix they change something."""
    ok("CLIP add song ON A1 AT 0 OUT 2 AS music VOLUME 30")
    ok("QUALITY fix")
    assert ok("INSPECT history")["results"][0]["undo"][0]["commands"] == ["QUALITY fix"]
    assert ok("UNDO")["results"][0]["undone"] == ["QUALITY fix"]
    ok("REDO")
    path = folder() / "project.hcut"
    db = json.loads(path.read_text(encoding="utf8"))
    db["undo"][-1]["commands"] = []  # However it came about, it must be possible to go back
    path.write_text(json.dumps(db), encoding="utf8")
    assert ok("INSPECT history")["results"][0]["undo"][0]["commands"]
    ok("UNDO")


def test_loudness_per_track(desk):
    ok("CLIP add song ON A1 AT 0 OUT 4 AS music VOLUME 0.1\nTRACK add audio A2\nCLIP add red ON A2 AT 0 OUT 4 AS talk")
    r = ok("INSPECT loudness")["results"][0]
    assert set(r["tracks"]) == {"A1", "A2"}
    assert 17 < r["tracks"]["A2"]["lufs"] - r["tracks"]["A1"]["lufs"] < 27
    assert r["mix"]["peak_db"] < 0 and abs(r["mix"]["lufs"] - r["tracks"]["A2"]["lufs"]) < 1


def test_transitions_can_be_seen_before_choosing(desk):
    ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=3", "-pix_fmt", "yuv420p", folder() / "assets/busy.mp4")
    ok("IMPORT busy.mp4 AS busy\nCLIP add busy ON V1 AT 0 IN 1 OUT 3 AS a FLIPH on\nCLIP add busy ON V1 AT 2 OUT 2 AS b")
    r = ok("TRANSITION list")["results"][0]
    names = [t["name"] for t in r["transitions"]]
    assert {"dissolve", "push", "black", "whip"} <= set(names) and all(t["about"] for t in r["transitions"])
    r = ok("TRANSITION list b --thumbs")["results"][0]
    pictures = {t["name"]: t["picture"] for t in r["transitions"]}
    assert all(v.startswith("data:image/jpeg;base64,") for v in pictures.values())
    twins = {t["name"]: t["same_as"] for t in r["transitions"] if "same_as" in t}
    assert twins and all(pictures[a] == pictures[b] for a, b in twins.items())
    # With another shot behind it, fade is a dissolve
    own = {k: v for k, v in pictures.items() if k not in twins and k != "fade"}
    assert len(set(own.values())) == len(own) and pictures["fade"] == pictures["dissolve"]


def test_colour_of_the_whole_film_follows_its_length(desk):
    ok("CLIP add red ON V1 AT 0 OUT 2 AS a\nADJUST all SATURATION -100")
    r, g, b = picture(1).mean(axis=(0, 1))
    assert max(r, g, b) - min(r, g, b) < 6
    ok("CLIP add blue ON V1 AT 2 OUT 2 AS b")
    assert now()["clips"]["fx-all"]["dur"] == pytest.approx(4)
    r, g, b = picture(3).mean(axis=(0, 1))
    assert max(r, g, b) - min(r, g, b) < 6
    # An effect over everything lives on the same layer, and taking it off keeps the colour
    ok("FX add all snow\nFX remove all snow")
    assert now()["clips"]["fx-all"]["saturation"] == -100
    ok("ADJUST all SATURATION 0")
    assert picture(1).mean(axis=(0, 1))[0] > 240
    bad("ADJUST all", "Say what")
    ok("PROJECT new Empty 160x90 30fps")
    bad("ADJUST all CONTRAST 10", "Add a clip")


def test_speed_can_close_the_gap(desk):
    ok(THREE)
    ok("SPEED set b 2 RIPPLE all")
    c = now()["clips"]
    assert c["b"]["dur"] == pytest.approx(1) and starts("b", "c", "tc", "music") == [2, 3, 3.5, 0]
    ok("SPEED set b 0.5 RIPPLE on")
    assert now()["clips"]["b"]["dur"] == pytest.approx(4) and starts("c", "tc") == [6, 3.5]
    ok("UNDO")
    ok("SPEED set b 1")
    assert starts("c") == [3]  # Without RIPPLE nothing else moves
    bad("SPEED set b 2 RIPPLE", "on or all")


def test_settings_can_be_taken_away_with_off(desk):
    ok("CLIP add red ON V1 AT 0 OUT 2 AS a")
    plain = picture(1)
    ok("""TEXT add "Hi" ON T1 AT 0 DUR 2 AS t SIZE 40""")
    bare = picture(1)
    ok("SET t BOX #000000 PADDING 8 GRADIENT #00ff00 SHADOW 2,3,4,#000000 STROKE #0000ff 3px GLOWTEXT #ffffff STYLE wave ANIM_IN fade")
    assert np.abs(picture(1) - bare).max() > 60
    ok("SET t BOX off GRADIENT off SHADOW off STROKE off GLOWTEXT off STYLE off ANIM_IN off")
    c = now()["clips"]["t"]
    assert not {"box", "gradient", "shadow", "strokes", "glowcolor", "style", "intro"} & set(c)
    assert np.abs(picture(1) - bare).max() <= 1
    ok("SET a CROP 0,0,.5,.5 CHROMA #ff0000 WHEELS '[[0.1,0,0],[1,1,1],[1,1,1]]'")
    ok("CLIP delete t\nSET a CROP off CHROMA off WHEELS off")
    assert np.abs(picture(1) - plain).max() <= 1


def test_rename_and_no_more_ducking(desk):
    ok("CLIP add song ON A1 AT 0 OUT 2 AS music\nTRACK add audio A2\nCLIP add red ON A2 AT 0 OUT 2 AS talk\nAUDIO duck music UNDER talk -20dB")
    quiet = loud(1.5)
    ok("AUDIO duck music off")
    assert "duck" not in now()["clips"]["music"] and loud(1.5) > quiet
    ok('PROJECT rename "Sunday walk"')
    assert now()["name"] == "Sunday walk"
    bad('PROJECT rename ""', "rename")


def test_a_forgotten_solo_is_reported(desk):
    ok("CLIP add song ON A1 AT 0 OUT 2 AS music\nTRACK add audio A2\nCLIP add red ON A2 AT 0 OUT 2 AS talk\nTRACK solo A1 on")
    found = [i for i in ok("QUALITY --static")["results"][0]["issues"] if i["code"] == "track_solo"]
    assert found and "A2" in found[0]["message"] and found[0]["severity"] == "warning"
    ok("TRACK solo A1 off")
    assert not [i for i in ok("QUALITY --static")["results"][0]["issues"] if i["code"] == "track_solo"]


def test_a_wrong_export_setting_is_explained(desk):
    ok("CLIP add red ON V1 AT 0 OUT 1 AS a")
    r = bad("EXPORT x.mp4 70", "'70'")
    assert r["code"] == "syntax" and "1080p" in r["hint"]
