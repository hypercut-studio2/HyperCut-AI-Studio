"""Cuts, titles and effects on the exact beat, very small steps, and the very small timeline."""

import cv2, numpy as np, pytest
from dsl.runner import run
from engine import store
from engine.model import duration, folder, frames_in
from footage import FPS, save, shot
from music import distance, song, store as keep

BPM = 123.4


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Two films with cuts at known times, and a song."""
    d = tmp_path_factory.mktemp("exact")
    x, _, beats = song(BPM, start=0.3, seconds=16, seed=5)
    keep(d / "song.wav", x)
    save(d / "one.mp4", [*shot(100, 1, (1, 0)), *shot(100, 2, (0, 1)), *shot(100, 3, (2, 1))])  # Cuts at 100/30 and 200/30 s
    save(d / "two.mp4", [*shot(150, 4, (1, 1)), *shot(150, 5, (-1, 0))])
    return d, beats


@pytest.fixture
def root(tmp_path, monkeypatch, files):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    r = folder()
    for f in files[0].iterdir():
        if f.suffix in (".wav", ".mp4"):
            (r / "assets" / f.name).write_bytes(f.read_bytes())
    return r


def ok(script, **more):
    r = run(script, **more)
    assert r["status"] == "ok", r
    return r


def bad(script, *words, **more):
    r = run(script, **more)
    assert r["status"] == "error" and all(w in r["error"] + (r["hint"] or "") for w in words), r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


HEAD = f"PROJECT new x 320x180 {FPS}fps\nIMPORT song.wav AS song\nIMPORT one.mp4 AS one\nIMPORT two.mp4 AS two\nCLIP add song ON A1 AT 0 AS music"


def film(root, beats, beside, rate=FPS):
    """Shots whose cuts lie beside the beats by so many seconds: {number of the beat: distance}."""
    cuts = [round((beats[n] + d) * rate) / rate for n, d in beside.items()]
    parts, rows, a = [("one", 0.4), ("two", 1.0), ("one", 3.6), ("two", 5.8), ("one", 7.2)], [], 0.0
    for i, (cut, (asset, start)) in enumerate(zip([*cuts, cuts[-1] + 1.2], parts)):
        rows.append(f"CLIP add {asset} ON V1 AT {a:.6f} IN {start} OUT {start + cut - a:.6f} AS s{i + 1}")
        a = cut
    ok(HEAD + "\n" + "\n".join(rows))
    return cuts


BESIDE = {3: 0.09, 6: -0.07, 9: 0.05, 12: -0.1}


def starts(p, names="s2 s3 s4 s5".split()):
    return [p["clips"][k]["at"] for k in names]


@pytest.mark.parametrize("rate", [30, 60, 25])
def test_every_cut_goes_to_the_closest_picture(root, files, rate):
    beats = files[1]
    film(root, beats, BESIDE)
    end = duration({"clips": {k: c for k, c in now(root)["clips"].items() if k != "music"}})
    ok(f"PROJECT rate {rate}fps")
    before = ok("SYNC show")["results"][0]
    assert before["edges"] == 4 and before["largest_ms"] > 80 and abs(before["bpm"] - BPM) < 0.01
    r = ok("SYNC fix")["results"][0]
    p = now(root)
    half = 500 / rate
    assert distance(beats, starts(p)).max() <= half + 0.3 and r["after"]["largest_ms"] <= half + 0.3 and r["after"]["on_the_beat"] == 4
    assert all(abs(t * rate - round(t * rate)) < 1e-6 for t in starts(p))
    rows = sorted((c["at"], c["at"] + c["dur"]) for k, c in p["clips"].items() if k != "music")
    assert all(abs(x[1] - y[0]) < 1e-6 for x, y in zip(rows, rows[1:])) and abs(rows[-1][1] - end) < 1e-6  # No holes, and the film is as long as before
    assert ok("SYNC fix")["results"][0]["moved"] == [] and len(r["moved"]) == 4
    assert ok("SYNC show 0 2s")["results"][0]["edges"] == 1


def test_a_shot_that_plays_with_time_can_get_longer(root, files):
    """Found with a real film: one cut stayed beside the beat, because the next shot went with the beat."""
    beats = files[1]
    film(root, beats, {3: 0.09, 6: 0.08, 9: -0.07, 12: -0.1})
    ok("TIME add s3 velocity\nTIME add s2 rewind AT 0.5 FOR 0.6\nTIME add s4 stutter AT 0.4 FOR 0.4")
    before = now(root)["clips"]
    when = lambda c: c["at"] + c["plays"][0]["at"] - c["offset"]  # noqa: E731
    r = ok("SYNC fix")["results"][0]
    p = now(root)["clips"]
    assert not [x for x in r["stay"] if x["what"] == "cut"], r["stay"]
    assert distance(beats, [p[k]["at"] for k in ("s2", "s3", "s4", "s5")]).max() < 17.2
    assert abs(when(p["s4"]) - when(before["s4"])) < 1e-3 and p["s4"]["at"] != before["s4"]["at"]  # At the same moment of the film
    c = p["s3"]
    assert abs(c["plays"][0]["long"] - c["dur"]) < 1e-3 and abs(c["plays"][0]["at"] - c["offset"]) < 1e-3
    assert distance(beats, np.array(c["plays"][0]["hits"]) - c["offset"] + c["at"]).max() < 1
    for k in ("s2", "s3", "s4"):
        assert p[k]["remap"] == sorted(p[k]["remap"], key=lambda x: x[0])


def test_one_step_back_and_nothing_else_changes(root, files):
    film(root, files[1], BESIDE)
    before = now(root)
    r = ok("SYNC fix s3")
    p = now(root)
    assert [x["clip"] for x in r["results"][0]["moved"]] == ["s3"] and starts(p, ["s2", "s4", "s5"]) == starts(before, ["s2", "s4", "s5"])
    ok("UNDO")
    assert now(root)["clips"] == before["clips"]


def test_no_picture_of_another_shot_slips_in(root, files):
    """The used part ends right before a cut in the file, so the shot has to begin earlier instead."""
    beats = files[1]
    cut, beat = round((beats[4] - 0.1) * FPS) / FPS, beats[4]  # Has to move to the right, so the first shot grows
    a = 100 / FPS - cut
    ok(HEAD + f"\nCLIP add one ON V1 AT 0 IN {a:.6f} OUT {100 / FPS:.6f} AS s1\nCLIP add two ON V1 AT {cut:.6f} IN 1 OUT 3 AS s2")
    ok("SYNC fix")
    p = now(root)
    assert abs(p["clips"]["s2"]["at"] - beat) < 0.5 / FPS + 1e-6
    s = p["clips"]["s1"]
    assert s["in"] + (s["offset"] + s["dur"]) * s["length"] / s["span"] <= 100 / FPS + 1e-6 and s["in"] < a - 0.05
    assert s["at"] == 0 and abs(s["at"] + s["dur"] - p["clips"]["s2"]["at"]) < 1e-6


def test_what_cannot_move_is_named_with_a_reason(root, files):
    beats = files[1]
    film(root, beats, {3: 0.09, 6: 0.24, 9: 0.05, 12: -0.1})
    ok("TRANSITION between s4 s5 dissolve 0.3")
    r = ok("SYNC fix")["results"][0]
    why = {x["clip"]: x["reason"] for x in r["stay"]}
    assert "further than allowed" in why["s3"] and "run into each other" in why["s5"] and {x["clip"] for x in r["moved"]} == {"s2", "s4"}
    ok("SYNC fix s3 WITHIN 0.3")
    assert distance(beats, starts(now(root), ["s3"])).max() <= 17
    ok("UNDO 2\nCLIP nudge s2 start BY 2f".splitlines()[0])
    ok("TRACK lock V1 on")
    assert all("locked" in x["reason"] for x in ok("SYNC fix")["results"][0]["stay"] if x["clip"] == "s2")


def test_other_places_than_beats(root, files):
    beats = files[1]
    film(root, beats, BESIDE)
    halves = np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))
    for to, allowed in (("half", halves), ("bar", beats[::4]), ("hit", beats)):
        r = ok(f"SYNC show TO {to}")["results"][0]
        assert all(distance(allowed, [x["beat"]])[0] < 3 for x in r["rows"]), to
    bad("SYNC show TO moon", "moon")
    bad("SYNC dance", "dance")
    bad("SYNC show FROM s1", "s1")
    bad("SYNC show FROM nobody", "nobody")
    bad("SYNC fix WITHIN 9", "WITHIN")


def test_titles_begin_on_the_beat_and_end_with_their_shot(root, files):
    beats = files[1]
    cuts = film(root, beats, BESIDE)
    ok(f'TEXT add "One" ON T1 AT {beats[1] + 0.08:.4f} DUR {cuts[0] - beats[1] - 0.08:.6f} AS t1\nTRANSITION t1 in fade 0.2')
    ok("SYNC fix")
    p = now(root)
    t, cut = p["clips"]["t1"], p["clips"]["s2"]["at"]
    assert distance(beats, [t["at"]])[0] <= 17 and abs(t["at"] + t["dur"] - cut) < 1e-6 and t["offset"] == 0 and t["intro"][1] == 0.2


def test_a_title_that_comes_later_can_still_be_read(root, files):
    beats = files[1]
    film(root, beats, BESIDE)
    ok(f'TEXT add "Two words" ON T1 AT {beats[4] - 0.1:.4f} DUR 0.7 AS t1')
    ok("SYNC fix t1")
    t = now(root)["clips"]["t1"]
    assert distance(beats, [t["at"]])[0] <= 17 and abs(t["dur"] - 0.7) < 1e-6
    ok("UNDO")
    ok(f'TEXT add "Next" ON T1 AT {beats[4] + 0.62:.4f} DUR 0.4 AS t2')
    ok("SYNC fix t1")
    t = now(root)["clips"]["t1"]
    assert distance(beats, [t["at"]])[0] <= 17 and t["at"] + t["dur"] <= beats[4] + 0.62


def test_the_beat_goes_along_with_the_music(root, files):
    beats = files[1]
    film(root, beats, BESIDE)
    ok("SYNC beats\nFX add s2 flash HITS beat\nTIME add s3 velocity")
    p = now(root)
    assert distance(p["beats"], beats).max() < 1 and p["pulse"]["clip"] == "music"
    inside = [t for t in beats if p["clips"]["s2"]["at"] <= t < p["clips"]["s2"]["at"] + p["clips"]["s2"]["dur"]]
    assert np.allclose(np.array(p["clips"]["s2"]["fx"][0]["hits"]) + p["clips"]["s2"]["at"], inside, atol=1e-3)
    ok("CLIP nudge music both BY 60ms")
    q = now(root)
    assert np.allclose(q["beats"][: len(p["beats"])], np.array(p["beats"])[: len(q["beats"])] + 0.06, atol=1e-4)
    first = q["clips"]["s2"]["fx"][0]["hits"][0] + q["clips"]["s2"]["at"]
    assert distance(q["beats"], [first])[0] < 0.01
    late = q["clips"]["s3"]["plays"][0]["hits"][0] - q["clips"]["s3"]["offset"] + q["clips"]["s3"]["at"]
    assert distance(q["beats"], [late])[0] < 0.01
    ok("CLIP move s2 AT 0.5 ON V9" if "V9" in q["tracks"] else "CLIP trim s2 1.9 2.6")
    q = now(root)
    assert distance(q["beats"], np.array(q["clips"]["s2"]["fx"][0]["hits"]) + q["clips"]["s2"]["at"]).max() < 0.01
    ok("CLIP delete music")
    assert now(root)["beats"] == [] and "pulse" not in now(root)


def test_without_music(root, files):
    ok(HEAD.replace("\nCLIP add song ON A1 AT 0 AS music", "\nCLIP add two ON V1 AT 0 IN 0 OUT 3 AS s1"))
    bad("SYNC show", "no sound")
    bad("FX add s1 flash HITS beat", "no sound")
    bad("TIME add s1 velocity", "beat")
    ok("FX add s1 flash")  # Two a second when nobody says anything


def test_very_small_steps(root, files):
    film(root, files[1], BESIDE)
    p = now(root)
    a = p["clips"]["s2"]["at"]
    r = ok("CLIP nudge s2 start BY 10ms")
    q = now(root)
    assert abs(q["clips"]["s2"]["at"] - a - 0.01) < 1e-6 and abs(q["clips"]["s1"]["dur"] - q["clips"]["s2"]["at"]) < 1e-6
    assert abs(q["clips"]["s2"]["in"] + q["clips"]["s2"]["offset"] - p["clips"]["s2"]["in"] - 0.01) < 1e-6  # The picture under it stays where it was
    assert r["warnings"][0]["code"] == "between_frames" and "Sound is exact" in r["warnings"][0]["message"]
    ok("CLIP nudge s2 start -10ms")
    assert not ok("CLIP nudge s3 end BY 1f")["warnings"]
    q = now(root)
    assert abs(q["clips"]["s4"]["at"] - p["clips"]["s4"]["at"] - 1 / FPS) < 1e-6 and abs(q["clips"]["s3"]["at"] + q["clips"]["s3"]["dur"] - q["clips"]["s4"]["at"]) < 1e-6
    ok("CLIP nudge s4 content BY -2f")
    assert abs(now(root)["clips"]["s4"]["in"] - q["clips"]["s4"]["in"] + 2 / FPS) < 1e-6
    ok("CLIP nudge music both BY 0.0005")
    assert abs(now(root)["clips"]["music"]["at"] - 0.0005) < 1e-9  # Sound can lie anywhere
    bad("CLIP nudge s2 start BY 9", "small steps")
    bad("CLIP nudge s2 up BY 1f", "side")
    bad("CLIP nudge s1 start BY -1f", "before the film")
    bad("CLIP nudge s2 start BY 4s", "footage")
    ok("TRACK lock V1 on")
    bad("CLIP nudge s2 start BY 1f", "locked")


def test_the_very_small_timeline_finds_what_is_wrong(root, files):
    beats = files[1]
    film(root, beats, BESIDE)
    p = now(root)
    cut = p["clips"]["s3"]["at"]
    ok(f"CLIP trim s2 {p['clips']['s2']['at']} {cut - 2 / FPS}")  # A hole of two pictures
    d = ok(f"INSPECT detail {cut - 0.4} {cut + 0.4}")["results"][0]
    assert d["columns"][:2] == ["picture", "seconds"] and len(d["pictures"]) in (24, 25) and len(d["level_db"]) == 80
    e = next(e for e in d["edges"] if e["clip"] == "s3")
    assert e["picture"] == frames_in(cut, FPS) and abs(e["beat_ms"] - 1000 * (cut - beats[6])) < 17.5
    assert distance(d["beats"], [beats[6]])[0] < 1 and distance([h[0] for h in d["hits"]], [beats[6]])[0] < 3
    said = " ".join(r["message"] for r in d["remarks"])
    assert "A hole of 2 pictures between s2 and s3" in said and "before the beat" in said
    for r in d["remarks"]:
        ok(r["script"])  # Every suggestion works as it is
    again = ok(f"INSPECT detail {cut - 0.4} {cut + 0.4}")["results"][0]["remarks"]
    assert not any("hole" in r["message"] or "beat" in r["message"] for r in again), again
    bad("INSPECT detail 0 9", "5 seconds")
    bad("INSPECT detail 1", "START END")


def test_a_stray_picture_and_a_click(root, files):
    """One picture of the next shot at the end, and a sound that stops in the middle of a wave."""
    ok(HEAD + f"\nCLIP add one ON V1 AT 0 IN 1 OUT {101 / FPS:.6f} AS s1\nCLIP add two ON V1 AT {71 / FPS:.6f} IN 1 OUT 3 AS s2\nCLIP trim music 0 1.5")
    d = ok("INSPECT detail 2 2.8")["results"][0]
    r = next(r for r in d["remarks"] if "another shot" in r["message"])
    assert r["message"].startswith("The last picture of s1") and abs(r["at"] - 70 / FPS) < 1e-3 and r["script"] == "CLIP nudge s1 content BY -1f"
    assert next(x for x in d["pictures"] if x[0] == 70)[4] == "stray" and not any(x[4] for x in d["pictures"] if x[0] != 70)
    from perception import detail

    p = now(root)
    (e, bad_, n), *_ = detail.seams(p, root, [e for e in __import__("dsl.sync", fromlist=["x"]).edges(p) if e["clip"] == "s2"])
    assert bad_ == -1 and n >= 8
    ok("CLIP nudge s1 content BY -1f")
    p = now(root)
    assert [b for _, b, _ in detail.seams(p, root, [e for e in __import__("dsl.sync", fromlist=["x"]).edges(p) if e["clip"] == "s2"])] == [None]
    c = next(r for r in ok("INSPECT detail 1.2 1.9")["results"][0]["remarks"] if "clicks" in r["message"])
    assert c["clip"] == "music" and "FADEOUT" in c["script"]
    ok(c["script"])
    assert not any("clicks" in r["message"] for r in ok("INSPECT detail 1.2 1.9")["results"][0]["remarks"])


def test_one_picture_with_everything(root, files):
    film(root, files[1], BESIDE)
    r = ok("SHEET 1.4 2.4 fine.png --detail")["results"][0]
    a = cv2.imread(str(root / "out/fine.png"))
    assert a.shape[1] == 1920 and a.shape[0] > 500 and a.std() > 20 and r["pictures"] <= 72 and r["edges"]
    ok("PROJECT rate 60fps\nSHEET 1.4 2.4 fine60.png --detail")


def test_the_finished_file_has_its_cuts_on_the_beat(root, files):
    """From the made-up song to the exported film: what is measured there is what was promised."""
    import av

    beats = files[1]
    film(root, beats, BESIDE)
    ok("PROJECT rate 60fps\nSYNC fix\nEXPORT a.mp4")
    before, jumps = None, []
    with av.open(str(root / "out/a.mp4")) as f:
        for i, pic in enumerate(f.decode(video=0)):
            a = cv2.resize(pic.to_ndarray(format="gray"), (64, 36), interpolation=cv2.INTER_AREA).astype(int)
            if before is not None and np.abs(a - before).mean() > 18:
                jumps.append(i / 60)
            before = a
    want = starts(now(root))
    assert len([j for j in jumps if j < want[-1] + 0.1]) == 4 and np.allclose(jumps[:4], want, atol=1e-6)
    assert distance(beats, jumps[:4]).max() <= 8.6


# ---------------------------------------------------------------- the right picture at the right time


@pytest.fixture(scope="module")
def numbered(tmp_path_factory):
    """Every picture carries its own number. MP4 counts exactly, Matroska and WebM in thousandths of a second."""
    import av

    d = tmp_path_factory.mktemp("numbered")
    for name, codec in (("mp4", "libx264"), ("mkv", "libx264"), ("webm", "libvpx")):
        with av.open(str(d / f"n.{name}"), "w") as f:
            s = f.add_stream(codec, rate=30)
            c = s.codec_context
            c.width, c.height, c.pix_fmt = 256, 64, "yuv420p"
            if codec == "libvpx":
                c.bit_rate = 3_000_000
            for i in range(120):
                a = np.zeros((64, 256, 3), np.uint8)
                for b in range(8):
                    a[:, b * 32 : b * 32 + 32] = 235 if i >> b & 1 else 20
                f.mux(s.encode(av.VideoFrame.from_ndarray(a, format="rgb24")))
            f.mux(s.encode())
    return d


def seen(root, numbered, script, count, first=0):
    from engine.render import Renderer

    for f in numbered.iterdir():
        if not (root / "assets" / f.name).exists():
            (root / "assets" / f.name).write_bytes(f.read_bytes())
    ok("PROJECT new x 256x64 30fps\nIMPORT n.mp4 AS mp4\nIMPORT n.mkv AS mkv\nIMPORT n.webm AS webm\n" + script)
    r = Renderer(now(root), root)
    out = [sum(1 << b for b in range(8) if a[32, b * 32 + 16, 0] > 128) for a in (r.frame((first + i) / 30) for i in range(count))]
    r.close()
    return out


@pytest.mark.parametrize("name", ["mp4", "mkv", "webm"])
def test_no_picture_is_shown_twice_or_left_out(root, numbered, name):
    """Of recordings in Matroska and WebM every third picture was shown twice, and the next one never."""
    assert seen(root, numbered, f"CLIP add {name} ON V1 AT 0 AS c", 90) == list(range(90))


def test_a_time_with_three_decimals_means_the_picture_beside_it(root, numbered):
    """A cut at 2.367 appeared at 2.4, because 71/30 is 2.36667."""
    for digits in (3, 4, 6):
        for n in range(20, 32):
            cut = round(n / 30, digits)
            got = seen(root, numbered, f"CLIP add mp4 ON V1 AT 0 IN 0 OUT {cut} AS a\nCLIP add mp4 ON V1 AT {cut} IN 3 OUT 4 AS b", 3, n - 1)
            assert got == [n - 1, 90, 91], (digits, n)
            assert frames_in(cut, 30) == n


def test_backwards_it_begins_with_the_last_picture_that_is_used(root, numbered):
    for line in ("CLIP reverse a", "TIME add a reverse"):
        assert seen(root, numbered, f"CLIP add mkv ON V1 AT 0 IN 1 OUT 2 AS a\n{line}", 30) == list(range(59, 29, -1)), line


def test_jumps_in_time_come_with_the_right_picture(root, numbered):
    got = seen(root, numbered, "CLIP add mp4 ON V1 AT 0 IN 0.5 OUT 2.5 AS a\nTIME add a stutter AT 0.4 FOR 0.8 TIMES 4", 45)
    assert got == [*range(15, 27), *(list(range(27, 33)) * 4), *range(51, 60)]
    got = seen(root, numbered, "CLIP add mp4 ON V1 AT 0 IN 0.5 OUT 2.5 AS a\nTIME add a stop-motion RATE 10", 30)
    assert got == [15 + 3 * (i // 3) for i in range(30)]


# ---------------------------------------------------------------- the beat follows, and nobody is blamed for it


def test_music_that_moves_does_not_touch_what_a_person_made(root, files):
    """The hits of an effect follow the beat by themselves. That is no change of the clip by a helper."""
    film(root, files[1], BESIDE)
    ok("FX add s2 flash HITS beat\nTIME add s3 velocity")
    before = now(root)
    r = run("CLIP nudge music both BY 40ms", by="sound", session="team-1")
    assert r["status"] == "error" and r["code"] == "yours"  # The music itself is the person's
    ok("CLIP nudge music both BY 40ms", by="you")
    p = now(root)
    assert p["clips"]["s2"]["fx"][0]["hits"] != before["clips"]["s2"]["fx"][0]["hits"]
    from engine import merge

    assert set(merge.touched(before, p)["clips"]) == {"music"}


def test_putting_everything_right_takes_no_clip_away_from_the_team(root, files):
    """Pressing Everything on the beat is no work on a certain shot. Moving one of them by hand is."""
    from engine import team

    film(root, files[1], BESIDE)
    ok("TRACK add video V2")
    with team.board(root) as b:
        b["run"] = dict(id="team-1", state="working", seats=["shots"])
    ok("CLIP add two ON V2 AT 0 IN 0 OUT 1 AS t1\nCLIP add one ON V2 AT 1.05 IN 0 OUT 1 AS t2", by="shots", session="team-1")
    with team.board(root) as b:
        b["run"] = None
    r = ok("PROJECT rate 60fps\nSYNC fix\nCOLOR auto all", by="you")
    p = now(root)["clips"]
    assert "t2" in r["affected_ids"] and p["t1"]["by"] == p["t2"]["by"] == "shots" and "by" not in p["s2"]
    ok("CLIP nudge t2 start BY 1f", by="you")
    p = now(root)["clips"]
    assert "by" not in p["t2"] and p["t1"]["by"] == "shots"


def test_an_effect_on_the_beat_can_be_taken_back_after_the_music_moved(root, files):
    film(root, files[1], BESIDE)
    clean = now(root)["clips"]
    ok("FX add s2 flash HITS beat\nTIME add s3 velocity", by="effects")
    ok("CLIP nudge music both BY 40ms", by="you")
    ok("SET s2 OPACITY .9", by="you")
    ok("UNDO by effects")
    p = now(root)
    assert not p["clips"]["s2"].get("fx") and p["clips"]["s2"]["opacity"] == 0.9 and not p["clips"]["s3"].get("plays") and "remap" not in p["clips"]["s3"]
    assert abs(p["clips"]["music"]["at"] - 0.04) < 1e-6 and p["clips"]["s4"] == clean["s4"]


def test_from_python(root, files):
    from hypercut_sdk import HyperCut, HyperCutError

    film(root, files[1], BESIDE)
    e = HyperCut(workspace=str(root))
    assert e.sync(fix=False)["largest_ms"] > 80 and e.sync()["after"]["largest_ms"] < 17.5
    at = now(root)["clips"]["s2"]["at"]
    e.nudge("s2", "1f")
    assert abs(now(root)["clips"]["s2"]["at"] - at - 1 / FPS) < 1e-6 and e.detail(at - 0.2, at + 0.2)["edges"][0]["clip"] == "s2"
    e.play("s3", "rewind", at=0.8, length=0.6)
    e.effect("s4", "punch", hits="beat")
    e.colour("s1")
    e.colour("s2", like="s1")
    f = e.add_formula(r"\frac{a}{b}", start=0, duration=1, write=0.5)
    c = now(root)["clips"]
    assert c["s3"]["plays"][0]["long"] == 0.6 and c["s4"]["fx"][0]["on"] == "beat" and c[f]["kind"] == "scene" and len(e.plays()["plays"]) == 12
    with pytest.raises(HyperCutError):
        e.play("s1", "warp")


def test_the_close_look_over_mcp(root, files):
    """An AI app gets the numbers and one picture."""
    import asyncio
    import json

    from interfaces.mcp_server import mcp

    film(root, files[1], BESIDE)
    out = asyncio.run(mcp.call_tool("inspect.detail", dict(start="1", end="2")))
    out = out[0] if isinstance(out, tuple) else out
    d = json.loads(out[0].text)
    assert d["status"] == "ok" and d["edges"] and out[1].type == "image"
    out = asyncio.run(mcp.call_tool("inspect.detail", dict(start="0", end="9")))
    out = out[0] if isinstance(out, tuple) else out
    assert json.loads(out[0].text)["status"] == "error" and len(out) == 1
