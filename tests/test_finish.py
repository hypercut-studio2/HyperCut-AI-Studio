"""The two helpers that finish a film: Effects and Precision, alone and together with the others."""

import shutil
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from dsl import wishes
from dsl.crew import Crew
from dsl.runner import run
from engine import store, team
from engine.model import duration, folder, frames_in
from footage import save, shot
from music import distance, song, store as keep

BPM = 118.6


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    """Three films, one of them too dark, a photo, and a song that opens up at beat 24."""
    root = tmp_path_factory.mktemp("stock6")
    (root / "assets").mkdir()
    (root / "cache").mkdir()
    save(root / "assets/lake.mp4", [*shot(170, 1, (1, 0), [(60, 90, 3, 0, 22)]), *shot(200, 2, (0, 1))])
    save(root / "assets/street.mp4", [np.uint8(f * 0.3) for f in shot(210, 4, (1, 1))])
    save(root / "assets/walk.mp4", [*shot(200, 6, (0, -1)), *shot(160, 7, (1, 0), [(200, 60, -2, 1, 20)])])
    cv2.imwrite(str(root / "assets/photo.jpg"), next(shot(1, 40)))
    x, _, beats = song(BPM, start=0.21, seconds=32, seed=9, quiet_until=24)
    keep(root / "assets/song.wav", x)
    np.save(root / "beats.npy", beats)
    return root


@pytest.fixture
def root(tmp_path, monkeypatch, stock):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import dsl.crew
    import perception.words

    monkeypatch.setattr(perception.words, "spoken", lambda root, path: [])
    monkeypatch.setattr(dsl.crew, "seeing", lambda root: False)
    root = folder()
    for d in ("assets", "cache"):  # What was measured once travels with the copy
        shutil.copytree(stock / d, root / d, dirs_exist_ok=True, copy_function=shutil.copy2)
    yield root
    crew = Crew.here.get(str(root))
    if crew:
        crew.halt("The test is over")
        assert crew.join(40)
    for pattern in ("glance-*.json", "ear-*.json"):
        for f in (root / "cache").glob(pattern):
            if not (stock / "cache" / f.name).exists():
                shutil.copy2(f, stock / "cache" / f.name)


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


def go(*args, wait=120):
    answer = ok([dict(command="TEAM", args=["start", *args])])["results"][0]
    crew = Crew.here.get(str(folder()))
    if crew and wait:
        assert crew.join(wait), team.view(folder())
    return answer


@contextmanager
def helping(root, *seats):
    """As if the helpers in these seats were at work."""
    with team.board(root) as b:
        b["run"] = dict(id="team-x", state="working", seats=list(seats))
    try:
        yield
    finally:
        with team.board(root) as b:
            b["run"] = None


def by(p, name):
    return {k: c for k, c in p["clips"].items() if c.get("by") == name}


def notes(root, frm=None, to=None):
    return [n for n in team.read(root)["notes"] if frm in (None, n["by"]) and to in (None, n.get("to"))]


def beats_of(root, p, stock):
    """The true beats of the song at the place where it lies in the film."""
    truth = np.load(stock / "beats.npy")
    return np.sort(np.concatenate([[t - c["in"] + c["at"] - c["offset"] for t in truth if c["in"] + c["offset"] <= t < c["in"] + c["offset"] + c["dur"]] for c in p["clips"].values() if c["track"] == "A1"]))


NEW = 'PROJECT new "Lake" 320x180 30fps'


# ---------------------------------------------------------------- together


def test_six_helpers_make_a_film_on_the_beat(root, stock):
    ok(NEW)
    a = go("12 seconds, fast, title 'Lake day'")
    assert a["seats"] == ["shots", "titles", "sound", "effects", "cutout", "precision", "check"]
    b, p = team.read(root), now(root)
    assert b["run"]["state"] == "done" and b["run"]["complete"] and {s["state"] for s in b["seats"].values()} == {"done"}, b
    shots = sorted(by(p, "shots").values(), key=lambda c: c["at"])
    assert len(shots) > 6 and all(abs(x["at"] + x["dur"] - y["at"]) < 1e-6 for x, y in zip(shots, shots[1:]))
    cuts = [frames_in(c["at"], p["fps"]) / p["fps"] for c in shots[1:]]
    off = distance(beats_of(root, p, stock), cuts)
    assert np.sort(off)[int(0.85 * len(off))] <= 17.2 and np.median(off) < 14, off  # Nearly all on the closest picture
    assert min(c["dur"] for c in shots) > 0.4 and duration(p) == pytest.approx(12, abs=0.05)
    dark = [c for c in shots if c["asset"] == "street"]
    assert dark and all(c.get("exposure", 0) > 0.3 for c in dark), "The dark film is made brighter"
    assert any(c.get("fx") or c.get("plays") for c in shots), "A fast film gets a few effects"
    said = " ".join(n["text"] for n in notes(root, "precision"))
    assert "on the beat" in said and "single pictures looked at" in said
    text = b["run"]["summary"]["text"]
    assert "cuts and titles on the beat" in text and b["run"]["summary"]["checks"]["FAIL"] == 0
    who = {s.get("by") for s in store.load(root / "project.hcut")["undo"][1:]}
    assert {"shots", "titles", "sound", "effects", "check"} <= who


def test_a_calm_film_and_the_words_no_effects(root):
    ok(NEW)
    go("10 seconds, calm, no effects")
    p = now(root)
    assert not any(c.get("fx") or c.get("plays") or c.get("cutout") for c in p["clips"].values())
    assert any(c.get("exposure") for c in by(p, "shots").values()), "Colours are still looked after"
    assert any("No effects, as you wished" in n["text"] for n in notes(root, "effects"))


def test_named_effects_are_used(root):
    ok(NEW)
    go("10 seconds, fast, rewind, with rain, vignette")
    p = now(root)
    assert any(r["name"] == "rewind" for c in p["clips"].values() for r in c.get("plays", ())), [n["text"] for n in notes(root, "effects")]
    assert {"rain", "vignette"} <= {r["name"] for r in p["clips"]["fx-all"]["fx"]} and p["clips"]["fx-all"]["by"] == "effects"
    ok("UNDO by effects")
    q = now(root)
    assert "fx-all" not in q["clips"] and not any(c.get("plays") for c in q["clips"].values()) and by(q, "shots").keys() == by(p, "shots").keys()


def test_the_same_wish_gives_the_same_film(root):
    films = []
    for _ in range(2):
        ok(NEW)
        go("10 seconds, fast")
        films.append({k: {f: v for f, v in c.items()} for k, c in now(root)["clips"].items()})
    assert films[0] == films[1]


# ---------------------------------------------------------------- the person comes first


def own_film(root, stock):
    """A film that a person has cut, a little beside the beat, one shot far too dark."""
    beats = np.load(stock / "beats.npy")
    a, b, c = round(beats[3] * 30 + 2) / 30, round(beats[7] * 30 - 2) / 30, round(beats[11] * 30) / 30
    ok(f"""{NEW}
IMPORT song.wav AS song
IMPORT lake.mp4 AS lake
IMPORT street.mp4 AS street
CLIP add song ON A1 AT 0 OUT {c} AS music
CLIP add lake ON V1 AT 0 IN 0.5 OUT {0.5 + a} AS mine1
CLIP add street ON V1 AT {a} IN 1 OUT {1 + b - a} AS mine2
CLIP add lake ON V1 AT {b} IN 7 OUT {7 + c - b} AS mine3""")
    return now(root)


def test_they_only_suggest_on_your_own_film(root, stock):
    before = own_film(root, stock)
    go("no titles, fast", "SEATS", "effects,precision,check")
    p = now(root)
    for k in ("mine1", "mine2", "mine3", "music"):
        assert {f: v for f, v in p["clips"][k].items() if f not in ("fadein", "fadeout", "ends")} == {f: v for f, v in before["clips"][k].items() if f not in ("fadein", "fadeout", "ends")}, k
    sync = next(n for n in notes(root, "precision", "you") if "beside the beat" in n["text"])
    dark = next(n for n in notes(root, "effects", "you") if "mine2" in n["text"])
    assert "too dark" in dark["text"] and dark["script"] == "COLOR auto mine2" and sync["script"].startswith("SYNC fix mine2")
    ok(sync["script"])
    ok(dark["script"])
    q = now(root)
    assert distance(np.load(stock / "beats.npy"), [q["clips"]["mine2"]["at"], q["clips"]["mine3"]["at"]]).max() < 17.2 and q["clips"]["mine2"]["exposure"] > 0.3
    assert "by" not in q["clips"]["mine2"]


def test_a_clip_that_you_take_over_is_left_alone(root, monkeypatch):
    """While Effects thinks about a shot, the person changes it."""
    from dsl.finish import Effects

    ok(NEW)
    real, once = Effects.moments, []

    def moments(self, level, talk):
        if not once:
            once.append(1)
            k = sorted(by(now(root), "shots"))[2]
            ok(f"SET {k} OPACITY .8", by="you")
            once.append(k)
        return real(self, level, talk)

    monkeypatch.setattr(Effects, "moments", moments)
    go("10 seconds, fast, more effects")
    c = now(root)["clips"][once[1]]
    assert "by" not in c and c["opacity"] == 0.8 and not c.get("fx") and not c.get("plays")


def test_pause_and_stop_hold_for_the_new_seats_too(root):
    ok(NEW)
    go("10 seconds, fast", wait=0)
    crew = Crew.here[str(root)]
    ok("TEAM stop effects precision", by="you")
    assert crew.join(120)
    b, p = team.read(root), now(root)
    assert b["seats"]["effects"]["state"] == b["seats"]["precision"]["state"] == "stopped" and b["seats"]["check"]["state"] == "done"
    assert by(p, "shots") and not any(c.get("plays") for c in p["clips"].values())


# ---------------------------------------------------------------- one of them alone


def test_precision_closes_holes_and_takes_a_stray_picture_away(root, stock):
    """The team made these shots, so it may correct them."""
    beats = np.load(stock / "beats.npy")
    cut = round(beats[4] * 30) / 30
    ok(NEW + "\nIMPORT song.wav AS song\nIMPORT lake.mp4 AS lake\nIMPORT walk.mp4 AS walk")
    # lake.mp4 has a cut at 170/30 s, so the last picture of a belongs to the next shot
    first = 171 / 30 - cut + 2 / 30
    with helping(root, "shots", "sound"):
        ok(f"CLIP add lake ON V1 AT 0 IN {first:.6f} OUT {171 / 30:.6f} AS a\nCLIP add walk ON V1 AT {cut:.6f} IN 1 OUT 4 AS b", by="shots", session="team-x")
        ok("CLIP add song ON A1 AT 0 OUT 5 AS m", by="sound", session="team-x")
    assert ok("INSPECT gaps")["results"][0]["gaps"]
    go("fast", "SEATS", "precision")
    p = now(root)
    a, b = p["clips"]["a"], p["clips"]["b"]
    assert abs(a["at"] + a["dur"] - b["at"]) < 1e-6 and distance(beats, [b["at"]])[0] < 17.2
    last = a["in"] + (a["offset"] + a["dur"]) * a["length"] / a["span"]
    assert last <= 170 / 30 + 1e-6, "No picture of the next shot is left"


def test_what_talks_is_not_moved(root, monkeypatch):
    """Cuts between sentences belong to the words."""
    from dsl.finish import Precision

    ok(NEW)
    monkeypatch.setattr(Precision, "talking", lambda self: set(by(now(root), "shots")))
    seen = []
    real = Precision.align

    def align(self):
        seen.append(sorted(c["at"] for c in by(now(root), "shots").values()))
        r = real(self)
        seen.append(sorted(c["at"] for c in by(now(root), "shots").values()))
        return r

    monkeypatch.setattr(Precision, "align", align)
    go("10 seconds, fast, no titles")
    assert seen[0] == seen[1]


def test_effects_without_music_and_without_a_model(root, monkeypatch):
    import perception.subject as subject

    (root / "assets/song.wav").unlink()
    real = subject.model_path
    monkeypatch.setattr(subject, "model_path", lambda name, root=None: None if name == "u2netp.onnx" else real(name, root))
    ok(NEW)
    go("8 seconds, fast, cut out the people, flash")
    b = team.read(root)
    assert b["run"]["state"] == "done" and b["run"]["complete"], b["run"]
    said = " ".join(n["text"] for n in b["notes"])
    assert "nothing is cut out" in said and "no music with a beat" in said


def test_music_without_a_beat(root):
    """One long tone. There is nothing to put the cuts on, and that is no reason to give up."""
    t = np.arange(48000 * 16) / 48000
    keep(root / "assets/song.wav", np.float32(0.3 * np.sin(2 * np.pi * 220 * t)))
    ok(NEW)
    go("8 seconds, fast, flash")
    b = team.read(root)
    assert b["run"]["complete"] and {s["state"] for s in b["seats"].values()} == {"done"}, b["run"]
    said = " ".join(n["text"] for n in notes(root, "precision"))
    assert "no music with a beat" in said and "single pictures looked at" in said


def test_a_film_whose_files_are_silent_is_not_called_perfect(root):
    """Found by ChatGPT: 12 of 12 checks passed, beside a film without any sound."""
    for f in (root / "assets").iterdir():
        if f.name != "lake.mp4":
            f.unlink()
    save(root / "assets/mute.mp4", list(shot(200, 12, (1, 0))), np.zeros(320000))
    ok(NEW)
    go("6 seconds, no titles", "FILES", "mute.mp4")
    run_ = team.read(root)["run"]
    counts = run_["summary"]["checks"]
    assert counts["FAIL"] == 1 and f"{counts['PASS']} of {sum(counts.values())} checks" in run_["summary"]["text"] and any("silence" in x or "silent" in x for x in run_["summary"]["open"]), run_["summary"]
    assert any("Do you want to keep it like that?" in n["text"] for n in notes(root, "check", "you"))


def test_one_that_fails_leaves_a_clear_word(root, monkeypatch):
    from dsl.finish import Effects

    monkeypatch.setattr(Effects, "colour", lambda self: 1 / 0)
    ok(NEW)
    go("8 seconds, fast")
    b = team.read(root)
    assert b["run"]["state"] == "done" and b["run"]["complete"] is False and b["run"]["failed"] == ["effects"]
    assert b["seats"]["precision"]["state"] == "done" and "Effects could not finish" in b["run"]["summary"]["open"]


# ---------------------------------------------------------------- corrections that ChatGPT made


def test_a_setting_of_zero_is_a_setting(root):
    """Somebody has set the brightness to 0 on purpose. Adding what is missing does not cover that."""
    ok(NEW + "\nIMPORT lake.mp4 AS lake\nCLIP add lake ON V1 AT 0 OUT 3 AS c\nSET c BRIGHTNESS 0")
    with helping(root, "shots"):
        for value in ("0.2", "0"):
            r = run("SET c BRIGHTNESS " + value, by="shots", session="team-x")
            assert (r["status"], r.get("code")) == (("error", "yours") if value != "0" else ("ok", None)), r
        assert run("SET c CONTRAST 5", by="shots", session="team-x")["status"] == "ok"


def test_a_long_drag_is_waited_for(root, monkeypatch):
    """Holding is renewed every few seconds. Nobody saves in between, however long it takes."""
    monkeypatch.setattr(team, "HOLD", 0.4)
    ok(NEW)
    team.join(root, "titles", "Claude")
    team.hold(root, True)
    done = threading.Event()

    def renew():
        for _ in range(12):
            time.sleep(0.2)
            team.hold(root, True)
        done.set()
        time.sleep(0.05)
        team.hold(root, False)

    threading.Thread(target=renew, daemon=True).start()
    r = run('TEXT add "later" ON T1 AT 0 DUR 1 AS t', by="titles")
    assert r["status"] == "ok" and done.is_set()


def test_a_pause_during_a_drag_counts(root):
    ok(NEW)
    team.join(root, "titles", "Claude")
    team.hold(root, True)
    out = []
    t = threading.Thread(target=lambda: out.append(run('TEXT add "no" ON T1 AT 0 DUR 1 AS t', by="titles")), daemon=True)
    t.start()
    time.sleep(0.3)
    team.order(root, "pause", ["titles"])
    team.hold(root, False)
    t.join(20)
    assert out and out[0].get("code") == "paused" and now(root)["clips"] == {}


# ---------------------------------------------------------------- what can be said


@pytest.mark.parametrize("text,want", [
    ("20 seconds, no effects", dict(effects=False)), ("party, lots of effects", dict(effects="more")), ("with effects", dict(effects=True)),
    ("rewind and glitch", dict(named=["rewind", "glitch-hit"])), ("reverse and then forward", dict(named=["rewind"])), ("cut out the people", dict(named=["cutout"])),
    ("with snow and a vignette", dict(named=["vignette", "snow"])), ("velocity edit", dict(named=["velocity"])), ("light trails", dict(named=["light-trail"])),
    ("no effects, rewind", dict(effects=False)), ("reverse front", dict(named=["rewind"])), ("it just reverses the video and goes to the front", dict(named=["rewind"])),
    ("play it backwards", dict(named=["reverse"])), ("runs back and forward again", dict(named=["rewind"])),
])  # fmt: skip
def test_wishes_about_effects(text, want):
    r = wishes.read(text)
    assert {k: r.get(k) for k in want} == want and (want.get("named") or "named" not in r or not r["named"]), r


def test_things_in_the_picture_are_not_effects():
    r = wishes.read("30 seconds about the rain, the stars and leaves")
    assert "named" not in r and {"rain", "stars", "leaves"} <= set(r["unclear"])


def test_shots_of_one_file_are_spread():
    """Found by ChatGPT: three pieces of one file in a row at the end."""
    from dsl import outline

    def film(text):
        rows = [dict(kind="shot", asset=a, dur=1.0, start=i, why=str(i), score=1, id=f"shot{i}") for i, a in enumerate(text)]
        outline.mixed(rows)
        return rows

    rows = film("abcaabbbcaaa")
    order = "".join(r["asset"] for r in rows)
    assert order[0] == "a" and sorted(order) == sorted("abcaabbbcaaa") and all(x != y for x, y in zip(order, order[1:]))
    assert sorted((r["asset"], r["start"], r["why"]) for r in rows) == sorted((a, i, str(i)) for i, a in enumerate("abcaabbbcaaa"))
    assert "".join(r["asset"] for r in film("aaaa")) == "aaaa"


