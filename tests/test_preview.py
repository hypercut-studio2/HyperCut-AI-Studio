"""PREVIEW film and AB: small films to look at before the export, with answers that are known."""

import json, time
from pathlib import Path

import av, cv2 as cv, numpy as np
import pytest

from dsl import pictures, versions
from dsl.runner import run
from engine import quick, store
from engine.model import duration, folder
from tests import footage
from tests.test_watch import film, ok, root, still  # noqa: F401


def pictures_of(path):
    with av.open(str(path)) as f:
        s = f.streams.video[0]
        return [x.to_ndarray(format="rgb24") for x in f.decode(s)], float(s.average_rate)


def sound_of(path):
    with av.open(str(path)) as f:
        rows = [x.to_ndarray() for x in f.decode(f.streams.audio[0])]
    return np.concatenate([r.mean(axis=0) if r.ndim > 1 else r for r in rows], axis=-1)


def current(root):
    return store.load(root / "project.hcut")["current"]


HITS = [0.5, 1.6, 2.9, 4.2]


@pytest.fixture
def edit(root):  # noqa: F811
    """Six seconds at 60 frames a second, a loud hit at 2.9 s, and three clips with cuts at 1.5 and 3.5 s."""
    folder()
    frames = [*film(still(90), 51), *film(still(120), 52), *film(still(150), 53)]
    y = 0.4 * footage.clicks(HITS, 6)
    y[int(2.9 * 48000) : int(2.95 * 48000)] *= 2.4
    footage.save(root / "assets/raw.mp4", frames, y, fps=60)
    ok("PROJECT new t 480x270 60fps\nIMPORT raw.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 0 OUT 1.5 AS one\nCLIP add raw ON V1 AT 1.5 IN 1.5 OUT 3.5 AS two\nCLIP add raw ON V1 AT 3.5 IN 3.5 OUT 6 AS three")
    return root


@pytest.mark.parametrize("size,fps,wanted,rate", [("1080x1920", "60fps", [540, 960], 30), ("1920x1080", "30fps", [960, 540], 30), ("3840x2160", "24fps", [960, 540], 24), ("1080x1080", "50fps", [540, 540], 25), ("1280x720", "120fps", [640, 360], 30)])
def test_half_the_size_and_at_most_thirty_frames(root, size, fps, wanted, rate):  # noqa: F811
    ok(f"PROJECT new t {size} {fps}")
    p = current(root)
    assert quick.size_of(p) == wanted and quick.rate_of(p["fps"]) == rate


def test_the_preview_shows_the_film_at_the_same_moments(edit):
    ok('TEXT add "Now" ON T1 AT 1.5 DUR 1 AS word SIZE 90\nFX add two punch HITS 1.4')
    r = ok("PREVIEW film")
    x = r["results"][0]
    assert r["preview_url"] == "/out/preview-1.mp4" and x["size"] == "240x136" and x["fps"] == 30 and x["simpler"] == []
    ok("EXPORT full.mp4 HIGH")
    small, rate = pictures_of(edit / "out/preview-1.mp4")
    full, _ = pictures_of(edit / "out/full.mp4")
    assert rate == 30 and len(small) == 180 and len(full) == 360
    off = [float(np.abs(cv.resize(full[2 * i], (240, 136), interpolation=cv.INTER_AREA).astype(int) - im).mean()) for i, im in enumerate(small)]
    assert max(off) < 6, (int(np.argmax(off)), max(off))  # Every picture is the one of the film at that time
    late = float(np.abs(cv.resize(full[92], (240, 136), interpolation=cv.INTER_AREA).astype(int) - small[44]).mean())
    assert late > 20  # A cut that came one picture late would be noticed here
    a, b = sound_of(edit / "out/preview-1.mp4"), sound_of(edit / "out/full.mp4")
    k = min(len(a), len(b))
    assert abs(len(a) - len(b)) < 4800 and np.abs(a[:k] - b[:k]).max() < 0.05  # The same sound, to the sample


def test_the_second_preview_only_draws_what_changed(edit):
    first = ok("PREVIEW film")["results"][0]
    ok("SET three CONTRAST 20")
    second = ok("PREVIEW film")["results"][0]
    assert second["url"] == "/out/preview-2.mp4" and first["parts"]["reused"] == 0
    assert 0 < second["parts"]["reused"] < second["parts"]["count"] == first["parts"]["count"], second["parts"]
    part = ok("PREVIEW film 1 2")["results"][0]
    assert part["seconds"] == 1 and len(pictures_of(edit / "out/preview-3.mp4")[0]) == 30


def test_slow_drawing_is_named(edit):
    ok("CLIP add raw ON V1 AT 6 IN 0 OUT 0.5 DUR 1.5 AS slow\nSET slow FLOW on\nPROJECT shutter 180 4")
    x = ok("PREVIEW film")["results"][0]
    assert any("FLOW" in s and "slow" in s for s in x["simpler"]) and any("SHUTTER" in s for s in x["simpler"]), x["simpler"]
    p = current(edit)
    q, *_ = quick.small(p)
    assert "flow" not in q["clips"]["slow"] and p["clips"]["slow"]["flow"] and p["samples"] == 4  # Only the copy is simpler


def test_export_waits_for_the_word_of_the_person(edit):
    codes = lambda r: [w["code"] for w in r["warnings"]]  # noqa: E731
    assert "preview_not_approved" not in codes(ok("EXPORT a.mp4 320x180"))  # Nobody has asked for a preview
    ok("PREVIEW film")
    assert "preview_not_approved" in codes(ok("EXPORT a.mp4 320x180"))
    ok("PREVIEW good")
    assert "preview_not_approved" not in codes(ok("EXPORT a.mp4 320x180"))
    ok("SET one CONTRAST 10")
    r = ok("EXPORT a.mp4 320x180")
    assert "changed after the last preview" in next(w["message"] for w in r["warnings"] if w["code"] == "preview_not_approved")


def test_the_strongest_moment_is_found(edit):
    x = ok("AB find")["results"][0]
    (a, b), hit = x["moment"], x["hit"]
    assert abs(hit - 2.9) < 0.03 and a + 0.35 <= hit < b and 2.1 <= b - a <= 2.9, x
    assert any(w["what"] == "hit in the sound" for w in x["why"]) and x["next"].startswith("AB make ")


def test_two_versions_one_after_the_other(edit):
    before = (edit / "project.hcut").read_bytes()
    r = ok("AB make 1.5 3.5")
    x = r["results"][0]
    assert (edit / "project.hcut").read_bytes() == before  # Nothing changes until somebody chooses
    assert r["preview_url"] == "/out/versions-1.mp4" and x["plays"]["A"] == [0, 2] and x["plays"]["B"] == [2.5, 4.5]
    assert x["A"]["parts"] == ["time", "sound"] and x["B"]["parts"] == ["cuts", "shake"] and abs(x["hit"] - 2.9) < 0.03
    ims, rate = pictures_of(edit / "out/versions-1.mp4")
    assert len(ims) == 135 and rate == 30
    assert max(im.mean() for im in ims[61:74]) < 3 and min(im.mean() for im in [*ims[:59], *ims[76:]]) > 30  # Black between them
    y = sound_of(edit / "out/versions-1.mp4")
    loud = lambda u, v: float(np.sqrt((y[int(u * 48000) : int(v * 48000)] ** 2).mean()))  # noqa: E731
    assert loud(0.9, 1.3) < 0.5 * loud(3.4, 3.8) and loud(2.05, 2.45) < 1e-3  # A is quiet before the hit, B is not
    assert abs(loud(1.4, 1.5) / loud(3.9, 4.0) - 1) < 0.1  # The hit itself is equally loud in both
    raw, _ = pictures_of(edit / "assets/raw.mp4")
    letters = [cv.resize(raw[90 + 2 * i], (240, 136), interpolation=cv.INTER_AREA).astype(int) for i in (2, 3)]
    assert np.abs(letters[0] - ims[77])[4:30, 8:36].mean() > 15  # A letter stands in the corner


def test_the_choice_changes_the_film_and_is_remembered(edit):
    ok("AB make 1.0 3.2")  # Reaches over a cut, so the clips are parted at its edges
    was = duration(current(edit))
    x = ok("AB choose A")["results"][0]
    p = current(edit)
    assert x["chosen"] == "A" and abs(duration(p) - was) < 1e-6
    assert {k: (round(c["at"], 3), round(c["dur"], 3)) for k, c in p["clips"].items()} == {"one": (0, 1), "one-2": (1, 0.5), "two": (1.5, 1.7), "two-2": (3.2, 0.3), "three": (3.5, 2.5)}
    assert p["clips"]["two"]["plays"][0]["name"] == "ramp-down" and "volume" in p["clips"]["two"]["keys"] and "fx" not in p["clips"]["two"]
    row = p["memory"]["choices"][-1]
    assert row["choice"] == "A" and row["parts"] == {"time": "A", "sound": "A"} and p["memory"]["style"] == "Quiet and slow before the hit"
    ok("UNDO")
    p = current(edit)
    assert "memory" not in p and list(p["clips"]) == ["one", "two", "three"]


def test_a_mix_of_both(edit):
    ok("AB make 1.5 3.5")
    x = ok("AB choose B sound=A shake=A")["results"][0]
    p = current(edit)
    assert x["chosen"] == "mix" and x["parts"] == {"cuts": "B", "sound": "A"}
    assert [r["name"] for r in p["clips"]["two"]["fx"]] == ["zoom-steps"] and "volume" in p["clips"]["two"]["keys"] and "plays" not in p["clips"]["two"]
    ok("UNDO")  # The film is as it was, so another answer is possible
    assert ok("AB choose mix music=A shake=B")["results"][0]["parts"] == {"shake": "B", "sound": "A"}


def test_the_rest_follows_the_choice(edit):
    ok("AB make 1.5 3.5\n")
    ok("AB choose B")
    x = ok("AB rest")["results"][0]
    p = current(edit)
    for k, hit in (("one", 0.5), ("three", 0.7)):
        rows = {r["name"]: r for r in p["clips"][k]["fx"]}
        assert set(rows) == {"zoom-steps", "shake-hit"} and any(abs(h - hit) < 0.03 for h in rows["shake-hit"]["hits"]), rows
    assert len(x["commands"]) == 4
    ok("UNDO")
    ok("AB rest three")
    p = current(edit)
    assert "fx" in p["clips"]["three"] and "fx" not in p["clips"]["one"]


def test_own_versions_in_words_of_commands(edit):
    own = {"about": "the word", "A": {"name": "Silent", "does": {"sound": ["SET {clip} VOLUME 0"]}}, "B": {"name": "Named", "does": {"words": ['TEXT add "NOW" ON T1 AT {start} DUR 0.5 AS now'], "zoom": "FX add {clip} punch HITS {hit}"}}}
    x = ok(f"AB make 1.5 3.5 '{json.dumps(own)}'")["results"][0]
    assert x["B"]["parts"] == ["camera", "words"] and x["B"]["name"] == "Named"
    ok("AB choose A camera=B")
    p = current(edit)
    assert p["clips"]["two"]["volume"] == 0 and p["clips"]["two"]["fx"][0]["name"] == "punch" and "now" not in p["clips"]


def test_a_changed_film_asks_for_new_versions(edit):
    ok("AB make 1.5 3.5")
    ok("SET one CONTRAST 12")
    r = run("AB choose A")
    assert r["status"] == "error" and r["code"] == "changed_since" and "AB make" in r["hint"]


@pytest.mark.parametrize("text,code", [
    ("AB choose A", "not_found"), ("AB rest", "not_found"), ("AB make 0 0.2", "out_of_range"), ("AB make ABOUT nothing", "not_found"), ("AB dance", "syntax"), ("AB make {}", "syntax"),
    ("""AB make '{"A":{"does":{"sound":["EXPORT x.mp4"]}},"B":{"does":{"sound":["SET {clip} VOLUME 0"]}}}'""", "invalid"),
    ("""AB make '{"A":{"does":{"sound":["SET {clap} VOLUME 0"]}},"B":{"does":{"sound":["SET {clip} VOLUME 0"]}}}'""", "invalid"),
    ("PREVIEW film 1", "syntax"), ("PREVIEW nothing", None),
])  # fmt: skip
def test_mistakes_are_explained(edit, text, code):
    r = run(text)
    assert r["status"] == "error" and (code is None or r["code"] == code), r


def test_done_takes_the_previews_and_leaves_the_films(edit):
    ok("PREVIEW film")
    ok("AB make 1.5 3.5")
    ok("PREVIEW clip 0 0.5 160x90")
    ok("READ raw FRAME 3")
    ok("EXPORT final.mp4 320x180")
    (edit / "out/preview-9.mp4").write_bytes((edit / "out/final.mp4").read_bytes())  # A film of the person with such a name
    ok("EXPORT versions-1.mp4 320x180")  # And one that was exported over a film for looking
    stay = {p: p.read_bytes() for p in [edit / "assets/raw.mp4", edit / "project.hcut", *(edit / "out" / n for n in ("final.mp4", "preview-9.mp4", "versions-1.mp4"))]}
    assert len(list((edit / "cache/quick").glob("*.mp4"))) >= 3
    r = ok("READ done")["results"][0]
    assert sorted(Path(x).name.split("-")[0] for x in r["deleted"]) == ["preview", "read", "review"] and [Path(x["file"]).name for x in r["kept"]] == ["versions-1.mp4"], r
    assert all(p.read_bytes() == data for p, data in stay.items())
    assert not list((edit / "cache/quick").glob("*.mp4")) and not (edit / "cache/ab.json").exists()


def test_previews_do_not_go_by_themselves(edit):
    ok("PREVIEW film 0 1")
    rows = json.loads(pictures.place(edit).read_text())
    for row in rows.values():
        row[2] = int(time.time() - 400 * 86400)
    pictures.place(edit).write_text(json.dumps(rows))
    ok("READ raw FRAME 3")
    assert (edit / "out/preview-1.mp4").is_file()


def test_every_door_leads_to_it(edit):
    from engine.jobs import Jobs
    from hypercut_sdk import HyperCut

    jobs = Jobs()
    ids = [jobs.submit(text, edit)["id"] for text in ("PREVIEW film 0 1", "AB make 1.5 3.5")]
    jobs.queue.join()
    one, two = (jobs.status(k, edit) for k in ids)
    assert one["status"] == two["status"] == "done", (one["error"], two["error"])
    assert (edit / one["url"][1:]).is_file() and (edit / two["url"][1:]).is_file() and two["result"]["A"]["name"]
    hc = HyperCut(str(edit))
    assert hc.ab_choose("B", sound="A")["chosen"] == "mix"
    assert Path(hc.quick_preview(0, 1)).is_file()
    hc.preview_good()
    assert hc.ab_find()["moment"]


def test_the_moment_ends_on_a_cut_that_lies_near():
    found = dict(length=20.0, rows=[[5.0, 1.0, "cut"], [12.0, 1.2, "hit"], [12.02, 1.5, "flash"], [12.5, 0.6, "cut"], [19.9, 1.2, "hit"]], hits=[], beats=[])
    a, b, hit, _ = versions.strongest(found, 2.5, 30)
    assert abs(hit - 12) < 0.05 and a + 1.0 <= hit and b == 12.5 and 2.3 <= b - a <= 2.7
