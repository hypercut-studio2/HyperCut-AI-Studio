"""READ: five seconds as one picture, with the exact frame of everything between the small ones."""

import asyncio, json, subprocess, sys, time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dsl import pictures, reading
from dsl.runner import run
from perception import fifty, read
from tests import footage
from tests.test_watch import BASE, film, known, ok, root, still  # noqa: F401


@pytest.fixture(scope="module")
def pages(known):  # noqa: F811
    return read.read(known[0])


def sudden(page, kind):
    return [e for e in [*page["opening"], *(e for r in page["rows"] for e in r["sudden"])] if e["kind"] == kind]


def test_five_seconds_are_fifty_pictures_and_every_frame_is_measured(pages):
    (one, two), facts = pages
    assert [len(p["pictures"]) for p in (one, two)] == [50, 10] and (one["measured"], two["measured"]) == (150, 30)
    assert [x["f"] for x in one["pictures"]] == list(range(0, 150, 3)) and [x["f"] for x in two["pictures"]] == list(range(150, 180, 3))
    assert [x["n"] for x in one["pictures"]] == list(range(1, 51)) and one["pictures"][22]["t"] == 2.2
    # No frame is forgotten between two pictures, and none is counted twice
    frames = [f for p in (one, two) for r in p["rows"] for f in range(r["first"], r["last"] + 1)]
    assert sorted([*frames, 0, 150]) == list(range(180))
    assert facts["left"] is None


def test_sudden_things_have_their_exact_frame(pages):
    (one, two), _ = pages
    assert [e["f"] for e in sudden(one, "cut")] == [30, 60, 90, 120] and [e["f"] for e in two["opening"] if e["kind"] == "cut"] == [150]
    assert [e["f"] for e in sudden(one, "flash")] == [75]
    (zoom,), (whip,), (shake,), (freeze,) = (sudden(p, k) for p, k in ((one, "zoom"), (one, "slide"), (one, "shake"), (two, "freeze")))
    assert 44 <= zoom["f"] <= 47 and "ZOOM in" in zoom["say"] and 104 <= whip["f"] <= 107 and "WHIP right" in whip["say"]
    assert 126 <= shake["f"] <= 133 and 137 <= shake["to"] <= 145 and 159 <= freeze["f"] <= 162 and 168 <= freeze["to"] <= 172
    assert [e["f"] for e in sudden(one, "HIT")] == [30, 61, 99, 120]
    row = one["rows"][9]  # From picture 10, frame 27, to picture 11, frame 30
    assert (row["n"], row["first"], row["last"]) == (10, 28, 30) and {"cut", "HIT"} <= {e["kind"] for e in row["sudden"]}


def test_the_text_says_it_in_few_words(pages):
    (one, two), _ = pages
    text = read.text(one, "known", "x.jpg", 1, 2, rate=30)
    assert "10>11 f28-30: CUT f30 (1.000 s); HIT" in text and "picture n is frame 0 + (n - 1) x 3" in text and "`135f`" in text
    lines = [x for x in text.splitlines() if x[:1].isdigit() and ">" in x[:4]]
    assert len(lines) == 50 and lines[-1].startswith("50>end f148-149")
    assert len(text) < 6500  # About as much as a tenth of a picture costs an AI for every second
    assert "start f150: CUT f150" in read.text(two, "known", "x.jpg", 2, 2)
    assert "give commands seconds and not frames" in read.text(one, "known", "x.jpg", rate=24)


def test_gentle_movement_is_measured_and_calm_is_calm(root):  # noqa: F811
    moves = [*[dict(x=0.01 * i) for i in range(15)], *[dict(x=0.14, zoom=1 + 0.01 * i) for i in range(15)], *[dict(x=0.14, zoom=1.14)] * 15]
    footage.save(root / "assets/slow.mp4", film(moves, 41))
    (page,), _ = read.read(root / "assets/slow.mp4")
    said = [" ".join(r["gentle"]) for r in page["rows"]]
    assert "moves right 3" in said[1] and any(f"zoom in {v}" in said[7] for v in ("2.7", "2.8", "2.9", "3.0")), said
    assert said[12] == "still", said
    assert not [e for r in page["rows"] for e in r["sudden"] if e["kind"] == "cut"]


def test_what_only_the_frames_between_show_is_added(root):  # noqa: F811
    a = film(still(45), 42)
    for i in (19, 20):  # Pictures 7 and 8 are the frames 18 and 21
        a[i] = a[i].copy()
        a[i][60:110, 200:290] = (20, 240, 250)
    footage.save(root / "assets/badge.mp4", a)
    (page,), _ = read.read(root / "assets/badge.mp4")
    assert len(page["extra"]) == 1 and page["extra"][0]["f"] in (19, 20) and page["extra"][0]["after"] == 7, page["extra"]
    assert "SEE THE ADDED PICTURE" in read.line(page["rows"][6])


@pytest.mark.parametrize("fps,frames", [(24, [0, 2, 4, 7, 9, 12]), (25, [0, 2, 5, 7, 10, 12]), (60, [0, 6, 12, 18, 24, 30])])
def test_frames_are_right_at_other_speeds(root, fps, frames):  # noqa: F811
    footage.save(root / "assets/f.mp4", film(still(fps), 43), fps=fps)
    (page,), _ = read.read(root / "assets/f.mp4")
    assert [x["f"] for x in page["pictures"][:6]] == frames and page["measured"] == fps
    text = read.text(page, "f", "f.jpg")
    assert ("picture n is frame" in text) == (fps == 60)


@pytest.mark.parametrize("shape", [16 / 9, 1.0, 9 / 16, 4 / 3, 21 / 9])
def test_the_page_can_be_read_by_ai_models(pages, shape):
    grid = fifty.layout(shape)
    assert grid["columns"] * grid["rows"] >= fifty.PLACES and grid["spare"] >= 4 and abs(grid["w"] / grid["h"] - shape) < 0.05
    page = pages[0][0]
    im = fifty.draw(page, "known", grid)
    assert im.width == fifty.WIDE and im.height <= fifty.HIGH + 20
    assert fifty.draw(page, "known", grid, large=True).width == round(fifty.WIDE * fifty.LARGE)


def test_before_and_after_have_the_same_places(root, known):  # noqa: F811
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    ok("PROJECT new t 480x270 30fps\nIMPORT known.mp4 AS raw")
    before = ok("READ raw 0 5")["results"][0]
    assert [p["first_frame"] for p in before["pictures"]] == [0] and "remembered" not in before
    assert ok("READ raw 0 5")["results"][0]["remembered"]
    # The second shot is cut away, and one frame is forgotten between the clips
    ok("CLIP add raw ON V1 AT 0f IN 0f OUT 30f AS one\nCLIP add raw ON V1 AT 31f IN 60f OUT 180f AS two")
    r = ok("READ timeline 0 5 AFTER raw 0 5")
    x = r["results"][0]
    (page,) = x["pictures"]
    assert r["preview_url"].endswith("-after.jpg") and x["before"] == "raw"
    assert page["changed_pictures"][0] == 11 and len(page["changed_pictures"]) >= 38, page["changed_pictures"]
    assert any(n.startswith("f30: nothing is on the screen for 1 frame") for n in page["look_again"]), page["look_again"]
    assert "% f75 is now f46" in x["report"] and "Cut away from raw: CUT f30 (1.000 s); HIT 1.0 mid f30 (1.000 s); ZOOM in" in x["report"], x["report"]
    assert "From another part of raw: CUT f121" in x["report"] and "still there" in x["report"], x["report"]
    assert "one (V1) f0-29: raw f0 to f29" in x["report"] and "two (V1) f31-149: raw f60 to f178" in x["report"]
    first, second = (Image.open(root / p["url"][1:]) for p in (before["pictures"][0], page))
    assert first.width == second.width and np.abs(np.asarray(first, int)[60:150, 30:200] - np.asarray(second, int)[60:150, 30:200]).mean() < 8
    # The mistake is corrected
    ok("CLIP nudge two both BY -1f")
    x = ok("READ timeline 0 5 AFTER raw 0 5")["results"][0]
    assert "remembered" not in x and not [n for n in x["pictures"][0]["look_again"] if "nothing is on the screen" in n]


def test_the_timeline_is_compared_with_itself(root, known):  # noqa: F811
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    ok("PROJECT new t 480x270 30fps\nIMPORT known.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 0 OUT 3 AS one")
    r = run("READ timeline 0 2 AFTER")
    assert r["status"] == "error" and r["code"] == "not_found" and "before you edit" in r["hint"]
    ok("READ timeline 0 3")
    ok('SHAPE add circle ON T1 AT 30f DUR 15f AS dot COLOR #ffffff')
    for asked in ("READ timeline 0 3 AFTER", "READ timeline 0 2 AFTER"):  # Also a part of what was read
        x = ok(asked)["results"][0]
        assert x["pictures"][0]["changed_pictures"] == [11, 12, 13, 14, 15], x["pictures"]
    ok("UNDO")
    x = ok("READ timeline 0 3 AFTER")["results"][0]
    assert x["pictures"][0]["changed_pictures"] == [] and "not visible" in x["report"]


def test_a_small_white_title_on_a_bright_picture_is_seen(root):  # noqa: F811
    bright = [np.clip(im.astype(np.float32) * 0.35 + 150, 0, 255).astype(np.uint8) for im in film(still(60), 44)]
    footage.save(root / "assets/snow.mp4", bright)
    ok("PROJECT new t 960x540 30fps\nIMPORT snow.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 0 OUT 2 AS one")
    ok("READ timeline 0 2")
    assert ok("READ timeline 0 2 AFTER raw 0 2")["results"][0]["pictures"][0]["changed_pictures"] == []  # Only compressed again
    ok("TEXT add ICE ON T1 AT 15f DUR 30f AS word SIZE 34 COLOR #ffffff")
    for asked in ("AFTER", "AFTER raw 0 2"):
        assert ok(f"READ timeline 0 2 {asked}")["results"][0]["pictures"][0]["changed_pictures"] == list(range(6, 16)), asked


def test_one_frame_in_full_size(root, known):  # noqa: F811
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    ok("PROJECT new t 480x270 30fps\nIMPORT known.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 2 OUT 4 AS one")
    x, y = (ok(f"READ {f}")["results"][0] for f in ("raw FRAME 75", "timeline FRAME 15"))  # The same moment, the flash
    ims = [np.asarray(Image.open(root / r["pictures"][0]["url"][1:]), int) for r in (x, y)]
    assert ims[0].shape == ims[1].shape == (270, 480, 3) and x["at"] == 2.5 and ims[0].mean() > 240 and ims[1].mean() > 240


def test_a_long_film_says_where_to_go_on(root, known):  # noqa: F811
    (root / "out/known.mp4").write_bytes(known[0].read_bytes())
    x = ok("READ known.mp4 --pages 1")["results"][0]
    assert len(x["pictures"]) == 1 and x["next"] == "READ known.mp4 5 6"
    y = ok(x["next"])["results"][0]
    assert y["pictures"][0]["first_frame"] == 150 and "next" not in y


def test_done_deletes_only_its_own_pictures(root, known, tmp_path_factory):  # noqa: F811
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    (root / "out/film.mp4").write_bytes(known[0].read_bytes())
    ok("PROJECT new t 480x270 30fps\nIMPORT known.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 0 OUT 1 AS one")
    made = [p["url"][1:] for c in ("READ raw 0 1", "READ raw FRAME 5", "WATCH raw 0 1 --no-speech") for p in ok(c)["results"][0]["pictures"]]
    mine = root / "out/read-mine.jpg"  # Of the person, although it has such a name
    Image.new("RGB", (40, 40), "red").save(mine)
    changed = root / made.pop(0)
    Image.open(changed).rotate(90).save(changed)  # The person has worked on it
    away = tmp_path_factory.mktemp("away")
    (away / "score.jpg").write_bytes(mine.read_bytes())
    pictures.note(root, {away / "score.jpg": away / "score.jpg"})  # As the command line does in other folders
    everything = {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and "cache" not in p.parts}
    r = run("READ done", dry_run=True)["results"][0]
    assert len(r["deleted"]) == len(made) + 1 and all(p.is_file() for p in everything) and (away / "score.jpg").is_file()
    r = ok("READ done")["results"][0]
    assert set(r["deleted"]) == {*made, str(away / "score.jpg")} and [x["file"] for x in r["kept"]] == [changed.relative_to(root).as_posix()], r
    assert not (away / "score.jpg").exists()
    for path, data in everything.items():
        if path.relative_to(root).as_posix() in made:
            assert not path.exists(), path
        else:
            assert path.read_bytes() == data, path
    assert (root / "out/read-raw-0_00-1_00.md").is_file() and mine.is_file()
    assert ok("READ done")["results"][0]["deleted"] == []
    assert "remembered" not in ok("READ raw 0 1")["results"][0]  # They can be made again
    r = run("SET one CONTRAST 1.1\nREAD done")
    assert r["status"] == "error" and "alone" in r["error"]


def test_forgotten_pictures_go_after_some_days(root, known):  # noqa: F811
    (root / "out/known.mp4").write_bytes(known[0].read_bytes())
    old, new = (root / ok(f"READ known.mp4 FRAME {n}")["results"][0]["pictures"][0]["url"][1:] for n in (3, 4))
    rows = json.loads(pictures.place(root).read_text())
    rows["out/" + old.name][2] = int(time.time() - (pictures.DAYS + 1) * 86400)
    pictures.place(root).write_text(json.dumps(rows))
    ok("READ known.mp4 FRAME 5")
    assert not old.exists() and new.exists()


@pytest.mark.parametrize("text,code", [("READ nothing.mp4", "not_found"), ("READ ../secret.mp4", "not_found"), ("READ", "empty_timeline"), ("READ timeline 1 2 3", "syntax"), ("READ foo 3", "syntax"), ("READ timeline --pages 99", "syntax"), ("READ timeline FRAME x", "syntax")])
def test_mistakes_are_explained(root, text, code):  # noqa: F811
    r = run(text)
    assert r["status"] == "error" and r["code"] == code, r


def test_words_are_understood():
    films = {"raw", "timeline"}
    moment = lambda w: float(w) if w.replace(".", "").isdigit() else None  # noqa: E731
    ask = lambda t: reading.Ask(t.split(), moment, films.__contains__)  # noqa: E731
    for text, wanted in {"": ("timeline", None, None), "0 5": ("timeline", 0, 5), "raw": ("raw", None, None), "raw 5": ("raw", 5, 10), "raw 9 4": ("raw", 4, 9), "3": ("timeline", 3, 8)}.items():
        x = ask(text)
        assert (x.film, x.a, x.b, x.after) == (*wanted, None), text
    assert ask("0 5 AFTER raw").after == ("raw", 0, 5) and ask("0 5 after").after == ("timeline", 0, 5) and ask("timeline 0 5 AFTER raw 60 65").after == ("raw", 60, 65)
    assert ask("raw FRAME f:7").frame == 7 and ask("FRAME 7f").film == "timeline"


def test_every_door_leads_to_it(root, known, monkeypatch):  # noqa: F811
    from engine.jobs import Jobs
    from hypercut_sdk import HyperCut
    from interfaces import mcp_server as m

    (root / "out/known.mp4").write_bytes(known[0].read_bytes())
    out = m.read_film("known.mp4", "0", "1")
    assert out[0].startswith("# READ known.mp4") and sum(hasattr(x, "data") for x in out) == 1
    assert json.loads(m.read_film("no.mp4")[0])["status"] == "error"
    assert m.read_film("known.mp4", "2", "3", whole=True)[0].startswith("# What happens in known.mp4")
    assert sum(hasattr(x, "data") for x in m.read_film("known.mp4", frame=75)) == 1
    answer = asyncio.run(m.mcp.call_tool("film.read", dict(film="known.mp4", start="0", end="1", after="known.mp4 2 3")))
    parts = answer[0] if isinstance(answer, tuple) else answer
    assert [c.type for c in parts] == ["text", "text", "image", "text", "image"], parts  # Before and after
    hc = HyperCut(str(root))
    assert hc.read("known.mp4", 0, 1)["read"] == "known.mp4" and hc.read_frame("known.mp4", 3)["frame"] == 3
    jobs = Jobs()
    job = jobs.submit("READ known.mp4 5 6", root)
    jobs.queue.join()
    done = jobs.status(job["id"], root)
    assert done["status"] == "done" and (root / done["url"][1:]).is_file(), done
    assert len(hc.read_done()["deleted"]) >= 4


def test_any_file_from_the_command_line(tmp_path, known, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HC_HOME", str(tmp_path / "home"))
    go = lambda *a: subprocess.run([sys.executable, BASE / "launcher.py", "read", *map(str, a)], capture_output=True, text=True, encoding="utf8", timeout=120, cwd=tmp_path)  # noqa: E731
    r = go(known[0], "0", "1", "after", known[0], "2", "3", "--to", tmp_path / "look")
    assert r.returncode == 0, r.stderr[-800:]
    names = {p.name for p in (tmp_path / "look").iterdir()}
    assert names == {f"read-known-{x}.{e}" for x in ("2_00-3_00", "0_00-1_00-after") for e in ("jpg", "md")} and "Compared with before" in r.stdout
    r = go("done")
    assert r.returncode == 0 and "2 pictures" in r.stdout and "0 preview films" in r.stdout, r.stdout + r.stderr
    assert {p.suffix for p in (tmp_path / "look").iterdir()} == {".md"} and Path(known[0]).is_file()
    assert go(tmp_path / "none.mp4").returncode != 0
