"""A film that is exported in parts: the same pictures, the same sound, and nothing is made twice."""

import hashlib, json, random, time
from pathlib import Path
import av, numpy as np, pytest
from dsl.runner import run
from engine import parts, store
from engine.export import Cancelled, pictures
from engine.jobs import JOBS
from engine.model import duration, folder
from footage import FPS, clicks, save, shot


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("films")
    save(d / "a.mp4", list(shot(150, 1, (1, 0), [(20, 90, 2, 0, 20)])), clicks([0.5, 1.7, 3.1], 5))
    save(d / "b.mp4", list(shot(150, 2, (0, 1), [(200, 60, -1, 1, 26)])))
    save(d / "c.mp4", list(shot(120, 3, (-1, 0))))
    t = np.arange(48000 * 14) / 48000  # A soft chord, in which every click would be heard
    save(d / "m.mp4", list(shot(2, 4)), 0.2 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277.2 * t)))
    return d


@pytest.fixture
def root(tmp_path, monkeypatch, files):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    r = folder()
    for f in files.iterdir():
        (r / "assets" / f.name).write_bytes(f.read_bytes())
    yield r
    parts.arrange(r)


FILM = f"""PROJECT new Harbour 320x180 {FPS}fps
IMPORT a.mp4 AS a
IMPORT b.mp4 AS b
IMPORT c.mp4 AS c
IMPORT m.mp4 AS m
CLIP add a ON V1 AT 0 IN 0 OUT 3.4 AS s1 MUTE on
CLIP add b ON V1 AT 3.4 IN 0.5 OUT 4.5 AS s2
CLIP add c ON V1 AT 7.4 IN 0 OUT 3.6 AS s3
CLIP add m ON A1 AT 0 IN 0 OUT 11 AS music
TEXT add "Harbour" ON T1 AT 1 DUR 2 AS title SIZE 40 ANIM_IN pop"""


def ok(script, **more):
    r = run(script, **more)
    assert r["status"] == "ok", r
    return r


def bad(script, *words):
    r = run(script)
    assert r["status"] == "error", r
    for w in words:
        assert w.lower() in f"{r['error']} {r['hint']}".lower(), r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


def drawn(p, root, a, b):
    """A fingerprint of the exact pictures from number a to b."""
    out = hashlib.sha256()
    for im in pictures(p, root, 0, p["fps"], b - a, 2, a):
        out.update(np.ascontiguousarray(im))
    return out.hexdigest()


def decoded(path):
    with av.open(str(path)) as f:
        rows = [(float(x.pts * x.time_base), x.to_ndarray(format="rgb24")) for x in f.decode(video=0)]
    with av.open(str(path)) as f:
        sound = np.concatenate([x.to_ndarray() for x in f.decode(audio=0)], axis=1) if f.streams.audio else None
    return [r[0] for r in rows], [r[1] for r in rows], sound


def test_the_film_is_the_same_as_in_one_piece(root):
    ok(FILM + "\nFX add all film-grain AMOUNT 0.4\nFX add s2 echo\nTRANSITION between s1 s2 dissolve 0.4\nTIME add s3 rewind AT 1 FOR 1")
    p = now(root)
    whole, piece = ok('EXPORT "whole.mp4"')["results"][0], ok('EXPORT "joined.mp4" PARTS 2s')["results"][0]
    assert piece["frames"] == whole["frames"] == 330 and piece["parts"]["count"] >= 5 and piece["parts"]["reused"] == 0
    t1, a, x = decoded(root / "out/whole.mp4")
    t2, b, y = decoded(root / "out/joined.mp4")
    assert len(a) == len(b) == 330 and np.allclose(t1, t2, atol=1e-5)
    exact = [im[:, :, :3].copy() for im in pictures(p, root, 0, FPS, 330, 2)]
    for i, (im, truth) in enumerate(zip(b, exact)):  # Every picture is the one that belongs there
        far = [float(np.abs(im.astype(int) - exact[j]).mean()) for j in (max(0, i - 2), i, min(329, i + 2))]
        assert far[1] <= min(far[0], far[2]) + 0.3 and far[1] < 5, (i, far)
    assert x.shape == y.shape and np.abs(x - y).max() < 1e-3  # One sound, so nothing clicks at a joint


def test_a_part_holds_exactly_the_pictures_of_the_film(root):
    ok(FILM + "\nFX add all rain\nFX add all echo\nSTABILIZE s2\nSPEED curve s3 PRESET hero HYPERFRAME off")
    p = now(root)
    rows = parts.joints(p, 2, FPS)
    whole = [hashlib.sha256(np.ascontiguousarray(im)).hexdigest() for im in pictures(p, root, 0, FPS, rows[-1][1], 2)]
    for a, b in rows:
        assert [hashlib.sha256(np.ascontiguousarray(im)).hexdigest() for im in pictures(p, root, 0, FPS, b - a, 1, a)] == whole[a:b]


EDITS = [
    "SET title SIZE {n}", "SET title X 0.{n}", "SET s2 EXPOSURE 0.{n}", "SET s1 VOLUME 0.{n}", "SET music VOLUME 0.{n}", "FX add s{k} echo AMOUNT 0.{n}", "FX add all film-grain AMOUNT 0.{n}",
    "FX add all echo AMOUNT 0.{n}", "FX add all slow-zoom AMOUNT 0.{n}", "FX remove all all", "FX add s{k} flash HITS 0.{n},1.1,2.2", "KEYFRAME set s{k}.scale AT 0 VALUE 1 -> AT 2 VALUE 1.{n}",
    "KEYFRAME set s{k}.scale AT 0 VALUE 1 -> AT 1 VALUE 1.1 -> AT 3 VALUE 1.{n}", "CLIP trim s3 0 3.{n}", "TRANSITION s2 in fade 0.{n}", "TRANSITION s3 out fade 0.{n}", "SET s1 BRIGHTNESS {n}",
    'TEXT add "End" ON T1 AT 9 DUR 1.{n} AS end{n}', "PROJECT background #1020{n}", "ADJUST all CONTRAST {n}", "CLIP nudge s2 start BY 100ms", "TIME add s{k} freeze AT 1.{n}", "MASK add s{k} SHAPE circle RADIUS 0.{n}", "UNDO",
]  # fmt: skip


@pytest.mark.parametrize("seed", range(3))
def test_the_same_name_always_means_the_same_pictures(root, seed):
    """Many edits in a row. Whenever a part keeps its name, it must look exactly as before."""
    r, book, kept = random.Random(seed), {}, 0
    ok(FILM)
    for _ in range(9):
        p = now(root)
        for a, b in parts.joints(p, 2, 10):
            k = parts.key(p, root, a, b, 10, "x")
            look = drawn({**p, "fps": 10}, root, a, b)
            kept += k in book
            assert book.setdefault(k, look) == look, (a, b)
        for _ in range(r.randint(1, 2)):
            run(r.choice(EDITS).format(n=r.randint(12, 88), k=r.randint(1, 3)))
    assert kept >= 10  # Otherwise nothing would ever be used again


def test_only_what_changed_is_made_again(root):
    ok(FILM)
    first = ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]
    again = ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]
    assert first["reused"] == 0 and again["made"] == 0 and again["reused"] == first["count"]
    ok("SET music VOLUME 0.5\nCLIP extract s2 AS voice\nMARKER here AT 2")  # Nothing that can be seen
    assert ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]["made"] == 0
    ok("SET title SIZE 44")  # Lies in the first two parts only
    assert ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]["made"] == 2
    ok('TEXT add "End" ON T1 AT 10 DUR 1 AS end')
    assert ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]["made"] == 1


def test_joints_lie_on_cuts_and_find_them_again(root):
    ok(FILM)
    a = [y / FPS for _, y in parts.joints(now(root), 4, FPS)]
    assert a[0] == pytest.approx(3.4, abs=0.04) and a[1] == pytest.approx(7.4, abs=0.04)
    names = [parts.key(now(root), root, x, y, FPS, "") for x, y in parts.joints(now(root), 4, FPS)]
    ok("CLIP trim s1 0 3 RIPPLE all\nCLIP trim music 0 10.6")
    later = [parts.key(now(root), root, x, y, FPS, "") for x, y in parts.joints(now(root), 4, FPS)]
    assert later[1:] == names[1:] and later[0] != names[0]  # What only moved is used again


def test_after_a_stop_it_goes_on(root):
    ok(FILM)
    seen = []
    stop = lambda: len(list(parts.home(root).glob("*.mp4"))) >= 2  # noqa: E731
    with pytest.raises(Cancelled):
        parts.export(now(root), root, root / "out/film.mp4", 2, progress=lambda *a, **k: seen.append(a), cancelled=stop)
    assert not (root / "out/film.mp4").exists() and len(list(parts.home(root).glob("*.mp4"))) == 2
    assert ok('EXPORT "film.mp4" PARTS 2s')["results"][0]["parts"]["reused"] == 2


def test_parts_are_made_while_the_film_is_edited(root):
    late = next(x for x in FILM.splitlines() if x.startswith("CLIP add c "))
    ok(FILM.replace(late + "\n", ""))
    ok('PARTS start "film.mp4" 2s CRF 20')
    assert parts.show(now(root), root)["on"]
    since = {}
    assert not parts.AHEAD.step(root, since)  # Nobody said that anything is finished
    ok("PARTS ready 4")
    states = [r["state"] for r in ok("PARTS show")["results"][0]["parts"]]
    assert states[:2] == ["waiting", "waiting"] and "open" in states or states[0] == "done"
    end = time.monotonic() + 60
    while time.monotonic() < end and ok("PARTS show")["results"][0]["done"] < 2:
        time.sleep(0.2)
    assert ok("PARTS show")["results"][0]["done"] >= 2
    ok(late)  # Meanwhile the film goes on
    job = ok("PARTS finish")["results"][0]["job"]
    done = JOBS.wait(job["id"], 90)
    assert done["status"] == "done" and done["parts"]["reused"] >= 2, done
    assert len(decoded(root / "out/film.mp4")[0]) == 330
    assert ok("PARTS show")["results"][0] == {"on": False}


def test_a_part_that_is_changed_meanwhile_is_dropped(root):
    ok(FILM)
    parts.arrange(root, file="film.mp4", seconds=2.0, words=[], ready="all", finishing=False)
    p = now(root)
    part, how = parts.AHEAD.next(p, root, parts.order(root), {})
    assert part["first"] == 0
    ok("SET s1 EXPOSURE 0.5")
    again, _ = parts.AHEAD.next(now(root), root, parts.order(root), {})
    assert again["path"] != part["path"]


def test_what_it_refuses(root):
    ok(FILM)
    bad('EXPORT "film.gif" PARTS 5s', ".mp4, .mov or .webm")
    bad('EXPORT "film.mp4" PARTS 0.2s', "1 to 120")
    bad('EXPORT "film.mp4" PARTS', "needs a value")
    bad("PREVIEW clip 0 2 PARTS 5s", "belongs to export")
    bad("PARTS finish", "PARTS start")
    bad("PARTS ready 99", "nobody has started")
    ok("PARTS start")
    assert parts.order(root)["file"] == "Harbour.mp4" and parts.order(root)["seconds"] == 5
    bad("PARTS ready 99", "11.00 s so far")
    bad("PARTS go", "PARTS start")
    ok("PARTS stop")
    assert json.loads(json.dumps(ok("PARTS show")["results"][0])) == {"on": False}
    assert run("EXPORT film.mp4 PARTS 5s", dry_run=True)["status"] == "ok" and not list(Path(root / "out").glob("*"))


@pytest.mark.parametrize("name, words", [("film.mov", ""), ("film.webm", ""), ("film.mp4", " H265"), ("film.mp4", " 60fps 640x360")])
def test_other_formats(root, name, words):
    ok("\n".join(FILM.splitlines()[:7]) + "\nCLIP trim s2 3.4 4.6")
    ok(f'EXPORT "{name}"{words} PARTS 2s')
    t, rows, sound = decoded(root / "out" / name)
    rate = 60 if "60fps" in words else FPS
    assert len(rows) == round(duration(now(root)) * rate) and np.allclose(np.diff(t), 1 / rate, atol=2e-3) and sound is not None
