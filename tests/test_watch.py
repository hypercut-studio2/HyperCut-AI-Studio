"""WATCH: films in which every move, cut, flash and sound is known to the picture."""

import json, subprocess, sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from dsl.runner import run
from perception import board, watch
from tests import footage

FPS, W, H = 30, 480, 270
BASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    for d in ("assets", "cache", "out"):
        (tmp_path / d).mkdir()
    return tmp_path


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def seen(wall, x=0.0, y=0.0, zoom=1.0, turn=0.0):
    """A look at a wall: moved by shares of the picture, enlarged and turned."""
    m = cv.getRotationMatrix2D((450, 280), turn, zoom)
    m[:, 2] += [W / 2 - 450 + x * W, H / 2 - 280 + y * H]
    return cv.warpAffine(wall, m, (W, H), flags=cv.INTER_AREA)


def film(moves, seed):
    wall = footage.texture(seed)
    return [seen(wall, **m) for m in moves]


def still(n, **m):
    return [dict(x=0.0016 * i, **m) for i in range(n)]


def glide(n, **to):
    return [{k: (1 if k == "zoom" else 0) + (v - (k == "zoom")) * i / (n - 1) for k, v in to.items()} for i in range(n)]


def kinds(r, kind, a=0.0, b=1e9):
    return [e for e in r["events"] if e["kind"] == kind and a <= e["start"] <= b]


@pytest.fixture(scope="module")
def known(tmp_path_factory):
    """Six seconds. 0 calm, 1.0 cut and fast zoom at 1.5, 2.0 cut and flash at 2.5, 3.0 cut and whip at 3.5,
    4.0 cut and shake from 4.3 to 4.7, 5.0 cut and standing still from 5.3 to 5.7."""
    place = tmp_path_factory.mktemp("watch")
    a = film(still(30), 1)
    b = film([*still(15), *glide(6, zoom=1.4), *[dict(zoom=1.4 + 0.0016 * i) for i in range(9)]], 2)
    c = film(still(30), 3)
    c[15] = np.full_like(c[15], 250)
    c[16] = cv.addWeighted(c[16], 0.5, np.full_like(c[16], 250), 0.5, 0)
    d = film([*still(15), *glide(5, x=0.42), *[dict(x=0.42 + 0.0016 * i) for i in range(10)]], 4)
    rng = np.random.default_rng(3)
    jolt = [dict(x=0.02 * (-1) ** i + 0.004 * rng.normal(), y=0.02 * (-1) ** (i // 2)) for i in range(12)]
    e = film([*still(9), *jolt, *still(9)], 5)
    moving = [dict(x=0.004 * i) for i in range(30)]
    f = film([*moving[:9], *[moving[9]] * 12, *moving[9:18]], 6)
    path = place / "known.mp4"
    footage.save(path, [*a, *b, *c, *d, *e, *f], footage.clicks([1.0, 2.02, 3.3, 4.0, 5.0], 6.0))
    return path, watch.watch(path, speech=False)


def test_every_cut_and_nothing_else(known):
    _, r = known
    assert np.allclose([s["start"] for s in r["shots"]], [0, 1, 2, 3, 4, 5], atol=1e-3), r["shots"]
    assert r["facts"]["pictures"] == 180 and r["facts"]["cuts_per_minute"] == 50


def test_moves_have_the_right_name_time_and_size(known):
    _, r = known
    (zoom,) = [e for e in kinds(r, "zoom") if e["quick"]]
    assert 1.45 < zoom["start"] < 1.58 and zoom["way"] == "in" and 30 < float(zoom["words"].split("by ")[1][:-1]) < 50, zoom
    (whip,) = [e for e in kinds(r, "slide") if e["quick"]]
    assert 3.45 < whip["start"] < 3.58 and whip["way"] == "right", whip
    (flash,) = kinds(r, "flash")
    assert flash["peak"] == 2.5
    (shake,) = kinds(r, "shake")
    assert 4.2 < shake["start"] < 4.45 and 4.55 < shake["end"] < 4.85, shake
    (freeze,) = kinds(r, "freeze")
    assert 5.28 < freeze["start"] < 5.4 and 5.6 < freeze["end"] < 5.75, freeze
    assert not kinds(r, "black") and not kinds(r, "corner") and not kinds(r, "turn") and not kinds(r, "blend"), r["events"]


def test_cuts_are_measured_against_the_sound(known):
    _, r = known
    on = r["facts"]["cuts_on_hits"]
    assert (on["on"], on["of"]) == (4, 5), on  # The hit at 3.3 s answers no cut
    assert on["luck"] < 0.2
    assert abs(on["off"][1] + 20) <= 3  # The cut at 2.00 s comes 20 ms before its sound


def test_a_calm_film_is_called_calm(root):
    footage.save(root / "assets/calm.mp4", film(still(90), 8))
    r = watch.watch(root / "assets/calm.mp4")
    assert len(r["shots"]) == 1 and not [e for e in r["events"] if e["weight"] >= 0.5], r["events"]
    assert not r["faults"], r["faults"]
    assert "The film has no sound" in r["questions"]


def test_faults_are_found_where_they_are(root):
    a, b = film(still(40), 11), film(still(50), 12)
    a[20] = np.zeros_like(a[20])
    for i in range(20, 24):  # The picture turns too far and shows an empty corner
        b[i][: H // 3, : W // 3] = np.where(np.add.outer(np.arange(H // 3) / (H // 3), np.arange(W // 3) / (W // 3))[..., None] < 0.8, 0, b[i][: H // 3, : W // 3])
    footage.save(root / "assets/bad.mp4", a + b)
    r = watch.watch(root / "assets/bad.mp4")
    said = {round(f["at"], 1): f["message"] for f in r["faults"]}
    assert "black" in said[0.7] and "corner" in said[2.0], r["faults"]
    assert len(r["shots"]) == 2, r["shots"]


def test_a_scope_is_no_empty_corner(root):
    """The black tube of a scope and a soft dark edge are pictures. A picture that was moved or turned too far is not."""
    far = np.hypot(*np.mgrid[-H / 2 : H / 2, -W / 2 : W / 2])
    tube = np.clip((150 - far) / 6, 0, 1)[..., None]
    soft = np.clip((300 - far) / 90, 0, 1)[..., None]
    for name, change, empty in (
        ("tube", lambda im, k: im * (1 - k + k * tube), False), ("soft", lambda im, k: im * (1 - k + k * soft), False),
        ("side", lambda im, k: cv.warpAffine(im, np.float32([[1, 0, 40 * k], [0, 1, 24 * k]]), (W, H)), True),
        ("turned", lambda im, k: cv.warpAffine(im, cv.getRotationMatrix2D((W / 2, H / 2), 9 * k, 1), (W, H)), True),
        ("small", lambda im, k: cv.warpAffine(im, cv.getRotationMatrix2D((W / 2, H / 2), 0, 1 - 0.2 * k), (W, H)), True),
    ):  # fmt: skip
        a = film(still(60), 31)
        for i in range(30, 45):
            a[i] = np.clip(change(a[i].astype(np.float32), np.sin(np.pi * (i - 29) / 16)), 0, 255).astype(np.uint8)
        footage.save(root / f"assets/{name}.mp4", a)
        found = kinds(watch.watch(root / f"assets/{name}.mp4", speech=False), "corner")
        assert bool(found) == empty, (name, found)
        assert not found or 1 <= found[0]["start"] < 1.2, found


def test_a_dissolve_is_no_cut_and_a_pan_no_dissolve(root):
    mixed = footage.dissolve(film(still(45), 21), film(still(45), 22), 20)
    pan = film([dict(x=-0.25 + 0.008 * i) for i in range(60)], 23)
    footage.save(root / "assets/mix.mp4", mixed + pan)
    r = watch.watch(root / "assets/mix.mp4")
    (blend,) = kinds(r, "blend")
    assert 0.7 < blend["start"] < 1.0 and 1.3 < blend["end"] < 1.7, blend
    (move,) = kinds(r, "slide")
    assert not move["quick"] and move["way"] == "right"
    assert np.allclose([s["start"] for s in r["shots"]], [0, 1.167, 2.333], atol=0.04), r["shots"]  # A dissolve joins two shots


def test_moving_shots_dissolve_and_a_quick_turn_does_not(root):
    first, second = (film([dict(x=way * i, zoom=1 + 0.002 * i) for i in range(40)], seed) for way, seed in ((0.006, 24), (-0.006, 25)))
    turn = film([dict(x=-0.35 + 0.7 * (0.5 - 0.5 * np.cos(np.pi * min(1, max(0, i - 15) / 14)))) for i in range(45)], 26)
    footage.save(root / "assets/moving.mp4", [*footage.dissolve(first, second, 10), *turn])
    r = watch.watch(root / "assets/moving.mp4", speech=False)
    (blend,) = kinds(r, "blend")
    assert 0.85 < blend["start"] < 1.15 and 1.2 < blend["end"] < 1.5, blend


def test_a_stretch_keeps_the_time_of_the_film(known):
    path, _ = known
    r = watch.watch(path, 2.2, 2.9, speech=False)
    assert r["facts"]["start"] == 2.2 and kinds(r, "flash")[0]["peak"] == 2.5
    page = dict((s, w) for s, _, w in board.draw(r, "x"))
    assert page["shots1"].startswith("every picture") and "moments" not in page
    late = watch.watch(path, 12.2, 12.9, speech=False, zero=10.0)  # The same file as a part of a longer film
    assert kinds(late, "flash")[0]["peak"] == 12.5


def test_long_films_are_thinned_and_say_so(known, monkeypatch):
    path, _ = known
    monkeypatch.setattr(watch, "MOST", 90)
    r = watch.watch(path, speech=False)
    assert r["facts"]["every"] == 2 and 85 <= r["facts"]["pictures"] <= 95
    assert np.allclose([s["start"] for s in r["shots"]], range(6), atol=0.05)
    assert "one of every 2" in watch.report(r, "x")
    assert watch.watch(path, speech=False, full=True)["facts"]["every"] == 1


def test_pages_can_be_read_by_ai_models(known):
    _, r = known
    pages = board.draw(r, "known.mp4", pages=2)
    assert [s for s, _, _ in pages] == ["score", "shots1", "shots2", "moments"]
    for _, page, _ in pages:
        assert page.width == board.WIDE and page.height <= board.WIDE
    picked, missing = board.chosen(r, 24)
    t = r["seen"]["m"]["t"][picked]
    assert missing == 0 and len(picked) == 24
    assert all(((t >= k) & (t < k + 1)).sum() >= 2 for k in range(6))  # Every shot is there with two pictures


def test_command_stages_files_and_remembers(root, known):
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    ok("IMPORT known.mp4 AS raw")
    before = ok("INSPECT conflicts")["revision"]
    r = ok("WATCH raw --pages 1 --no-speech")
    x = r["results"][0]
    assert r["revision"] == before and r["preview_url"] == "/out/watch-raw-score.jpg"
    assert all((root / p["url"][1:]).stat().st_size > 5000 for p in x["pictures"])
    assert (root / x["text"][1:]).read_text(encoding="utf8") == x["report"]
    assert "remembered" not in x and ok("WATCH raw --pages 1 --no-speech")["results"][0]["remembered"]
    assert "remembered" not in ok("WATCH raw --pages 2 --no-speech")["results"][0]
    assert ok("WATCH known.mp4 2.2 2.9 --no-speech")["results"][0]["facts"]["start"] == 2.2
    json.dumps(x)


def test_the_timeline_is_watched_with_its_clips(root, known):
    (root / "assets/known.mp4").write_bytes(known[0].read_bytes())
    ok("PROJECT new t 480x270 30fps\nIMPORT known.mp4 AS raw\nCLIP add raw ON V1 AT 0 IN 2 OUT 3 AS one\nCLIP add raw ON V1 AT 1 IN 0 OUT 1 AS two")
    x = ok("WATCH --no-speech")["results"][0]
    assert x["watched"] == "timeline" and x["facts"]["shots"] == 2
    assert "clips one" in x["report"] and "clips two" in x["report"]
    part = ok("WATCH timeline 0.8 1.2 --no-speech")["results"][0]
    assert part["facts"]["start"] == 0.8 and part["facts"]["shots"] == 2
    ok("SET two CONTRAST 20")
    assert "remembered" not in ok("WATCH --no-speech")["results"][0]


def test_two_films_beside_each_other(root, known):
    (root / "out/mine.mp4").write_bytes(known[0].read_bytes())
    footage.save(root / "out/calm.mp4", film(still(90), 8))
    x = ok("WATCH mine.mp4 VS calm.mp4 --pages 2 --no-speech")["results"][0]
    assert any(t.startswith("Hold shots longer") for t in x["to_come_closer"]), x["to_come_closer"]
    assert x["pictures"][0]["url"].endswith("watch-mine-beside-calm-score.jpg")


@pytest.mark.parametrize("text,code", [("WATCH nothing.mp4", "not_found"), ("WATCH ../secret.mp4", "not_found"), ("WATCH", "empty_timeline"), ("WATCH timeline 1 2 3", "syntax"), ("WATCH timeline --pages 99", "syntax"), ("WATCH x VS", "syntax")])
def test_mistakes_are_explained(root, text, code):
    r = run(text)
    assert r["status"] == "error" and r["code"] == code, r


def test_the_tool_for_ai_apps_returns_pictures(root, known):
    from interfaces import mcp_server as m

    (root / "out/known.mp4").write_bytes(known[0].read_bytes())
    out = m.watch_film("known.mp4", pages=1)
    assert out[0].startswith("# What happens in known.mp4")
    assert sum(hasattr(x, "data") for x in out) == 3
    assert json.loads(m.watch_film("no.mp4")[0])["status"] == "error"


def test_any_file_from_the_command_line(tmp_path, known):
    done = subprocess.run([sys.executable, BASE / "launcher.py", "watch", known[0], "2.2", "2.9", "--to", tmp_path / "look"], capture_output=True, text=True, encoding="utf8", timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
    assert {p.name for p in (tmp_path / "look").iterdir()} == {"REPORT.md", "score.jpg", "shots1.jpg", "shots2.jpg"}
    assert "What happens in known.mp4" in done.stdout
