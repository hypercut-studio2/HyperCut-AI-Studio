"""Effects on hits, trails in time, subjects, cut-outs, and measured colour."""

from pathlib import Path
import cv2, numpy as np, pytest
from dsl.runner import run
from engine import fx, store
from engine.export import pictures
from engine.model import folder
from engine.render import Renderer
from footage import save, shot, texture
from music import distance, song, store as keep


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    r = folder()
    save(r / "assets/a.mp4", list(shot(90, 1, (2, 0), [(20, 90, 4, 0, 26)])))
    return r


HEAD = "PROJECT new x 320x180 30fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS c"
MODEL = Path("build/models/u2netp.onnx").is_file()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def now(root):
    return store.load(root / "project.hcut")["current"]


def draw(root, *times, p=None):
    r = Renderer(p or now(root), root)
    try:
        return [r.frame(t).copy() for t in times]
    finally:
        r.close()


def far(a, b):
    return float(np.abs(a[:, :, :3].astype(int) - b[:, :, :3]).mean())


# ---------------------------------------------------------------- hits


def test_every_picture_of_every_effect_can_be_drawn():
    """One picture in a hundred of the sparks could not, and an export would have ended there."""
    a = np.full((54, 96, 4), 90, np.uint8)
    a[:, 40:, :3], a[:, :, 3] = 180, 255
    for name in (e.name for e in fx.ALL.values() if e.group in ("beat", "trail")):
        for more in (dict(), dict(hits=[0.31, 1.34, 1.5]), dict(speed=10), dict(bpm=71, beat=0.2)):
            for i in range(0, 100, 1 if name == "burst" else 7):
                out = fx.apply(a, dict(fx=[dict(name=name, amount=1, **more)], offset=0, dur=2), i / 50)
                assert out.shape == a.shape, name


@pytest.mark.parametrize("name", [e.name for e in fx.ALL.values() if e.group == "beat"])
def test_strongest_on_the_picture_closest_to_the_hit(root, name):
    """Between two hits everything calms down, except for effects that change something for good."""
    ok(HEAD)
    plain = draw(root, *(i / 30 for i in range(30, 75)))
    ok(f"FX add c {name} AMOUNT 1 HITS 1.21,1.93")
    got = [far(a, b) for a, b in zip(plain, draw(root, *(i / 30 for i in range(30, 75))))]
    first, second = round(1.21 * 30) - 30, round(1.93 * 30) - 30
    steady = name in ("lean", "flip-sides", "zoom-steps", "multiply")
    if not steady:
        assert max(got[: first - 1] or [0]) < 0.3  # Nothing before the first hit
        assert max(got[first : first + 4]) > 4 * max(0.2, got[second - 2])
    assert max(got[first : first + 4]) > 1.5 or name in ("zoom-steps", "multiply")
    before, after = got[second - 1], max(got[second : second + 4])
    assert abs(after - before) > 0.4


def flashes(row):
    """The most flashes in one second: the same place gets a tenth of full light brighter and darker again,
    in at least a quarter of the picture. That is how the usual safety rule counts."""
    a = np.full((90, 160, 4), 70, np.uint8)
    a[:, 80:, :3], a[:, :, 3] = 185, 255
    light = np.stack([cv2.resize(fx.apply(a, dict(fx=[row], offset=0, dur=6), i / 60)[:, :, 0], (16, 9), interpolation=cv2.INTER_AREA).astype(int).ravel() for i in range(150)])
    steps, second = np.diff(light, axis=0, prepend=light[:1]), []
    for way in (1, -1):
        on = way * steps > 25
        begins = on & ~np.roll(on, 1, axis=0)  # Several pictures in a row are one change
        total = np.cumsum(np.vstack([np.zeros(144, int), begins]), axis=0)
        second.append(total[60:] - total[:-60])
    pairs = np.minimum(*second)
    return int(np.sort(pairs, axis=1)[:, -36].max())


def test_never_more_than_three_flashes_a_second():
    """Quicker flashing can cause seizures. SPEED makes the clock of an effect run faster, and this must not."""
    seen = 0
    for name in ("flash", "negative-hit", "light-hit", "strobe", "burst"):
        for more in (dict(), dict(bpm=400), dict(hits=[i * 0.11 for i in range(30)])):
            for speed in (1, 2.5, 10):
                n = flashes(dict(name=name, amount=1, speed=speed, **more))
                assert n <= 3, (name, more, speed)
                seen += n > 0
    assert seen > 10  # They do flash, and the measurement sees it
    assert flashes(dict(name="flash", amount=0.001)) == 0


def test_the_exact_beat_of_the_film(root):
    x, _, beats = song(131.7, start=0.2, seconds=8, seed=7)
    keep(root / "assets/s.wav", x)
    ok(HEAD + "\nIMPORT s.wav AS s\nCLIP add s ON A1 AT 0 AS m\nTRIM".replace("\nTRIM", ""))
    r = ok("FX add c punch HITS beat")
    c = now(root)["clips"]["c"]
    assert distance(beats, c["fx"][0]["hits"]).max() < 1 and c["fx"][0]["on"] == "beat"
    assert any("follows" in w["message"] for w in r["warnings"])
    ok("FX add c shake-hit\nFX add c zoom-pulse HITS bar\nFX add c rgb-hit HITS hit\nFX add c light-hit HITS half")  # After that the beat is the usual thing
    rows = {f["name"]: f for f in now(root)["clips"]["c"]["fx"]}
    assert rows["shake-hit"]["hits"] == rows["punch"]["hits"] and len(rows["light-hit"]["hits"]) > 1.8 * len(rows["punch"]["hits"]) and len(rows["zoom-pulse"]["hits"]) < len(rows["punch"]["hits"])
    ok("FX add all flash HITS beat")
    everywhere = np.array(now(root)["clips"]["fx-all"]["fx"][0]["hits"])
    assert distance(beats, everywhere[everywhere < beats[-1] + 0.1]).max() < 1 and len(everywhere) >= len(beats)


@pytest.mark.parametrize("line,word", [("FX add c rain HITS 1,2", "does not follow hits"), ("FX add c flash HITS now", "now"), ("FX add c flash HITS beat", "no sound")])
def test_mistakes(root, line, word):
    ok(HEAD)
    r = run(line)
    assert r["status"] == "error" and word in r["error"], r


# ---------------------------------------------------------------- trails


@pytest.mark.parametrize("name", [e.name for e in fx.ALL.values() if e.group == "trail"])
def test_trails_are_the_same_in_every_order_and_in_the_export(root, name):
    ok(HEAD)
    plain = draw(root, 1.5)[0]
    ok(f"FX add c {name} AMOUNT 0.9")
    times = [0.4, 0.9, 1.5, 1.5333333, 2.3]
    one, two = draw(root, *times), draw(root, *reversed(times))[::-1]
    assert all(np.array_equal(x, y) for x, y in zip(one, two)) and far(one[2], plain) > (0.1 if name == "light-trail" else 0.6)  # Only what shines leaves light
    p = now(root)
    out = [a.copy() for a in pictures(p, root, 1.0, 30, 24, 3)]  # Three workers, each with every third picture
    want = draw(root, *(1 + i / 30 for i in range(24)))
    assert all(np.array_equal(x, y) for x, y in zip(out, want))
    assert far(draw(root, 0)[0], draw(root, 0, p={**p, "clips": {"c": {k: v for k, v in p["clips"]["c"].items() if k != "fx"}}})[0]) < 0.6  # Nothing came before the first picture


def test_trails_over_everything_and_after_a_look(root):
    ok(HEAD + '\nTEXT add "HI" ON T1 AT 0 DUR 3 AS t SIZE 60\nFX add all noir AMOUNT 1\nFX add all echo AMOUNT 1')
    a, b = draw(root, 1.0, 1.5)
    assert np.abs(a[:, :, 0].astype(int) - a[:, :, 2]).max() <= 3  # The earlier pictures went through the look as well
    assert far(a, b) > 0.5
    p = now(root)
    out = [x.copy() for x in pictures(p, root, 1.0, 30, 12, 2)]
    assert all(np.array_equal(x, y) for x, y in zip(out, draw(root, *(1 + i / 30 for i in range(12)))))


def test_memory_of_a_trail_has_a_limit():
    from engine.render import Trail

    t = Trail(room=1000)
    for i in range(50):
        t.put(i, np.zeros(100, np.uint8))
    assert len(t.rows) == 10 and t.get(49) is not None and t.get(0) is None and t.used == 1000


# ---------------------------------------------------------------- subjects


def person(root, name="me.jpg", clear=True):
    """A drawn person in front of a soft background, or only the background."""
    a = cv2.GaussianBlur(cv2.resize(texture(3), (960, 540)), (0, 0), 6)
    if clear:
        shirt, skin = (60, 60, 200), (120, 160, 215)
        cv2.ellipse(a, (470, 400), (84, 165), 0, 0, 360, shirt, -1, cv2.LINE_AA)
        cv2.line(a, (402, 312), (315, 456), shirt, 42, cv2.LINE_AA)
        cv2.line(a, (538, 312), (636, 254), shirt, 42, cv2.LINE_AA)
        cv2.rectangle(a, (448, 206), (492, 265), skin, -1)
        cv2.ellipse(a, (470, 157), (50, 65), 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(a, (470, 133), (55, 48), 0, 180, 360, (30, 34, 50), -1, cv2.LINE_AA)
    cv2.imwrite(str(root / "assets" / name), a)


@pytest.mark.skipif(not MODEL, reason="Run packaging/models.py")
def test_the_subject_steps_out_of_a_photo(root, monkeypatch):
    person(root)
    ok('PROJECT new x 640x360 30fps\nIMPORT me.jpg AS me\nCLIP add me ON V1 AT 0 DUR 3 AS one COVER on\nTEXT add "TOP" ON T1 AT 0 DUR 3 AS t SIZE 40')
    plain = draw(root, 1.0)[0]
    r = ok("POPOUT one STYLE sticker ZOOM 1.2")
    p = now(root)
    front, back = p["clips"]["one-pop"], p["clips"]["one"]
    assert r["affected_ids"] == ["one", "one-pop"] and not r["warnings"] and front["cutout"] and front["link"] == back["link"] and front["mute"]
    order = list(p["tracks"])
    assert order.index(back["track"]) < order.index(front["track"]) < order.index("T1")
    a = draw(root, 1.0)[0]
    chest, corner = (slice(245, 285), slice(290, 335)), (slice(20, 80), slice(20, 100))
    assert far(a[chest], plain[chest]) < 40 and a[chest][:, :, 0].mean() > 150  # The shirt is still there, in front
    assert cv2.Laplacian(a[corner][:, :, 1], cv2.CV_64F).std() < cv2.Laplacian(plain[corner][:, :, 1], cv2.CV_64F).std() + 0.5
    assert (a[:, :, :3].min(axis=2) > 235).sum() > 600  # The white edge
    from perception import subject

    subject.found.cache_clear()
    draw(root, *(i / 30 for i in range(12)))
    assert subject.found.cache_info().misses == 1  # A photo is asked about once, not for every picture
    ok("CLIP trim one 0.5 2.5")
    q = now(root)["clips"]
    assert q["one-pop"]["at"] == q["one"]["at"] == 0.5
    for line, word in (("POPOUT one-pop", "already"), ("POPOUT t", "no photo"), ("POPOUT one STYLE neon", "neon"), ("POPOUT one ZOOM 9", "ZOOM"), ("POPOUT nobody", "nobody")):
        e = run(line)
        assert e["status"] == "error" and word in e["error"], e


@pytest.mark.skipif(not MODEL, reason="Run packaging/models.py")
def test_a_photo_without_a_subject_gets_a_warning(root):
    person(root, "wall.jpg", clear=False)
    ok("PROJECT new x 640x360 30fps\nIMPORT wall.jpg AS w\nCLIP add w ON V1 AT 0 DUR 3 AS one")
    r = run("POPOUT one")
    assert r["status"] == "ok" and any(w["code"] == "unclear_subject" for w in r["warnings"]), r


def test_the_edge_of_a_cut_out():
    """Outline and shadow lie behind the subject and nowhere else."""
    from engine.render import edged

    a = np.zeros((120, 160, 4), np.float32)
    a[40:80, 60:100] = (0.8, 0.1, 0.1, 1)
    out = edged(a, dict(strokes=[["#00ff00", 6]], shadow="0,14,6,#000000ff"))
    assert np.allclose(out[60, 80], (0.8, 0.1, 0.1, 1), atol=0.02) and np.allclose(out[36, 80], (0, 1, 0, 1), atol=0.05)
    assert out[100, 80, 3] > 0.05 and out[100, 80, 1] < 0.05 and out[10, 10, 3] == 0
    assert edged(a, {}) is a


def test_how_clear_a_subject_is():
    from perception.subject import clear

    m = np.zeros((360, 640), np.uint8)
    cv2.ellipse(m, (320, 190), (70, 150), 0, 0, 360, 255, -1, cv2.LINE_AA)
    good = clear(m)
    foggy = clear(cv2.GaussianBlur(m, (0, 0), 60))
    assert good["sure"] > 0.9 and good["whole"] == 1 and 0.1 < good["share"] < 0.2 and foggy["sure"] < good["sure"] - 0.3 and clear(m * 0)["box"] is None


# ---------------------------------------------------------------- colour


def street(r):
    """A made-up street with sky, houses, a grey road, windows and dark corners."""
    h, w = 360, 640
    a = np.zeros((h, w, 3), np.float32)
    y = np.linspace(0, 1, h)[:, None, None]
    a[:] = np.float32([0.62, 0.70, 0.84]) + (1 - y) * 0.12
    a[int(0.62 * h) :] = (0.36, 0.37, 0.37)
    for i in range(9):
        x, t = int(r.integers(0, w - 90)), int(r.integers(60, 150))
        cv2.rectangle(a, (x, 200 - t), (x + int(r.integers(40, 88)), 215), tuple(map(float, r.random(3) * 0.4 + 0.25)), -1)
    for i in range(26):
        x, q = int(r.integers(0, w - 40)), int(r.integers(80, 330))
        cv2.rectangle(a, (x, q), (x + int(r.integers(9, 34)), q + int(r.integers(8, 26))), (0.04, 0.04, 0.045) if i % 2 else (0.95, 0.95, 0.94), -1)
    a *= np.linspace(0.9, 1.08, w, dtype=np.float32)[None, :, None]  # No real light is the same everywhere
    return np.clip(cv2.GaussianBlur(a, (0, 0), 0.8) + r.normal(0, 0.01, a.shape), 0, 1)


@pytest.fixture
def streets(root):
    r = np.random.default_rng(4)
    good = street(r)
    lamps = good * 0.07
    for i in range(24):
        cv2.circle(lamps, (int(r.integers(0, 640)), int(r.integers(60, 240))), int(r.integers(3, 8)), (1.0, 0.85, 0.55), -1)
    rows = dict(good=good, dark=good * 0.3, flat=0.4 + 0.25 * good, blue=np.clip(good * [0.82, 0.97, 1.2], 0, 1), green=np.clip(good * [0.92, 1.1, 0.92], 0, 1), night=np.clip(lamps, 0, 1))
    for k, a in rows.items():
        cv2.imwrite(str(root / f"assets/{k}.png"), np.uint8(np.clip(a, 0, 1)[:, :, ::-1] * 255))
    ok("PROJECT new x 640x360 30fps\n" + "\n".join(f"IMPORT {k}.png AS a_{k}\nCLIP add a_{k} ON V1 AT {i} DUR 1 AS {k}" for i, k in enumerate(rows)))
    return list(rows)


def look(root, names):
    return dict(zip(names, draw(root, *(i + 0.5 for i in range(len(names))))))


def cast(a):
    road = a[250:, :, :3].reshape(-1, 3).astype(float)
    grey = road[(road.max(axis=1) - road.min(axis=1)) < 60]
    return grey[:, 0].mean() - grey[:, 2].mean(), grey[:, 1].mean() - grey[:, [0, 2]].mean()


def test_only_what_is_wrong_is_corrected(root, streets):
    before = look(root, streets)
    found = {k: ok(f"COLOR auto {k}")["results"][0]["clips"][0] for k in streets}
    after = look(root, streets)
    assert "too dark" in found["dark"]["found"] and "a blue cast" in found["blue"]["found"] and "a green cast" in found["green"]["found"] and any("flat" in x for x in found["flat"]["found"])
    assert found["good"]["found"] == [] and found["good"]["set"] == {} and np.array_equal(before["good"], after["good"])
    assert found["night"]["set"] == {} and np.array_equal(before["night"], after["night"])  # A night stays a night
    assert after["dark"].mean() > 1.6 * before["dark"][:, :, :3].mean()
    assert after["flat"][:, :, :3].std() > 1.2 * before["flat"][:, :, :3].std()
    assert abs(cast(after["blue"])[0]) < 0.55 * abs(cast(before["blue"])[0]) and abs(cast(after["green"])[1]) < 0.65 * abs(cast(before["green"])[1])
    ok("COLOR auto blue AMOUNT 0")
    assert "temperature" not in now(root)["clips"]["blue"]


def landscape(kind, r):
    """Seas, sunsets and forests in the colours that they have, and a room with grey walls."""
    h, w = 180, 320
    y, a = np.linspace(0, 1, h)[:, None, None], np.zeros((h, w, 3), np.float32)
    if kind == "beach":
        a[:] = np.float32([0.45, 0.66, 0.92]) + y * 0.35
        a[80:120], a[120:] = (0.10, 0.42, 0.58), (0.86, 0.76, 0.58)
    elif kind == "sunset":
        a[:] = np.float32([0.98, 0.55, 0.25]) * (1 - 0.6 * y) + np.float32([0.15, 0.1, 0.25]) * y
        cv2.circle(a, (160, 80), 14, (1, 0.95, 0.75), -1)
        a[120:] = (0.09, 0.08, 0.1)
    elif kind == "forest":
        t = cv2.GaussianBlur(np.float32(r.random((h, w))), (0, 0), 3)[..., None]
        a[:] = 0.08 + (t - t.min()) / np.ptp(t) * np.float32([0.35, 0.6, 0.18])
        a[:26] += np.float32([0.3, 0.35, 0.4])
        a[:, 60:70] = (0.28, 0.2, 0.13)
    else:
        a[:] = (0.74, 0.73, 0.71)
        a[130:], a[40:90, 40:110] = (0.42, 0.31, 0.22), (0.95, 0.96, 0.97)
        for box, c in (((150, 90, 260, 150), (0.22, 0.25, 0.33)), ((180, 88, 222, 140), (0.7, 0.3, 0.35)), ((280, 60, 310, 130), (0.2, 0.42, 0.2))):
            cv2.rectangle(a, box[:2], box[2:], c, -1)
        cv2.circle(a, (200, 70), 18, (0.82, 0.6, 0.48), -1)
        a *= cv2.GaussianBlur(np.float32(r.random((h, w))), (0, 0), 30)[..., None] * 0.8 + 0.6
    a *= np.linspace(0.92, 1.06, w, dtype=np.float32)[None, :, None]  # No real light is the same everywhere
    a = np.clip(a + r.normal(0, 0.01, a.shape), 0, 1).astype(np.float32)
    return cv2.resize(a, (128, 72), interpolation=cv2.INTER_AREA)  # As small as the program looks at it


@pytest.mark.parametrize("kind", ["beach", "sunset", "forest", "room"])
def test_the_colours_of_a_place_are_no_fault(kind):
    """A blue sea is no blue cast. Real photos were used to find this: 6 of 26 good ones would have been changed."""
    from perception import colour

    for seed in range(5):
        a = landscape(kind, np.random.default_rng(seed))
        casts = lambda x: {"warm", "cool", "green", "pink"} & set(colour.improved([(x, np.ones(x.shape[:2], bool))])[0])  # noqa: B023, E731
        assert not casts(a), seed
        if kind == "room":  # Here the walls tell what the light is like
            assert casts(np.clip(a * np.float32([0.82, 0.97, 1.2]), 0, 1)) == {"cool"} and "warm" in casts(np.clip(a * np.float32([1.12, 1, 0.72]), 0, 1))


def test_a_drawing_is_left_alone(root):
    card = np.full((360, 640, 3), (180, 90, 20), np.uint8)
    cv2.putText(card, "LOGO", (180, 210), 0, 3, (235, 235, 235), 8, cv2.LINE_AA)
    cv2.imwrite(str(root / "assets/card.png"), card)
    ok("PROJECT new x 640x360 30fps\nIMPORT card.png AS card\nCLIP add card ON V1 AT 0 DUR 2 AS c")
    assert ok("COLOR auto c")["results"][0]["clips"][0]["set"] == {}


def test_a_white_screen_stays_white(root, streets):
    """Found with real films: recordings of an app turned grey, because they were bright and other shots were not."""
    page = np.full((360, 640, 3), (247, 246, 250), np.uint8)
    cv2.rectangle(page, (250, 30), (390, 340), (40, 30, 25), 6)
    for i in range(6):
        cv2.putText(page, "Unit 1 is free", (262, 80 + 40 * i), 0, 0.5, (60, 50, 40), 1, cv2.LINE_AA)
    save(root / "assets/app.mp4", [np.roll(page, i // 9, axis=0) for i in range(45)])
    ok("IMPORT app.mp4 AS app\nCLIP add app ON V1 AT 6 AS screen")
    r = ok("COLOR auto all")["results"][0]
    assert next(x for x in r["clips"] if x["clip"] == "screen")["set"] == {}
    assert draw(root, 6.5)[0][20:60, 20:120, :3].mean() > 244


def test_a_person_before_a_wall_is_no_screen():
    from perception import colour

    r = np.random.default_rng(2)
    y, x = np.mgrid[0:72, 0:128].astype(np.float32)
    wall = np.float32([0.82, 0.78, 0.72]) * 62 + 26 * (x / 128 - 0.5 + 0.4 * y / 72)[..., None]
    cv2.ellipse(wall, (64, 34), (11, 15), 0, 0, 360, (84, 60, 48), -1, cv2.LINE_AA)
    cv2.ellipse(wall, (64, 74), (26, 26), 0, 0, 360, (18, 26, 40), -1, cv2.LINE_AA)
    rows = [(np.uint8(np.clip(wall + r.normal(0, 0.6, wall.shape), 0, 255)).astype(np.float32) / 255, np.ones((72, 128), bool)) for _ in range(4)]
    wrong, values = colour.improved(rows)
    assert not colour.drawn(rows) and "dark" in wrong and values["exposure"] > 0.4


def test_white_stays_white_when_a_picture_is_too_bright():
    """A hazy white picture gets depth, and its white does not turn grey."""
    from engine.visual import points
    from perception import colour

    r = np.random.default_rng(3)
    a = cv2.resize(cv2.GaussianBlur(np.float32(r.random((180, 320, 1)) * [1, 1, 1]), (0, 0), 5), (128, 72))
    a = np.clip(0.42 + 0.75 * (a - a.min()) / np.ptp(a) ** 1, 0, 1).astype(np.float32)
    rows = [(a, np.ones((72, 128), bool))]
    wrong, values = colour.improved(rows)
    after = points(a.reshape(1, -1, 3), values, None)[0]
    assert "bright" in wrong and np.percentile(after, 98) > np.percentile(a, 98) - 0.04 and np.percentile(after, 5) < np.percentile(a, 5) - 0.03


def test_one_light_for_all_shots_from_one_film():
    from perception import colour

    def rows(*casts):
        return {f"s{i}": ("film", ["cool"] if c else [], dict(temperature=c, exposure=0.2) if c else {}) for i, c in enumerate(casts)}

    few, most = rows(12, 0, 0, 10, 0), rows(12, 0, 16, 10, 14)
    colour.agreed(few)
    colour.agreed(most)
    assert all("temperature" not in v and not w for _, w, v in few.values()) and few["s0"][2] == {"exposure": 0.2}
    assert {v["temperature"] for _, _, v in most.values()} == {13}
    alone = {"a": ("one", ["cool"], dict(temperature=9)), "b": ("two", [], {})}
    colour.agreed(alone)
    assert alone["a"][2] == {"temperature": 9} and alone["b"][2] == {}


def test_very_different_shots_are_not_pulled_together(streets, root):
    from perception import colour

    x = np.random.default_rng(1).uniform(0.2, 0.5, (900, 3)).astype(np.float32)
    rows = {"a": (x, {}), "b": (x * 1.02, {}), "c": (x * 0.98, {}), "near": (x * 0.72, {}), "far": (x * 0.4, {})}
    more = colour.even(rows)
    assert 0.1 < more["near"]["exposure"] < 0.4 and set(more) == {"near"}


def test_one_shot_like_another_and_everything_off(root, streets):
    before = look(root, streets)
    r = ok("COLOR match dark TO good")["results"][0]["clips"][0]
    after = look(root, streets)
    assert r["like"] == "good" and far(after["dark"], before["good"]) < 0.45 * far(before["dark"], before["good"])
    ok("COLOR auto all")
    p = now(root)["clips"]
    assert "exposure" not in p["night"]
    ok("COLOR off all")
    assert all(np.array_equal(x, y) for x, y in zip(before.values(), look(root, streets).values()))
    ok("KEYFRAME set dark.exposure AT 0 VALUE 0 -> AT 1 VALUE 1")
    assert "animated" in run("COLOR auto dark")["error"]
    for line, word in (("COLOR match dark", "Name the clip"), ("COLOR auto", "Name a clip"), ("COLOR auto nobody", "nobody"), ("COLOR auto dark LOUD 3", "AMOUNT")):
        r = run(line)
        assert r["status"] == "error" and word in r["error"], r
