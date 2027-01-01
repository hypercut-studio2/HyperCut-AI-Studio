"""CUTOUT: how exact the edge is, whether it stays exact through a film, and what can be done with it.

All shapes and faces are made up, so the true share of every pixel is known."""

import json, math, shutil, time

import cv2 as cv
import numpy as np
import pytest

from benchmarks import cutouts as benchmark
from dsl.runner import run
from engine import cuts, fx
from engine.jobs import JOBS
from engine.store import load
from footage import save, texture
from known import Face, compose, score, shape, skin, unsharp
from perception import cutting, eyes, follow
from perception.subject import model_path

W, H = 480, 270
MODEL = model_path("u2netp.onnx") is not None


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    (tmp_path / "assets").mkdir()
    return tmp_path


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def project(root):
    return load(root / "project.hcut")["current"]


def picture(root, t, name="x.png"):
    ok(f"FRAME {t} {name}")
    return cv.imread(str(root / "out" / name)).astype(int)


def moving(kind="star", n=16, cut=None, flash=None, seed=7, gone=()):
    """A thing that flies and turns over a background: (pictures BGR, true shares, places)."""
    wall, other = (cv.resize(texture(k, 900, 560, 40), (int(W * 1.3), int(H * 1.3))) for k in (3, 8))
    fore, im, al, at = skin(0.3, 2 * W, 2 * H, seed), [], [], []
    for i in range(n):
        t = i / 30
        cx, cy = W * (0.3 + 0.35 * i / 16), H * (0.55 - 0.2 * math.sin(3.1 * t))
        second = cut is not None and i >= cut
        a = shape(kind, W, H, seed, cx, cy, 0.2 * H, 1.2 * t) * (0 if second or i in gone else 1)
        back = (other if second else wall)[20 : 20 + H, 10 + i : 10 + i + W]
        x, real = compose(a, fore[int(H - cy) :][:H, int(W - cx) :][:, :W], back, seed=i)
        im.append(np.uint8(np.clip(x.astype(int) + 190, 0, 255)) if i == flash else x)
        al.append(real)
        at.append((cx / W, cy / H))
    return im, al, at


@pytest.fixture(scope="module")
def star(tmp_path_factory):
    im, al, at = moving()
    return save(tmp_path_factory.mktemp("star") / "star.mp4", im), al, at


@pytest.fixture(scope="module")
def person(tmp_path_factory):
    """A made-up face with a cut-out of its eyes that was measured once."""
    f = Face(1, W, H, 62.0)
    rows = [f.draw(0.6 + i / 30) for i in range(14)]
    return save(tmp_path_factory.mktemp("face") / "face.mp4", [r[0][:, :, ::-1] for r in rows]), rows


def film(root, path, w=W, h=H):
    shutil.copy(path, root / "assets" / path.name)
    ok(f"PROJECT new t {w}x{h} 30fps\nIMPORT {path.name} AS a\nCLIP add a ON V1 AT 0 AS s1")


def masks(root, name, layer=None):
    cut = cuts.Cut(root / project(root)["cuts"][name]["file"])
    out = [cut.whole(i, layer or cut.layers[0]) for i in range(len(cut.times))]
    cut.close()
    return out


# ---------------------------------------------------------------- one picture


@pytest.mark.parametrize("kind,most", [("circle", 0.2), ("ellipse", 0.2), ("star", 0.25), ("blob", 0.2), ("hair", 2.2)])
def test_the_edge_is_exact(kind, most):
    a = shape(kind, W, H, 4)
    im, real = compose(a, skin(0.3, W, H, 4), cv.resize(texture(12, 900, 560, 30), (W, H)))
    rough = cv.warpAffine(np.uint8(real > 0.5), np.float32([[1.03, 0, -9], [0, 0.98, 4]]), (W, H)) > 0  # Wrong by some pixels
    got = cutting.refine(im, rough, 7)
    assert score(got, real)["edge"] < most
    if kind != "hair":  # And no half-seen dust anywhere else
        far = cv.erode(np.uint8(real < 0.01), np.ones((9, 9), np.uint8)) > 0
        assert got[far].max() < 0.02


@pytest.mark.parametrize("how, most", [(dict(blur=1.5), 0.45), (dict(blur=3.0), 0.95), (dict(move=9), 0.5), (dict(move=17), 0.95)])
def test_a_soft_edge_stays_soft(how, most):
    """Out of focus or quick: the edge is 6 to 17 pixels wide in the picture, and so it must be in the mask."""
    for seed in (0, 3):
        im, real = unsharp("blob", W, H, seed, **how)
        got = cutting.refine(im, real > 0.5, 5)
        band = (real > 0.02) & (real < 0.98)
        assert score(got, real)["edge"] < most and np.abs(got - real)[band].mean() < 0.08, (seed, score(got, real), float(np.abs(got - real)[band].mean()))


def test_no_rim_of_the_old_wall(root):
    """A dark thing in front of a bright wall that turns black: nothing of the bright wall may stay around it."""
    share = cv.GaussianBlur(shape("blob", W, H, 1), (0, 0), 1.8)
    q = np.random.default_rng(3)
    im = np.float32([70, 40, 30]) * share[..., None] + np.float32([228, 232, 240]) * (1 - share[..., None]) + q.normal(0, 1.5, (H, W, 3))
    cv.imwrite(str(root / "assets/p.png"), np.uint8(np.clip(im, 0, 255))[..., ::-1])
    at = np.argwhere(share > 0.99).mean(0)
    ok(f"PROJECT new t {W}x{H} 30fps\nIMPORT p.png AS p\nCLIP add p ON V1 AT 0 DUR 1 AS s1\nCUTOUT find s1 object {at[1] / W:.3f},{at[0] / H:.3f} AS thing")
    for name, most in (("darkness", 24), ("negative", 40)):  # One that knows cut-outs, and one of the others
        ok(f"FX add s1 {name} OUT thing AMOUNT 1")
        got = picture(root, 0.2)
        edge = (share > 0.03) & (share < 0.97)
        assert got[edge].max(1).mean() < 70 and np.percentile(got[edge].max(1), 98) < 70 + most, (name, got[edge].max(1).mean(), np.percentile(got[edge].max(1), 98))
        ok(f"FX remove s1 {name}")


def test_what_is_on_the_edge_belongs_to_one_side():
    """A cut-out that is put somewhere else takes nothing of its old background along."""
    a = shape("circle", W, H, 2)
    im, real = compose(a, np.full((H, W, 3), (40, 180, 60), np.float32), np.full((H, W, 3), (230, 20, 200), np.uint8), noise=0)
    alone = cuts.apart(im, np.uint8(real * 255))
    edge = (real > 0.15) & (real < 0.9)
    assert np.abs(alone[edge] - (40, 180, 60)).max() < 12
    rest = cuts.apart(im, np.uint8(real * 255), thing=False)
    edge = (real > 0.1) & (real < 0.85)
    assert np.abs(rest[edge] - (230, 20, 200)).max() < 12


# ---------------------------------------------------------------- through a film


def test_a_thing_is_followed_exactly(root, star):
    path, al, at = star
    film(root, path)
    r = ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star")
    assert r["affected_ids"] == ["star"]
    e = [score(m, real)["edge"] for m, real in zip(masks(root, "star"), al)]
    assert len(e) == len(al) and np.median(e) < 0.35 and max(e) < 1.0, np.round(e, 2)
    ok(f"CUTOUT find s1 box {at[0][0] - 0.17:.3f},{at[0][1] - 0.28:.3f},0.34,0.56 AS boxed")
    e = [score(m, real)["edge"] for m, real in zip(masks(root, "boxed"), al)]
    assert np.median(e) < 0.4 and max(e) < 1.2, np.round(e, 2)


def test_pointing_in_the_finished_picture(root, star):
    """The film lies small on an upright canvas, begins later, and somebody points at picture 9 of it."""
    path, al, at = star
    film(root, path, 540, 960)
    ok("CLIP trim s1 0.1 0.5\nCLIP move s1 AT 2")
    x, y = at[9]
    ok(f"CUTOUT find s1 object {x:.4f},{0.5 + (y - 0.5) * 540 * H / W / 960:.4f} FRAME {2 + 6 / 30:.4f} AS star")
    about = project(root)["cuts"]["star"]
    assert about["spot"] == pytest.approx([x, y], abs=0.002) and about["at"] == pytest.approx(0.3, abs=0.002)
    e = [score(m, real)["edge"] for m, real in zip(masks(root, "star"), al)]
    assert np.median(e) < 0.4, np.round(e, 2)
    assert "does not reach" in run("CUTOUT find s1 object 0.5,0.05 FRAME 2.2")["error"]
    assert "not shown at" in run("CUTOUT find s1 object 0.5,0.5 FRAME 1")["error"]


def test_flash_hidden_and_hard_cut(root, tmp_path):
    im, al, at = moving(n=22, flash=6, cut=18, gone=(11, 12, 13))
    film(root, save(tmp_path / "hard.mp4", im))
    r = ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star")
    assert "cut" in [w["code"] for w in r["warnings"]]
    got = masks(root, "star")
    for i, (m, real) in enumerate(zip(got, al)):
        if i == 6 or i in (10, 11, 14):
            continue
        if real.sum() < 5:
            assert m.sum() < 0.1 * al[0].sum(), i  # Hidden, or another shot
        else:
            assert score(m, real)["edge"] < 1.5, i


def test_a_circle_is_a_circle(root, tmp_path):
    im, al, at = moving("circle", n=10)
    film(root, save(tmp_path / "ball.mp4", im))
    ok(f"CUTOUT find s1 circle {at[0][0]:.3f},{at[0][1]:.3f} AS ball")
    e = [score(m, real)["edge"] for m, real in zip(masks(root, "ball"), al)]
    assert max(e) < 0.3, np.round(e, 2)
    row = ok("CUTOUT show ball")["results"][0]["cutouts"][0]
    assert row["round"] == 1 and row["what"] == "circle" and row["pictures"] == 10 and row["used_by"] == []


# ---------------------------------------------------------------- eyes


def test_eyes(root, person):
    path, rows = person
    film(root, path)
    ok("CUTOUT find s1 whites")
    p = project(root)
    assert list(p["cuts"]) == ["whites"] and p["cuts"]["whites"]["layers"] == ["white"]
    for layer, name, most in (("white", "white", 1.4), ("iris", "iris", 1.0), ("opening", "opening", 1.4)):
        e = [score(m, r[1][name])["edge"] for m, r in zip(masks(root, "whites", layer), rows) if r[2][0]["open"] > 0.5]
        assert np.median(e) < most, (layer, np.round(e, 2))
    ok("CUTOUT find s1 irises AS iris")  # The same file holds all parts of an eye
    p = project(root)
    assert p["cuts"]["iris"]["file"] == p["cuts"]["whites"]["file"]
    cut = cuts.Cut(root / p["cuts"]["iris"]["file"])
    assert cut.facts["eyes"] == 2 and all(len(cut.places(i)) == 2 for i in range(len(cut.times)))
    for place, true in zip(sorted(cut.places(5)), sorted(rows[5][2], key=lambda f: f["x"])):
        assert np.hypot(place[0] - true["x"], place[1] - true["y"]) < 0.2 * true["half"]
    cut.close()


@pytest.mark.parametrize("tone", range(6))
def test_eyes_of_every_skin_tone_are_found(tone):
    """At least in some pictures of each film, and the film before that is followed back."""
    hits = 0
    for seed in range(2):
        f = Face(20 + seed, W, H, 50.0, tone)
        for t in (0.7, 1.1, 1.6, 2.0):
            im, _, facts = f.draw(t)
            if len(facts) == 2 and facts[0]["open"] > 0.6:
                hits += any(all(np.hypot(p[i][0] - facts[i]["x"], p[i][1] - facts[i]["y"]) < 0.8 * facts[i]["half"] for i in (0, 1)) for p in eyes.pairs(im))
    assert hits >= 2


def test_nothing_burns_in_a_shut_eye():
    f = Face(2, W, H, 60.0)
    t = 2.3 - f.phase[6] % 2.3 + 0.12  # In the middle of a blink
    rows = [f.draw(t + (i - 8) / 30) for i in range(17)]
    found = follow.eyepath([r[0] for r in rows])
    assert len(found) == 2 and rows[8][2][0]["open"] < 0.1
    shown = lambda i: sum(float(m.sum()) for e in found for m, _, _ in [follow.eyemasks(e.pieces[i - e.first], e.rows[i - e.first], e.usual)["white"]])  # noqa: E731
    assert shown(8) < 0.06 * shown(1) and shown(16) > 0.6 * shown(1)


def test_eyes_that_are_hidden_at_first():
    f = Face(1, W, H, 60.0)
    rows = [f.draw(0.6 + i / 30) for i in range(16)]
    pics = []
    for i, (im, _, facts) in enumerate(rows):
        im = im.copy()
        if i < 4:
            y, s = facts[0]["y"], facts[0]["half"]
            im[int(y - 0.8 * s) : int(y + 0.8 * s), 60:-60] = 110  # A dark bar in front of the eyes
        pics.append(im)
    late = follow.eyepath(pics)
    back = follow.eyepath(pics, earlier=lambda n, first: ((m, pics[m]) for m in range(n - 1, first - 1, -1)))
    assert min(e.first for e in late) == 6 and [e.first for e in back] == [4, 4]
    assert all(len(e.rows) == len(e.good) == len(e.pieces) == 12 for e in back)


# ---------------------------------------------------------------- what can be done with it


def test_effects_inside_and_outside(root, star):
    path, al, at = star
    film(root, path)
    plain = picture(root, 0.2)
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star\nFX add s1 negative IN star AMOUNT 1")
    inside, real = picture(root, 0.2), al[6]
    core, out = cv.erode(real, np.ones((7, 7))) > 0.99, cv.dilate(real, np.ones((5, 5))) < 0.02
    assert np.array_equal(inside[out], plain[out]) and np.abs(inside[core] - (255 - plain[core])).max() <= 2
    ok("FX remove s1 negative\nFX add s1 negative OUT star AMOUNT 1")
    outside = picture(root, 0.2)
    assert np.array_equal(outside[core], plain[core]) and np.abs(outside[out] - (255 - plain[out])).max() <= 2
    edge = (real > 0.3) & (real < 0.7)
    assert np.abs((inside + outside - 255)[edge]).max() < 25  # Together they are the inverted whole
    assert "used by" in run("CUTOUT drop star")["error"]
    ok("FX remove s1 negative\nCUTOUT drop star")
    assert "cuts" not in project(root)


def test_every_effect_for_a_cutout_draws_something(root, star):
    path, al, at = star
    film(root, path)
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star")
    names = [n for n, e in fx.ALL.items() if e.group == "inside"]
    assert len(names) == 15
    plain = {t: picture(root, t) for t in (0.4, 0.5)}
    near = cv.dilate(np.uint8(al[12] > 0.02), np.ones((25, 25))) > 0
    for n in names:
        more = " ".join(f"{k.upper()} {v}" for k, v in (("speed", 1.5), ("size", 1.2)) if k in fx.ALL[n].takes)
        ok(f"FX add s1 {n} IN star {more}")
        got = max((np.abs(picture(root, t) - plain[t]).max(2)[near] > 12).mean() for t in plain)
        assert got > 0.008, n
        ok(f"FX remove s1 {n}")


def test_it_stays_on_the_thing_when_the_clip_changes(root, star):
    path, al, at = star
    film(root, path)
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star\nFX add s1 darkness IN star AMOUNT 1")

    def check(t, k, flip=False):
        got, real = picture(root, t).max(2), al[k][:, ::-1] if flip else al[k]
        assert (got[real > 0.98] < 60).mean() > 0.95 and (got[cv.dilate(real, np.ones((7, 7))) < 0.01] < 40).mean() < 0.4, (t, k)

    check(0.3, 9)
    ok("CLIP trim s1 0.2 0.5")
    check(0.3, 9)
    ok("SPEED set s1 0.5")
    check(0.4, 9)
    ok("SPEED set s1 1\nCLIP reverse s1")
    check(0.3, 6)
    ok("CLIP reverse s1\nSET s1 FLIPH on")
    check(0.3, 9, True)


def test_alone_in_front_and_edge(root, star):
    path, al, at = star
    film(root, path)
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star\nPROJECT background #00ff00\nCUTOUT only s1 star")
    alone, real = picture(root, 0.3), al[9]
    out, core = cv.dilate(real, np.ones((5, 5))) < 0.02, cv.erode(real, np.ones((7, 7))) > 0.99
    assert np.abs(alone[out] - (0, 255, 0)).max() <= 1
    ok("CUTOUT set star GROW -6")
    small = picture(root, 0.3)
    assert (np.abs(small - (0, 255, 0)).max(2) <= 1).sum() > (np.abs(alone - (0, 255, 0)).max(2) <= 1).sum() + 100
    ok("CUTOUT set star GROW 0\nCUTOUT only s1 off")
    plain = picture(root, 0.3)
    assert np.abs(plain[core] - alone[core]).max() <= 2
    ok('TEXT add "HHHHHHHH" AS title ON T1 AT 0 DUR 0.5 SIZE 190 COLOR #ffffff POS 50%,45%')
    before = picture(root, 0.3)
    r = ok("CUTOUT front s1 star")
    assert r["affected_ids"] == ["s1", "s1-front"] and project(root)["clips"]["s1-front"]["mute"]
    front = picture(root, 0.3)
    hidden = core & (np.abs(before - plain).max(2) > 60)
    assert hidden.sum() > 200 and np.abs(front[hidden] - plain[hidden]).max() < 14
    assert np.abs(front[out] - before[out]).max() <= 2


def test_one_correction_changes_only_what_is_wrong(root, star):
    path, al, at = star
    film(root, path)
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star")
    first, file = masks(root, "star"), project(root)["cuts"]["star"]["file"]
    # Somebody insists at picture 8 that a round piece of the background belongs to it, and later that it does not
    x, y = at[8][0] + 0.17, at[8][1] - 0.2
    ok(f"CUTOUT fix star yes {x:.3f},{y:.3f},0.03 SECOND {8 / 30:.4f}")
    p = project(root)["cuts"]["star"]
    assert p["file"] != file and len(p["marks"]) == 1 and (root / file).is_file()
    more = masks(root, "star")
    assert more[8][int(y * H), int(x * W)] > 0.5 and first[8][int(y * H), int(x * W)] < 0.1
    ok(f"CUTOUT fix star no {x:.3f},{y:.3f},0.05 FRAME {8 / 30:.4f}")
    less = masks(root, "star")
    assert less[8][int(y * H), int(x * W)] < 0.2
    assert np.median([score(m, real)["edge"] for m, real in zip(less, al)]) < 0.8
    assert run("CUTOUT fix star maybe .5,.5")["status"] == "error"


def test_background_job_measures_and_the_edit_is_ready(root, star):
    path, al, at = star
    film(root, path)
    words = f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star"
    now = JOBS.wait(JOBS.submit(words)["id"], 120)
    assert now["status"] == "done", now
    assert "cuts" not in project(root) and len(list((root / "mattes").glob("*.cut"))) == 1
    t = time.perf_counter()
    ok(words)
    assert time.perf_counter() - t < 1.5 and len(list((root / "mattes").glob("*.cut"))) == 1


@pytest.mark.parametrize("kind", ["circle", "amoeba", "limb"])
def test_nothing_sticks_to_a_thing_of_nearly_the_same_colour(kind, tmp_path):
    """Seed 0 paints a blue thing in front of a wall that is blue in many places. The outline must neither drift away
    nor take a piece of the wall along, also when the thing bends."""
    im, al = benchmark.film(kind, 0, 40)
    seen = benchmark.decoded(tmp_path, im)
    far = np.array([score(m, real)["edge"] for m, real in zip(follow.shape(seen, al[0] > 0.5), al)])
    assert np.median(far) < 0.4 and far.max() < 0.6 and np.median(far[-10:]) < np.median(far[:10]) + 0.15, far.round(2)


def test_hair_is_followed_hair_by_hair(tmp_path):
    im, al = benchmark.film("hair", 1, 24)
    seen = benchmark.decoded(tmp_path, im)
    wrong = [float(np.abs(m - real).sum() / real.sum()) for m, real in zip(follow.shape(seen, al[0] > 0.5), al)]
    assert np.mean(wrong[8:]) < 0.12, np.round(wrong, 3)
    # And an edge that is only soft is no hair
    im, al = benchmark.film("circle", 2, 6)
    told = {}
    cutting.refine(benchmark.decoded(tmp_path, im)[0], al[0] > 0.5, 5, told=told)
    assert told["hair"] is None


def test_what_was_measured_stays_with_its_file(root, star, tmp_path):
    """Another file in the same clip, or the look of one clip on another one, takes no outline and no movement along."""
    path, al, at = star
    film(root, path)
    save(root / "assets/other.mp4", moving("blob", n=16)[0])
    ok(f"CUTOUT find s1 object {at[0][0]:.3f},{at[0][1]:.3f} AS star\nFX add s1 darkness IN star\nFX add s1 warm\nCUTOUT only s1 star\nSTABILIZE s1")
    ok("IMPORT other.mp4 AS b\nCLIP add b ON V1 AT 1 AS s2\nCLIP attributes s1 TO s2")
    c = project(root)["clips"]["s2"]
    assert [r["name"] for r in c["fx"]] == ["warm"] and "steady" not in c and "cutout" not in c
    ok("CLIP replace s1 WITH b")
    c = project(root)["clips"]["s1"]
    assert c["asset"] == "b" and [r["name"] for r in c["fx"]] == ["warm"] and "steady" not in c and "cutout" not in c
    picture(root, 0.2)
    ok("UNDO")
    c = project(root)["clips"]["s1"]
    assert len(c["fx"]) == 2 and c["cutout"] == "star" and "steady" in c


def test_a_long_stretch_belongs_into_the_background(root, star, monkeypatch):
    """Nobody waits for minutes in front of a page that does not answer."""
    from dsl import cutouts

    path, al, at = star
    film(root, path)
    monkeypatch.setattr(cutouts, "WAIT", 8)
    words = f"CUTOUT find s1 object {at[0][0]:g},{at[0][1]:g} QUALITY fast"
    r = run(words)
    assert r["status"] == "error" and r["code"] == "takes_long" and "JOB submit " + words in r["hint"]
    assert JOBS.wait(JOBS.submit(words)["id"], 120)["status"] == "done"
    ok(words + " AS star")


@pytest.mark.skipif(not MODEL, reason="Needs the model that finds people")
def test_photo_and_looking_at_the_edge(root):
    a = shape("blob", W, H, 3)
    im, real = compose(a, skin(0.3, W, H, 3), cv.resize(texture(5, 900, 560, 40), (W, H)))
    cv.imwrite(str(root / "assets/one.png"), im)
    ok(f"PROJECT new t {W}x{H} 30fps\nIMPORT one.png AS a\nCLIP add a ON V1 AT 0 DUR 2 AS s1\nCUTOUT find s1 object 0.5,0.5 AS thing")
    assert score(masks(root, "thing")[0], real)["edge"] < 0.25
    look = ok("INSPECT cutout thing FRAME 1")["results"][0]
    assert look["sheet"].startswith("data:image/jpeg") and look["frame"] is not None and look["covers"] == pytest.approx(real.mean(), abs=0.01)
    x0, y0, x1, y1 = look["area"]
    ys, xs = np.nonzero(real > 0.5)
    assert x0 <= xs.min() / W and x1 >= xs.max() / W and y0 <= ys.min() / H and y1 >= ys.max() / H


@pytest.mark.skipif(not MODEL, reason="Needs the model that finds people")
def test_the_model_part_can_be_replaced(root, star, monkeypatch):
    """A person is found by a model. Here it is one that sees the star, first badly and then well."""
    from perception import cutout

    path, al, at = star
    film(root, path)

    class Seer:
        where, path = "CPU", model_path("u2netp.onnx")

        def __init__(self):
            self.n = 0

        def closer(self, rgb, near=None, room=0.14):
            i = min(len(al) - 1, max(0, self.n))
            self.n += 1
            out = al[i].copy()
            if self.n % 4 == 2:
                out[: H // 2] = 0  # Now and then it overlooks half of it
            return out

    monkeypatch.setattr(cutout, "asked", lambda root, strong=False: Seer())
    monkeypatch.setattr(cutout, "person", lambda rgb, root, at=None, near=None: None)
    r = ok("CUTOUT find s1 subject AS star")
    e = [score(m, real)["iou"] for m, real in zip(masks(root, "star"), al)]
    assert np.median(e) > 0.93 and min(e) > 0.75, (np.round(e, 2), r["warnings"])


def test_a_stronger_model_and_a_graphics_card(tmp_path, monkeypatch):
    """QUALITY ultra takes models/cutout-hq.onnx when it is there. A card that gives up hands over to the processor."""
    import onnxruntime as ort
    from perception import cutout

    (tmp_path / "models").mkdir()
    for name in ("cutout-hq.onnx", "u2netp.onnx"):
        (tmp_path / "models" / name).write_bytes(b"x")
    made, asked = [], []

    class Session:
        def __init__(self, path, options=None, providers=()):
            self.path, self.providers = path, list(providers)
            made.append((path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1], self.providers[0]))

        def get_providers(self):
            return self.providers

        def get_inputs(self):
            big = "hq" in self.path
            return [type("Entry", (), dict(name="pixels", shape=[1, 3, 1024, 1024] if big else [1, 3, 320, 320], type="tensor(float16)" if big else "tensor(float)"))]

        def run(self, _, feed):
            x = feed["pixels"]
            asked.append((x.shape, x.dtype))
            if self.providers[0] != "CPUExecutionProvider":
                raise RuntimeError("out of memory")
            light = x[0, 0].astype(np.float32)
            return [np.where(light > 0, 6.0, -6.0)[None, None].astype(np.float32)]  # Before the last step of the model

    monkeypatch.setattr(ort, "InferenceSession", Session)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    strong, usual = cutout.Model(tmp_path, True), cutout.Model(tmp_path)
    assert made == [("cutout-hq.onnx", "DmlExecutionProvider"), ("u2netp.onnx", "DmlExecutionProvider")]
    im = np.zeros((90, 160, 3), np.uint8)
    im[30:60, 50:100] = 255
    got = strong.ask(im)
    assert asked[0] == ((1, 3, 1024, 1024), np.dtype(np.float16)) and strong.where == "CPU"
    assert got.shape == (90, 160) and got[45, 75] > 0.99 and got[5, 5] < 0.01
    assert usual.side == 320 and not usual.half


def test_mistakes_are_explained(root, star):
    path, al, at = star
    film(root, path)
    for text, word in {
        "CUTOUT": "CUTOUT",
        "CUTOUT find": "find",
        "CUTOUT find nobody eyes": "nobody",
        "CUTOUT find s1 nose": "nose",
        "CUTOUT find s1 object": "Say where",
        "CUTOUT find s1 object 3,4": "from 0 to 1",
        "CUTOUT find s1 eyes FRAME 0.1": "place",
        "CUTOUT find s1 eyes QUALITY best": "best",
        "CUTOUT find s1 eyes": "No eyes",
        "CUTOUT only s1 hat": "hat",
        "CUTOUT again hat": "hat",
        "CUTOUT blend s1": "blend",
        "FX add s1 flames IN hat": "hat",
        "INSPECT cutout hat": "hat",
    }.items():
        r = run(text)
        assert r["status"] == "error" and word in r["error"], (text, r["error"])
    assert "cuts" not in project(root) and not list((root / "mattes").glob("*.part"))


def test_the_file_of_a_cutout(tmp_path):
    a = shape("ellipse", 200, 120, 1)
    w = cuts.Writer(tmp_path / "a.cut", 200, 120, ["one", "two"], what="object")
    assert not (tmp_path / "a.cut").exists()
    w.add(0.0, dict(one=a), [(100, 60, 50, 0.1)])
    x, y, u, v = cv.boundingRect(np.uint8(a > 0))
    w.add(0.1, dict(one=[(a[y : y + v, x : x + u], y, x)], two=a * 0))
    w.add(0.2, {})
    w.close(eyes=2)
    c = cuts.Cut(tmp_path / "a.cut")
    assert c.facts["eyes"] == 2 and c.times == [0.0, 0.1, 0.2] and c.places(0) == [[100, 60, 50, 0.1]] and c.places(1) == []
    assert np.abs(c.whole(0, "one") - a).max() <= 1 / 255 + 1e-6 and np.array_equal(c.whole(0, "one"), c.whole(1, "one")) and c.whole(2, "one").max() == 0
    assert c.at(0.149) == (1, True) and c.at(5.0) == (2, False)
    half = c.draw(0, ["one"], np.array([[0.5, 0, -0.25], [0, 0.5, -0.25]]), 100, 60).astype(float) / 255
    assert abs(half.sum() * 4 - a.sum()) < 0.01 * a.sum()
    b = cuts.Writer(tmp_path / "b.cut", 200, 120, ["one", "two"])
    b.copy(c, 0)
    b.copy(c, 2)
    b.close()
    d = cuts.Cut(tmp_path / "b.cut")
    assert np.array_equal(d.whole(0, "one"), c.whole(0, "one")) and d.places(0) == c.places(0) and d.rows[1] == {}
    c.close(), d.close()


def test_the_command_is_described():
    listed = json.dumps([run(f"HELP {x}")["results"][0] for x in ("CUTOUT find", "CUTOUT")])
    for word in ("eyes", "circle", "only", "front", "fix", "again", "FRAME"):
        assert word in listed


def test_from_python(root, star):
    from hypercut_sdk import HyperCut

    path, al, at = star
    with HyperCut(workspace=root) as editor:
        editor.create_project("t", W, H, 30)
        editor.import_asset(path, "a")
        editor.add_clip("a", "V1", 0, clip_id="s1") if "clip_id" in HyperCut.add_clip.__code__.co_varnames else editor.add_clip("a", "V1", 0, id="s1")
        name = editor.cut_out("s1", "object", at[0], id="star")
        editor.effect("s1", "darkness", in_=name, speed=2)
        editor.steady("s1", crop=0.1)
        editor.add_chart("column", {"Mon": 3, "Tue": 5}, start=0, duration=0.5, id="c", title="A title")
        c = editor.state(compact=False)["clips"]
        assert name == "star" and editor.state()["cuts"]["star"]["what"] == "object" and c["s1"]["fx"][0]["in"] == "star" and c["s1"]["steady"]["mode"] == "smooth" and c["c"]["kind"] == "scene"
        assert "black_point" in editor.scopes(0.2)
        editor.steady("s1", "off")
        assert "steady" not in editor.state()["clips"]["s1"]
