"""The seventh helper: what it understands, which shots it takes, and that it leaves the person's clips alone."""

import json
import time

import cv2 as cv
import numpy as np
import pytest

from dsl import wishes
from dsl.crew import Crew
from dsl.runner import run
from engine import team
from engine.store import load
from footage import save, shot, texture
from known import Face


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    (tmp_path / "assets").mkdir()
    yield tmp_path
    crew = Crew.here.get(str(tmp_path))
    if crew:
        crew.halt("The test is over")
        crew.join(20)


def ok(text):
    r = run(text)
    assert r["status"] == "ok", (text, r["error"], r.get("hint"))
    return r


def cuts(text):
    return [" ".join(str(v) for v in c.values()) for c in wishes.read(text).get("cuts", [])]


@pytest.mark.parametrize(
    "text,want",
    [
        ("fire in the eyes", ["whites flames"]),
        ("change the eye white colour into flame and darkness", ["whites darkness", "whites flames"]),
        ("30 seconds, fast, flames in the white of the eyes and dark background", ["whites flames", "person darkness True"]),
        ("make his eyes glow blue", ["whites shining #2a7bff"]),
        ("red veins in the eyes", ["whites veins"]),
        ("red lightning in the eyes", ["whites lightning #ff2a1a"]),
        ("the girl with blue eyes", ["irises recolour #2a7bff"]),
        ("neon outline around the dancer", ["person neon-line"]),
        ("wavy background", ["person wavy True"]),
        ("background on fire", ["person flames True"]),
        ("smoke behind the singer", ["person black-smoke True"]),
        # What only describes a picture is no order
        ("a man in a dark room", []),
        ("people in the light of the evening", []),
        ("a calm film of the sea with stars", []),
        ("black and white, calm", []),
        ("no effects, fire in the eyes", []),
    ],
)
def test_wishes(text, want):
    assert cuts(text) == want


def test_title_behind_the_person():
    w = wishes.read('30 seconds, title "NO LIMITS" behind the person, calm')
    assert w["behind"] and w["words"] == ["NO LIMITS"] and w["length"] == 30 and w["pace"] == "calm" and not w["unclear"]
    assert not wishes.read("a person behind the house").get("behind")


def faces(path, n=66, eye=58.0):
    f = Face(1, 480, 270, eye)
    return save(path, [f.draw(0.55 + i / 30)[0][:, :, ::-1] for i in range(n)])


def ended(root, limit=170):
    crew = Crew.here.get(str(root))
    end = time.time() + limit
    while Crew.here.get(str(root)) and time.time() < end:
        time.sleep(0.2)
    assert crew is None or crew.join(5)
    return team.read(root)


def test_fire_in_the_eyes_of_the_right_shot(root):
    """One film shows a face, the other a wall and a ball. Only the face gets flames."""
    faces(root / "assets/face.mp4")
    save(root / "assets/wall.mp4", shot(60, 3, (1, 0), [(60, 60, 2, 0, 18)]))
    ok("PROJECT new My 480x270 30fps")
    ok('TEAM start "6 seconds, fire in the eyes, no titles, no music" SEATS shots,cutout')
    b = ended(root)
    p = load(root / "project.hcut")["current"]
    burning = [k for k, c in p["clips"].items() if any(r["name"] == "flames" for r in c.get("fx", []))]
    assert burning and all(p["assets"][p["clips"][k]["asset"]]["path"].endswith("face.mp4") for k in burning), b["notes"]
    for k in burning:
        row = next(r for r in p["clips"][k]["fx"] if r["name"] == "flames")
        about = p["cuts"][row["in"]]
        assert about["what"] == "whites" and (root / about["file"]).is_file() and p["clips"][k]["by"] == "shots"
    assert b["seats"]["cutout"]["state"] == "done" and any("Cut out exactly" in n["text"] for n in b["notes"])
    # A picture really burns: brighter and redder than without the effect, and only around the eyes
    c = p["clips"][burning[0]]
    t = c["at"] + 0.5 * c["dur"]
    ok(f"FRAME {t} a.png\nFX remove {burning[0]} flames\nFRAME {t} b.png")
    a, b_ = (cv.imread(str(root / "out" / n)).astype(int) for n in ("a.png", "b.png"))
    far = np.abs(a - b_).max(2) > 25
    assert 0.0005 < far.mean() < 0.12


def test_the_clips_of_the_person_are_only_advised(root):
    faces(root / "assets/face.mp4", 40)
    ok("PROJECT new My 480x270 30fps\nIMPORT face.mp4 AS a\nCLIP add a ON V1 AT 0 AS mine")
    ok('TEAM start "fire in the eyes, no titles, no music" SEATS cutout')
    b = ended(root)
    p = load(root / "project.hcut")["current"]
    assert not p["clips"]["mine"].get("fx") and "cuts" not in p
    note = next(n for n in b["notes"] if n.get("script"))
    assert note["to"] == "you" and "FX add mine flames IN whites" in note["script"]
    ok(note["script"])
    assert load(root / "project.hcut")["current"]["clips"]["mine"]["fx"][0]["in"] == "whites"


def test_nothing_is_cut_out_without_a_wish(root):
    save(root / "assets/wall.mp4", shot(50, 3, (1, 0)))
    ok("PROJECT new My 320x180 30fps")
    ok('TEAM start "5 seconds, no music, no titles" SEATS shots,cutout')
    b = ended(root)
    assert b["seats"]["cutout"]["state"] == "done" and not list((root / "mattes").glob("*.cut") if (root / "mattes").is_dir() else [])
    assert "cuts" not in load(root / "project.hcut")["current"]


def test_no_eyes_is_said_plainly(root):
    save(root / "assets/wall.mp4", shot(50, 5, (1, 0)))
    ok("PROJECT new My 320x180 30fps")
    ok('TEAM start "5 seconds, fire in the eyes, no music, no titles" SEATS shots,cutout')
    b = ended(root)
    assert any("no eyes" in n["text"] for n in b["notes"]), [n["text"] for n in b["notes"]]
    assert b["seats"]["cutout"]["state"] == "done"


def test_seven_seats():
    assert [*team.SEATS] == ["shots", "titles", "sound", "effects", "cutout", "precision", "check"]
    assert len({s["colour"] for s in team.SEATS.values()}) == 7
    assert "cutout" in json.dumps(run("TEAM show")["results"][0])


def test_a_wall_has_no_eyes():
    from perception import eyes, follow

    wrong = 0
    for s in range(6):
        im = cv.resize(texture(s + 50, 900, 560, 5), (480, 270))
        for p in eyes.pairs(im)[:2]:
            two = follow.both(im, p)
            wrong += min(g for _, g in two) > 0.5 and eyes.agree(two[0][0], two[1][0]) > 0.6
    assert wrong == 0
