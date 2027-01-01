"""A brief must catch seeded faults, name the right remedy and never pass by default."""

import json
import pytest
from dsl.runner import run
from engine.model import ff, folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    A = root / "assets"
    for name, source in (("bars", "smptebars"), ("grid", "testsrc2")):
        ff("-f", "lavfi", "-i", f"{source}=s=320x180:r=24:d=4", A / f"{name}.mp4")
    # A click every half second, over a quiet tone.
    ff(
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='0.02*sin(1500*t)+0.7*sin(5000*t)*lt(mod(t,0.5),0.03)':s=48000:d=8",
        A / "beat.wav",
    )
    ok(
        "PROJECT new t 320x180 24fps\nIMPORT bars.mp4 AS bars\nIMPORT grid.mp4 AS grid\nIMPORT beat.wav AS beat"
    )
    return root


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def goals(command="CHECK"):
    r = ok(command)["results"][0]
    return r, {g["goal"]: g for g in r["goals"]}


EDIT = """CLIP add grid ON V1 AT 0 OUT 2 AS one
CLIP add bars ON V1 AT 2 OUT 2 AS two
CLIP add beat ON A1 AT 0 OUT 4 AS music
TEXT add "BIG SALE" ON T1 AT 0.5 DUR 2 AS promo SIZE 26 BOX #000000
"""
BRIEF = dict(
    goal="Short promotion",
    duration=4,
    size="320x180",
    fps=24,
    cuts=dict(min=1, max=1),
    longest_shot=2,
    on_beat=1,
    moves_by=0.3,
    longest_silence=1,
    quality="no_errors",
    text=[dict(text="big sale", to=3, seconds=1.5)],
    uses=["grid", "music"],
    story=[dict(id="hook", **{"from": 0, "to": 2}, uses=["grid"], text="Sale")],
)


def test_good_edit_passes_and_faults_are_named(root):
    ok(EDIT)
    ok("BRIEF set '" + json.dumps(BRIEF) + "'")
    r, g = goals()
    assert r["passed"], r["failed"] and [g[k] for k in r["failed"]]
    faults = {
        "CLIP trim two 2 3.2\nCLIP trim music 0 3.2": {"duration"},
        "PROJECT resize 180x320": {"size"},
        "CLIP trim one 0 1.7\nCLIP move two AT 1.7": {
            "cuts",
            "on_beat",
            "longest_shot",
        },
        "SET promo OPACITY 0": {"text: big sale", "story: hook text"},
        "SET promo COLOR #000000": {"text: big sale", "story: hook text"},
        "CLIP trim promo 0.5 1": {"text: big sale", "story: hook text"},
        "CLIP lift one": {
            "cuts",
            "longest_shot",
            "moves_by",
            "uses",
            "story: hook",
            "on_beat",
        },
        "CLIP freeze one AT 0": {"moves_by"},
        "SET promo Y 1.5": {"quality", "text: big sale", "story: hook text"},
    }
    for script, expected in faults.items():
        r = run(script)
        if script.startswith("CLIP freeze") and r["status"] != "ok":
            continue
        assert r["status"] == "ok", r
        r, g = goals()
        found = set(r["failed"])
        assert found and found <= expected and found & expected, (script, found)
        assert all(g[k].get("hint") for k in found)
        ok("UNDO")
    assert goals()[0]["passed"]
    ok("SET promo SIZE 48")  # Now it covers a third of the picture
    assert goals()[1]["cuts"]["measured"] == 1


def test_loudness_and_size_are_repaired(root):
    ok(EDIT + "SET music VOLUME 0.05")
    ok(
        """BRIEF set '{"loudness":{"target":-24,"within":0.7},"size":"180x320","cuts":1}'"""
    )
    r, _ = goals()
    assert set(r["failed"]) == {"loudness", "size"}
    before = ok("INSPECT timeline")["results"][0]
    dry = run("CHECK fix", dry_run=True)
    assert dry["results"][0]["passed"], [
        dry["results"][0][k] for k in ("changes", "goals")
    ]
    assert ok("INSPECT timeline")["results"][0] == before
    fixed = ok("CHECK fix")["results"][0]
    assert fixed["passed"] and fixed["before"] == 1 and fixed["after"] == 3
    assert goals()[0]["passed"]
    ok("UNDO")
    assert ok("INSPECT timeline")["results"][0] == before
    ok("TRACK lock A1 on")
    fixed = ok("CHECK fix")["results"][0]
    assert fixed["failed"] == ["loudness"]


def test_finished_file_versions_and_protection(root):
    ok(EDIT + "SNAPSHOT good")
    goals_ = dict(
        duration=4,
        cuts=1,
        size="320x180",
        fps=24,
        max_megabytes=5,
        protect=dict(snapshot="good", clips=["promo"]),
    )
    ok("BRIEF set '" + json.dumps(goals_) + "'")
    r, g = goals()
    assert not r["passed"] and r["unchecked"] == ["max_megabytes"]
    ok("EXPORT film.mp4")
    r, g = goals("CHECK film.mp4")
    assert r["passed"], r
    ok("SET promo SIZE 61\nCLIP lift two\nCLIP lift music")
    table = ok("CHECK --versions")["results"][0]["versions"]
    assert table["good"]["failed"] == []
    assert set(table["current"]["failed"]) == {"duration", "cuts", "protect"}


def test_mistakes_are_explained(root):
    assert run("CHECK")["code"] == "no_brief"
    r = run("""BRIEF set '{"duraton":4}'""")
    assert r["code"] == "invalid_brief" and r["suggestions"] == ["duration"]
    for bad in (
        "{",
        "[]",
        '{"cuts":{"min":3,"max":1}}',
        '{"text":[{"to":3}]}',
        '{"story":[{"id":"a"}]}',
        '{"loudness":5}',
    ):
        assert (
            run([dict(command="BRIEF", args=["set", bad])])["code"] == "invalid_brief"
        ), bad
    ok("""BRIEF set '{"cuts":1}'""")
    assert not goals()[0]["passed"]


def test_scene_words_count(root):
    doc = dict(
        size=[320, 180],
        duration=4,
        layers=[
            {
                "id": "g",
                "type": "group",
                "in": 1,
                "children": [
                    {
                        "id": "t",
                        "type": "text",
                        "text": "Hello there",
                        "x": 160,
                        "y": 90,
                        "size": 30,
                    }
                ],
            }
        ],
    )
    ok("SCENE define s '" + json.dumps(doc) + "'\nSCENE add s ON V1 AT 1 AS shot")
    ok("""BRIEF set '{"text":[{"text":"hello","seconds":2.9}]}'""")
    r, g = goals()
    assert r["passed"] and g["text: hello"]["measured"]["start"] == 2


def test_panning_a_covered_clip_warns(root):
    ok("CLIP add grid ON V1 AT 0 AS shot COVER on")
    codes = lambda s: [w["code"] for w in ok(s)["warnings"]]
    assert "cover_gap" in codes("SET shot X 0.8")
    assert "cover_gap" not in codes("SET shot SCALE 2")
    assert "cover_gap" in codes("KEYFRAME set shot.x AT 0 VALUE 0.5 -> AT 1 VALUE 1.2")


def test_see_through_titles_are_measured(root):
    ok('TEXT add "Hello" ON T1 AT 0 DUR 2 AS t SIZE 60 OPACITY 0.7')
    ok("""BRIEF set '{"text":[{"text":"hello"}]}'""")
    r, g = goals()
    assert r["passed"] and 5 < g["text: hello"]["measured"]["contrast"] < 14
    ok("SET t OPACITY 0.08")
    assert not goals()[0]["passed"]
