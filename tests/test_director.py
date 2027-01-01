"""From a brief to a finished edit without a model, and what the project remembers."""

import json, shutil
import numpy as np, pytest
from dsl.runner import run
from engine import store
from engine.model import ff, folder
from footage import clicks, save, shot


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_FONTS", str(tmp_path / "none"))
    return folder()


def ok(command, *args):
    r = run([dict(command=command, args=[str(a) for a in args])] if args else command)
    assert r["status"] == "ok", r
    return r


def last(*a):
    return ok(*a)["results"][-1]


def clips():
    return last("INSPECT timeline")["clips"]


@pytest.fixture(scope="module")
def stock(tmp_path_factory):
    """Two takes and music. The middle of the first take is spoiled: dark, and then blurred.

    Measured once, because the remembered measurements travel with a copy of the folder."""
    import cv2

    root = tmp_path_factory.mktemp("stock")
    for d in ("assets", "cache"):
        (root / d).mkdir()
    a = list(shot(240, 31, (1, 0), [(40, 80, 1, 0, 24)]))
    a[90:150] = [np.uint8(f * 0.04) for f in a[90:150]]
    a[150:200] = [cv2.GaussianBlur(f, (0, 0), 6) for f in a[150:200]]
    save(root / "assets/a.mp4", a)
    save(root / "assets/b.mp4", shot(150, 32, (0, 1)))
    save_music(root)
    r = run(HEAD + "\nINSPECT video walk\nINSPECT video wall\nINSPECT video song", root.resolve())
    assert r["status"] == "ok", r
    return root


HEAD = "PROJECT new promo 320x180 30fps\nIMPORT a.mp4 AS walk\nIMPORT b.mp4 AS wall\nIMPORT beat.wav AS song"


@pytest.fixture
def film(root, stock):
    for d in ("assets", "cache"):
        shutil.copytree(stock / d, root / d, dirs_exist_ok=True, copy_function=shutil.copy2)
    ok(HEAD)
    return root


def save_music(root):
    raw = root / "assets/beat.f32"
    np.asarray(clicks([0.5 * k for k in range(1, 24)], 12), "<f4").tofile(raw)
    ff("-f", "f32le", "-ar", "48000", "-ac", "1", "-i", raw, root / "assets/beat.wav")
    raw.unlink()


BRIEF = dict(
    topic="A walk along a wall", audience="Neighbours", mood=["calm", "proud"], style="quiet",
    duration=6, size="320x180", longest_shot=2.5, uses=["wall"],
    text=[{"text": "Come along", "to": 2.5}],
)  # fmt: skip


def test_from_brief_to_a_checked_film(film):
    ok("BRIEF", "set", json.dumps(BRIEF))
    plan = last("PLAN draft")
    assert plan["seconds"] == 6 and [s["from"] for s in plan["scenes"]][0] == 0 and plan["scenes"][-1]["to"] == 6
    assert all("score" in s["why"] or "card" in s for s in plan["scenes"]) and plan["decisions"]
    shots = [s["shot"] for s in plan["scenes"]]
    assert {"walk", "wall"} == {s["asset"] for s in shots}
    for s in shots:  # Neither the dark nor the blurred part of the walk is chosen
        assert s["asset"] == "wall" or s["out"] <= 3.05 or s["in"] >= 6.6, s
    assert plan["music"]["asset"] == "song"
    assert last("PLAN draft") == plan  # The same input gives the same plan
    assert last("PLAN check")["verdict"] in ("PASS", "WARNING")
    built = last("PLAN build")
    assert built["seconds"] == pytest.approx(6, abs=0.05)
    assert {"plan-music", "scene1-shot", "scene1-text1"} <= set(clips())
    r = last("PLAN review")
    assert r["goals"]["met"] == r["goals"]["total"], r
    assert (film / "out/review-plan.png").stat().st_size > 5000 and r["look_at"]
    ok("UNDO")
    assert "scene1-shot" not in clips()


def test_a_dissolve_never_fades_from_black(film):
    """It needs footage before its cut, or after the cut of the scene before."""
    from engine.render import Renderer

    def scenes(first, second):
        return json.dumps({"scenes": [
            {"id": "a", "from": 0, "to": 2, "shot": {"asset": "walk", "in": first, "out": first + 2}},
            {"id": "b", "from": 2, "to": 4, "shot": {"asset": "wall", "in": second, "out": second + 2}, "enter": {"name": "dissolve", "time": 0.4}},
        ]})  # fmt: skip

    def darkest(root):
        r = Renderer(store.load(root / "project.hcut")["current"], root)
        try:
            return min(r.frame(t)[:, :, :3].mean() for t in np.arange(1.5, 2.6, 1 / 30))
        finally:
            r.close()

    for first, second in ((0, 1), (0, 0)):  # Room before the second, and room after the first
        ok("PLAN", "set", scenes(first, second))
        r = last("PLAN build")
        c = clips()
        assert r["notes"] == [] and c["b-shot"]["intro"][1] == pytest.approx(0.4)
        assert c["a-shot"]["at"] + c["a-shot"]["dur"] - c["b-shot"]["at"] == pytest.approx(0.4, abs=0.01)
        assert r["seconds"] == pytest.approx(4) and darkest(film) > 80
    ok("PLAN", "set", scenes(6, 0))  # No room anywhere
    r = last("PLAN build")
    assert "begins with a cut" in r["notes"][0] and "intro" not in clips()["b-shot"]


def test_built_commands_can_be_run_by_hand(film):
    ok("BRIEF", "set", json.dumps(BRIEF))
    ok("PLAN draft")
    script = last("PLAN build")["script"]
    made = clips()
    ok("UNDO")
    ok(script)
    again = clips()
    assert set(again) == set(made)
    for k in made:
        assert again[k] == made[k], k


PLAN = {
    "look": {"accent": "#ff5a3c"},
    "scenes": [
        {"id": "hook", "from": 0, "to": 2, "shot": {"asset": "walk", "in": 0.5, "out": 2.5}, "text": [{"say": "It's here", "from": 0.2, "to": 1.8, "at": "50%,80%", "set": {"color": "#ffee00"}}]},
        {"id": "turn", "from": 2, "to": 4, "shot": {"asset": "wall", "in": 1, "out": 3, "volume": 0.5}, "enter": {"name": "dissolve", "time": 0.4},
         "camera": {"from": {"scale": 1.0}, "to": {"scale": 1.2}, "feel": "gentle"}, "effects": [{"name": "warm", "amount": 0.4}], "sound": [{"asset": "song", "at": 0.5, "volume": 0.2}]},
        {"id": "end", "from": 4, "to": 6, "card": {"template": "title", "with": {"headline": "Thank you"}}, "exit": {"name": "fade", "time": 0.3}},
    ],
}  # fmt: skip


def test_a_plan_of_your_own(film):
    r = last("PLAN", "set", json.dumps(PLAN))
    assert r["counts"]["FAIL"] == 0, r
    ok("PLAN build")
    c = clips()
    assert c["turn-shot"]["at"] == pytest.approx(1.6) and c["turn-shot"]["intro"][0] == "fade"
    assert c["turn-shot"]["keys"]["scale"][-1][1] == 1.2 and c["turn-shot"]["fx"][0]["name"] == "warm"
    assert c["hook-text1"]["text"] == "It's here" and c["hook-text1"]["color"] == "#ffee00"
    assert c["turn-sound1"]["at"] == pytest.approx(2.5) and c["end-card"]["template"]["brand"] == "plan"
    # A second build replaces its own clips, but not what somebody changed or added.
    ok("TEXT add Mine AS mine AT 0 DUR 1")
    ok("PLAN build")
    ok("SET hook-shot SATURATION 10")
    r = run("PLAN build")
    assert r["code"] == "in_use" and "hook-shot" in r["error"]
    ok("PLAN build all")
    assert "saturation" not in clips()["hook-shot"] and "mine" in clips()
    ok("PLAN clear")
    assert "hook-shot" in clips() and last("PLAN show") == {}


@pytest.mark.parametrize(
    "change,check",
    [
        (lambda s: s[0]["shot"].update(asset="wlak"), "sources"),
        (lambda s: s[0]["shot"].update({"in": 7, "out": 9}), "sources"),
        (lambda s: s[1].update({"from": 2.6}), "times"),
        (lambda s: s[2].update({"to": 9}), "times"),
        (lambda s: s[0]["text"][0].update(say="Else"), "words"),
        (lambda s: s[1]["enter"].update(name="wobble"), "names"),
        (lambda s: s[1]["effects"][0].update(name="nonexistent-fx"), "names"),
        (lambda s: s[2]["card"]["with"].update(footer="x"), "names"),
        (lambda s: s[1]["shot"].update(asset="walk", **{"in": 3, "out": 5}), "required"),
        (lambda s: s[1]["effects"][0].update(name="glitch"), "memory"),
    ],
)
def test_impossible_plans_are_named_and_not_built(film, change, check):
    ok('MEMORY reject effect glitch WHY "too noisy"')
    ok("BRIEF", "set", json.dumps({"duration": 6, "uses": ["wall"], "text": [{"text": "it's here", "to": 2}]}))
    plan = json.loads(json.dumps(PLAN))
    assert last("PLAN", "set", json.dumps(plan))["counts"]["FAIL"] == 0
    change(plan["scenes"])
    r = last("PLAN", "set", json.dumps(plan))
    assert next(c for c in r["checks"] if c["check"] == check)["status"] == "FAIL", r
    before = clips()
    r = run("PLAN build")
    assert r["code"] == "invalid_plan" and clips() == before


@pytest.mark.parametrize(
    "bad",
    ['{"scenes":[]}', '{"scenes":[{"id":"a","from":2,"to":1}]}', '{"scenes":[{"id":"a b","from":0,"to":1}]}', '{"scenes":[{"id":"a","from":0,"to":1,"colour":1}]}',
     '{"scenes":[{"id":"a","from":0,"to":1},{"id":"a","from":1,"to":2}]}', '{"mood":1,"scenes":[{"id":"a","from":0,"to":1}]}', "{", '{"scenes":[{"id":"a","from":0,"to":1,"shot":{"asset":"x","fill":"wide"}}]}'],
)  # fmt: skip
def test_malformed_plans(root, bad):
    r = run([dict(command="PLAN", args=["set", bad])])
    assert r["status"] == "error" and r["code"] == "invalid_plan" and r["hint"], r


def test_review_names_the_scene_and_fix_improves(film):
    ok("BRIEF", "set", json.dumps({"duration": 6, "text": [{"text": "it's here", "to": 2}], "loudness": {"target": -16, "within": 2}}))
    plan = json.loads(json.dumps(PLAN))
    plan["scenes"][0]["text"][0].update(set={"color": "#808080", "box": "#7a7a7a"})
    plan["music"] = {"asset": "song", "volume": 0.05}
    ok("PLAN", "set", json.dumps(plan))
    ok("PLAN build\nSET hook-text1 POS 50%,99%")
    r = last("PLAN review")
    assert not r["ready"] and any(t.get("scene") == "hook" and t["what"] == "titles_on_canvas" for t in r["todo"]), r["todo"]
    got = last("PLAN fix")
    assert got["better"] and got["changes"] and tuple(got["after"]) > tuple(got["before"])
    after = last("PLAN review")
    assert len(after["todo"]) < len(r["todo"]) and "loudness" not in after["goals"]["failed"]
    ok("UNDO")
    assert last("PLAN review")["todo"] == r["todo"]


def test_versions_are_ranked_and_kept(film):
    ok("BRIEF", "set", json.dumps({"duration": 6, "uses": ["wall"]}))
    ok("PLAN", "set", json.dumps(PLAN))
    ok("PLAN build\nSNAPSHOT good\nCLIP lift turn-shot\nCLIP trim end-card 4 5\nSNAPSHOT bad")
    r = last("PLAN versions")
    assert r["best"] == "good" and r["use"] == "RESTORE good"
    assert [v["version"] for v in r["versions"]][0] == "good"
    ok(r["use"])
    assert last("PLAN versions")["best"] == "current"


# ------------------------------------------------ memory


def test_memory_is_kept_undone_and_not_carried_over(root):
    ok('MEMORY set style "calm, few cuts"')
    ok("MEMORY add transitions fade\nMEMORY add transitions slide\nMEMORY add colors accent #ff5a3c")
    ok('MEMORY add characters Asha "woman with a red scarf"')
    ok("MEMORY", "set", "captions", json.dumps({"size": 40, "box": "#000000a0", "stroke": "#000000 3"}))
    m = last("MEMORY show")["memory"]
    assert m["transitions"] == ["fade", "slide"] and m["characters"]["Asha"].startswith("woman")
    ok("MEMORY remove transitions fade")
    assert last("MEMORY show transitions") == {"transitions": ["slide"]}
    ok("UNDO")
    assert last("MEMORY show transitions") == {"transitions": ["fade", "slide"]}
    assert last("MEMORY export taste.json")["url"] == "/out/taste.json"
    assert json.loads((root / "out/taste.json").read_text(encoding="utf8")) == m
    ok("PROJECT new other 320x180 30fps")
    assert last("MEMORY show")["memory"] == {}  # Nothing travels on its own
    (root / "assets/taste.json").write_bytes((root / "out/taste.json").read_bytes())
    ok("MEMORY load taste.json")
    assert last("MEMORY show")["memory"] == m
    ok("MEMORY clear")
    assert "memory" not in store.load(root / "project.hcut")["current"]


@pytest.mark.parametrize(
    "line",
    ["MEMORY add transitions wobble", "MEMORY add effects nonexistent-fx", "MEMORY add colors accent blurple", 'MEMORY add fonts "No Such Font"', "MEMORY set tempo fast",
     "MEMORY add colors accent", "MEMORY reject mood sad", "MEMORY remove notes", "MEMORY export ../x.json", 'MEMORY set captions {"sizee":3}', "MEMORY fly", "MEMORY approve nothere"],
)  # fmt: skip
def test_memory_mistakes(root, line):
    command, *args = line.split(" ", 3) if '"' not in line and "{" not in line else [*line.split(" ", 3)[:3], line.split(" ", 3)[3].strip('"')]
    r = run([dict(command=command, args=args)])
    assert r["status"] == "error" and r["hint"], r


def test_approved_and_rejected(root):
    ok("PROJECT new x 320x180 30fps\nTEXT add Hello AS t DUR 2 SIZE 40 BOX #000000\nTEXT add Bye AS u AT 2 DUR 2 SIZE 40 BOX #000000")
    ok("MEMORY approve t AS opening\nMEMORY reject effect glitch WHY noisy\nMEMORY reject transition spin")
    assert last("MEMORY check")["verdict"] == "PASS"
    ok("CLIP move t AT 0.1")
    assert last("MEMORY check")["verdict"] == "PASS"  # The same content at another time
    ok("FX add u glitch\nTRANSITION u in spin 0.3")
    r = last("MEMORY check")
    assert r["verdict"] == "WARNING" and len(r["problems"]) == 2 and "noisy" in r["problems"][0]["message"] + r["problems"][1]["message"]
    ok("SET t SIZE 41")
    assert last("MEMORY check")["verdict"] == "FAIL"
    rows = {c["check"]: c for c in last("VERIFY timeline structural")["checks"]}
    assert rows["memory"]["status"] == "FAIL" and any(x["clip"] == "t" for x in rows["memory"]["problems"])


def test_new_goals_of_a_brief(root):
    ok("PROJECT new x 320x180 30fps\nTEXT add नमस्ते AS t DUR 2 SIZE 40 COLOR #ff5a3c")
    ok("BRIEF", "set", json.dumps(dict(language="hi", palette=["#ff5a3c"], topic="Greeting", mood=["warm"])))
    assert last("CHECK")["passed"] and last("CHECK")["total"] == 2
    r = last('TEXT add "Good morning" AS u DUR 2 POS 50%,80% SIZE 20 COLOR #2255ff\nCHECK')
    assert set(r["failed"]) == {"language", "palette"}
    assert r["goals"][0]["measured"]["other_script"][0]["clip"] == "u"
    assert r["goals"][1]["measured"]["outside"][0]["color"] == "#2255ff"
