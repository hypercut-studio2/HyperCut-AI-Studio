"""Agent-facing behaviour: discovery, dry runs, revisions, jobs, recovery, SDK."""

import json, subprocess, sys, threading, time
import av, numpy as np, pytest
from fastapi.testclient import TestClient
from dsl.runner import run
from dsl.schema import COMMANDS, PROPERTIES, VERBS
from engine import store
from engine.model import ff, folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.delenv("HC_TOKEN", raising=False)
    return folder()


def ok(script, **k):
    r = run(script, **k)
    assert r["status"] == "ok", r
    return r


BASE = "PROJECT new Agent 320x180 24fps\nTEXT add Hello AS title DUR 2 SIZE 40"


def test_errors_are_actionable(root):
    ok(BASE)
    cases = {
        "TEXTT add x": ("unknown_command", "text"),
        "SET titel X 1": ("not_found", "title"),
        "SET title OPACTY 1": ("unknown_property", "opacity"),
        "SET title BLUR 100000": ("out_of_range", None),
        'SET title TEXT "open': ("syntax", None),
        "MARKER": ("syntax", None),
        "RESTORE nothing": ("not_found", None),
    }
    before = (root / "project.hcut").read_bytes()
    for script, (code, hint) in cases.items():
        r = run("# comment\n" + script)
        assert (r["status"], r["code"], r["line"]) == ("error", code, 2), r
        assert hint is None or hint in r["suggestions"], r
        assert r["hint"]
    assert (root / "project.hcut").read_bytes() == before
    assert ok("SET title SCALE 30")["warnings"][0]["code"] == "unusual_value"
    assert run("# note\nUNDO\n\n")["status"] == "ok"


def test_dry_run_and_revision(root):
    first = ok(BASE)["revision"]
    before = (root / "project.hcut").read_bytes()
    r = ok("SET title X .2\nSHAPE add circle AS dot\nEXPORT a.mp4", dry_run=True)
    assert r["diff"]["changed"]["title"]["x"] == [None, 0.2]
    assert r["diff"]["added"] == ["dot"] and r["results"][0]["would_write"] == "a.mp4"
    assert (root / "project.hcut").read_bytes() == before
    assert not (root / "out/a.mp4").exists()
    assert ok("SET title X .3", expect_revision=first)["revision"] == first + 1
    assert run("SET title X .4", expect_revision=first)["code"] == "revision_conflict"
    a = ok("SHAPE add star AS s1", request_id="abc")
    b = ok("SHAPE add star AS s1", request_id="abc")
    assert b["replayed"] and a["revision"] == b["revision"]


def test_selective_state(root):
    ok(
        BASE
        + "\n"
        + "\n".join(f"SHAPE add circle AS c{i} AT {i} DUR 1" for i in range(12))
    )
    page = ok("INSPECT timeline --compact --kind shape --limit 5 --offset 5")[
        "results"
    ][0]
    assert list(page["clips"]) == [f"c{i}" for i in range(5, 10)]
    assert page["page"] == dict(total=12, offset=5, returned=5, next_offset=10)
    part = ok("INSPECT timeline --compact --range 3.5 4.5")["results"][0]["clips"]
    assert set(part) == {"c3", "c4"}
    full = len(json.dumps(ok("INSPECT timeline")["results"][0]))
    assert len(json.dumps(ok("INSPECT timeline --compact")["results"][0])) < full / 2


def test_structure_queries(root):
    ok("""PROJECT new Gaps 320x180 24fps
SHAPE add circle AS a AT 1 DUR 1
SHAPE add circle AS b AT 3 DUR 2
SHAPE add circle AS c AT 4 DUR 2
SNAPSHOT start
SET a X .2""")
    r = ok("INSPECT gaps\nINSPECT overlaps\nINSPECT conflicts\nINSPECT diff start")[
        "results"
    ]
    picture = [(g["start"], g["end"]) for g in r[0]["gaps"] if g["scope"] == "picture"]
    assert picture == [(0, 1), (2, 3)]
    assert r[1]["overlaps"] == [dict(track="V1", clips=["b", "c"], start=4, end=5)]
    assert r[3]["changed"] == {"a": {"x": [None, 0.2]}}


def test_catalogue_matches_implementation(root):
    from dsl.parser import BOOL, NUM, STR

    missing = {*NUM, *BOOL, *STR} - set(PROPERTIES) - {"cycle"}
    assert missing <= {"radial"} or not missing, missing
    top = ok("HELP")["results"][0]
    assert top["protocol"] == 3 and "available" in top
    assert len(json.dumps(top)) < 9000  # Discovery must stay cheap
    assert ok("HELP blur")["results"][0]["property"]["blur"]["unit"] == "pixels"
    for c in COMMANDS:
        assert c["command"].split()[0].lower() in VERBS
        assert c["example"].split()[0] == c["command"].split()[0], c


def test_recovery_from_damage(root):
    ok(BASE)
    ok("SET title X .4")
    state = root / "project.hcut"
    good = json.loads(state.read_text(encoding="utf8"))
    assert good["schema"] == store.SCHEMA and store.backups(root)
    state.write_text('{"current": {"cl', encoding="utf8")
    r = run("INSPECT timeline")
    assert r["code"] == "corrupt_project" and "PROJECT recover" in r["hint"]
    r = ok("PROJECT recover")
    assert r["recovered_from"].startswith("project-")
    assert "title" in ok("INSPECT timeline")["results"][0]["clips"]
    assert list(root.glob("project-damaged-*"))
    good["schema"] = 99
    state.write_text(json.dumps(good), encoding="utf8")
    assert "newer" in run("INSPECT timeline")["error"]


def test_old_projects_migrate(root):
    """A 0.2 database has no schema or revision fields."""
    ok(BASE)
    state = root / "project.hcut"
    db = json.loads(state.read_text(encoding="utf8"))
    for k in ("schema", "revision"):
        del db[k]
    state.write_text(json.dumps(db), encoding="utf8")
    ok("SET title X .1")
    assert json.loads(state.read_text(encoding="utf8"))["schema"] == store.SCHEMA


def test_replace_waits_for_reader(root):
    target, source = root / "a.txt", root / "b.txt"
    target.write_text("old")
    source.write_text("new")
    handle = target.open()
    threading.Timer(0.3, handle.close).start()
    store.replace(source, target)
    assert target.read_text() == "new"


def test_relink_and_keyframe_clear(root):
    for name, d in (("a", 2), ("b", 3), ("short", 1)):
        ff(
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=160x90:r=24:d={d}",
            root / f"assets/{name}.mp4",
        )
    ok("PROJECT new R 160x90 24fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS c")
    ok("RELINK raw b.mp4")
    assert (
        ok("INSPECT timeline")["results"][0]["assets"]["raw"]["path"] == "assets/b.mp4"
    )
    assert run("RELINK raw short.mp4")["status"] == "error"
    ok("KEYFRAME set c.scale AT 0 VALUE 1 -> AT 1 VALUE 2\nKEYFRAME clear c.scale")
    assert ok("INSPECT timeline")["results"][0]["clips"]["c"]["keys"] == {}


def test_jobs_run_beside_edits(root):
    from interfaces.api_server import app

    ok("PROJECT new Job 640x360 30fps\nTEXT add Wait AS t DUR 8 SIZE 60 STYLE wave")
    with TestClient(app) as c:
        job = c.post("/jobs", json={"command": "EXPORT job.mp4"})
        assert job.status_code == 202, job.text
        key = job.json()["id"]
        t = time.perf_counter()
        assert run("SET t X .4")["status"] == "ok"
        assert time.perf_counter() - t < 3
        for _ in range(400):
            row = c.get("/jobs/" + key).json()
            if row["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert row["status"] == "done" and row["frames_done"] == 240, row
        check = ok("VERIFY job.mp4")["results"][0]
        assert check["ok"] and check["frames"] == 240 and check["color"] == [1, 1, 1]
        key = c.post("/jobs", json={"command": "EXPORT gone.mp4 1080p"}).json()["id"]
        c.delete("/jobs/" + key)
        for _ in range(200):
            row = c.get("/jobs/" + key).json()
            if row["status"] == "cancelled":
                break
            time.sleep(0.05)
        assert row["status"] == "cancelled" and not (root / "out/gone.mp4").exists()
        assert c.post("/jobs", json={"command": "SET t X 1"}).status_code == 400
        assert c.get("/capabilities?topic=SET").json()["commands"]


def test_server_input_handling(root, monkeypatch):
    from interfaces import api_server

    with TestClient(api_server.app) as c:
        with c.websocket_connect("/ws") as ws:
            ws.send_text("not json")
            assert ws.receive_json()["code"] == "bad_request"
            ws.send_json({"script": "INSPECT gaps"})
            assert ws.receive_json()["status"] == "ok"
        monkeypatch.setattr(api_server, "MAX_UPLOAD", 10)
        r = c.post("/upload", files={"file": ("big.srt", b"x" * 100)})
        assert r.status_code == 413 and not (root / "assets/big.srt").exists()
        assert not list((root / "cache").glob("upload-*"))
        for name in ("../x.srt", "a.exe", "..\\x.srt"):
            assert c.post("/upload", files={"file": (name, b"1")}).status_code in (
                400,
                409,
            )
        assert c.get("/out/..%2fproject.hcut").status_code in (400, 404)
        assert c.get("/library").headers["x-content-type-options"] == "nosniff"
        r = c.get("/library", headers={"Origin": "http://evil.example"})
        assert r.status_code == 403


def test_sdk(root, tmp_path):
    from hypercut_sdk import HyperCut, HyperCutError

    source = tmp_path / "elsewhere"
    source.mkdir()
    ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=2", source / "intro clip.mp4")
    with HyperCut(workspace=root) as e:
        e.create_project("SDK", 320, 180, 24)
        with e.batch() as result:
            e.import_asset(source / "intro clip.mp4", asset_id="intro")
            shot = e.add_clip("intro", start=0)
            text = e.add_text(
                'It\'s "quoted" #1', start=0.5, duration=1, size=24, id="t1"
            )
            e.animate(text, "scale", [(0, 1), (0.5, 1.2, "ease-out")])
        assert result["status"] == "ok"
        e.undo()
        assert e.state()["clips"] == {}
        e.redo()
        assert e.state()["clips"]["t1"]["text"] == 'It\'s "quoted" #1'
        assert e.state()["clips"][shot]["end"] == 2
        path = e.export("final.mp4")
        with av.open(str(path)) as f:
            assert len(list(f.decode(video=0))) == 48
        assert e.verify("final.mp4")["ok"]
        with pytest.raises(HyperCutError) as err:
            e.set("missing", x=1)
        assert err.value.code == "not_found"


def test_interchange(root):
    ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=4", root / "assets/a.mp4")
    ok("""PROJECT new Cut 160x90 24fps
IMPORT a.mp4 AS raw
CLIP add raw AS one IN 1 OUT 2
CLIP add raw AS two AT 2 IN 0 OUT 2
SPEED set two 2
MARKER hit AT 1
EXPORT cut.otio
EXPORT cut.edl""")
    doc = json.loads((root / "out/cut.otio").read_text())
    a, gap, b = doc["tracks"]["children"][0]["children"]
    assert a["source_range"]["start_time"]["value"] == 24
    assert (
        gap["OTIO_SCHEMA"] == "Gap.1" and gap["source_range"]["duration"]["value"] == 24
    )
    assert b["effects"][0]["time_scalar"] == 2
    lines = (root / "out/cut.edl").read_text().splitlines()
    assert "00:00:01:00 00:00:02:00 00:00:00:00 00:00:01:00" in lines[3]


def test_trim_extends_into_unused_source(root):
    ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=6", root / "assets/a.mp4")
    ok("""PROJECT new T 160x90 24fps
IMPORT a.mp4 AS raw
CLIP add raw AS c AT 3 IN 2 OUT 4
KEYFRAME set c.x AT 0 VALUE .2 -> AT 1 VALUE .8""")
    from engine import store as s
    from engine.render import Renderer

    def shot(t):
        return np.array(
            Renderer(s.load(root / "project.hcut")["current"], root).frame(t)
        )

    before = shot(3.5)
    ok("CLIP trim c 2 6")
    c = ok("INSPECT timeline")["results"][0]["clips"]["c"]
    assert (c["at"], c["dur"], c["in"], c["length"]) == (2, 4, 1, 4)
    assert np.array_equal(before, shot(3.5))  # The same source frame and position
    r = run("CLIP trim c 0 6")
    assert "1.000s before and 1.000s after" in r["error"]


def test_natural_times(root):
    ok(BASE + "\nMARKER hit AT 12f\nSHAPE add circle AS d AT hit DUR 6f")
    c = ok("INSPECT timeline")["results"][0]["clips"]["d"]
    assert (c["at"], c["dur"]) == (0.5, 0.25)
    assert "45f" in run("SHAPE add circle AT soon")["error"]
    r = run("SET title SIZE 10,20")
    assert (
        r["code"] == "invalid_value"
        and r["error"] == "SIZE expects one number, got '10,20'"
    )


def test_dur_without_out_warns_about_speed(root):
    ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=4", root / "assets/a.mp4")
    r = ok("PROJECT new T 160x90 24fps\nIMPORT a.mp4 AS raw\nCLIP add raw DUR 2 AS c")
    assert r["warnings"][0]["code"] == "speed_changed"
    assert not ok("CLIP add raw OUT 2 AT 5 AS d")["warnings"]


def test_renamed_playlists_are_refused(root):
    ff("-f", "lavfi", "-i", "testsrc2=s=64x64:d=1", root / "assets/real.mp4")
    (root / "assets/list.mp4").write_text("ffconcat version 1.0\nfile 'real.mp4'\n")
    (root / "assets/hls.mp4").write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nreal.mp4\n#EXT-X-ENDLIST\n"
    )
    ok("PROJECT new P 64x64 24fps\nIMPORT real.mp4 AS real")
    for name in ("list", "hls"):
        assert run(f"IMPORT {name}.mp4 AS {name}")["status"] == "error"


def test_verify_in_the_exporting_batch(root):
    r = ok(BASE + "\nEXPORT a.mp4\nVERIFY a.mp4")
    assert r["results"][-1]["ok"] and r["results"][-1]["frames"] == 48


def test_piped_text_is_utf8(root):
    script = (BASE + '\nTEXT add "नमस्ते 你好" AS w').encode()
    for name, args in (("launcher.py", ["cli"]), ("hypercut.py", [])):
        r = subprocess.run([sys.executable, name, *args], input=script, capture_output=True)
        assert r.returncode == 0, r.stderr[-500:]
        clips = ok("INSPECT timeline")["results"][0]["clips"]
        assert clips["w"]["text"] == "नमस्ते 你好"
