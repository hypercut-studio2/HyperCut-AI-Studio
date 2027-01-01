"""Perception and quality checks against media whose answers are known."""

import json
import cv2 as cv, numpy as np, pytest
from dsl.runner import run
from engine.audio import RATE
from engine.model import ff, folder


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def codes(r):
    return {i["code"] for i in r["results"][-1]["issues"]}


def write(path, frames, fps=30, sound=None):
    h, w = frames[0].shape[:2]
    raw = path.with_suffix(".raw")
    raw.write_bytes(b"".join(f.tobytes() for f in frames))
    a = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        raw,
    ]
    if sound is not None:
        pcm = path.with_suffix(".pcm")
        pcm.write_bytes(np.float32(sound).tobytes())
        a += ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", pcm]
    ff(*a, "-crf", "14", "-pix_fmt", "yuv420p", path)


def textured(seed, w=320, h=180):
    r = np.random.default_rng(seed)
    a = cv.resize(
        np.uint8(r.integers(40, 215, (18, 32, 3))),
        (w + 200, h + 100),
        interpolation=cv.INTER_CUBIC,
    )
    return a


def test_events_match_known_cut_pan_and_hit(root):
    one, two = textured(1), textured(2)
    frames = [one[:180, :320] for _ in range(30)] + [
        two[20:200, 3 * i : 3 * i + 320] for i in range(45)
    ]
    t = np.arange(int(2.5 * RATE)) / RATE
    sound = (
        0.8
        * np.exp(-np.maximum(0, t - 1.5) * 25)
        * (t >= 1.5)
        * np.sin(2 * np.pi * 180 * t)
    )
    write(root / "assets/a.mp4", frames, sound=sound)
    ok("PROJECT new E 320x180 30fps\nIMPORT a.mp4 AS raw")
    data = ok("INSPECT video raw")["results"][0]
    assert any(abs(c - 1.0) < 0.07 for c in [s["start"] for s in data["shots"]][1:]), (
        data["shots"]
    )
    r = ok("INSPECT events raw")["results"][0]
    text = json.dumps(r)
    assert any(abs(e["t"] - 1.5) < 0.06 for e in r["audio_impacts"]), text[:800]
    pan = ok('INSPECT search raw "camera pan"')["results"][0]
    assert pan["results"] and 0.9 < pan["results"][0]["start"] < 2.4, pan
    loud = ok('INSPECT search raw "loud impact"')["results"][0]
    assert loud["results"][0]["start"] <= 1.5 <= loud["results"][0]["end"], loud


def test_search_says_when_unsupported(root):
    write(root / "assets/a.mp4", [textured(1)[:180, :320]] * 20)
    ok("PROJECT new E 320x180 30fps\nIMPORT a.mp4 AS raw")
    r = ok('INSPECT search raw "melancholy nostalgia"')["results"][0]
    assert not r["results"] and r.get("note"), r


def test_safe_zone_avoids_detail(root):
    a = np.full((180, 320, 3), 30, np.uint8)
    a[110:] = np.random.default_rng(1).integers(0, 255, (70, 320, 3), np.uint8)
    write(root / "assets/a.mp4", [a] * 30)
    ok("PROJECT new E 320x180 30fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS c")
    zones = ok("INSPECT safezones timeline 0 1")["results"][0]["zones"]
    assert zones[0]["zone"].startswith("upper") and "lower" in zones[-1]["zone"]
    assert zones[0]["text_color"] == "#ffffff"


def test_quality_finds_each_defect_and_clean_passes(root):
    still = textured(3)[:180, :320]
    frames = [textured(3)[10:190, 2 * i : 2 * i + 320] for i in range(45)] + [
        np.zeros_like(still)
    ] * 30
    t = np.arange(int(2.5 * RATE)) / RATE
    write(root / "assets/a.mp4", frames, sound=0.3 * np.sin(2 * np.pi * 220 * t))
    ok("PROJECT new Q 320x180 30fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS c OUT 1.4")
    clean = ok("QUALITY")["results"][0]
    assert not [i for i in clean["issues"] if i["severity"] != "info"], clean["issues"]
    ok("CLIP trim c 0 2.5")
    assert "black_frames" in {c for c in codes(ok("QUALITY"))} or any(
        "black" in c for c in codes(ok("QUALITY"))
    )
    ok("SET c VOLUME 9")
    assert any("clip" in c or "peak" in c or "loud" in c for c in codes(ok("QUALITY")))
    ok(
        'TEXT add "A very long caption line" ON T1 AT 0 DUR 1 AS t1 SIZE 40 POS .95,.5\nTEXT add Other ON T1 AT .5 DUR 1 AS t2 SIZE 20'
    )
    found = codes(ok("QUALITY --static"))
    assert "overlapping_captions" in found and any(
        "text" in c or "canvas" in c for c in found - {"overlapping_captions"}
    ), found
    fixed = ok("QUALITY fix")["results"][0]["fixed"]
    assert fixed and "overlapping_captions" not in codes(ok("QUALITY --static"))
    (root / "assets/a.mp4").unlink()
    assert "missing_asset" in codes(ok("QUALITY --static"))


def test_timeline_analysis_reuses_unchanged_sections(root):
    write(root / "assets/a.mp4", [textured(4)[10:190, i : i + 320] for i in range(180)])
    ok("PROJECT new C 320x180 30fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS c")
    first = ok("INSPECT video timeline")["results"][0]["analysis"]
    ok("TEXT add Late AT 5 DUR .5 SIZE 30")
    second = ok("INSPECT video timeline")["results"][0]["analysis"]
    assert (
        first["reused"] == 0
        and second["rendered"] == 1
        and second["reused"] == first["rendered"] - 1
    ), (first, second)


def test_verify_reports_wrong_media(root):
    ok("PROJECT new V 320x180 30fps\nSHAPE add circle AS c DUR 2 COLOR #ff0000")
    ok("EXPORT good.mp4")
    assert ok("VERIFY good.mp4")["results"][0]["ok"]
    ff("-i", root / "out/good.mp4", "-t", "1", "-c", "copy", root / "out/short.mp4")
    assert not ok("VERIFY short.mp4")["results"][0]["ok"]


def test_mcp_vision_and_background_measurement(root):
    from interfaces import mcp_server as m
    from engine.jobs import JOBS

    ok("PROJECT new M 320x180 30fps\nSHAPE add circle AS c DUR 1 COLOR #ff0000")
    image, url = m.inspect_frame("0.5")
    a = cv.imdecode(np.frombuffer(image.data, np.uint8), 1)
    assert (
        a.shape == (180, 320, 3)
        and a[90, 160, 2] > 200
        and url == "/out/review-frame.png"
    )
    assert m.contact_sheet("0", "1")[0].data
    assert m.asset_list()["status"] == "ok"
    assert m.render_export("INSPECT gaps")["code"] == "syntax"
    job = m.render_export("INSPECT video timeline")["job"]
    row = JOBS.wait(job["id"], 60)
    assert row["status"] == "done" and row["result"]["media"][
        "duration"
    ] == pytest.approx(1)
    with pytest.raises(ValueError, match="Unknown time"):
        m.inspect_frame("nowhere")


@pytest.mark.parametrize("bars", ["pad=180:320:0:109", "pad=640:180:160:0"])
def test_cuts_between_black_bars(tmp_path, bars):
    from engine.model import ff
    from perception.index import analyze

    path = tmp_path / "v.mp4"
    size = "s=180x102" if "320" in bars else "s=320x180"
    ff(
        *("-f", "lavfi", "-i", f"testsrc2={size}:r=24:d=2"),
        *("-f", "lavfi", "-i", f"smptebars={size}:r=24:d=2"),
        *("-filter_complex", f"concat=n=2:v=1,{bars}", path),
    )
    assert [round(s["start"], 2) for s in analyze(path)["shots"]] == [0, 2]


def test_a_moving_shape_between_bars_is_not_a_cut(root):
    ok(
        "PROJECT new t 320x180 24fps\nSHAPE add rectangle ON V1 AT 0 DUR 2 AS s SCALE 0.3\nKEYFRAME set s.x AT 0 VALUE 0.1 -> AT 0.4 VALUE 0.9 -> AT 0.8 VALUE 0.1"
    )
    assert len(ok("INSPECT video timeline")["results"][0]["shots"]) == 1
