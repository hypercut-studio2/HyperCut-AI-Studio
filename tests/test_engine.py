import shutil
from pathlib import Path
import av, numpy as np, pytest
from engine.model import ff, folder, ease
from engine.audio import pcm, mix
from engine.render import Reader
from dsl.runner import run


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=24:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=997:sample_rate=48000:duration=2",
        "-c:v",
        "libx264",
        "-g",
        36,
        "-c:a",
        "aac",
        root / "assets/test.mp4",
    )
    font = next(
        Path(s)
        for s in (
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        )
        if Path(s).exists()
    )
    shutil.copy(font, root / "fonts/Custom.ttf")
    return root


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


BASE = """PROJECT new Promo 320x180 24fps
IMPORT test.mp4 AS raw
CLIP add raw ON V1 AT 0 IN 0 OUT 2 AS main"""


def test_e2e(home):
    result = ok(
        BASE
        + """
CLIP split main AT f:24 AS second
SPEED curve second PRESET hero HYPERFRAME optical_flow
KEYFRAME set main.scale AT f:0 VALUE 1 -> AT f:20 VALUE 1.15 EASE bezier(0.22, 1, 0.36, 1)
TRANSITION second in whip .3s
COLOR hsl main CHANNEL orange SAT +25 LUM +10
MASK add second SHAPE circle CENTER 50%,50% RADIUS 43% FEATHER 5px
TEXT add "HYPER DETAIL" AS title ON T1 AT 250ms DUR 1.5s FONT Custom.ttf SIZE 23 STROKE #000000 2px SHADOW 0,3,3,#000000aa POS 50%,70% ANIM_IN pop WORD_HIGHLIGHT #ffcc22
CLIP add raw AS bed ON A1 AT 0 DUR 2
AUDIO duck bed UNDER main -14dB ATTACK 120ms RELEASE 400ms
AUDIO dsp bed eq 500,1,-3
INSPECT video raw --motion --beats
FRAME f:12 check.png
SHEET 0 2 strip.png
PREVIEW clip f:6 f:18 24fps 160x90
EXPORT out/final.mp4 24fps H264 HIGH
INSPECT timeline"""
    )
    index = result["results"][0]
    assert len(index["frame_energy"]) == 48 and len(index["motion"]) == 8
    p = result["results"][-1]
    y = mix(p, home, 0, 2)
    p["clips"]["bed"].pop("duck")
    assert y[24000:44000].std() < mix(p, home, 0, 2)[24000:44000].std() * 0.8
    for file, count in [
        (home / "out/final.mp4", 48),
        (next((home / "out").glob("review*")), 12),
    ]:
        with av.open(str(file)) as f:
            assert len(f.streams.audio) == len(f.streams.video) == 1
            frames = list(f.decode(video=0))
            assert len(frames) == count
            assert all(not frame.is_corrupt for frame in frames)
            assert np.std(frames[10].to_ndarray(format="rgb24")) > 20
            assert abs(float(frames[-1].time) - (count - 1) / 24) < 1e-5
        data = pcm(file)
        assert abs(len(data) - count * 2000) < 1024 and data.std() > 0.01


def test_transaction(home):
    ok(BASE)
    state = (home / "project.hcut").read_bytes()
    bad = run("CLIP split main AT f:4\nFRAME 0 fail.png\nSET missing x 3")
    assert (
        bad["line"] == 3
        and state == (home / "project.hcut").read_bytes()
        and not (home / "out/fail.png").exists()
    )
    ok("CLIP split main AT 00:00:01:00\nCLIP ripple main")
    assert ok("UNDO")["new_duration"] == 2
    assert ok("REDO")["new_duration"] == 1
    assert ok("INSPECT timeline")["results"][0]["clips"]["main_R"]["offset"] == 1


def test_decode(home):
    path = home / "assets/test.mp4"
    with av.open(str(path)) as f:
        frames = [v.to_ndarray(format="rgba") for v in f.decode(video=0)]
    r = Reader(path)
    for i in (41, 12, 13, 0, 47):
        assert np.array_equal(frames[i], r.read(i / 24))
    mid = r.read(10.5 / 24, True)
    assert not any(np.array_equal(mid, a) for a in frames[10:12])
    r.file.close()
    assert 0.7 < ease(0.5, "bezier(0.22,1,0.36,1)") < 1
