from pathlib import Path
import numpy as np
import cv2 as cv
import av
import pytest
from engine.model import folder, ff
from engine.export import encoder
from engine.render import Renderer
from engine.audio import pcm
from dsl.runner import run


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(batch):
    r = run(batch)
    assert r["status"] == "ok", r
    return r


def test_vfr_reverse(home):
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=30:d=2",
        "-vf",
        "select='if(lt(t,1),not(mod(n,3)),1)'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        home / "assets/vfr.mp4",
    )
    with av.open(str(home / "assets/vfr.mp4")) as f:
        frames = [
            (float(frame.time), frame.to_ndarray(format="rgb24"))
            for frame in f.decode(video=0)
        ]
    assert len(set(round(b[0] - a[0], 4) for a, b in zip(frames, frames[1:]))) > 1
    p = ok(
        "PROJECT new VFR 160x90 30fps\nIMPORT vfr.mp4 AS raw\nCLIP add raw AS x OUT 2\nCLIP reverse x\nINSPECT timeline"
    )["results"][0]
    renderer = Renderer(p, home)
    try:
        for n in [0, 5, 29, 30, 45, 58]:
            t = 2 - n / 30 - 1e-6
            expected = next(pixels for pts, pixels in reversed(frames) if pts <= t)
            assert np.array_equal(renderer.frame(n / 30)[:, :, :3], expected)
    finally:
        renderer.close()


def test_disk_mix_boundary(home):
    ff(
        "-f",
        "lavfi",
        "-i",
        "sine=f=731:r=48000:d=17",
        "-c:a",
        "pcm_s16le",
        home / "assets/check.wav",
    )
    ok(
        "PROJECT new Check 160x90 30fps\nIMPORT check.wav AS raw\nCLIP add raw ON A1 AS sound\nEXPORT output.wav"
    )
    a, b = pcm(home / "assets/check.wav"), pcm(home / "out/output.wav")
    assert len(a) == len(b) == 17 * 48000
    assert np.max(abs(a - b)) < 0.0001


def test_accelerator_selection(home):
    selected = encoder("h264", 320, 180)
    assert selected in (
        "libx264",
        "h264_qsv",
        "h264_nvenc",
        "h264_vaapi",
        "h264_videotoolbox",
    )
    ok(
        "PROJECT new Video 320x180 24fps\nSHAPE add circle DUR .25\nEXPORT hardware.mp4 HW"
    )
    with av.open(str(home / "out/hardware.mp4")) as f:
        assert len(list(f.decode(video=0))) == 6


def test_rife(home):
    if not Path("build/models/rife49.onnx").is_file():
        pytest.skip("Run packaging/models.py first")
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=24:d=1",
        "-c:v",
        "libx264",
        home / "assets/a.mp4",
    )
    ok(
        "PROJECT new Rife 160x90 24fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS x RIFE rife49.onnx\nFRAME f:6 a.png\nFRAME f:6.5 half.png\nFRAME f:7 b.png"
    )
    a, h, b = [
        cv.imread(str(home / "out" / name)) for name in ["a.png", "half.png", "b.png"]
    ]
    assert min(cv.absdiff(a, h).mean(), cv.absdiff(h, b).mean()) > 0.1
    assert h.std() > 30


def test_keyed_mattes_and_validation(home):
    ok("""PROJECT new Mask 160x90 24fps
SHAPE add rectangle AS card MW 1 MH 1
MASK stack card subtract SHAPE circle RADIUS .2
KEYFRAME set card.mask0.mx AT 0 VALUE .1 -> AT 1 VALUE .8
FRAME 0 a.png
FRAME 1 b.png""")
    a, b = [cv.imread(str(home / "out" / name)) for name in ["a.png", "b.png"]]
    assert a[45, 16, 0] < 50 and b[45, 16, 0] > 200
    for bad in (
        "SET card CROP .1,.2,.1,.5",
        "SET card COLOR #zzzzzz",
        "SET card STYLE absent",
    ):
        assert run(bad)["status"] == "error"


def test_object_paths(home):
    if (
        not Path("build/people.png").is_file()
        or not Path("build/models/yolox.onnx").is_file()
    ):
        pytest.skip("Requires OpenCV basketball1.png and YOLOX")
    ff(
        "-loop",
        "1",
        "-i",
        "build/people.png",
        "-t",
        "0.75",
        "-r",
        8,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        home / "assets/scene.mp4",
    )
    result = ok(
        "PROJECT new Objects 120x180 8fps\nIMPORT scene.mp4 AS scene\nINSPECT video scene --objects"
    )
    data = result["results"][0]
    people = [o for o in data["objects"] if o["label"] == "person"]
    assert len(people) >= 4 and len({o["id"] for o in people}) < len(people)
    assert np.max(data["object_heatmap"]) > 1
    result = ok("CLIP add scene AS clip\nREFRAME clip person\nINSPECT timeline")
    assert len(result["results"][0]["clips"]["clip"]["keys"]["framecenter"]) == 6
