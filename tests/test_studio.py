"""Integration tests for the 0.2 timeline, effects, model and codec paths."""

from pathlib import Path
import json
import av, cv2 as cv, numpy as np, pytest, pysubs2
from engine.model import folder, ff, seconds, project
from engine.revisions import recover
from engine.audio import mix
from engine.visual import grade
from dsl.runner import run
from perception.index import transcript


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return folder()


def ok(script):
    result = run(script)
    assert result["status"] == "ok", result
    return result


def state():
    return ok("INSPECT timeline")["results"][0]


def movie(root):
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=30:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=f=997:d=2",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        root / "assets/video.mp4",
    )
    ok("PROJECT new Video 160x90 30fps\nIMPORT video.mp4 AS src\nCLIP add src AS a")


def test_rates(root):
    p = project(fps="29.97fps")
    assert abs(seconds("01:00:00;00", p) * p["fps"] - 107892) < 1e-6
    assert seconds("00:01:00;02", p) == pytest.approx(1800 / p["fps"])
    with pytest.raises(ValueError):
        seconds("00:01:00;00", p)
    ok("PROJECT new Film 160x90 24000/1001fps\nTEXT add Film DUR f:12\nEXPORT rate.mp4")
    with av.open(str(root / "out/rate.mp4")) as f:
        assert str(f.streams.video[0].average_rate) == "24000/1001"
        assert len(list(f.decode(video=0))) == 12


def test_links_delta_and_recovery(root):
    movie(root)
    ok("CLIP extract a AS sound\nCLIP split a AT 1 AS b")
    assert state()["clips"]["sound_R"]["at"] == 1
    ok("CLIP trim b 1.1 1.9")
    assert state()["clips"]["sound_R"]["dur"] == pytest.approx(0.8)
    ok("CLIP lift b")
    assert set(state()["clips"]) == {"a", "sound"}
    ok("UNDO")
    assert len(state()["clips"]) == 4
    ok("REDO")
    assert len(state()["clips"]) == 2
    assert "delta_v1" in json.loads((root / "project.hcut").read_text())["undo"][-1]
    stage = root / ".publish"
    (stage / "out").mkdir(parents=True)
    (stage / "out/ok.txt").write_text("recover")
    (stage / "manifest.json").write_text('["out/ok.txt"]')
    recover(root)
    assert (root / "out/ok.txt").read_text() == "recover"


def test_join(root):
    ok("""PROJECT new Join 160x90 24fps
SHAPE add rectangle AS first MW 1 MH 1 COLOR #ff0000 DUR 1
SHAPE add rectangle AS second MW 1 MH 1 COLOR #0000ff AT .5 DUR 1""")
    ok("""JOIN first second dissolve AS joint
FRAME .75 blend.png""")
    im = cv.imread(str(root / "out/blend.png"))
    assert np.max(abs(im[40, 40].astype(int) - [128, 0, 128])) <= 1
    ok("UNDO")
    ok("COMPOUND group ON V1 first second\nNESTED group SET second opacity .25")
    assert state()["clips"]["group"]["sequence"]["clips"]["second"]["opacity"] == 0.25


def test_angles(root):
    movie(root)
    ff(
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:r=30:d=2",
        "-c:v",
        "libx264",
        root / "assets/b.mp4",
    )
    ok("""IMPORT b.mp4 AS camera
MULTICAM a camera AT 1
CROP a 1:1
FRAME f:35 blue.png
WAVEFORM add src ON T1 AS wave
FRAME 1 waveform.png
SHEET 0 2 sheet.png --motion""")
    blue = cv.imread(str(root / "out/blue.png"))
    assert blue[40, 80, 0] > 230 and blue[40, 5, 0] < 50
    assert (
        np.mean(abs(cv.imread(str(root / "out/waveform.png")).astype(float) - blue)) > 5
    )


def test_mask_stack_and_lut(root):
    ok("""PROJECT new Masks 160x90 30fps
SHAPE add rectangle ON V1 AS plate MW 1 MH 1
MASK stack plate subtract SHAPE circle RADIUS .2
MASK stack plate intersect SHAPE bezier POINTS '[[0,0],[0,1],[1,1],[1,0]]'
EFFECT plate lens 3
FRAME 0 mask.png""")
    im = cv.imread(str(root / "out/mask.png"))
    assert im[45, 80, 0] < 60 and im[15, 80, 0] > 200
    (root / "luts/test.cube").write_text(
        "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\nLUT_3D_SIZE 2\n"
        + "".join(f"{i % 2} {(i // 2) % 2} {i // 4}\n" for i in range(8))
    )
    result = grade(np.ones((2, 2, 3), np.float32), {"lut": "test.cube"}, 0, root)
    assert np.allclose(result, 0.5)


def test_type_and_ass(root):
    cv.imwrite(str(root / "assets/fill.png"), np.full((10, 10, 3), 200, np.uint8))
    ok("""PROJECT new Type 480x270 24fps
TEXT add "Cut مرحبا 123" AS txt SIZE 32 INNER #ff00ff TEXTURE fill.png STYLE bounce TILTY 12 DEPTH 3 PATH '[[0.1,0.6],[0.3,0.2],[0.6,0.9],[0.9,0.5]]'
FRAME .5 shaped.png""")
    assert cv.imread(str(root / "out/shaped.png")).std() > 8
    doc = pysubs2.SSAFile()
    doc.styles["Label"] = pysubs2.SSAStyle(fontname="Arial", fontsize=47, bold=True)
    doc.append(pysubs2.SSAEvent(start=10, end=2000, style="Label", text=r"{\i1}Demo"))
    doc.save(str(root / "assets/sub.ass"))
    ok(
        "PROJECT new ASS 320x180 24fps\nCAPTIONS import sub.ass\nCAPTIONS export end.ass"
    )
    saved = pysubs2.load(str(root / "out/end.ass"))
    assert saved[0].text == doc[0].text and saved.styles["Label"].fontsize == 47


def test_gpu(root):
    if not cv.ocl.useOpenCL():
        pytest.skip("No OpenCL backend")
    ok(
        "PROJECT new GPU 320x180 24fps\nSHAPE add circle AS shape OPACITY .75\nTEXT add Test SIZE 28\nFRAME 0 cpu.png\nPROJECT gpu on\nFRAME 0 gpu.png"
    )
    diff = cv.absdiff(
        *(cv.imread(str(root / "out" / f)) for f in ("cpu.png", "gpu.png"))
    )
    assert diff.max() <= 2


def test_spectral(root):
    movie(root)
    ok(
        "SPEED curve a PRESET hero\nSET a PRESERVE on\nAUDIO dsp a vocals .5\nAUDIO dsp a formant 1"
    )
    y = mix(state(), root, 0, 2)
    assert y.shape == (96000, 2) and np.isfinite(y).all()
    data = y[12000:84000, 0]
    peak = np.argmax(abs(np.fft.rfft(data))) * 48000 / len(data)
    assert abs(peak - 997) < 10


@pytest.mark.parametrize("codec", ["h265", "av1", "h265 PQ"])
def test_delivery(root, codec):
    ok(
        "PROJECT new Delivery 160x90 24fps\nSHAPE add circle DUR f:4\nEXPORT clip.mp4 "
        + codec
    )
    with av.open(str(root / "out/clip.mp4")) as f:
        frames = list(f.decode(video=0))
        assert len(frames) == 4
        if "PQ" in codec:
            assert int(frames[0].color_trc) == 16
            assert "10" in frames[0].format.name


def test_lottie(root):
    data = {
        "v": "5.7.4",
        "fr": 24,
        "ip": 0,
        "op": 24,
        "w": 160,
        "h": 90,
        "layers": [
            {
                "ty": 1,
                "ind": 1,
                "sw": 160,
                "sh": 90,
                "sc": "#23ff56",
                "ip": 0,
                "op": 24,
                "st": 0,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [0, 0, 0]},
                    "a": {"a": 0, "k": [0, 0, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]},
                },
            }
        ],
    }
    (root / "assets/vector.json").write_text(json.dumps(data))
    ok(
        "PROJECT new Animation 160x90 24fps\nLOTTIE add vector.json AS icon\nFRAME .25 frame.png"
    )
    assert cv.imread(str(root / "out/frame.png"))[40, 50, 1] > 200


def test_models(root):
    if not Path("build/models/u2netp.onnx").is_file():
        pytest.skip("Run packaging/models.py")
    movie(root)
    ok("SET a CUTOUT on\nFRAME 0 removed.png")
    ff("-f", "lavfi", "-i", "anullsrc=r=48000", "-t", "1", root / "assets/quiet.wav")
    assert transcript(root / "assets/quiet.wav") == []
    if Path("build/jfk.flac").exists():
        speech = transcript("build/jfk.flac", speakers=1)
        assert "country" in str(speech).lower() and speech[0]["speaker_group"] == 1
