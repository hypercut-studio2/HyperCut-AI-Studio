import numpy as np, pytest, av
from engine.model import folder, ff
from dsl.runner import run
from engine.visual import BLENDS, EFFECTS, SHAPES, grade, blend, matte
from engine.render import ANIMS, transition
from engine.audio import pcm


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(text):
    r = run(text)
    assert r["status"] == "ok", r
    return r


def test_nested(root):
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=24:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=f=997:d=1",
        "-af",
        "volume=enable='between(t,0.25,0.75)':volume=0",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        root / "assets/source.mp4",
    )
    r = ok("""PROJECT new Edit 160x90 24fps
IMPORT source.mp4 AS src
CLIP add src AS shot ON V1
STABILIZE shot
DESILENCE shot 30ms
INSPECT timeline""")
    assert 0.45 < r["new_duration"] < 0.8
    ids = " ".join(r["results"][0]["clips"])
    ok("COMPOUND scene ON V1 " + ids + "\nSET scene SCALE 0.8\nEXPORT nest.mp4")
    assert pcm(root / "out/nest.mp4").std() > 0.01
    with av.open(str(root / "out/nest.mp4")) as f:
        assert next(f.decode(video=0)).to_ndarray().std() > 20


def test_filters(root):
    a = np.random.default_rng(5).random((72, 128, 3), dtype=np.float32)
    for name in BLENDS:
        assert np.isfinite(blend(a, a[::-1], name)).all()
    for name in EFFECTS:
        assert np.isfinite(grade(a.copy(), {name: 2}, 0.12, root)).all()
    for name in SHAPES:
        assert (
            matte(
                dict(mask=name, points=[[0, 0], [0.2, 0.4], [0.6, 0.2]]), 128, 72
            ).max()
            > 0
        )
    for name in ANIMS:
        assert transition(
            np.zeros((72, 128, 4), np.uint8),
            dict(intro=[name, 1, "linear"], span=1),
            0.2,
            128,
            72,
        ).shape == (72, 128, 4)


def test_formats(root):
    ok("""PROJECT new Formats 160x90 24fps
PROJECT background #00000000
SHAPE add circle AS dot DUR .25s COLOR #ee7744
KEYFRAME set dot.x AT 0 VALUE .3 -> AT .2 VALUE .7 EASE spring""")
    for name in [
        "mini.webm",
        "mini.mov",
        "mini.gif",
        "mini.wav",
        "mini.mp3",
        "mini.aac",
    ]:
        ok("EXPORT " + name)
        with av.open(str(root / "out" / name)) as f:
            if f.streams.video:
                frame = next(f.decode(video=0))
                if name.endswith(".mov"):
                    alpha = frame.to_ndarray(format="rgba")[:, :, 3]
                    assert alpha.min() == 0 and alpha.max() == 255
            else:
                assert next(f.decode(audio=0)).samples > 0


def test_caption_fonts(root):
    (root / "assets/words.srt").write_text(
        "1\n00:00:00,000 --> 00:00:00,500\nHello world\n"
    )
    ok("""PROJECT new Type 480x270 24fps
CAPTIONS import words.srt SIZE 30 HIGHLIGHT #ffaa00
CAPTIONS style T1 GRADIENT #88ddff BOX #11182799 GLOWTEXT #ff0000 STROKES '[["#000000",3],["#ffff00",1]]'
FRAME .2 text.png
CAPTIONS export words.ass
CAPTIONS export words.vtt""")
    assert "Hello world" in (root / "out/words.vtt").read_text()
