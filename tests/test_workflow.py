import av
from engine.model import folder, ff
from dsl.runner import run
from pathlib import Path


def test_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x90:rate=24:duration=1",
        "-c:v",
        "libx264",
        root / "assets/movie.mp4",
    )
    batch = """PROJECT new Test 160x90 24fps
PROJECT background gradient #111111 #333333
IMPORT movie.mp4 AS demo
CLIP add demo ON V1 AS main
SET main SCALE .7 CURVES '{"luma":[[0,0],[1,0.9]]}'
PROXY demo"""
    assert run(batch)["status"] == "ok"
    result = run("""PREVIEW clip 0 0.5 --proxies
INSPECT video timeline
INSPECT video timeline""")
    assert result["status"] == "ok", result
    assert result["results"][1] == result["results"][2]
    assert len(list((root / "cache").glob("*.json"))) == 1
    assert run("PROJECT background blur 4\nFRAME 0 blur.png")["status"] == "ok"
    assert run("PROJECT background image demo\nFRAME 0 image.png")["status"] == "ok"


def test_example(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    result = run(Path("examples/opening.hcs").read_text())
    assert result["status"] == "ok", result
    with av.open(str(tmp_path / "out/opening.mp4")) as f:
        assert len(list(f.decode(video=0))) == 48
