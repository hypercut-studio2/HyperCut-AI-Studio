"""Run the operator recipes against small diagnostic sources."""

import re, shutil
from pathlib import Path
from dsl.runner import run
from engine.model import folder, ff


def test_documented_recipes(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    font = next(
        Path(s)
        for s in (
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        )
        if Path(s).exists()
    )
    shutil.copy(font, root / "fonts/Brand.ttf")
    (root / "luts/clean.cube").write_text(
        "LUT_3D_SIZE 2\n"
        + "".join(f"{i % 2} {(i // 2) % 2} {i // 4}\n" for i in range(8))
    )
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=24:d=7",
        "-f",
        "lavfi",
        "-i",
        "sine=f=997:d=7",
        "-af",
        "volume=enable='between(t,2,2.8)':volume=0",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        root / "assets/test.mp4",
    )
    ff(
        "-f",
        "lavfi",
        "-i",
        "sine=f=997:d=7",
        "-af",
        "volume=enable='lt(mod(t,0.5),0.3)':volume=0",
        root / "assets/pulse.wav",
    )
    guide = (
        Path("docs/AI_OPERATOR_PROMPT.md")
        .read_text(encoding="utf8")
        .split("# HyperCut DSL")[0]
    )
    titles, montage, clean, mix, pip = re.findall(
        r"\x60{3}text\n(.*?)\x60{3}", guide, re.S
    )

    def execute(s):
        r = run(s)
        assert r["status"] == "ok", r

    execute("PROJECT new Demo 180x320 12fps\nSHAPE add rectangle AS bg DUR 3s")
    execute(titles)
    setup = "PROJECT new Demo 160x90 12fps\nIMPORT test.mp4 AS raw\nIMPORT pulse.wav AS music"
    execute(setup + "\nBEATS music")
    execute(montage)
    execute(setup + "\nCLIP add raw AS speaker ON V1")
    execute(clean)
    execute(mix)
    execute(setup + "\nIMPORT test.mp4 AS plate\nIMPORT test.mp4 AS green")
    execute(pip)
    assert len(list((root / "out").glob("review-*.mp4"))) == 4
