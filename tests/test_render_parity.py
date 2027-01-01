"""The tile compositor must match the frozen 0.2 full-frame compositor."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from engine.model import ff, folder
from engine.render import Renderer
from oracle.render_v02 import Renderer as Oracle
from dsl.runner import run

HEAD = "PROJECT new Parity 320x180 24fps\nIMPORT v.mp4 AS v\n"
CASES = {
    "video": "CLIP add v AS c ON V1",
    "fit": "CLIP add v AS c ON V1 SCALE .8 X .4 ROTATION 12",
    "titles": "CLIP add v AS c ON V1\nTEXT add Lower AS t DUR 2 SIZE 30 POS .3,.8 "
    "BOX #11111199\nSHAPE add circle AS s DUR 2 RADIUS .2 COLOR #ff8800 OPACITY .6",
    "keys": "SHAPE add star AS s DUR 2 COLOR #ff8800\nKEYFRAME set s.scale AT 0 VALUE .2 "
    "-> AT 1 VALUE 2 EASE spring\nKEYFRAME set s.rotation AT 0 VALUE 0 -> AT 1 VALUE 90",
    "text": 'TEXT add "Wave type" AS t DUR 2 SIZE 40 STYLE wave SHADOW 3,4,5,#ff0000aa '
    "STROKE #0000ff 2 GLOWTEXT #00ff00 GRADIENT #ff00ff",
    "pop": "TEXT add Popping AS t DUR 2 SIZE 40 STYLE pop",
    "highlight": 'TEXT add "one two three" AS t DUR 2 SIZE 30 HIGHLIGHT #ff0000',
    "color": "CLIP add v AS c ON V1 EXPOSURE .3 CONTRAST 12 TEMPERATURE 20 SATURATION 30",
    "tone": "CLIP add v AS c ON V1 HIGHLIGHTS -20 SHADOWS 15 WHITES 5 BLACKS -4 VIBRANCE 20",
    "curves": 'CLIP add v AS c ON V1 CURVES \'{"rgb":[[0,0],[0.5,0.6],[1,1]],"luma":[[0,0.1],[1,1]]}\' '
    "WHEELS '[[0.02,0,0],[1,1.1,1],[1,1,0.9]]'",
    "lut": "CLIP add v AS c ON V1 LUT a.cube INTENSITY .8",
    "adjust": "CLIP add v AS c ON V1\nTRACK add adjustment A\n"
    "ADJUST add ON A DUR 1 AS g CONTRAST 20 OPACITY .5",
    "mask": "CLIP add v AS c ON V1 MASK circle FEATHER 5 SCALE .9\n"
    "MASK stack c subtract SHAPE rectangle MX .4 MW .1 MH .1",
    "chroma": "CLIP add v AS c ON V1 CHROMA #00ff00 SPILL .5",
    "tilt": "TEXT add Tilt AS t DUR 2 SIZE 60 TILTX 20 TILTY 25",
    "alpha": "PROJECT background #00000000\nSHAPE add circle AS a DUR 2 OPACITY .5\n"
    "SHAPE add rectangle AS b DUR 2 COLOR #ff0000 OPACITY .5 X .6",
    "reverse": "CLIP add v AS c ON V1\nCLIP reverse c",
    "vignette": "CLIP add v AS c ON V1 VIGNETTE .7 SHARPEN .4 BLUR 2",
}
for name in "multiply screen overlay softlight difference dodge luminosity".split():
    CASES["blend_" + name] = (
        "CLIP add v AS c ON V1\n"
        f"SHAPE add circle AS s DUR 2 COLOR #aa6633 OPACITY .7 BLEND {name}"
    )
for name in "whip glitch wipe luma flash black spin slide pop flip".split():
    CASES["edge_" + name] = (
        "CLIP add v AS c ON V1\nSHAPE add circle AS s DUR 2 COLOR #aa6633\n"
        f"TRANSITION s in {name} 1s"
    )


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    import os

    path = tmp_path_factory.mktemp("parity")
    old, os.environ["HC_HOME"] = os.environ.get("HC_HOME"), str(path)
    r = folder()
    ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x180:r=24:d=2",
        "-c:v",
        "libx264",
        r / "assets/v.mp4",
    )
    grid = np.linspace(0, 1, 9)
    rows = [
        f"{x**0.8:.5f} {y:.5f} {z**1.2:.5f}" for z in grid for y in grid for x in grid
    ]
    (r / "luts/a.cube").write_text("LUT_3D_SIZE 9\n" + "\n".join(rows))
    yield r
    os.environ.pop("HC_HOME")
    if old:
        os.environ["HC_HOME"] = old


@pytest.mark.parametrize("name", CASES)
def test_parity(root, name):
    result = run(HEAD + CASES[name] + "\nINSPECT timeline")
    assert result["status"] == "ok", result
    p = result["results"][-1]
    new, old = Renderer(p, root), Oracle(p, root)
    try:
        for t in (0, 0.25, 0.25, 0.5, 0.9, 0.1):
            a, b = new.frame(t).astype(int), old.frame(t).astype(int)
            # Colour under fully transparent pixels has no meaning.
            visible = (a[:, :, 3] > 0) | (b[:, :, 3] > 0)
            diff = np.abs(a - b)[visible]
            assert np.percentile(diff, 99.9) <= 2, (name, t, diff.max())
            assert diff.mean() < 0.25, (name, t, diff.mean())
    finally:
        new.close()
        old.close()
