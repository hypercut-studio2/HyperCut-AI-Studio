"""Exact frames, audio placement, sizes, rates, scripts and isolation."""

import subprocess, sys, os, json
from fractions import Fraction
import av, numpy as np, pytest
from dsl.runner import run
from engine import store
from engine.audio import RATE
from engine.model import ff, folder
from engine.render import Renderer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


@pytest.mark.parametrize("rate", ["24fps", "30fps", "30000/1001fps", "60fps", "120fps"])
def test_every_frame_lands_on_its_number(root, rate):
    """Each second has a distinct flash. Decoded frames must match frame numbers."""
    ok(
        f"PROJECT new F 160x90 {rate}\nPROJECT background #000000\nSHAPE add rectangle AS a AT 0 DUR 1.5 COLOR #202020 SCALE 4\nSHAPE add rectangle AS b AT 10f DUR 1f COLOR #ffffff SCALE 4"
    )
    ok("EXPORT f.mp4")
    p = store.load(root / "project.hcut")["current"]
    with av.open(str(root / "out/f.mp4")) as f:
        s = f.streams.video[0]
        frames = [
            (x.pts * x.time_base, x.to_ndarray(format="gray").mean())
            for x in f.decode(s)
        ]
        assert s.average_rate == Fraction(rate.removesuffix("fps"))
    assert len(frames) == round(1.5 * p["fps"])
    bright = [i for i, (_, v) in enumerate(frames) if v > 150]
    assert bright == [10]
    step = 1 / Fraction(rate.removesuffix("fps"))
    assert all(
        abs(t - frames[0][0] - i * step) < 1e-3 for i, (t, _) in enumerate(frames)
    )


@pytest.mark.parametrize(
    "name,size",
    [
        ("720p", (1280, 720)),
        ("1080p", (1920, 1080)),
        ("4k", (3840, 2160)),
        ("1080x1920", (1080, 1920)),
    ],
)
def test_resolutions(root, name, size):
    ok(
        "PROJECT new R 320x180 30fps\nPROJECT background #203040\nTEXT add Size AS t DUR .1 SIZE 60"
    )
    ok(f"EXPORT r.mp4 {name}")
    with av.open(str(root / "out/r.mp4")) as f:
        x = f.streams.video[0].codec_context
        assert (x.width, x.height, x.pix_fmt) == (*size, "yuv420p")
        assert len(list(f.decode(video=0))) == 3


def test_audio_and_picture_stay_aligned(root):
    """A click and a flash at 7.5 s must leave the encoder together."""
    t = np.zeros(RATE * 9, np.float32)
    at = int(7.5 * RATE)
    t[at : at + 480] = 0.9
    (root / "a.pcm").write_bytes(t.tobytes())
    ff(
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        root / "a.pcm",
        root / "assets/click.wav",
    )
    ok(
        "PROJECT new A 160x90 60fps\nIMPORT click.wav AS k\nCLIP add k ON A1 AS s\nSHAPE add rectangle AT 7.5 DUR .1 COLOR #ffffff SCALE 4"
    )
    ok("EXPORT s.mp4")
    with av.open(str(root / "out/s.mp4")) as f:
        flash = next(
            float(x.pts * x.time_base)
            for x in f.decode(video=0)
            if x.to_ndarray(format="gray").mean() > 100
        )
    with av.open(str(root / "out/s.mp4")) as f:
        base = None
        for x in f.decode(audio=0):
            a = np.abs(x.to_ndarray()).max(axis=0)
            if a.max() > 0.3:
                click = float(x.pts * x.time_base) + int(np.argmax(a > 0.3)) / RATE
                break
    assert abs(click - flash) < 1 / 60, (click, flash)


SCRIPTS = dict(
    arabic="مرحبا بالعالم",
    hindi="नमस्ते दुनिया",
    chinese="你好世界",
    japanese="こんにちは世界",
    korean="안녕하세요",
    hebrew="שלום עולם",
    thai="สวัสดีชาวโลก",
    accents="Ünïcödé façade ¿qué?",
)


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_render_real_glyphs(root, name):
    """Every character needs a font, and the picture must differ from fallback boxes."""
    from engine.shaping import fallback_plan
    from engine.type import fontdata, typography

    def ink(s):
        c = dict(text=s, size=48, color="#ffffff", span=2, dur=2, offset=0)
        return typography(root, c, 1.0, 640, 160)[:, :, 3]

    text = SCRIPTS[name]
    missing = fallback_plan(root, dict(text=text), text, fontdata)[1]
    if missing:
        pytest.skip(f"No installed font covers {name}")
    a, box = ink(text), ink("\U000efffd" * len(text))
    assert a.max() > 200 and np.abs(a.astype(int) - box).mean() > 2


def test_missing_glyph_is_reported_not_fatal(root):
    ok(
        [
            dict(command="PROJECT", args=["new", "G", "320x180", "24fps"]),
            dict(
                command="TEXT", args=["add", "Hi \U000efffd", "AS", "t", "SIZE", "30"]
            ),
        ]
    )
    found = ok("QUALITY --static")["results"][0]["issues"]
    assert "U+EFFFD" in next(
        i["message"] for i in found if i["code"] == "missing_glyph"
    )


def test_mixed_style_and_kinetic_text(root):
    ok("""PROJECT new K 640x360 30fps
TEXT add "Big small" AS a DUR 2 SIZE 60 STYLE rise UNIT char STAGGER .03
SET a SPANS '[{"from":4,"to":9,"color":"#ff0000"}]'
TEXT add "Left edge" AS b DUR 2 SIZE 30 POS .1,.8 ORIGIN left""")
    p = store.load(root / "project.hcut")["current"]
    r = Renderer(p, root)
    early, late = np.array(r.frame(0.05)), np.array(r.frame(1.5))
    assert not np.array_equal(early, late)
    red = (late[:, :, 0] > 150) & (late[:, :, 1] < 60)
    assert red.sum() > 50
    x = np.nonzero(late[250:330, :, :3].max(axis=(0, 2)) > 128)[0]
    assert abs(x.min() - 64) <= 4


def test_workspaces_do_not_mix(tmp_path):
    a, b = folder_at(tmp_path / "a"), folder_at(tmp_path / "b")
    assert (
        run("PROJECT new A 160x90 24fps\nTEXT add One AS only_a", root=a)["status"]
        == "ok"
    )
    assert run("PROJECT new B 160x90 24fps", root=b)["status"] == "ok"
    assert "only_a" in run("INSPECT timeline", root=a)["results"][0]["clips"]
    assert run("INSPECT timeline", root=b)["results"][0]["clips"] == {}


def folder_at(path):
    old = os.environ.get("HC_HOME")
    os.environ["HC_HOME"] = str(path)
    try:
        return folder()
    finally:
        os.environ.pop("HC_HOME") if old is None else os.environ.update(HC_HOME=old)


def test_command_line(tmp_path):
    def cli(*a):
        r = subprocess.run(
            [sys.executable, "hypercut.py", "--home", str(tmp_path), *a],
            capture_output=True,
            text=True,
            encoding="utf8",
        )
        return r.returncode, json.loads(r.stdout)

    code, r = cli("--dry-run", "PROJECT new C 160x90 24fps")
    assert code == 0 and r["dry_run"] and not (tmp_path / "project.hcut").exists()
    assert cli("PROJECT new C 160x90 24fps\nTEXT add Hi AS t")[0] == 0
    code, r = cli("SET nope X 1")
    assert code != 0 and r["code"] == "not_found"
    env = {**os.environ, "HC_HOME": str(tmp_path), "HC_MCP_PORT": "9123"}
    out = subprocess.run(
        [sys.executable, "launcher.py", "config"],
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    assert json.loads(out)["mcpServers"]["hypercut"]["env"]["HC_HOME"] == str(
        tmp_path.resolve()
    )
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from interfaces.mcp_server import mcp; print(mcp.settings.port)",
        ],
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    assert out.strip() == "9123"


def test_browser_formats_still_export(root):
    ok("PROJECT new X 160x90 24fps\nSHAPE add star AS s DUR .5 COLOR #ffcc00")
    ok("EXPORT x.webm\nEXPORT x.gif")
    for n in ("x.webm", "x.gif"):
        with av.open(str(root / "out" / n)) as f:
            assert len(list(f.decode(video=0))) >= 11


def test_stacked_glow(tmp_path, monkeypatch):
    from dsl.runner import run
    from engine import store
    from engine.render import Renderer

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    add = "PROJECT new x 640x360 25fps\nPROJECT background #000000\nTEXT add HI AS t SIZE 120 DUR 1"

    def lit(extra):
        r = run(add + extra)
        assert r["status"] == "ok", r
        view = Renderer(store.load(tmp_path / "project.hcut")["current"], tmp_path)
        try:
            return int((view.frame(0.5)[:, :, :3].max(axis=2) > 12).sum())
        finally:
            view.close()

    bare = lit("")
    assert lit(""" SHADOWS '["0,0,30,#ff00ff","0,0,8,#ff00ff"]'""") > 2 * bare
    assert abs(lit(" SHADOWS 5") - bare) < 0.05 * bare  # One number stays a colour control
    for wrong in ('["0,0,30"]', '["0,0,900,#fff"]', '["0,0,5,blurple"]'):
        assert run(add + f" SHADOWS '{wrong}'")["status"] == "error"
