import base64, io, os, shutil, socket
from pathlib import Path
import numpy as np
import pytest
from fontTools.ttLib import TTFont
from PIL import Image
from dsl.runner import run
from engine import fonts, store
from engine import type as typography
from engine.model import folder
from engine.render import Renderer

LIBRARY = Path(__file__).parents[1] / fonts.FOLDER
SOURCES = [
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",) * 2,
    ("/System/Library/Fonts/Supplemental/Arial.ttf",) * 2,
]


def named(source, target, family, style, odd=False):
    """A copy of a system font under another name. odd gives H the shape of an O."""
    font = TTFont(source)
    if odd:
        font["glyf"]["H"], font["hmtx"]["H"] = font["glyf"]["O"], font["hmtx"]["O"]
    for row in list(font["name"].names):
        if row.nameID in (1, 2, 4, 13, 14, 16, 17):
            font["name"].removeNames(nameID=row.nameID)
    for key, text in ((1, family), (2, style), (13, "SIL Open Font License")):
        font["name"].setName(text, key, 3, 1, 0x409)
    target.parent.mkdir(parents=True, exist_ok=True)
    font.save(target)


@pytest.fixture
def root(tmp_path, monkeypatch):
    regular, bold = next(s for s in SOURCES if Path(s[0]).is_file())
    lib = tmp_path / "lib"
    named(regular, lib / "zebra/Zebra-Regular.ttf", "Zebra Grotesk", "Regular", odd=True)
    named(bold, lib / "zebra/Zebra-Bold.ttf", "Zebra Grotesk", "Bold")
    (lib / "broken.ttf").write_bytes(b"not a font")
    monkeypatch.setenv("HC_FONTS", str(lib))
    monkeypatch.setenv("HC_HOME", str(tmp_path / "ws"))
    monkeypatch.setattr(fonts, "SYSTEM", [])
    fonts.SHELVES.clear()
    fonts.FOUND.clear()
    yield folder()
    fonts.SHELVES.clear()
    fonts.FOUND.clear()


def ok(command, **k):
    r = run(command, **k)
    assert r["status"] == "ok", r
    return r


def clip(name="t"):
    return ok("INSPECT timeline")["results"][0]["clips"][name]


def test_a_name_finds_its_file(root):
    ok('TEXT add Hi AS t FONT "Zebra Grotesk Bold" DUR 1')
    assert clip()["font"] == "Zebra-Bold.ttf"
    ok('SET t FONT "zebra grotesk"')
    assert clip()["font"] == "Zebra-Regular.ttf"
    r = run('SET t FONT "Zebra Grotsk"')
    assert r["status"] == "error" and "Did you mean Zebra Grotesk?" in r["error"]


def test_a_used_font_is_kept_with_the_project(root, tmp_path):
    ok('TEXT add Hi AS t FONT "Zebra Grotesk" DUR 1', dry_run=True)
    assert not list((root / "fonts").iterdir())
    ok('TEXT add Hi AS t FONT "Zebra Grotesk" DUR 1')
    assert [f.name for f in (root / "fonts").iterdir()] == ["Zebra-Regular.ttf"]
    before = drawn(root)
    shutil.rmtree(tmp_path / "lib")
    assert np.array_equal(drawn(root), before)
    # The comparison can tell this face from the one that would replace it.
    ok("TEXT add Hi AS u AT 1 DUR 1")
    usual = drawn(root, 1.5)
    assert before.max() > 200 and (np.abs(usual - before) > 100).sum() > 0.1 * (before > 100).sum()
    # Without its copy the project says so. It does not quietly take another face.
    (root / "fonts/Zebra-Regular.ttf").unlink()
    with pytest.raises(ValueError, match="font"):
        drawn(root)


def drawn(root, t=0.5):
    """The letters as a new session draws them, without any remembered font or picture."""
    typography.fontdata.cache_clear()
    typography.CACHE.items.clear()
    fonts.SHELVES.clear()
    fonts.FOUND.clear()
    r = Renderer(store.load(root / "project.hcut")["current"], root)
    try:
        return r.frame(t)[:, :, 0].astype(int)
    finally:
        r.close()


def test_one_name_does_not_read_every_font(root, tmp_path):
    ok('TEXT add Hi AS t FONT "Zebra Grotesk Bold" DUR 1')
    assert clip()["font"] == "Zebra-Bold.ttf"
    assert not (root / "cache/fonts.json").exists()  # Nothing else was described
    # File names that hide the weight must not lead to the wrong file.
    lib = tmp_path / "lib"
    for file, style in (("lion.ttf", "Regular"), ("lionbd.ttf", "Bold")):
        named(lib / "zebra/Zebra-Regular.ttf", lib / file, "Lion", style)
    ok('SET t FONT "Lion Bold"')
    assert clip()["font"] == "lionbd.ttf"
    ok("SET t FONT Lion")
    assert clip()["font"] == "lion.ttf"


def test_other_weights_stay_reachable(root):
    """The project keeps a copy of the bold file. Asking for the plain one must not give it."""
    ok('TEXT add Hi AS t FONT "Zebra Grotesk Bold" DUR 1')
    fonts.SHELVES.clear()
    fonts.FOUND.clear()  # As in a new session
    for _ in range(2):
        ok('SET t FONT "Zebra Grotesk"')
        assert clip()["font"] == "Zebra-Regular.ttf"
        ok("FONTS zebra")  # Now with every font described
    ok('SET t FONT "Zebra Grotesk Bold"')
    assert clip()["font"] == "Zebra-Bold.ttf"


def test_scene_text_takes_names_too(root):
    ok(
        """SCENE define s '{"layers":[{"id":"a","type":"group","children":[{"id":"b","type":"text","text":"Hi","font":"Zebra Grotesk Bold"}]}]}'"""
    )
    layer = ok("INSPECT timeline")["results"][0]["scenes"]["s"]["layers"][0]
    assert layer["children"][0]["font"] == "Zebra-Bold.ttf"


def test_grouped_text_takes_names_too(root):
    ok("TEXT add Hi AS t DUR 1\nTEXT add Ho AS u DUR 1\nCOMPOUND box ON V1 t u")
    ok('NESTED box SET t FONT "Zebra Grotesk Bold"')
    inner = clip("box")["sequence"]["clips"]["t"]
    assert inner["font"] == "Zebra-Bold.ttf" and (root / "fonts/Zebra-Bold.ttf").is_file()


def test_search_measures_and_draws(root):
    r = ok('FONTS "bold sans" --text "नमस्ते" --thumbs')["results"][0]
    assert r["results"] == []  # Neither test font draws Devanagari
    r = ok('FONTS "a bold sans font" --thumbs')["results"][0]
    row = r["results"][0]
    assert r["matches"] == 1 and row["name"] == "Zebra Grotesk"
    assert row["licence"] == "SIL Open Font License" and row["weights"] == [400, 700]
    image = Image.open(io.BytesIO(base64.b64decode(row["picture"].split(",")[1])))
    assert image.width > 100 and image.convert("L").getextrema()[1] > 200
    assert ok("FONTS nonsense")["results"][0]["results"] == []


def test_new_fonts_are_noticed(root, tmp_path):
    ok("FONTS")
    source = tmp_path / "lib/zebra/Zebra-Regular.ttf"
    named(source, tmp_path / "lib/late.ttf", "Latecomer", "Regular")
    ok("TEXT add Hi AS t FONT Latecomer DUR 1")
    assert clip()["font"] == "late.ttf"


@pytest.mark.skipif(not LIBRARY.is_dir(), reason="The font library is not here")
def test_weights_of_variable_fonts(root, tmp_path, monkeypatch):
    lib = tmp_path / "real"
    for name in ("inter", "caveat", "playfairdisplay", "oswald", "hind"):
        shutil.copytree(LIBRARY / "All_Fonts" / name, lib / name)
    monkeypatch.setenv("HC_FONTS", str(lib))
    fonts.SHELVES.clear()
    ok('TEXT add Hi AS t FONT "Inter SemiBold Italic" DUR 1')
    assert clip()["font"] == "Inter-Italic-Variable.ttf"
    assert clip()["axes"] == {"wght": 600}
    ok("""SET t FONT "Inter Bold" AXES '{"opsz":32}'""")
    assert clip()["axes"] == {"wght": 700, "opsz": 32}
    ok('SET t FONT "Hind"')
    assert "axes" not in clip()
    tags = {r["name"]: r["tags"] for r in ok("FONTS")["results"][0]["results"]}
    assert "contrast" in tags["Playfair Display"] and "condensed" in tags["Oswald"]
    first = lambda q: ok(f'FONTS "{q}"')["results"][0]["results"][0]["name"]
    assert first("handwritten") == "Caveat" and first("hindi") == "Hind"


def test_page(root, tmp_path):
    if not os.getenv("HC_BROWSER"):
        pytest.skip("Set HC_BROWSER to a Chromium executable")
    from playwright.sync_api import sync_playwright
    from test_interfaces import service

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (
        service("uvicorn", port, "interfaces.api_server:app", "--port", str(port)),
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(
            executable_path=os.environ["HC_BROWSER"], headless=True
        )
        page, errors = browser.new_page(viewport={"width": 1360, "height": 850}), []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        shots = Path(os.getenv("HC_SHOTS", tmp_path))
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()
        page.click("#designs")
        page.select_option("#designName", "lower-third")
        page.fill("[name=name]", "Asha")
        box = page.locator("#designFields .fontbox")
        box.locator("input").fill("zebra bold")
        box.locator("button").first.click()
        page.wait_for_selector("#designFields .fontlist img", timeout=60000)
        page.locator("#designFields .fontlist button").first.click()
        page.screenshot(path=shots / "designs.png")
        page.click("#designSave")
        page.wait_for_selector(".clip", timeout=20000)
        c = next(iter(ok("INSPECT timeline")["results"][0]["clips"].values()))
        assert c["template"]["values"] == {"name": "Asha", "font": "Zebra Grotesk Bold"}
        page.locator(".clip").first.click()
        page.click("#designs")
        assert page.input_value("[name=name]") == "Asha"
        page.fill("[name=role]", "Chef")
        page.click("#designSave")
        page.wait_for_selector("#designDialog", state="hidden", timeout=20000)
        c = next(iter(ok("INSPECT timeline")["results"][0]["clips"].values()))
        assert c["template"]["values"]["role"] == "Chef"
        assert not errors, errors
        browser.close()
