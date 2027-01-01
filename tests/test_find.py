"""Finding shots by description: ranking, honesty, memory of footage, and the page."""

import os, socket, sys, time
from pathlib import Path
import cv2 as cv, numpy as np, pytest
from dsl.runner import run
from engine.model import folder
from perception import vision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/search"))
from compare import film  # noqa: E402
from labelled import DRAWN  # noqa: E402

ready = pytest.mark.skipif(
    vision.home() is None, reason="Needs the optional search model"
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.setenv("HC_AUTO_INDEX", "0")
    root = folder()
    names = ["car", "cat", "snowman", "pizza", "sailboat", "clock"]
    film(root / "assets/film.mp4", [(n, DRAWN[n][0]()) for n in names])
    cv.imwrite(str(root / "assets/house.png"), DRAWN["house"][0]()[..., ::-1])
    ok(
        "PROJECT new t 480x270 24fps\nIMPORT film.mp4 AS film\nIMPORT house.png AS photo"
    )
    return root


def ok(script):
    r = run(script)
    assert r["status"] == "ok", r
    return r


def best(words, more=""):
    r = ok(f'FIND "{words}" {more}')["results"][0]
    return r["results"][0], r


@ready
def test_right_moment_first(root):
    for words, name, start in (
        ("a red car", "film", 0),
        ("eine Katze", "film", 1.5),
        ("a boat on the sea", "film", 6),
        ("a house", "photo", 0),
    ):
        top, _ = best(words)
        assert top["asset"] == name and abs(top["start"] - start) < 0.51, (words, top)
        assert top["end"] - top["start"] <= 2.01 or name == "photo"
        assert top["match"] == "likely"
    # The suggested command must work as written.
    top, _ = best("a snowman", "IN film")
    ok(top["use"] + " AS pick")
    r = ok('FIND "a snowman" IN timeline --limit 2')["results"][0]
    assert r["results"][0]["asset"] == "timeline" and "use" not in r["results"][0]


@ready
def test_absent_things_are_not_promised(root):
    for words in ("an elephant", "a wedding cake with candles", "a football stadium"):
        _, r = best(words)
        assert "note" in r and all(x["match"] != "likely" for x in r["results"]), r


@ready
def test_footage_is_seen_once(root, monkeypatch):
    best("a clock")
    monkeypatch.setattr(vision, "encode", None)
    began = time.perf_counter()
    best("a clock")
    assert time.perf_counter() - began < 1
    best("pizza")  # A new question about known footage
    old = ok('INSPECT search film "a snowman"')["results"][0]
    assert (
        old["method"].startswith("model: SigLIP")
        and abs(old["results"][0]["start"] - 3) < 0.51
    )


@ready
def test_background_and_mistakes(root):
    from engine.jobs import JOBS

    job = JOBS.wait(JOBS.submit('FIND "a red car" IN film', root)["id"], 60)
    assert job["status"] == "done" and job["result"]["results"][0]["start"] == 0
    assert run('FIND "a car" IN nothing')["code"] == "not_found"
    assert run("FIND")["status"] == "error"
    assert run('FIND "  "')["status"] == "error"
    assert run('FIND "a car" --limit 0')["status"] == "error"


def test_missing_model_is_explained(root, monkeypatch):
    monkeypatch.setattr(vision, "home", lambda root=None: None)
    r = run('FIND "a red car"')
    assert r["status"] == "error" and "models.py --search" in r["error"]
    assert (
        ok('INSPECT search film "a snowman"')["results"][0]["method"] == "unsupported"
    )


def test_moments_split_and_join():
    v = np.eye(3, dtype=np.float32)[[0, 0, 1, 1, 1, 0]]
    rows = [
        r for r, _ in vision.moments(np.arange(6) * 0.5, v, np.float32([1, 0, 0]), 3, 2)
    ]
    assert [(r["start"], r["end"]) for r in rows] == [(0, 1), (2.5, 3)]


@ready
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
        errors = []
        page = browser.new_page(viewport={"width": 1360, "height": 850})
        page.on(
            "console", lambda m: errors.append(m.text) if m.type == "error" else None
        )
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()
        page.fill("#wanted", "a cat")
        page.press("#wanted", "Enter")
        page.wait_for_selector(".match img", timeout=60000)
        assert "film, 1.5" in page.locator(".match").first.inner_text()
        assert page.locator(".match.weak").count() == 0
        page.screenshot(path=Path(os.getenv("HC_SHOTS", tmp_path)) / "find.png")
        page.locator(".match").first.click()
        page.wait_for_selector(".clip", timeout=20000)
        clip = next(iter(ok("INSPECT timeline")["results"][0]["clips"].values()))
        assert abs(clip["in"] - 1.5) < 0.05 and clip["track"] == "V1"
        assert not errors
        browser.close()


@ready
def test_unverified_similarity(root):
    item, report = best("a fire truck")
    assert item["verified"] is False and "review" in report["note"].lower()
