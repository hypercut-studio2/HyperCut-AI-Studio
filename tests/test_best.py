"""EXPORT ... BEST: sharper drawings and RIFE in-between pictures, only when it is asked for."""
import pytest
import cv2 as cv
from engine import best
from engine.model import folder, ff
from dsl.runner import run


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    return folder()


def film(home, rate=12):
    ff("-f", "lavfi", "-i", f"testsrc2=s=160x90:r={rate}:d=1", "-f", "lavfi", "-i", "sine=f=440:d=1", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", home / "assets/a.mp4")
    r = run(f"PROJECT new Best 160x90 {rate}fps\nIMPORT a.mp4 AS raw\nCLIP add raw AS x")
    assert r["status"] == "ok", r


def test_without_the_programs_it_says_what_is_missing(home, monkeypatch, tmp_path):
    for k in ("HC_REALESRGAN", "HC_RIFE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HC_TOOLS", str(tmp_path / "nothing"))
    monkeypatch.setattr(best, "_find", lambda program, env: None)
    film(home)
    r = run("EXPORT out.mp4 BEST")
    assert r["status"] == "error" and r["code"] == "missing_tool", r
    assert "rife-ncnn-vulkan" in r["error"]
    assert not (home / "out/out.mp4").exists()


def test_best_belongs_to_a_whole_film(home, monkeypatch):
    monkeypatch.setattr(best, "missing", lambda: "")
    film(home)
    for line, word in (("EXPORT out.mp4 PARTS 5s BEST", "PARTS"), ("EXPORT out.gif BEST", ".mp4")):
        r = run(line)
        assert r["status"] == "error" and word in r["error"], r


@pytest.mark.skipif(best.missing() != "", reason="Real-ESRGAN and RIFE are not on this computer")
def test_best_makes_smooth_sixty_pictures_a_second(home):
    film(home)
    r = run("EXPORT best.mp4 BEST")
    assert r["status"] == "ok", r
    out = home / "out/best.mp4"
    cap = cv.VideoCapture(str(out))
    fps, n, w, h = cap.get(cv.CAP_PROP_FPS), int(cap.get(cv.CAP_PROP_FRAME_COUNT)), int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    pics = [cap.read()[1] for _ in range(n)]
    cap.release()
    assert round(fps) == 60 and 58 <= n <= 62 and (w, h) == (160, 90)
    moving = sum(cv.absdiff(a, b).mean() > 0.3 for a, b in zip(pics, pics[1:]))
    assert moving > n * 0.8  # 12 drawings a second became motion in almost every picture
    assert any(w.get("code") == "best_quality_slow" for w in r["warnings"])
    assert r["results"][0]["best"]["fps"] == 60
