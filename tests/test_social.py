import pytest
from dsl.runner import run


@pytest.mark.parametrize(
    "name,size",
    [
        ("short", "1080x1920"),
        ("reel", "1080x1920"),
        ("tiktok", "1080x1920"),
        ("square", "1080x1080"),
        ("landscape", "1920x1080"),
    ],
)
def test_format(tmp_path, monkeypatch, name, size):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    assert (
        run("""PROJECT new x 320x180 30fps
TEXT add Title AS t DUR 1 SIZE 32 POS 50%,97%
BRIEF set '{"goal":"keep"}'""")["status"]
        == "ok"
    )
    r = run("SOCIAL " + name)
    assert r["status"] == "ok", r
    assert {"safe_area", "loudness"} <= set(r["results"][0]["failed"])
    b = run("BRIEF show")["results"][0]
    assert b["goal"] == "keep" and b["size"] == size
    assert run("SET t POS 50%,50%\nCHECK")["results"][-1]["failed"] == ["loudness"]
    assert run("UNDO\n")["status"] == "ok"
    assert run("UNDO")["status"] == "ok"
    assert run("BRIEF show")["results"][0] == {"goal": "keep"}
    assert run("SOCIAL bad")["status"] == "error"
