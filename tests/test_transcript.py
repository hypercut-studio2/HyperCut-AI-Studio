import numpy as np, pytest
from dsl.runner import run
from engine.model import ff, folder


@pytest.fixture
def speech(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    ff("-f", "lavfi", "-i", "anullsrc=r=48000", "-t", "4", root / "assets/a.wav")
    assert (
        run(
            "PROJECT new words 320x180 25fps\nIMPORT a.wav AS a\nCLIP add a ON A1 AT 1 AS voice\nSHAPE add circle AT 1 DUR 4 AS picture"
        )["status"]
        == "ok"
    )
    from perception import index

    monkeypatch.setattr(
        index,
        "transcript",
        lambda path, model: [
            {
                "words": [
                    [0.1, 0.42, "hello"],
                    [0.45, 0.77, "Um,"],
                    [0.8, 1.03, "world."],
                    [2.1, 3, "Next!"],
                ]
            }
        ],
    )
    monkeypatch.setattr("perception.subject.model_path", lambda *args: root)


def timeline():
    return run("INSPECT timeline")["results"][0]


@pytest.mark.parametrize(
    "action,removed",
    [
        ("delete 2", 0.32),
        ("sentence 1", 0.92),
        ("fillers", 0.32),
        ("pauses .6 0", 1.08),
        ("pauses .6", 0.88),
    ],
)
def test_edit_speech(speech, action, removed):
    old = timeline()
    words = run("TRANSCRIPT list voice")
    assert words["status"] == "ok", words
    assert words["results"][0]["words"][1]["start"] == 1.45
    cmd = "TRANSCRIPT " + action.split()[0] + " voice " + " ".join(action.split()[1:])
    dry = run(cmd, dry_run=True)
    assert dry["status"] == "ok" and timeline() == old
    edit = run(cmd)
    assert edit["status"] == "ok", edit
    assert abs(edit["new_duration"] - (5 - removed)) <= 0.04
    clips = timeline()["clips"]
    intervals = lambda tr: sorted(
        (c["at"], c["dur"], c["offset"]) for c in clips.values() if c["track"] == tr
    )
    assert len(intervals("V1")) == 2 and intervals("A1") == intervals("V1")
    assert run("UNDO")["status"] == "ok" and timeline() == old


def test_locked(speech):
    run("TRACK lock V1 on")
    old = timeline()
    assert run("TRANSCRIPT delete voice 2")["status"] == "error"
    assert timeline() == old


def test_speech_panel(tmp_path, monkeypatch):
    import os, shutil, socket
    from pathlib import Path
    from test_interfaces import service

    if (
        not os.getenv("HC_BROWSER")
        or not Path("build/jfk.flac").exists()
        or not Path("build/models/tiny").exists()
    ):
        pytest.skip("Requires Edge, local Whisper tiny and speech fixture")
    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("HC_HOME", str(tmp_path))
    root = folder()
    shutil.copyfile("build/jfk.flac", root / "assets/speech.flac")
    assert (
        run(
            "PROJECT new test 320x180 25fps\nIMPORT speech.flac AS speech\nCLIP add speech ON A1 AS talk"
        )["status"]
        == "ok"
    )
    old = timeline()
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
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Connected").wait_for()
        page.click("#goals")
        page.fill("#goalTime", "8")
        page.fill("#goalSize", "320x180")
        page.fill("#goalText", "It's fine")
        page.click("#goalSave")
        page.wait_for_selector("#goalDialog", state="hidden")
        assert timeline()["brief"] == {
            "duration": 8,
            "size": "320x180",
            "text": [{"text": "It's fine"}],
        }
        with page.expect_response(
            lambda r: r.url.endswith("/exec") and "UNDO" in (r.request.post_data or "")
        ):
            page.click("#undo")
        assert timeline() == old
        page.locator(".clip.audio").click()
        page.click("#speech")
        page.wait_for_selector("#speechWords span", timeout=60000)
        assert "country" in page.inner_text("#speechWords").lower()
        page.locator("#speechWords button").nth(1).click()
        page.click("#speechCheck")
        page.get_by_text("Hear cut 1").click()
        page.wait_for_selector("#hearCut:not([hidden])")
        assert timeline() == old
        page.select_option("#speechMode", "delete")
        page.fill("#speechRange", "2 3")
        page.click("#speechCheck")
        page.wait_for_selector("#speechApply:enabled", timeout=60000)
        assert timeline() == old
        page.click("#speechApply")
        page.wait_for_selector(".clip.audio >> nth=1", timeout=60000)
        assert len(timeline()["clips"]) == 2
        assert run("UNDO")["status"] == "ok" and timeline() == old
        # Captions from the button, in short pieces and in time with the voice
        page.wait_for_selector(".clip.audio >> nth=1", state="detached", timeout=20000)
        page.locator(".clip.audio").click()
        page.click("#captions")
        page.wait_for_selector(".clip.text >> nth=2", timeout=90000)
        caps = [c for k, c in timeline()["clips"].items() if k.startswith("cap-talk-")]
        assert "country" in " ".join(c["text"] for c in caps).lower()
        assert all(len(c["text"].split()) <= 7 for c in caps)
        begins = [w["start"] for w in run("TRANSCRIPT list talk")["results"][0]["words"]]
        assert all(min(abs(c["at"] - t) for t in begins) < 0.01 for c in caps)
        browser.close()


def test_splices_do_not_click(speech):
    from engine.audio import pcm

    ff(
        "-f",
        "lavfi",
        "-i",
        "sine=r=48000:f=437:d=4",
        "-ac",
        "2",
        speech_file := folder() / "assets/tone.wav",
    )
    assert speech_file.is_file()
    r = run(
        "TRACK add audio A2\nIMPORT tone.wav AS tone\nCLIP add tone ON A2 AT 1 AS hum\nTRANSCRIPT delete voice 2\nEXPORT cut.wav"
    )
    assert r["status"] == "ok", r
    x = pcm(folder() / "out/cut.wav")[:, 0]
    at = round(r["results"][0]["cuts"][0][0] * 48000)
    step = np.abs(np.diff(x))
    assert step[at - 960 : at + 960].max() <= step[at + 4800 : at + 48000].max() * 1.05


def test_words_follow_the_sound():
    from perception.words import tighten

    level = np.full(200, 0.0002)
    level[20:50] = level[120:150] = 0.2
    rows = tighten([[0.1, 1.1, "one"], [1.1, 1.9, "two"]], level)
    assert np.allclose([r[:2] for r in rows], [[0.17, 0.55], [1.17, 1.55]])
    assert tighten([[0, 1, "quiet"]], np.zeros(200)) == [[0, 1, "quiet"]]


def test_recognised_once(speech, monkeypatch):
    first = run("TRANSCRIPT list voice")["results"]
    from perception import index

    monkeypatch.setattr(index, "transcript", None)
    assert run("TRANSCRIPT list voice")["results"] == first


def test_choose_and_hear(speech, monkeypatch):
    from perception import words
    from engine.audio import pcm
    from pathlib import Path

    monkeypatch.setattr(
        words, "spoken", lambda *_: [[(i * 0.6, i * 0.6 + 0.2, "um") for i in range(5)]]
    )
    old = timeline()
    assert run("TRANSCRIPT list voice")["results"][0]["fillers"] == [1, 2, 3, 4, 5]
    for i in [1, 2]:
        r = run(f"TRANSCRIPT hear {i} select voice 2 4")
        assert r["status"] == "ok", r
        assert len(pcm(folder() / "out" / Path(r["results"][0]["audio"]).name)) == 24000
        assert timeline() == old
    r = run("TRANSCRIPT select voice 2 4")
    assert len(r["results"][0]["cuts"]) == 2
    assert abs(r["new_duration"] - 4.6) < 1e-6
    assert run("UNDO")["status"] == "ok" and timeline() == old


def test_captions_follow_the_clip(speech):
    """The recording says hello at 0.1 s. The clip starts at 1 s, and later it is trimmed and moved."""
    r = run("CAPTIONS auto voice ON T1 PREFIX cap SIZE 20 HIGHLIGHT #ffd60a")
    assert r["status"] == "ok", r
    caps = {k: c for k, c in timeline()["clips"].items() if k.startswith("cap")}
    assert [(c["text"], round(c["at"], 3)) for c in caps.values()] == [("hello Um, world.", 1.1), ("Next!", 3.1)]
    first = caps["cap0"]
    assert first["words"][0] == pytest.approx([0, 0.32], abs=1e-6) and first["wrap"] == 275  # Never wider than the picture
    assert first["at"] + first["dur"] == pytest.approx(2.28, abs=0.01)  # Long enough to be read
    assert run("UNDO")["status"] == "ok"
    assert run("CLIP trim voice 1.6 4\nCLIP move voice AT 0")["status"] == "ok"
    assert run("CAPTIONS auto voice ON T1 PREFIX cap MAX 1")["status"] == "ok"
    caps = [c for k, c in timeline()["clips"].items() if k.startswith("cap")]
    assert [(c["text"], round(c["at"], 3)) for c in caps] == [("Um,", 0), ("world.", 0.2), ("Next!", 1.5)]
    assert all(a["at"] + a["dur"] <= b["at"] + 1e-6 for a, b in zip(caps, caps[1:]))
    assert run("CAPTIONS auto voice ON T1 PREFIX more MAX 0")["status"] == "error"
    r = run("CAPTIONS auto nothing ON T1")
    assert r["status"] == "error" and r["code"] == "not_found"


def test_captions_leave_no_word_alone(monkeypatch):
    """Nine words with room for seven became seven and two, or worse, seven and one."""
    from perception import words

    def said(text):
        rows = [dict(id=i + 1, start=i * 0.4, end=i * 0.4 + 0.3, text=w, sentence=1) for i, w in enumerate(text.split())]
        monkeypatch.setattr(words, "plan", lambda *a: dict(words=rows))
        p = dict(width=1280, height=720, clips=dict(a=dict(at=0, dur=20)))
        return [r["text"] for r in words.phrases(p, None, "a", 7)]

    assert said("The boats come back with the first light") == ["The boats come back", "with the first light"]
    assert said("One two three") == ["One two three"]
    for n in range(1, 24):
        got = said(" ".join(f"w{i}" for i in range(n)))
        assert " ".join(got) == " ".join(f"w{i}" for i in range(n)) and all(len(r.split()) <= 7 for r in got)
        assert len(got) == 1 or len(got[-1].split()) >= 3, got
