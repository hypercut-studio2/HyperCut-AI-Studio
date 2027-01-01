import os, sys, json, subprocess, asyncio, time, socket
from contextlib import contextmanager
from pathlib import Path
import pytest
from dsl.runner import run
from engine.model import folder
from fastapi.testclient import TestClient
from interfaces.api_server import app
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.client.sse import sse_client


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_HOME", str(tmp_path))
    monkeypatch.delenv("HC_TOKEN", raising=False)
    monkeypatch.delenv("HC_HOST", raising=False)


def test_rest():
    with TestClient(app) as c:
        assert c.get("/").status_code == 200
        assert c.get("/openapi.json").json()["openapi"].startswith("3.1")
        assert (
            c.post(
                "/upload",
                files={
                    "file": ("test.srt", b"1\n00:00:00,000 --> 00:00:00,500\nHey\n")
                },
            ).status_code
            == 200
        )
        assert (
            c.post(
                "/exec",
                json={
                    "script": [
                        dict(command="PROJECT", args=["new", "API", "160x90", "24fps"]),
                        dict(command="CAPTIONS", args=["import", "test.srt"]),
                    ]
                },
            ).json()["status"]
            == "ok"
        )
        r = c.post(
            "/inspect/video_clip?start=0&end=0.5&resolution=160x90&include_audio=false"
        ).json()
        assert r["results"][0]["frames"] == 12
        assert (
            c.get(r["preview_url"], headers={"Range": "bytes=0-80"}).status_code == 206
        )
        with c.websocket_connect("/ws") as ws:
            ws.send_json({"script": "INSPECT timeline"})
            assert ws.receive_json()["new_duration"] == 0.5


def test_auth(monkeypatch):
    monkeypatch.setenv("HC_TOKEN", "a" * 32)
    with TestClient(app) as c:
        assert c.get("/library").status_code == 401
        assert (
            c.post(
                "/session", headers={"Authorization": "Bearer " + "a" * 32}
            ).status_code
            == 200
        )
        assert c.get("/library").status_code == 200


def wait_until_free(port, wait=10.0):
    """Windows gives a port back a few milliseconds after the server that used it has ended."""
    stop = time.monotonic() + wait
    while True:
        try:
            with socket.socket() as probe:
                return probe.bind(("127.0.0.1", port))
        except OSError:
            if time.monotonic() > stop:
                raise
            time.sleep(0.02)


@contextmanager
def service(module, port, *args):
    wait_until_free(port)
    proc = subprocess.Popen([sys.executable, "-m", module, *args])
    try:
        for _ in range(600):  # A busy computer needs up to a minute to load everything
            if proc.poll() is not None:
                raise RuntimeError("Startup failed")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.15)
        else:
            raise TimeoutError()
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=10)


async def check_mcp(client):
    async with client as streams:
        async with ClientSession(*streams[:2]) as session:
            await session.initialize()
            assert {t.name for t in (await session.list_tools()).tools} >= {
                "execute",
                "inspect.video_clip",
                "inspect.perceive_video",
            }
            r = await session.call_tool("execute", {"script": "INSPECT timeline"})
            assert not r.isError and r.structuredContent["status"] == "ok"


def test_cli_stdio():
    r = subprocess.check_output(
        [sys.executable, "hypercut.py", "PROJECT new CLI 320x180 25fps"]
    )
    assert json.loads(r)["status"] == "ok"
    asyncio.run(
        check_mcp(
            stdio_client(
                StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "interfaces.mcp_server"],
                    env=dict(os.environ),
                )
            )
        )
    )


@pytest.mark.parametrize("mode", ["sse", "streamable-http"])
def test_network(mode):
    with service("interfaces.mcp_server", 8766, mode):
        client = (
            sse_client("http://127.0.0.1:8766/sse")
            if mode == "sse"
            else streamable_http_client("http://127.0.0.1:8766/mcp")
        )
        asyncio.run(check_mcp(client))


def test_browser(tmp_path):
    shots = Path(os.getenv("HC_SHOTS", tmp_path))
    if not os.getenv("HC_BROWSER"):
        pytest.skip("Set HC_BROWSER to a Chromium executable")
    from playwright.sync_api import sync_playwright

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
        # The real policy first: any blocked resource appears in the console.
        strict = browser.new_page()
        strict.on(
            "console", lambda m: errors.append(m.text) if m.type == "error" else None
        )
        strict.goto(f"http://127.0.0.1:{port}")
        strict.get_by_text("Connected").wait_for()
        strict.close()
        assert not errors
        # The driver evaluates strings, which the policy rightly forbids.
        page = browser.new_page(
            viewport={"width": 1360, "height": 850}, bypass_csp=True
        )
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{port}")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Connected')"
        )
        page.click("#demo")
        page.wait_for_function(
            "document.querySelector('video').readyState>=1", timeout=60000
        )
        assert page.locator(".clip").count() == 2
        page.wait_for_function("!document.querySelector('video').paused", timeout=60000)  # The demo plays
        page.locator("video").evaluate("(v)=>{v.pause();v.currentTime=1}")
        page.wait_for_function("document.querySelector('video').readyState>=2")
        page.wait_for_function(
            "document.querySelector('#clock').textContent==='00:00:01:00'"
        )
        page.wait_for_timeout(450)
        page.screenshot(path=shots / "desktop.png")
        page.locator(".clip.text").click()
        page.click("#edit")
        page.fill("#opacity", "72")  # In percent, saved with Enter
        page.press("#opacity", "Enter")
        page.wait_for_function("p.clips.title.opacity===0.72")
        page.wait_for_function("document.querySelector('#still').naturalWidth>0")
        handle = page.locator(".clip.text .right").bounding_box()
        x, y = handle["x"] + 4, handle["y"] + 10
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x - 240, y, steps=5)
        page.mouse.up()
        page.wait_for_function("p.clips.title.dur<1.95")
        # Another client edits. The open page must follow without a reload.
        assert run("MARKER beat AT 0.5")["status"] == "ok"
        page.wait_for_selector(".marker", timeout=15000)
        # Goals set by an agent appear in the same panel.
        goals = '{"size":"640x360","text":[{"text":"HyperCut"}],"duration":9}'
        assert run([dict(command="BRIEF", args=["set", goals])])["status"] == "ok"
        page.wait_for_function("p.brief")
        page.click("#check")
        page.wait_for_selector("#quality[open]", timeout=60000)
        assert "Goals met: 2 of 3" in page.inner_text("#issues"), page.inner_text("#issues")
        page.screenshot(path=shots / "quality.png")
        page.click("#qclose")
        page.click("#export")
        page.fill("#filename", "ui.mp4")
        page.click("#save")
        page.wait_for_selector(".job a", timeout=60000)
        assert (folder() / "out/ui.mp4").stat().st_size > 1000
        page.keyboard.press("ArrowRight")
        page.screenshot(path=shots / "after.png")
        page.set_viewport_size({"width": 390, "height": 844})
        page.click("#next")
        page.wait_for_function("document.querySelector('#still').naturalWidth>0")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=shots / "mobile.png", full_page=True)
        assert not errors
        browser.close()
