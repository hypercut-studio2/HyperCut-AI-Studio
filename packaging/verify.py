"""Extract the packaged Windows program into a new folder and use it like a new user.

    python packaging/verify.py [ARCHIVE]

It runs with a PATH that knows Windows only and without a network for models. It covers the
command line, MCP, offline models, the server, import, fonts, timeline commands, quick
pictures, a preview, an export with its check, the project after a restart, the team, and what
needs the exact ear, the search for colours, the letters of formulas and the outline of a subject. With
HC_BROWSER set to a Chromium program it also opens the page under its real security policy.
"""

import sys, tempfile, zipfile, os, subprocess, time, asyncio, io, math, wave
from pathlib import Path
import socket, shutil, json
import httpx, av

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsl.schema import VERSION
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ARCHIVE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else str(Path(__file__).resolve().parents[1] / f"releases/{VERSION}/HyperCut-AI-Studio-{VERSION}-windows-x64.zip")
)


async def check_mcp(exe, env):
    async with stdio_client(
        StdioServerParameters(command=str(exe), args=["mcp"], env=env)
    ) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            response = await session.call_tool(
                "execute", {"script": "INSPECT timeline"}
            )
            assert response.structuredContent["new_duration"] == 2


def check(base):
    exe = base / "runtime/HyperCut.exe"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        HC_PORT=str(port),
        HF_HUB_OFFLINE="1",
        HF_HOME=str(base / "hf"),
        PATH=os.environ["SystemRoot"] + r"\system32;" + os.environ["SystemRoot"],
        HC_HOME=str(base / "studio"),
        HC_HOST="127.0.0.1",
        HC_TOKEN="verify-local-studio-only",
    )
    script = (base / "examples/opening.hcs").read_text()
    result = subprocess.run(
        [exe, "cli"],
        input=script,
        text=True,
        capture_output=True,
        env=env,
        cwd=base,
        timeout=120,
    )
    assert result.returncode == 0, (result.stderr, result.stdout)
    with av.open(str(base / "studio/out/opening.mp4")) as f:
        assert f.streams.audio and len(list(f.decode(video=0))) == 48
    print("Binary MP4 passed", flush=True)
    disconnected = subprocess.run(
        [exe, "mcp"], env=env, input=b"", capture_output=True, timeout=60
    )
    assert disconnected.returncode == 0 and b"Traceback" not in disconnected.stderr, (
        disconnected.stderr
    )
    asyncio.run(check_mcp(exe, env))
    print("Binary MCP passed", flush=True)
    fixture = Path("build/jfk.flac")
    if fixture.is_file():
        shutil.copyfile(fixture, base / "studio/assets/test.flac")
        shutil.copyfile(
            base / "studio/out/opening.mp4", base / "studio/assets/intro.mp4"
        )
        batch = """PROJECT new Offline 320x180 24fps
IMPORT test.flac AS speech
CAPTIONS auto speech MODEL tiny
CAPTIONS export words.srt
IMPORT intro.mp4 AS source
CLIP add source AS subject RIFE rife49.onnx CUTOUT on
FRAME f:8.5 half.png
INSPECT video source --objects"""
        result = subprocess.run(
            [exe, "cli"],
            input=batch,
            text=True,
            capture_output=True,
            env=env,
            cwd=base,
            timeout=180,
        )
        assert result.returncode == 0 and json.loads(result.stdout)["status"] == "ok", (
            result.stdout,
            result.stderr,
        )
        assert (
            "country"
            in (base / "studio/out/words.srt").read_text(encoding="utf8").lower()
        )
        assert "objects" in json.loads(result.stdout)["results"][-1]
        assert (base / "studio/out/half.png").stat().st_size > 200
        subprocess.run(
            [exe, "cli", "UNDO"], env=env, cwd=base, check=True, stdout=subprocess.PIPE
        )
        print("Offline models passed", flush=True)
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": "Bearer " + env["HC_TOKEN"]},
        timeout=httpx.Timeout(30, connect=1),
        trust_env=False,
    ) as client:
        proc = subprocess.Popen([exe], env=env, cwd=base)
        try:
            wait(client, proc)
            assert "HyperCut" in client.get("/").text
            assert client.get("/library").status_code == 200
            assert client.get("/openapi.json").json()["openapi"].startswith("3.1")
            for _ in range(120):
                if list((base / "studio/cache").glob("*.json")):
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("Background index missing")
            r = client.get("/inspect/perceive_video").json()
            assert len(r["results"][0]["frame_energy"]) == 48, r
            print("Packaged API, UI entry, background analysis passed", flush=True)
            edited = use(client, base)
            look(f"http://127.0.0.1:{port}", env["HC_TOKEN"])
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        proc = subprocess.Popen([exe], env=env, cwd=base)  # Close and open again
        try:
            wait(client, proc)
            again = do(client, "INSPECT timeline")["results"][0]
            assert again["clips"] == edited["clips"] and again["name"] == "Second day", again["name"]
            assert do(client, "UNDO")["status"] == "ok" and do(client, "REDO")["status"] == "ok"
            print("Project after a restart passed", flush=True)
            crew(client)
            exact(client)
            cut(client)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def wait(client, proc):
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError("Packaged server exited")
        try:
            return client.get("/status").raise_for_status()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            time.sleep(0.4)
    raise TimeoutError()


def do(client, script):
    r = client.post("/exec", json=dict(script=script)).json()
    assert r["status"] == "ok", r
    return r


def job(client, command):
    r = client.post("/jobs", json=dict(command=command)).json()
    for _ in range(300):
        r = client.get("/jobs/" + r["id"]).json()
        if r["status"] not in ("queued", "running"):
            break
        time.sleep(0.3)
    assert r["status"] == "done", r
    return r


def use(client, base):
    """A first small film, the way the page makes it."""
    film = (base / "studio/out/opening.mp4").read_bytes()
    assert client.post("/upload", files=dict(file=("first film.mp4", film))).status_code == 200
    facts = client.get("/media/first film.mp4").json()
    assert facts["tiles"] >= 6 and facts["peaks"], facts
    assert client.get("/media/first film.mp4/strip").content[:2] == b"\xff\xd8"
    do(client, """PROJECT new "Second day" 640x360 30fps
IMPORT "first film.mp4" AS film
CLIP add film ON V1 AT 0 OUT 1.5 AS one COVER on
CLIP add film ON V1 AT 1.5 IN .3 OUT 1.8 AS two COVER on
CLIP trim one 0 1.2 RIPPLE all
TRANSITION between one two dissolve .2
TEXT add "नमस्ते Hello" ON T1 AT .3 DUR 1.5 AS title FONT "Segoe UI Bold" SIZE 60
ADJUST all CONTRAST 10""")
    seen = do(client, "INSPECT typography title\nQUALITY\nINSPECT visibility title")["results"]
    # The opening film has a silent sound track. The check has to notice exactly that
    assert {i["code"] for i in seen[1]["issues"] if i["severity"] == "error"} == {"silent_mix"}, seen[1]["issues"]
    sound = io.BytesIO()
    with wave.open(sound, "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(b"".join(round(9000 * math.sin(i * 0.0576) * (1 + math.sin(i / 9000)) / 2).to_bytes(2, "little", signed=True) for i in range(3 * 48000)))
    assert client.post("/upload", files=dict(file=("tune.wav", sound.getvalue()))).status_code == 200
    do(client, "IMPORT tune.wav AS tune\nCLIP add tune ON A1 AT 0 OUT 2.7 AS music FADEOUT .5\nAUDIO master LUFS -16 PEAK -1")
    assert not [i for i in do(client, "QUALITY")["results"][0]["issues"] if i["severity"] == "error"]
    for _ in range(100):  # The lock of the background index is short
        r = client.get("/live/frame/20?width=480")
        if r.status_code == 200:
            break
        time.sleep(0.2)
    assert r.content[:2] == b"\xff\xd8", r.text
    assert {c["clip"] for c in client.get("/live/outlines/20").json()["clips"]} >= {"one", "title"}
    preview = job(client, "PREVIEW clip 0 1s 320x180")
    assert len(client.get(preview["url"]).content) > 1000
    done = job(client, 'EXPORT "second.mp4"')
    assert client.get(done["url"]).content[4:8] == b"ftyp"
    checked = do(client, "VERIFY second.mp4")["results"][0]
    assert checked["verdict"] in ("PASS", "WARNING") and not checked["counts"]["FAIL"], checked
    print("Import, fonts, timeline, preview, export and its check passed:", checked["verdict"], flush=True)
    return do(client, "INSPECT timeline")["results"][0]


def crew(client):
    """The helpers make a small film inside the packed program."""
    do(client, 'PROJECT new "Team" 640x360 30fps')
    do(client, [dict(command="TEAM", args=["start", "2 seconds, title 'Hello'", "files", '["first film.mp4", "tune.wav"]'])])
    for _ in range(600):
        board = client.get("/team").json()
        if not board["working"]:
            break
        time.sleep(0.3)
    assert board["run"]["state"] == "done" and {s["state"] for s in board["seats"]} == {"done"}, (board["run"], board["notes"])
    clips = do(client, "INSPECT timeline")["results"][0]["clips"]
    assert {c.get("by") for c in clips.values()} == {"shots", "titles", "sound"}, clips
    do(client, "UNDO by titles")
    print("The team passed:", board["run"]["summary"]["text"], flush=True)


def exact(client):
    """Cuts on the beat, measured colours, a cut-out, a formula and the very small timeline."""
    import cv2, numpy as np

    t = np.arange(6 * 48000) / 48000
    since = (t - 0.2) % 0.5
    x = np.where(t < 0.2, 0, 0.7 * np.sin(2 * np.pi * 70 * since) * np.exp(-since * 25))
    sound = io.BytesIO()
    with wave.open(sound, "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes((x * 32000).astype("<i2").tobytes())
    photo = cv2.GaussianBlur(np.random.default_rng(1).integers(20, 120, (360, 640, 3), np.uint8), (0, 0), 9)
    cv2.ellipse(photo, (320, 200), (70, 130), 0, 0, 360, (60, 70, 210), -1, cv2.LINE_AA)
    for name, data in (("beat.wav", sound.getvalue()), ("photo.png", cv2.imencode(".png", photo)[1].tobytes())):
        assert client.post("/upload", files=dict(file=(name, data))).status_code == 200
    do(client, """PROJECT new "Exact" 640x360 30fps
IMPORT beat.wav AS beat
IMPORT photo.png AS photo
IMPORT "first film.mp4" AS film
CLIP add beat ON A1 AT 0 OUT 5 AS music
CLIP add photo ON V1 AT 0 DUR 1.27 AS one COVER on
CLIP add film ON V1 AT 1.27 IN .1 OUT 1.6 AS two COVER on""")
    fixed = do(client, "SYNC fix")["results"][0]
    assert abs(fixed["bpm"] - 120) < 0.01 and fixed["after"]["largest_ms"] < 17.5, fixed
    r = do(client, "COLOR auto all\nPOPOUT one STYLE sticker\nTIME add two rewind AT .6 FOR .5\nFX add two punch HITS beat")
    assert not [w for w in r["warnings"] if "model" in w["message"]], r["warnings"]
    do(client, [dict(command="FORMULA", args=["add", r"\frac{\sqrt{x}}{2}", "ON", "T1", "AT", "0", "DUR", "1", "AS", "f", "WRITE", "0.4"])])
    close = do(client, "INSPECT detail .8 1.8")["results"][0]
    assert len(close["pictures"]) >= 30 and abs(close["edges"][0]["beat_ms"]) < 17.5, close["edges"]
    for script in ("SHEET .8 1.8 fine.png --detail", "FRAME .9 made.png"):
        assert client.get(do(client, script)["preview_url"]).content[:4] == b"\x89PNG"
    print("Exact timing, colours, cut-outs and formulas passed", flush=True)


def cut(client):
    """Exact cut-outs, effects inside them, charts, scopes, a steady picture and an export in parts."""
    do(client, """PROJECT new "Cut" 640x360 30fps
IMPORT photo.png AS photo
IMPORT "first film.mp4" AS film
CLIP add photo ON V1 AT 0 DUR 2 AS one
CLIP add film ON V1 AT 2 OUT 1.5 AS two
CUTOUT find one object .5,.55 AS thing
FX add one flames IN thing
FX add one wavy OUT thing SPEED 0:0.5,1:2
STABILIZE two""")
    row = do(client, "CUTOUT show thing")["results"][0]["cutouts"][0]
    assert 0.09 < row["share"] < 0.16, row  # The ellipse in the photo covers 12% of it
    none = client.post("/exec", json=dict(script="CUTOUT find one whites")).json()
    assert none["status"] == "error" and "No eyes" in none["error"], none  # The finder for faces is part of the program
    do(client, [dict(command="CHART", args=["add", "column", '{"a":2,"b":5}', "ON", "T1", "AT", "0.5", "DUR", "1.5", "AS", "chart"])])
    scopes = do(client, "INSPECT scopes 1")["results"][0]
    assert scopes["sheet"].startswith("data:image/jpeg") and scopes["white_point"] > scopes["black_point"]
    done = job(client, 'EXPORT "parts.mp4" PARTS 2s')
    assert client.get(done["url"]).content[4:8] == b"ftyp"
    checked = do(client, "VERIFY parts.mp4")["results"][0]
    assert not checked["counts"]["FAIL"], checked
    print("Exact cut-outs, charts, scopes, steady pictures and export in parts passed:", checked["verdict"], flush=True)


def look(url, token):
    if not os.getenv("HC_BROWSER"):
        return print("The page was not opened. Set HC_BROWSER to test it", flush=True)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["HC_BROWSER"], headless=True)
        page, errors = browser.new_page(viewport=dict(width=1366, height=768)), []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "401" not in m.text else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("dialog", lambda d: d.accept(token))
        page.goto(url)
        page.get_by_text("Connected").wait_for(timeout=60000)
        page.locator(".clip.text").click()
        page.locator("#words").wait_for()
        assert page.locator(".clip").count() == 5 and not errors, errors
        if os.getenv("HC_SHOTS"):
            page.wait_for_timeout(1500)
            page.screenshot(path=Path(os.environ["HC_SHOTS"]) / "packaged.png")
        browser.close()
    print("The page passed in a browser", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(folder)
        check(Path(folder) / "HyperCut-AI-Studio")
