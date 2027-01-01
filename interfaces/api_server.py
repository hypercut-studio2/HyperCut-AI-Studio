import asyncio, json, os, secrets, re, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import (
    FastAPI,
    WebSocket,
    UploadFile,
    HTTPException,
    Depends,
    Request,
    Response,
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, ValidationError
from engine.model import duration, folder, safe
from engine import team
from engine.jobs import JOBS
from engine.merge import stretch
from engine.store import load as load_state, replace
from dsl.query import first
from dsl.runner import explain, run
from dsl.schema import VERSION, describe
from . import live
from .mcp_server import video_clip, perceive_video



@asynccontextmanager
async def life(app):
    """An export in parts that somebody has started goes on when the program is opened again."""
    from engine import parts

    root = folder()
    if parts.order(root):
        parts.AHEAD.start(root)
    yield


app = FastAPI(title="HyperCut AI Studio", version=VERSION, lifespan=life)
bearer = HTTPBearer(auto_error=False)


MAX_UPLOAD = int(float(os.getenv("HC_MAX_UPLOAD_MB", "20000")) * 1_000_000)


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/redoc")):  # These load a public CDN
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'self'"
        )
    return response


def valid(token):
    key = os.getenv("HC_TOKEN")
    return not key or secrets.compare_digest(key, token or "")


def guard(
    request: Request, auth: HTTPAuthorizationCredentials | None = Depends(bearer)
):
    if not valid(auth.credentials if auth else request.cookies.get("hc")):
        raise HTTPException(401, "Enter the HyperCut token")
    if not os.getenv("HC_TOKEN") and request.url.hostname not in (
        "testserver",
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        raise HTTPException(403, "LAN mode requires HC_TOKEN")
    origin = request.headers.get("origin")
    if origin and origin.split("://")[-1] != request.headers.get("host"):
        raise HTTPException(403, "Origin mismatch")


auth = [Depends(guard)]


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str
    args: list[str]


class Batch(BaseModel):
    script: str | list[Command]
    dry_run: bool = False
    expect_revision: int | None = None
    request_id: str | None = None
    by: str | None = None
    merge: bool = False
    uses: list[str] | None = None


class Job(BaseModel):
    command: str


@app.post("/session", dependencies=auth, include_in_schema=False)
def session(response: Response):
    if os.getenv("HC_TOKEN"):
        response.set_cookie(
            "hc", os.environ["HC_TOKEN"], httponly=True, samesite="strict"
        )
    return {"status": "ok"}


@app.post("/exec", dependencies=auth, operation_id="execute")
def execute(body: Batch):
    """Submit a DSL script or an ordered array of tokenized commands."""
    return run(**body.model_dump())


@app.get("/capabilities", dependencies=auth, operation_id="capabilities")
def capabilities(topic: str = ""):
    """Discover commands, properties, units, ranges and available local models."""
    try:
        return describe(topic)
    except ValueError as exc:
        raise HTTPException(404, dict(error=str(exc), suggestions=exc.suggestions))


_status = {}


@app.get("/status", dependencies=auth, operation_id="status")
def status():
    """Cheap change detection for clients that share a project.

    An open page asks every one or two seconds. A large project is only read again when it was saved."""
    root = folder()
    state, mark = root / "project.hcut", None
    if state.is_file():
        s = state.stat()
        mark = str(state), s.st_mtime_ns, s.st_size
    if mark is None or _status.get("mark") != mark:
        try:
            db = load_state(state)
        except ValueError as exc:  # The page offers to open the newest copy
            raise HTTPException(409, explain(exc, dict(clips={}, assets={}, tracks={}, markers={})))

        def following(steps):
            return first(steps[-1]) if steps else None

        last = db["undo"][-1] if db["undo"] else {}
        answer = dict(
            version=VERSION,
            revision=db["revision"],
            project=db["current"]["name"],
            duration=duration(db["current"]),
            undo=following(db["undo"]),
            redo=following(db["redo"]),
            undo_steps=stretch(db["undo"]),
            undo_by=last.get("by"),
            redo_steps=stretch(db["redo"]),
        )
        _status.update(mark=mark, answer=answer)  # Saved between the two looks, it is read once more the next time
    else:
        answer = _status["answer"]
    return dict(answer, team=team.read(root)["seq"])


@app.get("/team", dependencies=auth, operation_id="team")
async def team_board(after: int = 0, seq: int = -1, wait: float = 0):
    """Who works on the film, where their cursors are, and what they say. With seq from the last
    answer and wait in seconds it answers as soon as something is new. Orders go to /exec as TEAM."""
    root, end = folder(), asyncio.get_running_loop().time() + min(25.0, max(0.0, wait))
    while True:
        board = await run_in_threadpool(team.view, root, after)
        if board["seq"] != seq or asyncio.get_running_loop().time() >= end:
            return board
        await asyncio.sleep(0.12)


@app.post("/jobs", dependencies=auth, operation_id="startJob", status_code=202)
def start_job(body: Job):
    """Run one EXPORT, PREVIEW or INSPECT video/events/search/safezones command without blocking."""
    try:
        return JOBS.submit(body.command)
    except Exception as exc:
        raise HTTPException(
            400, explain(exc, dict(clips={}, assets={}, tracks={}, markers={}))
        )


@app.get("/jobs", dependencies=auth, operation_id="listJobs")
def list_jobs():
    return {"jobs": JOBS.list()}


@app.get("/jobs/{job}", dependencies=auth, operation_id="jobStatus")
def job_status(job: str):
    try:
        return JOBS.status(job)
    except KeyError:
        raise HTTPException(404, "Unknown job")


@app.delete("/jobs/{job}", dependencies=auth, operation_id="cancelJob")
def cancel_job(job: str):
    try:
        return JOBS.cancel(job)
    except KeyError:
        raise HTTPException(404, "Unknown job")


@app.get("/inspect/perceive_video", dependencies=auth, operation_id="perceiveVideo")
def perception(
    asset: str = "timeline",
    transcript: bool = False,
    objects: bool = False,
    speakers: int = 0,
):
    return perceive_video(asset, transcript, objects, speakers)


@app.post("/inspect/video_clip", dependencies=auth, operation_id="videoClip")
def review(
    start: str,
    end: str,
    fps: int = 24,
    resolution: str = "640x360",
    include_audio: bool = True,
    asset: str = "timeline",
    inline: bool = False,
):
    return video_clip(start, end, fps, resolution, include_audio, asset, inline)


@app.post("/upload", dependencies=auth, operation_id="uploadAsset")
def upload(file: UploadFile):
    name = file.filename or ""
    if not re.fullmatch(r"[\w .()-]+", name):
        raise HTTPException(400, "Use a simple filename")
    ext = Path(name).suffix.lower()
    if (
        ext
        not in ".mp4 .mov .webm .avi .mkv .mp3 .m4a .aac .wav .ogg .flac .png .jpg .jpeg .gif .webp .ttf .otf .woff .woff2 .cube .json .vtt .srt .ass".split()
    ):
        raise HTTPException(400, "Unsupported extension")
    group = (
        "fonts"
        if ext in (".ttf", ".otf", ".woff", ".woff2")
        else "luts"
        if ext == ".cube"
        else "assets"
    )
    path = safe(folder() / group, name)
    if path.exists():
        raise HTTPException(409, "Filename already in use")
    # Write aside first, so an interrupted upload never looks like a finished asset.
    temp = folder() / "cache" / ("upload-" + uuid.uuid4().hex)
    size = 0
    try:
        with temp.open("xb") as f:
            while block := file.file.read(1 << 20):
                size += len(block)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "File exceeds HC_MAX_UPLOAD_MB")
                f.write(block)
        if path.exists():
            raise HTTPException(409, "Filename already in use")
        replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {"path": group + "/" + name}


@app.get("/library", dependencies=auth)
def library(details: bool = False):
    """Files of the workspace. details adds size and time, the newest first."""
    root = folder()
    rows = {}
    for k in ("assets", "fonts", "luts", "out"):
        files = [f for f in (root / k).iterdir() if f.is_file()]
        if details:
            files = sorted(((f.name, f.stat()) for f in files), key=lambda r: -r[1].st_mtime)
            rows[k] = [dict(name=n, bytes=s.st_size, modified=round(s.st_mtime)) for n, s in files]
        else:
            rows[k] = [f.name for f in files]
    return rows


@app.get("/live/frame/{frame}", dependencies=auth, operation_id="liveFrame", response_class=Response)
def live_frame(frame: int, width: int = 960):
    """A quick JPEG of one frame for people. Agents use FRAME, which is exact."""
    try:
        data, revision = live.MONITOR.frame(folder(), frame, min(1920, max(160, width)))
    except Exception as exc:
        raise HTTPException(422, explain(exc, dict(clips={}, assets={}, tracks={}, markers={})))
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Revision": str(revision)})


@app.get("/live/outlines/{frame}", dependencies=auth, operation_id="liveOutlines")
def live_outlines(frame: int):
    """Corners of every clip in one frame as shares of the canvas, the top one last."""
    try:
        return live.MONITOR.outlines(folder(), frame)
    except Exception as exc:
        raise HTTPException(422, explain(exc, dict(clips={}, assets={}, tracks={}, markers={})))


def described(name):
    try:
        return live.media(name)
    except FileNotFoundError:
        raise HTTPException(404, "No such file in assets/")
    except Exception as exc:
        raise HTTPException(422, "This file cannot be read: " + str(exc)[:200])


@app.get("/media/{name}", dependencies=auth, operation_id="mediaFacts")
def media_facts(name: str):
    """Length, size and waveform of a file in assets/, and how many pictures its strip has."""
    return described(name)[0]


@app.get("/media/{name}/strip", dependencies=auth, operation_id="mediaStrip", response_class=FileResponse)
def media_strip(name: str):
    """Evenly spread small pictures of a film side by side."""
    path = described(name)[1]
    if not path:
        raise HTTPException(404, "This file has no pictures")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/out/{name}", dependencies=auth)
def media(name: str):
    path = safe(folder() / "out", name)
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


class MiniNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    at: float | None = None


class MiniSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    on: bool | None = None
    height: int | None = None
    every: int | str | None = None


@app.get("/mini/state", dependencies=auth, include_in_schema=False)
def mini_state():
    """The small window: where the AI stands, the newest low preview, the cuts and measured advice."""
    from engine import mini

    return mini.state(folder())


@app.get("/mini/video/{name}", dependencies=auth, include_in_schema=False)
def mini_video(name: str):
    from engine import mini

    path = mini.home(folder()) / name
    if not re.fullmatch(r"mini_\d+_\d+\.mp4", name) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4")


@app.post("/mini/note", dependencies=auth, include_in_schema=False)
def mini_note(body: MiniNote):
    from engine import mini

    try:
        return mini.note(folder(), body.text, body.at)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/mini/settings", dependencies=auth, include_in_schema=False)
def mini_settings(body: MiniSettings):
    from engine import mini

    try:
        every = None if body.every is None else mini.seconds(f"{body.every}s" if isinstance(body.every, int) else body.every)
        s = mini.settings(folder(), body.on, body.height, every)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if body.on:
        mini.draw(folder())
    return {k: s[k] for k in ("on", "height", "every")}


@app.post("/mini/now", dependencies=auth, include_in_schema=False)
def mini_now():
    from engine import mini

    return dict(started=mini.draw(folder()))


@app.websocket("/ws")
async def ws(socket: WebSocket):
    if (
        not valid(
            socket.cookies.get("hc")
            or socket.headers.get("authorization", "").removeprefix("Bearer ")
        )
        or socket.headers.get("origin", "").split("://")[-1]
        not in ("", socket.headers.get("host"))
        or (
            not os.getenv("HC_TOKEN")
            and socket.url.hostname
            not in ("127.0.0.1", "localhost", "testserver", "::1")
        )
    ):
        return await socket.close(code=1008)
    await socket.accept()
    from starlette.websockets import WebSocketDisconnect

    try:
        while True:
            try:
                body = Batch.model_validate(json.loads(await socket.receive_text()))
            except (ValueError, ValidationError) as exc:
                detail = str(exc).splitlines()[0]
                await socket.send_json(
                    dict(status="error", code="bad_request", error=detail, line=0)
                )
                continue
            await socket.send_json(await run_in_threadpool(execute, body))
    except WebSocketDisconnect:
        return


app.mount(
    "/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "web", html=True)
)
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HC_HOST", "127.0.0.1")
    if host not in ("localhost", "127.0.0.1") and len(os.getenv("HC_TOKEN", "")) < 20:
        raise SystemExit("Set HC_TOKEN to a long random secret first")
    uvicorn.run(app, host=host, port=int(os.getenv("HC_PORT", "8765")))
