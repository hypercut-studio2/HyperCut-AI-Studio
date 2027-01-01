"""Python SDK for HyperCut AI Studio.

    from hypercut_sdk import HyperCut

    with HyperCut(workspace="MyProject") as editor:
        editor.create_project("Example", 1920, 1080, 60)
        editor.import_asset("intro.mp4", asset_id="intro")
        editor.add_clip("intro", track="V1", start=0)
        editor.add_text("HELLO", start=1, duration=3)
        editor.export("final.mp4")

Local mode runs the engine in this process. Remote mode, HyperCut(url=...), talks to
a running server and has the same methods.
"""

import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

__all__ = ["HyperCut", "HyperCutError"]


class HyperCutError(RuntimeError):
    """A rejected request. Nothing was changed."""

    def __init__(self, result):
        self.result = result
        self.code = result.get("code", "error")
        self.hint = result.get("hint")
        self.suggestions = result.get("suggestions", [])
        text = f"[{self.code}] {result.get('error')}"
        if self.suggestions:
            text += f" Did you mean {', '.join(self.suggestions)}?"
        super().__init__(text)


def _text(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.9f}".rstrip("0").rstrip(".")
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"))
    if isinstance(v, tuple):
        return ",".join(map(_text, v))
    return str(v)


def _options(values):
    out = []
    for k, v in values.items():
        if v is None:
            continue
        if k == "stroke" and isinstance(v, tuple):
            out += ["stroke", str(v[0]), _text(v[1])]
        else:
            out += [k.rstrip("_"), _text(v)]  # in_ is a word that Python keeps for itself
    return out


class HyperCut:
    def __init__(self, workspace=None, url=None, token=None, by=None):
        """by names the editor in the history, or is a seat of the team: shots, titles, sound, effects,
        precision, check."""
        if workspace is not None and url is not None:
            raise ValueError("Choose a local workspace or a server URL")
        self.url, self._batch, self._dry, self.by = url, None, False, by
        self.revision = None
        if url:
            import httpx

            head = {"Authorization": "Bearer " + token} if token else {}
            self._http = httpx.Client(base_url=url, headers=head, timeout=600)
        else:
            root = Path(workspace or os.getenv("HC_HOME", "studio")).resolve()
            root.mkdir(parents=True, exist_ok=True)
            # The engine resolves optional model files through HC_HOME.
            os.environ["HC_HOME"] = str(root)
            from engine.model import folder

            self.root = folder()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.url:
            self._http.close()

    # ------------------------------------------------------------ transport

    def execute(self, script, dry_run=False, expect_revision=None, request_id=None, merge=False, uses=None):
        """Send DSL text or a list of {command, args}. Raises HyperCutError.

        With merge a batch that was planned on expect_revision is applied on top of newer edits,
        unless somebody touched what it changes, names, lies next to, or lists in uses."""
        body = dict(
            script=script,
            dry_run=dry_run,
            expect_revision=expect_revision,
            request_id=request_id,
            by=self.by,
            merge=merge,
            uses=uses,
        )
        if self.url:
            r = self._http.post("/exec", json=body)
            r.raise_for_status()
            r = r.json()
        else:
            from dsl.runner import run

            r = run(root=self.root, **body)
        if r["status"] != "ok":
            raise HyperCutError(r)
        self.revision = r["revision"]
        return r

    def _do(self, command, *args):
        row = dict(command=command, args=[_text(a) for a in args])
        if self._batch is not None:
            self._batch.append(row)
            return None
        return self.execute([row])

    def _ask(self, command, *args):
        if self._batch is not None:
            raise RuntimeError("Queries are not available inside a batch")
        return self.execute([dict(command=command, args=list(map(_text, args)))])[
            "results"
        ][0]

    @contextmanager
    def batch(self, dry_run=False):
        """Collect edits and apply them as one undoable transaction.

        The yielded dictionary receives the result when the block ends."""
        if self._batch is not None:
            raise RuntimeError("Batches cannot be nested")
        self._batch, result = [], {}
        try:
            yield result
            rows, self._batch = self._batch, None
            if rows:
                result.update(self.execute(rows, dry_run=dry_run))
        finally:
            self._batch = None

    # ------------------------------------------------------------ project

    def create_project(self, name, width=1920, height=1080, fps=30, background=None):
        self._do("PROJECT", "new", name, f"{width}x{height}", f"{fps}fps")
        if background:
            self._do("PROJECT", "background", background)

    def state(self, compact=True, **filters):
        """Timeline state. Filters: clips, track, kind, start, end, limit, offset."""
        a = ["timeline"]
        if compact:
            a.append("--compact")
        for k in ("track", "kind", "limit", "offset"):
            if filters.get(k) is not None:
                a += ["--" + k, filters[k]]
        if filters.get("clips"):
            a += ["--clips", ",".join(filters["clips"])]
        if "start" in filters or "end" in filters:
            a += ["--range", filters.get("start", 0), filters.get("end", 1e9)]
        return self._ask("INSPECT", *a)

    def capabilities(self, topic=""):
        return self._ask("HELP", *topic.split())

    def issues(self):
        r = self.execute("INSPECT gaps\nINSPECT overlaps\nINSPECT conflicts")
        return {k: v for row in r["results"] for k, v in row.items()}

    def snapshot(self, name):
        self._do("SNAPSHOT", name)

    def restore(self, name):
        self._do("RESTORE", name)

    def diff(self, snapshot):
        return self._ask("INSPECT", "diff", snapshot)

    def undo(self):
        return self.execute("UNDO")

    def redo(self):
        return self.execute("REDO")

    # ------------------------------------------------------------ media

    def import_asset(self, path, asset_id=None):
        """Copy or upload a file into the workspace, then register it."""
        path = Path(path)
        name = path.name
        if self.url:
            with path.open("rb") as f:
                r = self._http.post("/upload", files={"file": (name, f)})
            if r.status_code == 409:
                raise HyperCutError(
                    dict(code="exists", error=f"{name} is already uploaded")
                )
            r.raise_for_status()
        elif path.resolve().parent != self.root / "assets":
            dest = self.root / "assets" / name
            if not path.is_file():
                raise FileNotFoundError(path)
            if dest.exists() and dest.stat().st_size != path.stat().st_size:
                raise FileExistsError(f"A different assets/{name} already exists")
            if not dest.exists():
                shutil.copyfile(path, dest)
        asset_id = asset_id or re.sub(r"[^\w.-]", "_", path.stem)
        self._do("IMPORT", name, "AS", asset_id)
        return asset_id

    # ------------------------------------------------------------ timeline

    def add_clip(
        self,
        asset,
        track="V1",
        start=0,
        id=None,
        source_in=None,
        source_out=None,
        duration=None,
        **props,
    ):
        """duration trims at normal speed. Use set or SPEED for retiming."""
        if duration is not None and source_out is None:
            source_out, duration = (source_in or 0) + duration, None
        a = ["add", asset, "ON", track, "AT", start]
        for k, v in (("IN", source_in), ("OUT", source_out), ("DUR", duration)):
            if v is not None:
                a += [k, v]
        return self._added("CLIP", a, id, props)

    def add_text(self, text, start=0, duration=3, track="T1", id=None, **props):
        a = ["add", text, "ON", track, "AT", start, "DUR", duration]
        return self._added("TEXT", a, id, props)

    def add_shape(self, shape, start=0, duration=3, track="V1", id=None, **props):
        a = ["add", shape, "ON", track, "AT", start, "DUR", duration]
        return self._added("SHAPE", a, id, props)

    def add_scene(
        self, name, document=None, start=0, duration=None, track="V1", id=None, **props
    ):
        """Place a structured animation. Pass a dict to define or replace it."""
        if document is not None:
            self._do("SCENE", "define", name, document)
        a = ["add", name, "ON", track, "AT", start]
        if duration is not None:
            a += ["DUR", duration]
        return self._added("SCENE", a, id, props)

    def _added(self, command, a, id, props):
        if id is None:
            self._count = getattr(self, "_count", 0) + 1
            id = f"{command.lower()}_{int(time.time() * 1000) % 10**9}_{self._count}"
        self._do(command, *a, "AS", id, *_options(props))
        return id

    def add_track(self, id, type="video"):
        self._do("TRACK", "add", type, id)

    def set(self, clip, **props):
        self._do("SET", clip, *_options(props))

    def animate(self, clip, prop, keys):
        """keys: [(time, value), (time, value, easing), ...] relative to the clip."""
        a = ["set", f"{clip}.{prop}"]
        for i, (t, v, *curve) in enumerate(keys):
            a += (["->"] if i else []) + ["AT", t, "VALUE", v]
            a += ["EASE", curve[0]] if curve else []
        self._do("KEYFRAME", *a)

    def smooth(self, clip, prop, ends="rest"):
        """Remove abrupt speed changes between keys."""
        self._do("KEYFRAME", "smooth", f"{clip}.{prop}", ends)

    def curve(self, clip, prop, samples=25):
        """Keys, sampled values, peak speed, overshoot and speed jumps."""
        return self._ask("INSPECT", "curve", f"{clip}.{prop}", "--samples", samples)

    def transition(self, clip, side, name, duration, easing="ease-in-out"):
        self._do("TRANSITION", clip, side, name, duration, easing)

    def split(self, clip, at, new_id):
        self._do("CLIP", "split", clip, "AT", at, "AS", new_id)
        return new_id

    def trim(self, clip, start, end):
        self._do("CLIP", "trim", clip, start, end)

    def move(self, clip, start, track=None):
        self._do("CLIP", "move", clip, "AT", start, *(["ON", track] if track else []))

    def remove(self, clip, ripple=False):
        self._do("CLIP", "ripple" if ripple else "lift", clip)

    # ------------------------------------------------------------ review

    def events(self, asset="timeline"):
        return self._ask("INSPECT", "events", asset)

    def search(self, query, asset="timeline", limit=5):
        return self._ask("INSPECT", "search", asset, query, "--limit", limit)

    def find(self, words, asset="all", limit=5):
        """Moments that look like the description, best first."""
        return self._ask("FIND", words, "IN", asset, "--limit", limit)

    def fonts(self, words="", text="", limit=12):
        """Fonts that fit a look, mood, script or name. Pass a name to font=."""
        return self._ask("FONTS", words, "--text", text, "--limit", limit)

    def safe_zones(self, start, end, asset="timeline"):
        return self._ask("INSPECT", "safezones", asset, start, end)

    def quality(self, start=None, end=None, static=False):
        span = (
            []
            if start is None and end is None
            else [start or 0, 1e9 if end is None else end]
        )
        return self._ask("QUALITY", *span, *(["--static"] if static else []))

    def effects(self, group=None):
        """Ready-made effects: look, beat, motion, trail, subject, inside, opening, repair, glitch, light, particles or film."""
        return self._ask("FX", "list", *([group] if group else []))

    def effect(self, clip, name, **settings):
        """Add a ready-made effect to a clip, or to the whole picture with "all". hits="beat" follows the music."""
        self._do("FX", "add", clip, name, *_options(settings))

    def plays(self):
        """Ready-made plays with time, such as rewind, stutter, freeze and velocity."""
        return self._ask("TIME", "list")

    def play(self, clip, name, **settings):
        """Let a clip run back and forward, stutter or go with the beat. at and length are seconds of the clip."""
        long = settings.pop("length", None)
        self._do("TIME", "add", clip, name, *_options({**settings, **({"for": long} if long is not None else {})}))

    def popout(self, photo, **settings):
        """The subject of a photo steps out in front of its background. style is sticker, shadow, glow or plain."""
        self._do("POPOUT", photo, *_options(settings))

    def colour(self, clip="all", like=None, amount=1.0):
        """Correct what is wrong with the colours of a clip or of all, or make a clip look like another one."""
        self._do("COLOR", *(["match", clip, "to", like] if like else ["auto", clip]), "amount", amount)

    def balance(self, clip, x, y, at=None):
        """White balance: x, y is a place in the finished picture that is white or grey in reality."""
        self._do("COLOR", "balance", clip, f"{x},{y}", *(["FRAME", at] if at is not None else []))

    def cut_out(self, clip, what="person", at=None, frame=None, id=None, quality="fine"):
        """Cut something out exactly, picture by picture: eyes, whites, irises, pupils, person, subject, or object, box
        and circle with at=(x, y, ...). frame is the moment of the film in which the place was seen. Returns its name,
        for effect(clip, name, in_=...) and effect(clip, name, out=...)."""
        spot = [",".join(str(v) for v in at)] if at else []
        words = ["AT", *spot] if spot and what not in ("object", "box", "circle") else spot
        r = self._do("CUTOUT", "find", clip, what, *words, *(["FRAME", frame] if frame is not None else []), *(["AS", id] if id else []), "QUALITY", quality)
        return r["affected_ids"][0] if isinstance(r, dict) else id

    def behind(self, clip, name="person"):
        """Put a cut-out in front of the titles, which then stand behind it."""
        self._do("CUTOUT", "front", clip, name)

    def steady(self, clip, mode="smooth", amount=0.6, crop=0.12):
        """Take the shaking out. mode is smooth, still (like a tripod) or off."""
        self._do("STABILIZE", clip, *(["off"] if mode == "off" else ["MODE", mode, "AMOUNT", amount, "CROP", crop]))

    def add_chart(self, kind, data, start=0, duration=4, track="T1", id=None, **settings):
        """A graph that draws itself: column, bar, line, area, pie, donut, number, progress or race. data is a dict, a
        list of pairs, or the name of a CSV file."""
        numbers = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        return self._added("CHART", ["add", kind, numbers, "ON", track, "AT", start, "DUR", duration], id, settings)

    def quick_preview(self, start=None, end=None):
        """A small film with sound, to look at before the full export. Returns its path, or its URL from a server."""
        r = self.execute([dict(command="PREVIEW", args=["film", *([] if start is None else [_text(start), _text(end)])])])
        return self._output(r["preview_url"])

    def preview_good(self):
        """The person likes the last preview, so the export in full quality can be made."""
        self.execute([dict(command="PREVIEW", args=["good"])])

    def ab_find(self, length=2.5):
        """The strongest moment of the film, and why."""
        return self._ask("AB", "find", length)

    def ab_make(self, start=None, end=None, about="feel", versions=None):
        """Two versions of one moment in one film, A and then B. about is feel, camera or colour. versions is a dict of
        your own: {"about": ..., "A": {"name": ..., "does": {"camera": ["FX add {clip} punch HITS {hits}"]}}, "B": ...}."""
        span = [] if start is None else [start, end]
        return self._ask("AB", "make", *span, *([json.dumps(versions, ensure_ascii=False)] if versions else ["ABOUT", about]))

    def ab_choose(self, version=None, **parts):
        """What the person said: ab_choose("A"), ab_choose("B", sound="A") or ab_choose(sound="A", camera="B")."""
        return self._ask("AB", "choose", *([version] if version else ["mix"]), *(f"{k}={v}" for k, v in parts.items()))

    def ab_rest(self, *clips):
        """A beginning by rules for the rest of the film in the chosen style."""
        return self._ask("AB", "rest", *clips)

    def read(self, film="timeline", start=None, end=None, after=None, pages=12, large=False):
        """Every 5 seconds as one image with 50 numbered pictures, and what happens between them with exact frames.

        after compares with the film before the edit: True for the earlier reading of the same place, a name such as
        "raw", or ("raw", 0, 5)."""
        span = [] if start is None and end is None else [start or 0, *([end] if end is not None else [])]
        old = [] if not after else ["AFTER"] if after is True else ["AFTER", *([after] if isinstance(after, str) else after)]
        return self._ask("READ", film, *span, *old, "--pages", pages, *(["--large"] if large else []))

    def read_frame(self, film, number):
        """One frame of a film in full size."""
        return self._ask("READ", film, "FRAME", number)

    def read_done(self):
        """The editing is completed: delete the pictures of READ and WATCH and the preview films, and nothing else."""
        return self._ask("READ", "done")

    def watch(self, film="timeline", start=None, end=None, beside=None, pages=4, full=False):
        """Look at and listen to a whole film: a report in words, and pictures of its shots, movement and sound."""
        span = [] if start is None else [start, end]
        return self._ask("WATCH", film, *span, *(["VS", beside] if beside else []), "--pages", pages, *(["--full"] if full else []))

    def scopes(self, at, clip=None):
        """Waveform, parade, vectorscope and histogram of one picture as numbers with remarks, and as one sheet."""
        return self._ask("INSPECT", "scopes", at, *([clip] if clip else []))

    def add_formula(self, tex, start=0, duration=3, track="T1", id=None, **settings):
        """A formula such as r"\\frac{a}{b}". write=1.2 lets it write itself within that time."""
        return self._added("FORMULA", ["add", tex, "ON", track, "AT", start, "DUR", duration], id, settings)

    def sync(self, *clips, fix=True, to="beat", within=None):
        """Put cuts, titles and effects on the frame closest to the beat, or only measure with fix=False.

        Returns the distances before and after in milliseconds, and what stays with the reason."""
        return self._ask("SYNC", "fix" if fix else "show", *clips, "to", to, *(["within", within] if within and fix else []))

    def nudge(self, clip, by, side="start"):
        """Move an edge (start, end), the clip (both) or what it shows (content) by "10ms", "-10ms" or "1f"."""
        self._do("CLIP", "nudge", clip, side, "BY", by)

    def detail(self, start, end):
        """Up to five seconds frame by frame: pictures, sound every 10 ms, hits, beats, edges and remarks."""
        return self._ask("INSPECT", "detail", start, end)

    def inspect(self, what, *of, start=None, end=None, objects=False, transcript=False):
        """segment, motion, subjects, continuity, composition, audio_sync, frames, visibility,
        typography, differences, workflow or techniques. of names an asset, clip, version or technique."""
        a = [what, *of]
        if start is not None or end is not None:
            a += [start or 0, 1e9 if end is None else end]
        return self._ask("INSPECT", *a, *(["--objects"] if objects else []), *(["--transcript"] if transcript else []))

    def plan(self, plan=None, action="show"):
        """Store a plan (dict), or run draft, show, check, build, review, fix, versions or clear."""
        return self._ask("PLAN", *(["set", plan] if plan is not None else [action]))

    def memory(self, key=None, value=None):
        """Read the memory of this project, or set one key."""
        if value is not None:
            return self._ask("MEMORY", "set", key, value)
        return self._ask("MEMORY", "show", *([key] if key else []))

    def team(self, order=None, *seats):
        """Who works on the film and what they do. order is pause, resume, stop or open."""
        if order:
            self._ask("TEAM", order, *seats)
        return self._ask("TEAM", "show")

    def make(self, wish="", seats=None, files=None, wait=True, progress=None):
        """Let the seven helpers of HyperCut make or complete the film, offline.

        Returns the state of the run with its summary. progress gets every new message."""
        args = ["start", *([wish] if wish else [])]
        args += ["seats", ",".join(seats)] if seats else []
        args += ["files", ",".join(files)] if files else []
        started = self._ask("TEAM", *args)
        if not wait:
            return started
        seen = 0
        while True:
            board = self._ask("TEAM", "show", seen)
            for note in board["notes"] if progress else ():
                progress(note)
            seen = board["n"]
            if not board["working"]:
                return dict(started, **{k: board["run"].get(k) for k in ("state", "took", "summary", "why")})
            time.sleep(0.4)

    def templates(self):
        """Designs with their fields, and the brands of this project."""
        return self._ask("TEMPLATE", "list")

    def brief(self, **goals):
        """Set the goals to check. Without arguments, return the current ones."""
        return self._ask("BRIEF", *(["set", goals] if goals else ["show"]))

    def check(self, file=None, fix=False, versions=False):
        """Measure the timeline, an export or every snapshot against the brief."""
        a = [file] if file else ["fix"] if fix else ["--versions"] if versions else []
        return self._ask("CHECK", *a)

    def fix(self):
        return self._ask("QUALITY", "fix")["fixed"]

    def _output(self, url):
        return url if self.url else self.root / url.lstrip("/")

    def preview(self, start, end, size="640x360", fps=24):
        r = self.execute(
            [
                dict(
                    command="PREVIEW",
                    args=["clip", _text(start), _text(end), size, f"{fps}fps"],
                )
            ]
        )
        return self._output(r["preview_url"])

    def frame(self, at, name="frame.png"):
        return self._output(self._ask("FRAME", at, name)["url"])

    def export(self, name, *options, wait=True, progress=None):
        """Render a delivery. Returns its path or URL, or the job when wait is False."""
        command = " ".join(["EXPORT", '"' + str(name) + '"', *map(str, options)])
        if self.url:
            r = self._http.post("/jobs", json={"command": command})
            if r.status_code == 400:
                raise HyperCutError(r.json()["detail"])
            r.raise_for_status()
            job = r.json()
        else:
            from engine.jobs import JOBS

            job = JOBS.submit(command, self.root)
        while wait:
            job = self.job(job["id"])
            if progress:
                progress(job)
            if job["status"] == "done":
                return self._output(job["url"])
            if job["status"] in ("error", "cancelled"):
                raise HyperCutError(
                    dict(code=job["status"], error=job["error"] or "Cancelled")
                )
            time.sleep(0.15)
        return job

    def job(self, id):
        if self.url:
            r = self._http.get("/jobs/" + id)
            r.raise_for_status()
            return r.json()
        from engine.jobs import JOBS

        return JOBS.status(id, self.root)

    def cancel(self, id):
        if self.url:
            return self._http.delete("/jobs/" + id).json()
        from engine.jobs import JOBS

        return JOBS.cancel(id, self.root)

    def verify(self, name="timeline", level=None):
        """Checks of a finished file or of the timeline, each PASS, WARNING, FAIL or UNCHECKED."""
        return self._ask("VERIFY", Path(name).name, *([level] if level else []))
