"""TEAM: seven helpers of HyperCut work on one film at the same time, and AI apps can take their seats.

The helpers in dsl/helpers.py, dsl/finish.py and dsl/cutter.py think side by side. They tell each other what they found out, save
through the same commands as everybody else, and wait, stop or keep away when the person wants
it. They follow fixed rules and measurements. No language model, no account and no internet is
involved."""

import hashlib, json, os, queue, re, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine import store, team
from engine.model import duration, probe, seconds
from . import wishes
from .schema import EditError, closest

EYES = min(3, max(1, (os.cpu_count() or 2) - 1))  # Films that are looked at side by side. More are not faster on four cores
MOVING = ".mp4 .mov .webm .avi .mkv".split()
STILLS = ".png .jpg .jpeg .webp .bmp".split()
SOUNDS = ".wav .flac .mp3 .ogg .m4a .aac".split()
BATCH = 6 * 3600  # Files that arrived within so many seconds of each other belong together
NAMELESS = {"untitled", "my film", "new project", ""}


class Stopped(Exception):
    """The person wants this helper to end."""


# ---------------------------------------------------------------- what there is to work with


def shelf(root, p):
    """Every usable file in assets/, and whether it seems to belong to this film."""
    known = {Path(i["path"]).name: k for k, i in p["assets"].items() if i["path"].startswith("assets/")}
    rows = []
    for f in sorted((root / "assets").iterdir()):
        ext = f.suffix.lower()
        kind = "film" if ext in MOVING else "picture" if ext in STILLS else "sound" if ext in SOUNDS else None
        if kind and f.is_file():
            rows.append(dict(name=f.name, kind=kind, asset=known.get(f.name), time=f.stat().st_mtime))
    used = [r["time"] for r in rows if r["asset"]]
    if used:  # What the film uses already, and what arrived since then
        for r in rows:
            r["use"] = bool(r["asset"]) or r["time"] >= min(used) - 60
    else:  # The newest batch, because older files may belong to an earlier film
        last = None
        for r in sorted(rows, key=lambda r: -r["time"]):
            r["use"] = last is None or last - r["time"] <= BATCH
            last = r["time"] if r["use"] else last
    return [{k: v for k, v in r.items() if k != "time"} for r in rows]


def material(root, p, names=None):
    """The files for this film with their facts: {name: {kind, asset, info}}."""
    rows = {r["name"]: r for r in shelf(root, p)}
    if names is not None:
        for n in names:
            if n not in rows:
                raise EditError(f"There is no usable file '{n}' in assets/", "missing_file", "TEAM files lists them", closest(n, rows))
    out = {}
    for n, r in rows.items():
        if n not in names if names is not None else not r["use"]:
            continue
        try:
            info = p["assets"][r["asset"]] if r["asset"] else probe(root / "assets" / n)
        except Exception:  # A file that cannot be opened is no reason to give up
            out[n] = dict(kind="broken", asset=None, info=None)
            continue
        kind = "sound" if not info["width"] else "picture" if info["still"] else "film"
        out[n] = dict(kind=kind, asset=r["asset"], info=info)
    return out


def seeing(root):
    """Whether the optional model that compares words with pictures is on this computer."""
    from perception import vision

    return vision.home(root) is not None


def free_memory():
    """Megabytes that programs can still get without slowing down the computer, or None."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong), *((k, ctypes.c_ulonglong) for k in "total free page pagefree virtual virtualfree extended".split())]

            s = Status()
            s.size = ctypes.sizeof(s)
            return s.free / 1e6 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
        text = Path("/proc/meminfo").read_text()
        return int(re.search(r"MemAvailable:\s+(\d+)", text)[1]) / 1e3
    except (OSError, TypeError, AttributeError):
        return None


def eyes(files, free):
    """How many films are looked at side by side. A decoder holds about a dozen whole pictures."""
    sizes = [r["info"]["width"] * r["info"]["height"] for r in files.values() if r["kind"] == "film"]
    need = 70 + max(sizes, default=0) * 1.5 * 12 / 1e6
    return EYES if free is None else max(1, min(EYES, int(0.4 * free / need)))


def gentle():
    """Looking at footage lets everything else on this computer go first, above all the page."""
    if os.name == "nt":
        import ctypes

        try:
            handle = ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentThread())
            ctypes.windll.kernel32.SetThreadPriority(handle, -1)
        except OSError:
            # Priority is optional. A restricted Windows host may deny it.
            pass


def usable_id(base, taken):
    base = re.sub(r"[^\w.-]+", "-", base).strip("-.") or "clip"
    k, n = base[:40], 2
    while k in taken:
        k, n = f"{base[:36]}-{n}", n + 1
    return k


# ---------------------------------------------------------------- the crew


class Crew:
    """One run of the helpers. What one finds out, the others can learn."""

    here = {}  # Workspace: the crew that this program runs

    def __init__(self, root, seats, wish, files, db):
        self.root, self.seats, self.wish, self.files = root, list(seats), wish, files
        self.project = db["current"]["name"]
        self.id, self.began, self.start = "team-" + uuid.uuid4().hex[:8], time.time(), db["revision"]
        self.told, self.gone, self.bell, self.over = {}, set(), threading.Condition(), threading.Event()
        self.idle = set()  # Seats that had nothing to do. When all others were stopped, the run was stopped
        self.pool = ThreadPoolExecutor(eyes(files, free_memory()), "team-eyes", gentle)
        self.ears = ThreadPoolExecutor(1, "team-ears", gentle)  # One after the other, because each time the speech model is loaded
        self.sights, self.guard = {}, threading.Lock()
        last = team.read(root)["run"] or {}
        self.old_words = last.get("words", []) if last.get("project") == db["current"]["name"] else []
        self.lease, self.summary, self.why, self.threads = team.lease(root), None, "", {}
        self.seeing = seeing(root)

    # Talking to each other

    def tell(self, name, value=True):
        with self.bell:
            self.told[name] = value
            self.bell.notify_all()

    def learn(self, name, source, helper, wait=None):
        """What another helper found out. None when it is not there, has ended, or takes too long."""
        end = time.monotonic() + wait if wait else None
        while True:
            with self.bell:
                if name in self.told:
                    return self.told[name]
                if source not in self.seats or source in self.gone or (end and time.monotonic() > end):
                    return None
                self.bell.wait(0.15)
            helper.breathe()

    def halt(self, why):
        self.why = self.why or why
        self.over.set()

    # Looking at files and listening to them, a few at a time

    def sight(self, kind, what, work, pool=None):
        """A measurement as a future. Everybody who asks for the same thing gets the same one."""
        with self.guard:
            key = kind, what
            if key not in self.sights:
                self.sights[key] = (pool or self.pool).submit(self._see, work)
            return self.sights[key]

    def _see(self, work):
        if self.over.is_set():
            raise Stopped
        return work()

    def film(self, name, info):
        """What is known about a film or a sound. A film gets a quick look, unless it was measured exactly before."""
        from perception.index import glance
        from .runner import inspect_video, remembered

        def work():
            p, a = dict(assets={name: info}), ["inspect", "video", name]
            if not info["width"] or remembered(p, a, self.root)[1].exists():
                with store.scratch(self.root / "cache") as tmp:
                    return inspect_video(p, a, self.root, Path(tmp), self.over.is_set)
            path = self.root / info["path"]
            key = f"1|{path.name}|{path.stat().st_mtime_ns}|{path.stat().st_size}"
            saved = self.root / "cache" / f"glance-{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
            try:
                return json.loads(saved.read_text(encoding="utf8"))
            except (OSError, ValueError):
                data = glance(path, self.over.is_set)
            part = saved.with_suffix(f".{uuid.uuid4().hex[:8]}.part")
            part.write_text(json.dumps(data), encoding="utf8")
            store.replace(part, saved)
            return data

        return self.sight("film", info["path"], work, None if info["width"] else self.ears)

    def closer(self, info, a, b):
        """Every picture between two moments of a film."""
        from perception.index import closer

        return self.sight("closer", (info["path"], round(a, 3), round(b, 3)), lambda: closer(self.root / info["path"], a, b, self.over.is_set))

    def ear(self, info):
        """The exact hits and beat of a file."""
        from perception import ear

        return self.sight("ear", info["path"], lambda: ear.listen(self.root, info), self.ears)

    def words(self, info):
        """What is said in a file as [[[start, end, word], ...], ...]. Empty without the speech model."""
        from perception import subject, words

        def work():
            if not info["audio"] or not subject.model_path("tiny", self.root) or info["duration"] > 900:
                return []
            lag = info.get("audio_start", 0)
            return [[[a + lag, b + lag, t] for a, b, t in row] for row in words.spoken(self.root, self.root / info["path"])]

        return self.sight("words", info["path"], work, self.ears)

    # Life

    def launch(self):
        from .cutter import Cutter
        from .finish import Effects, Precision
        from .helpers import HELPERS as first

        helpers = {**first, "effects": Effects, "cutout": Cutter, "precision": Precision}
        self.lease.acquire(timeout=0)
        with team.board(self.root) as b:
            b["notes"], b["moves"] = [], []
            b["run"] = dict(id=self.id, state="working", project=self.project, words=self.wish.get("words") or self.old_words, wish=self.wish.get("text", ""), understood=wishes.spoken(self.wish, self.seeing), seats=self.seats, began=self.began, start=self.start, files=len(self.files))
            for k in self.seats:
                b["seats"][k] = {**team.seat(), "state": "thinking", "doing": "Gets ready", "seen": time.time()}
        Crew.here[str(self.root)] = self
        films = [(n, r["info"]) for n, r in self.files.items() if r["kind"] == "film"]
        if {"shots", "check"} & set(self.seats):  # The longest first, so that nobody waits for a late starter
            for n, i in sorted(films, key=lambda f: -f[1]["duration"] * f[1]["width"] * f[1]["height"]):
                self.film(n, i)
        for k in self.seats:
            self.threads[k] = threading.Thread(target=helpers[k](self, k).live, daemon=True, name="team-" + k)
        for t in self.threads.values():
            t.start()
        self.threads["end"] = threading.Thread(target=self.finish, daemon=True, name="team-end")
        self.threads["end"].start()
        return self

    def finish(self):
        for k in self.seats:
            self.threads[k].join()
        self.over.set()
        for pool in (self.pool, self.ears):
            pool.shutdown(wait=True, cancel_futures=True)
        with team.board(self.root) as b:
            states = {b["seats"][k]["state"] for k in self.seats if k not in self.idle} or {"done"}
            failed = [k for k in self.seats if b["seats"][k]["state"] == "failed"]
            if (b["run"] or {}).get("id") == self.id:
                if failed:
                    b["run"]["failed"] = failed
                state = "stopped" if self.why or states == {"stopped"} else "failed" if states == {"failed"} else "done"
                b["run"].update(state=state, complete=state == "done" and not failed, ended=time.time(), took=round(time.time() - self.began, 1), summary=self.summary, why=self.why)
            b["claims"] = [c for c in b["claims"] if c["seat"] not in self.seats]
        self.lease.release()
        Crew.here.pop(str(self.root), None)

    def join(self, timeout=None):
        self.threads["end"].join(timeout)
        return not self.threads["end"].is_alive()


class Helper:
    """What every helper can do: look, save, speak, wait and stop."""

    def __init__(self, crew, k):
        self.crew, self.k, self.root, self.seen, self.refused = crew, k, crew.root, crew.start, None
        self.inbox = queue.Queue()
        crew.told["inbox-" + k] = self.inbox

    # Presence

    def breathe(self):
        """A good moment to wait or to end, if the person wants it."""
        while True:
            b = team.read(self.root)
            mine = b["seats"][self.k]
            if self.crew.over.is_set() or mine["order"] == "stop" or (b["run"] or {}).get("id") != self.crew.id:
                raise Stopped
            if mine["order"] != "pause":
                return
            time.sleep(0.15)

    def show(self, doing, state="thinking", step=0, of=0, **at):
        self.breathe()
        team.show(self.root, self.k, at or None, doing=doing, state=state, step=step, of=of)

    def say(self, text, to=None, **where):
        team.note(self.root, self.k, text, to, **where)

    # The film

    def look(self):
        """The film as it is now. When the person opened another state of it, the team ends."""
        db = store.load(self.root / "project.hcut")
        for e in reversed(db.get("log", [])):
            if e["r"] <= self.crew.start:
                break
            said = e.get("what", "").upper()
            if e.get("session") != self.crew.id and said.startswith(("UNDO", "REDO", "RESTORE", "PROJECT NEW")):
                self.crew.halt(f"The film was changed with {' '.join(said.split()[:2])}, so the team ended")
                raise Stopped
        self.seen = db["revision"]
        return db["current"]

    def save(self, rows, uses=()):
        """Run commands in the name of this seat. None when something is in the way, see refused."""
        from .runner import run

        script, end = [dict(command=str(a[0]), args=[str(x) for x in a[1:]]) for a in rows], time.monotonic() + 6
        while True:
            self.breathe()
            r = run(script, self.root, by=self.k, session=self.crew.id, expect_revision=self.seen, merge=True, uses=list(uses))
            if r["status"] == "ok":
                self.seen, self.refused = r["revision"], None
                return r
            self.refused = r
            if r["code"] == "stopped":
                raise Stopped
            if r["code"] == "paused":
                end = time.monotonic() + 6
            elif r["code"] not in ("claimed", "busy") or time.monotonic() > end:
                return None
            time.sleep(0.2)

    def change(self, make, uses=()):
        """make gives commands for the film as it is now. It is asked again when somebody was faster."""
        for _ in range(5):
            rows = make(self.look())
            if not rows:
                return None
            r = self.save(rows, uses)
            if r or self.refused["code"] != "revision_conflict":
                return r
        return None

    def mine(self, p):
        """Clips of an earlier run in this seat that nobody has touched since."""
        return [k for k, c in p["clips"].items() if c.get("by") == self.k]

    def tidy(self):
        """Take away what this seat made in an earlier run. The person's clips stay."""
        old = self.mine(self.look())
        if old:
            self.show("Takes back the last version", "editing")
            self.change(lambda p: [["CLIP", "delete", k] for k in self.mine(p)])
        return old

    # Life

    def live(self):
        state, doing = "done", "Finished"
        try:
            self.work()
            self.crew.tell("done-" + self.k)
            if self.k != "check":
                self.serve()
        except Stopped:
            state, doing = "stopped", "Stopped"
            if self.crew.why:
                doing = self.crew.why
        except Exception as exc:
            import logging

            logging.exception("The helper %s had to give up", self.k)
            state, doing = "failed", "Could not go on"
            try:
                self.say(f"I could not go on: {type(exc).__name__}: {exc}", "you")
            except Exception:
                pass
        finally:
            with self.crew.bell:
                self.crew.gone.add(self.k)
                self.crew.bell.notify_all()
            with team.board(self.root) as b:
                b["claims"] = [c for c in b["claims"] if c["seat"] != self.k]
                s = b["seats"][self.k]
                if (b["run"] or {}).get("id") == self.crew.id and s["who"] is None:
                    s.update(state=state, doing=doing, order=None, step=0, of=0, seen=time.time())

    def serve(self):
        """Correct what Check finds, until everybody is finished."""
        last = 0
        while "check" in self.crew.seats and "check" not in self.crew.gone and not self.crew.over.is_set():
            self.breathe()
            if time.monotonic() - last > 5:  # Saying it once is enough. Later it is only a sign of life
                team.show(self.root, self.k, doing="Waits for Check", state="waiting", step=0, of=0)
                last = time.monotonic()
            try:
                asked = self.inbox.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                asked["answer"] = bool(self.correct(asked))
            finally:
                asked["done"].set()
                last = 0

    def correct(self, asked):
        return False


# ---------------------------------------------------------------- the command


def seats_of(words, usual=()):
    out = []
    for w in ",".join(words).lower().replace(" ", ",").split(","):
        if w == "all":
            return [*team.SEATS]
        if w and w not in team.SEATS and w != "guest":
            raise EditError(f"There is no seat '{w}'", "not_found", "Seats: " + ", ".join(team.SEATS), closest(w, team.SEATS))
        out += [w] if w and w not in out else []
    return out or list(usual)


def one(words):
    k = seats_of(words)
    if len(k) != 1:
        raise EditError("Name one seat", "syntax", "Seats: " + ", ".join(team.SEATS))
    return k[0]


def options(a, names):
    """Words of a command as {name: [values]}, the ones before the first name under None."""
    out, name = {None: []}, None
    for x in a:
        if x.lower() in names:
            name = x.lower()
            out[name] = []
        else:
            out[name].append(x)
    return out


def start(root, db, wish, seats=None, files=None, dry=False):
    p = db["current"]
    b = team.read(root)
    if team.working(root, b):
        raise EditError("The team is at work already", "busy", "TEAM stop ends it, TEAM show tells what it does")
    apps = [k for k in team.SEATS if b["seats"][k]["who"] and team.time.time() - b["seats"][k]["seen"] < team.AWAY]
    seats = [k for k in (seats or team.SEATS) if k not in apps]
    if not seats:
        raise EditError("Every seat is taken by an AI app", "taken", "TEAM leave SEAT gives a seat back to HyperCut")
    want = wishes.read(wish, duration(p) or None)
    want["text"] = team.clean(wish or "", 400)
    have = material(root, p, files)
    if not duration(p) and not any(r["kind"] in ("film", "picture") for r in have.values()):
        raise EditError("There is nothing to work with yet", "empty_timeline", "Import films or pictures first. Music is welcome as well")
    crew = Crew(root, seats, want, have, db)
    answer = dict(run=crew.id, seats=seats, apps=apps, understood=wishes.spoken(want, crew.seeing), files={n: r["kind"] for n, r in have.items()})
    if dry:
        return answer
    from engine.jobs import JOBS

    crew.launch()
    if getattr(JOBS, "foreground", False):  # The command line ends with its command, so it waits
        crew.join()
        run = team.read(root)["run"]
        answer.update(state=run["state"], complete=run.get("complete", False), failed=run.get("failed", []), took=run.get("took"), summary=run.get("summary"), why=run.get("why"))
    return answer


def command(a, root, db, dry=False, app=None):
    """TEAM start, show, files, pause, resume, stop, open, hold, join, leave, say, at, claim, release

    app is the seat or guest of an AI app that sends this. It gives no orders and does not speak for the person."""
    sub, rest = (a[0].lower(), a[1:]) if a else ("show", [])
    p = db["current"]
    if app and sub in ("pause", "resume", "stop", "open", "hold"):
        raise EditError(f"Only the person can use TEAM {sub}", "not_allowed", "Ask your user, or write them a message with team.post")
    if app and sub in ("say", "at", "claim", "release", "leave") and rest:
        named = rest[0].lower()
        mine = named == app or (app == "guest" and named in team.SEATS and team.read(root)["seats"][named]["who"])
        if not mine:
            raise EditError(f"You cannot speak or act for {'the person' if named == 'you' else 'the seat ' + named}", "not_allowed", f"This was sent as {app}. Take the seat first (team.join, or TEAM join {named if named in team.SEATS else 'SEAT'} AS NAME), then send it with by={named if named in team.SEATS else 'SEAT'}, on the command line --by {named if named in team.SEATS else 'SEAT'}")
    if sub == "show":
        return team.view(root, int(rest[0]) if rest else 0)
    if sub == "files" and not rest:
        return dict(files=shelf(root, p))
    if sub == "start":
        d = options(rest, ("seats", "files"))
        named = " ".join(d.get("files", []))
        files = json.loads(named) if named.startswith("[") else [n.strip() for n in named.split(",") if n.strip()]
        files = files if "files" in d else None
        return start(root, db, " ".join(d[None]), seats_of(d["seats"]) if "seats" in d else None, files, dry)
    if dry:
        return dict(would=sub)
    if sub in ("pause", "resume", "stop", "open"):
        everybody = [*team.SEATS, *(k for k in team.read(root)["seats"] if k not in team.SEATS)]
        seats = seats_of(rest, everybody) if [x.lower() for x in rest] != ["all"] else everybody
        team.order(root, sub, seats)
        return dict(seats=seats, order=sub)
    if sub == "hold" and [x.lower() for x in rest] in (["on"], ["off"]):
        team.hold(root, rest[0].lower() == "on")
        return dict(hold=rest[0].lower())
    if sub == "join" and len(rest) == 3 and rest[1].lower() == "as":
        k = one(rest[:1])
        team.join(root, k, rest[2])
        return dict(seat=k, name=rest[2], job=team.SEATS[k]["job"], edit_with=f'by="{k}"')
    if sub == "leave" and len(rest) == 1:
        team.leave(root, one(rest))
        return dict(left=rest[0].lower())
    if sub == "say" and len(rest) >= 2:
        d = options(rest, ("to", "at", "clip"))
        who = d[None][0].lower()
        who = who if who == "you" else one([who])
        to = d.get("to", [None])[0]
        where = {k: v for k, v in dict(clip=d.get("clip", [None])[0], time=round(seconds(d["at"][0], p), 3) if d.get("at") else None).items() if v is not None}
        return dict(message=team.note(root, who, " ".join(d[None][1:]), to if to in (None, "you") else one([to]), **where))
    if sub == "at" and rest:
        d = options(rest, ("time", "row", "clip", "asset", "doing", "step", "of"))
        k = one(d[None])
        where = {f: d[f][0] for f in ("row", "clip", "asset") if d.get(f)}
        if d.get("time"):
            where["time"] = round(seconds(d["time"][0], p), 3)
        fields = {f: int(d[f][0]) for f in ("step", "of") if d.get(f)}
        if d.get("doing"):
            fields["doing"] = " ".join(d["doing"])
        team.show(root, k, where or None, state="thinking", **fields)
        return dict(seat=k, at=where)
    if sub == "claim" and len(rest) >= 2:
        d = options(rest, ("for",))
        k, what = one(d[None][:1]), d[None][1:]
        named = [x for x in what if x in p["tracks"] or x in p["clips"]]
        times = [seconds(x, p) for x in what if x not in named]
        if len(times) not in (0, 2):
            raise EditError("Use TEAM claim SEAT ROW|CLIP... [T T] [FOR SECONDS]", "syntax", "INSPECT timeline --compact lists rows and clips", closest(what[0], [*p["tracks"], *p["clips"]]))
        span = dict(zip(("a", "b_"), times))
        return team.claim(root, k, [x for x in named if x in p["tracks"]], [x for x in named if x not in p["tracks"]], seconds=float(d.get("for", [60])[0]), **span)
    if sub == "release" and len(rest) == 1:
        team.release(root, one(rest))
        return dict(released=rest[0].lower())
    known = "start show files pause resume stop open hold join leave say at claim release".split()
    raise EditError(f"TEAM has no form '{' '.join(a[:3])}'", "syntax", "Look it up with HELP TEAM", closest(sub, known))
