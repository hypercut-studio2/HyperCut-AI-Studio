"""The board of a team: who sits in which seat, what everybody does, and what the person wants.

Seven seats share the work on one film. HyperCut has a helper of its own for each of them, and
an AI app that somebody connected can take a seat instead. The board is a small file in the
workspace, so the page, connected apps and the command line all see the same team. It is not
part of the project: nothing on it is undone, exported or shared.

The person always comes first. Whoever sits in a seat waits while the person holds a clip,
stops when told to, and cannot save anything while paused."""

import json, os, re, threading, time, uuid
from contextlib import contextmanager

from filelock import FileLock, Timeout

from .merge import covers
from .store import replace, steady

SEATS = {
    "shots": dict(name="Shots", colour="#6cb6ff", job="Finds the best moments and cuts them together", rows="rows with pictures"),
    "titles": dict(name="Titles", colour="#c79bff", job="Writes titles and captions where they can be read", rows="rows with words"),
    "sound": dict(name="Sound", colour="#c3e553", job="Chooses music, cleans voices and balances everything", rows="rows with sound"),
    "effects": dict(name="Effects", colour="#ff9f5a", job="Corrects colours, cuts out subjects and puts effects on the music", rows="what lies over the shots, and effects on them"),
    "cutout": dict(name="Cutout", colour="#ffd84d", job="Cuts eyes, people and things out exactly and puts effects inside or behind them", rows="exact cut-outs, and effects inside or behind them"),
    "precision": dict(name="Precision", colour="#5fe0ea", job="Puts everything exactly on the beat and looks at every single picture", rows="the edges of everything"),
    "check": dict(name="Check", colour="#ff8cc6", job="Measures the result and tells the others what to correct", rows="none of its own"),
}
GUEST = dict(name="AI app", colour="#e7ecf0", job="An AI app that edits without a seat", rows="any")
MOVES, NOTES, CLAIMS = 160, 80, 20  # What the board remembers
AWAY = 150  # Seconds without a sign of life until a seat counts as away
HOLD = 10  # The longest time that others wait for a person who holds a clip
NAME = re.compile(r"[\w .()+-]{1,40}")
_own = threading.RLock()


def refusal(message, code, hint=None):
    error = ValueError(message)
    error.code, error.hint = code, hint
    return error


# ---------------------------------------------------------------- the file


def path(root):
    # Sync programs such as OneDrive leave .tmp files alone, and this one changes all the time
    return root / "cache" / "team.tmp"


def seat():
    return dict(who=None, session=None, state="free", doing="", step=0, of=0, at=None, seen=0, edits=0, order=None, shut=False)


def blank():
    return dict(seq=0, n=0, run=None, seats={k: seat() for k in SEATS}, moves=[], notes=[], claims=[], hold=0)


def read(root):
    try:
        b = json.loads(steady(path(root)))
    except (FileNotFoundError, ValueError):
        return blank()
    return b if isinstance(b, dict) and set(blank()) <= set(b) and set(SEATS) <= set(b["seats"]) else blank()


@contextmanager
def board(root):
    """Read the board, let somebody change it, and write it when something is different."""
    p = path(root)
    p.parent.mkdir(exist_ok=True)
    with _own, FileLock(str(p) + ".lock", timeout=15):
        b = read(root)
        before = json.dumps(b)
        yield b
        now = time.time()
        b["claims"] = [c for c in b["claims"] if c["until"] > now][-CLAIMS:]
        b["moves"], b["notes"] = b["moves"][-MOVES:], b["notes"][-NOTES:]
        if json.dumps(b) != before:
            b["seq"] += 1
            part = p.with_name(f"team-{os.getpid()}.tmp")
            part.write_text(json.dumps(b, ensure_ascii=False), encoding="utf8")
            replace(part, p)


def clean(text, most=300):
    """One line of plain words. Messages of other programs are shown to people and to AIs."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())[:most]


# ---------------------------------------------------------------- presence


def _move(b, k, at, doing, **more):
    b["n"] += 1
    b["moves"].append(dict(n=b["n"], seat=k, at=at, doing=doing, **more))


def show(root, k, at=None, **fields):
    """What a seat does now. at is {time, row, clip, asset, part}: where its cursor stands."""
    with board(root) as b:
        s = b["seats"].setdefault(k, seat())
        for name in ("doing",):
            if name in fields:
                fields[name] = clean(fields[name], 120)
        said = fields.get("doing", s["doing"])
        moved = at is not None and at != s["at"] or said != s["doing"]
        s.update(fields, seen=time.time(), **({"at": at} if at is not None else {}))
        if moved:
            _move(b, k, s["at"], said)
    return b


def note(root, by, text, to=None, **where):
    """A message on the board. by is a seat, guest or you."""
    with board(root) as b:
        b["n"] += 1
        row = dict(n=b["n"], by=by, to=to, text=clean(text), at=time.time(), **where)
        b["notes"].append({k: v for k, v in row.items() if v is not None})
        return b["n"]


def join(root, k, who):
    """An AI app takes a seat. Returns its session."""
    who = clean(who, 24) or "AI app"
    if not NAME.fullmatch(who):
        raise refusal("The name of the app has letters, digits, spaces and + - . only", "syntax")
    with board(root) as b:
        s = b["seats"].setdefault(k, seat())
        if s["shut"]:
            raise refusal(f"The person has closed the seat {k}", "stopped", "Only the person can open it again, on the page")
        if s["who"] is None and s["state"] not in ("free", "done", "failed", "stopped") and working(root, b):
            raise refusal(f"HyperCut's own helper is working in the seat {k}", "taken", "Wait until it has finished, or ask the person to stop it")
        if s["who"] == who:
            s["seen"] = time.time()
            return s["session"]
        b["seats"][k] = {**seat(), "who": who, "session": uuid.uuid4().hex[:8], "state": "ready", "doing": "Has taken the seat", "seen": time.time()}
        _move(b, k, None, "Has taken the seat")
        return b["seats"][k]["session"]


def leave(root, k):
    with board(root) as b:
        b["claims"] = [c for c in b["claims"] if c["seat"] != k]
        if k in SEATS:
            b["seats"][k] = {**seat(), "shut": b["seats"][k]["shut"]}
        else:
            b["seats"].pop(k, None)


# ---------------------------------------------------------------- the person


def forget(root):
    """A new project begins, so what the team said about the last one goes. A running team ends by itself."""
    if path(root).is_file():
        with board(root) as b:
            if (b["run"] or {}).get("state") != "working":
                b.update(run=None, notes=[], moves=[], claims=[])
                for k in [k for k, s in b["seats"].items() if s["who"] is None]:
                    b["seats"][k] = {**seat(), "shut": b["seats"][k]["shut"]}


def order(root, what, seats):
    """pause, resume, stop or open some seats. A stopped app cannot come back by itself."""
    with board(root) as b:
        run = b["run"] or {}
        for k in seats:
            s = b["seats"].setdefault(k, seat())
            busy = s["who"] is None and k in SEATS and run.get("state") == "working" and k in run.get("seats", ())
            if what == "pause":
                s["order"] = "pause"
            elif what in ("resume", "open"):
                s.update(order=None, shut=False)
            elif busy:
                s["order"] = "stop"
            else:
                b["claims"] = [c for c in b["claims"] if c["seat"] != k]
                app = s["who"] is not None or k not in SEATS
                b["seats"][k] = {**seat(), "shut": app or s["shut"], "state": "stopped" if app else "free", "doing": f"{s['who'] or 'AI app'} was stopped" if app else ""}


def hold(root, on):
    """The person holds a clip, or lets go of it. Holding runs out, because a page can be closed."""
    with board(root) as b:
        b["hold"] = time.time() + HOLD if on else 0


def free_hands(root, stop=None):
    """Wait until the person lets go."""
    # Each renewal extends the lease. A closed page stops renewing it.
    while not (stop and stop()):
        until = read(root)["hold"]
        if until <= time.time():
            return
        time.sleep(0.05)


# ---------------------------------------------------------------- who may save


def enter(root, by, session=None):
    """(name, session, seat) of the editor behind a name. Refuses one that is paused or stopped.

    A seat or guest is a member of the team. Every other name only appears in the history."""
    if not NAME.fullmatch(str(by)):
        raise refusal("BY is a name of up to 40 letters, digits, spaces and + - . ( )", "syntax")
    k = by.lower()
    if k not in SEATS and k != "guest":
        return ("you" if k == "you" else by), None, None
    # Orders may change during a drag. Check them after the wait.
    free_hands(root, lambda: read(root)["seats"].get(k, {}).get("order") in ("pause", "stop"))
    b = read(root)
    s = b["seats"].get(k) or seat()
    own = session is not None and s["who"] is None and (b["run"] or {}).get("id") == session
    if s["order"] == "pause":
        raise refusal(f"The person has paused {SEATS.get(k, GUEST)['name']}", "paused", "Save nothing now. team.wait tells when it goes on")
    if s["order"] == "stop" or (s["shut"] and not own):
        raise refusal(f"The person has stopped {SEATS.get(k, GUEST)['name']}", "stopped", "End your work here and tell the person what is still open")
    if own:
        return k, session, k
    session = s["session"] if s["who"] else join(root, k, "AI app")
    return f"{(read(root)['seats'].get(k) or s)['who']} ({k})", session, k


def blocked(root, k, clips):
    """Refuse to change what somebody else has reserved for a moment. The person is never refused."""
    now = time.time()
    for c in read(root)["claims"]:
        if c["seat"] == k or c["until"] <= now:
            continue
        for name, places in clips.items():
            inside = name in c["clips"] or any(x and x[0] in c["rows"] and covers(x, [x[0], c["from"], c["to"]]) for x in places)
            if inside:
                who, left = SEATS.get(c["seat"], GUEST)["name"], max(1, round(c["until"] - now))
                raise refusal(
                    f"{who} works on {describe(c)} at the moment, and '{name}' lies in it", "claimed",
                    f"The reservation ends in {left} s at the latest. Do something else first, or ask with a message to {c['seat']}",
                )  # fmt: skip


def describe(c):
    what = ", ".join([*(f"row {r}" for r in c["rows"]), *c["clips"]])
    return what + (f" from {c['from']:g} to {c['to']:g} s" if c["rows"] and (c["from"] > 0 or c["to"] < 1e8) else "")


def claim(root, k, rows=(), clips=(), a=0.0, b_=1e9, seconds=60):
    """Reserve rows, a stretch of them, or single clips. It ends by itself."""
    if not rows and not clips:
        raise refusal("Name a row or a clip to reserve", "syntax", "TEAM claim titles T1 0 10 FOR 60")
    row = dict(seat=k, rows=list(rows), clips=list(clips), **{"from": a, "to": b_}, until=time.time() + min(600, max(1, seconds)))
    with board(root) as b:
        now = time.time()
        for c in b["claims"]:
            shared = set(c["clips"]) & set(clips) or (set(c["rows"]) & set(rows) and c["from"] < b_ and a < c["to"])
            if c["seat"] != k and c["until"] > now and shared:
                raise refusal(f"{SEATS.get(c['seat'], GUEST)['name']} has reserved {describe(c)}", "claimed", "Choose another stretch, or wait")
        b["claims"] = [c for c in b["claims"] if c["seat"] != k or c["rows"] != row["rows"] or c["clips"] != row["clips"]] + [row]
    return dict(reserved=describe(row), seconds=round(row["until"] - time.time()))


def release(root, k):
    with board(root) as b:
        b["claims"] = [c for c in b["claims"] if c["seat"] != k]


def did(root, k, clips, command, revision):
    """Somebody saved an edit, so the cursor goes to where it happened."""
    spots = [(name, after or before) for name, (before, after) in clips.items() if after or before]
    at = None
    if spots:
        name, (row, a, z) = spots[-1]
        at = dict(clip=name, row=row, time=round(a, 3))
    with board(root) as b:
        s = b["seats"].setdefault(k, seat())
        s.update(seen=time.time(), edits=s["edits"] + 1)
        if s["who"]:  # An app says nothing about itself, so its command does
            s.update(doing=clean(command, 120), state="editing")
        if at:
            s["at"] = at
        _move(b, k, s["at"], s["doing"], edit=True, r=revision, clips=[x for x, _ in spots][:40])


# ---------------------------------------------------------------- looking at it


def lease(root):
    return FileLock(str(root / "cache" / "team-run.lock"), thread_local=False)


def working(root, b):
    """Whether the helpers of HyperCut are really at work. A closed program leaves its word behind."""
    if not b["run"] or b["run"]["state"] != "working":
        return False
    if time.time() - max(s["seen"] for s in b["seats"].values()) < 4:
        return True
    lock = lease(root)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def view(root, after=0):
    """The board for people and programs. after leaves out what they have seen already."""
    b, now = read(root), time.time()
    on = working(root, b)
    run = b["run"] and {**b["run"], "state": "interrupted" if b["run"]["state"] == "working" and not on else b["run"]["state"]}
    seats = []
    for k in [*SEATS, *(k for k in b["seats"] if k not in SEATS)]:
        s, about = b["seats"][k], SEATS.get(k, GUEST)
        state = s["state"]
        if s["who"] and now - s["seen"] > AWAY and state not in ("stopped",):
            state = "away"
        elif not s["who"] and not on and state not in ("free", "done", "failed", "stopped"):
            state = "free"
        if s["order"] == "pause":
            state = "paused"
        seats.append(dict(seat=k, name=about["name"], colour=about["colour"], job=about["job"], who=s["who"] or "HyperCut", app=bool(s["who"]) or k not in SEATS, state=state,
                          **{f: s[f] for f in ("doing", "step", "of", "at", "edits", "shut")}, seen=round(now - s["seen"], 1) if s["seen"] else None))  # fmt: skip
    return dict(
        seq=b["seq"], n=b["n"], working=on, run=run, seats=seats,
        moves=[m for m in b["moves"] if m["n"] > after], notes=[m for m in b["notes"] if m["n"] > after],
        claims=[dict(seat=c["seat"], what=describe(c), rows=c["rows"], clips=c["clips"], **{"from": c["from"], "to": c["to"]}, seconds=round(c["until"] - now)) for c in b["claims"] if c["until"] > now],
    )  # fmt: skip


def wait(root, seq, seconds, stop=None):
    """Return as soon as the board is another one than seq, or when the time is over."""
    end = time.monotonic() + seconds
    while time.monotonic() < end and not (stop and stop()):
        if read(root)["seq"] != seq:
            return True
        time.sleep(0.12)
    return False
