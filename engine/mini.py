"""The small window: a tiny, low preview of the film that follows the AI's work, where the AI stands now,
and short advice. Only for the person to look at. Nothing here changes a project or the final export.

The preview is drawn by a separate low-priority process after a step that changed the film, at most every
EVERY seconds (or after every step), so the AI never waits for it. The person may leave notes in the window,
and the AI's next command carries them back as a warning with the code person_note."""

import json, os, subprocess, sys, time
from pathlib import Path

SIZES = (140, 240, 320, 360)
FPS = 12
KEEP = 3  # previews kept on disk
STEPS = 12  # steps the window lists
BASE = dict(on=False, height=240, every=240, fps=FPS, step="", steps=[], notes=[], preview=None, made=0.0, wanted=0)
FLASHY = {"flash", "white", "flash-zoom", "light-hit", "strobe", "flashbulb", "invert-flash", "lightning-cut", "negative-hit"}


def home(root):
    return Path(root) / "mini"


def read(root):
    try:
        s = json.loads((home(root) / "mini.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        s = {}
    return {**BASE, **s}


def write(root, s):
    d = home(root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"mini.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(s), encoding="utf8")
    for _ in range(20):  # Windows refuses a replace while the page reads the file
        try:
            os.replace(tmp, d / "mini.json")
            return
        except PermissionError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def project(root):
    from engine import store

    db = store.load(Path(root) / "project.hcut")
    return db.get("current", db), db.get("revision", 0)


# ---------------------------------------------------------------- after every command of the AI


def after(root, result, lines, changed):
    """Called by the runner after a command is saved. Cheap: no picture is drawn here."""
    s = read(root)
    if not s["on"]:
        return
    if lines:
        s["step"] = lines[0][:160]
        s["steps"] = [*s["steps"], dict(at=time.time(), text=lines[0][:160], revision=result.get("revision", 0))][-STEPS:]
    new = [n for n in s["notes"] if not n.get("told")]
    if new:
        said = " | ".join((f"at {n['at']:.2f}s: " if n.get("at") is not None else "") + n["text"] for n in new)
        result.setdefault("warnings", []).append(
            dict(code="person_note", message="The person wrote in the mini window: " + said)
        )
        for n in new:
            n["told"] = True
    if changed:
        s["wanted"] = result.get("revision", 0)
    write(root, s)
    if changed and (s["every"] == "step" or time.time() - s["made"] >= float(s["every"])):
        draw(root)


def busy(root):
    """A drawing process writes its file at least every few seconds while it works."""
    f = home(root) / "drawing.pid"
    try:
        return time.time() - f.stat().st_mtime < 25
    except OSError:
        return False


def progress(root):
    try:
        return json.loads((home(root) / "drawing.pid").read_text())
    except (OSError, ValueError):
        return None


def draw(root):
    """Start the drawing process unless one is running; a running one looks again for newer work when it ends."""
    if busy(root):
        return False
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
    here = Path(__file__).resolve().parents[1]
    p = subprocess.Popen(
        [sys.executable, "-m", "engine.mini", "draw", str(Path(root).resolve())],
        cwd=here, creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "HC_HOME": str(Path(root).resolve())},
    )
    home(root).mkdir(parents=True, exist_ok=True)
    (home(root) / "drawing.pid").write_text(json.dumps(dict(pid=p.pid, done=0, total=0)))
    return True


def drawing(root):
    """The separate process: draw the newest film at the chosen height until nothing newer is waiting."""
    from engine.export import export
    from engine.model import duration

    root = Path(root)
    beat = home(root) / "drawing.pid"
    beat.write_text(json.dumps(dict(pid=os.getpid(), done=0, total=0)))
    last = [0.0]

    def told(done, total):
        if time.time() - last[0] > 1:
            last[0] = time.time()
            beat.write_text(json.dumps(dict(pid=os.getpid(), done=done, total=total)))

    try:
        for _ in range(6):
            s = read(root)
            p, rev = project(root)
            done = s["preview"] or {}
            if done.get("revision") == rev and done.get("short", done.get("height")) == s["height"]:
                break
            end = duration(p)
            if end <= 0:
                break
            short = int(s["height"])  # 240p means the shorter side, also for a tall film
            k = short / min(p["width"], p["height"])
            w, h = (max(2, round(p[x] * k / 2) * 2) for x in ("width", "height"))
            out = home(root) / f"mini_{rev}_{short}.mp4"
            part = out.with_name(out.stem + ".part.mp4")
            t0 = time.time()
            export(p, root, part, 0, end, fps=int(s.get("fps", FPS)), size=(w, h), crf=30, draft=True, progress=told)
            os.replace(part, out)
            s = read(root)
            s["preview"] = dict(file=out.name, revision=rev, height=h, width=w, short=short, made=time.time(), seconds=round(time.time() - t0, 1), length=round(end, 2))
            s["made"] = time.time()
            write(root, s)
            old = sorted(home(root).glob("mini_*.mp4"), key=lambda f: f.stat().st_mtime)
            for f in old[:-KEEP]:
                if f.name != out.name:
                    f.unlink(missing_ok=True)
    finally:
        (home(root) / "drawing.pid").unlink(missing_ok=True)


# ---------------------------------------------------------------- what the window shows


def cuts(p):
    """The shots on video tracks in time order, with the transition into each."""
    tracks = p.get("tracks", {})
    rows = [
        (c["at"], k, c)
        for k, c in p["clips"].items()
        if c.get("kind") in ("clip", "compound", "scene") and tracks.get(c.get("track"), {}).get("type", "video") == "video"
    ]
    rows.sort(key=lambda r: r[0])
    return [dict(id=k, at=round(c["at"], 3), dur=round(c.get("dur", 0), 3), into=(c.get("intro") or [None])[0]) for _, k, c in rows]


def advice(p):
    """Short measured hints. Exact counting, no guessing."""
    from engine import fx

    out, shots = [], cuts(p)
    ins = [s["into"] for s in shots]
    for i in range(2, len(ins)):
        if ins[i] and ins[i] == ins[i - 1] == ins[i - 2]:
            out.append(dict(at=shots[i]["at"], text=f"The transition {ins[i]} is used three times in a row. Vary it."))
    hard = sum(1 for x in ins[1:] if not x)
    if len(ins) > 4 and hard / (len(ins) - 1) > 0.7:
        out.append(dict(at=None, text=f"{hard} of {len(ins) - 1} cuts are hard cuts. A few smooth transitions would help the flow."))
    for s in shots:
        if 0 < s["dur"] < 0.15:
            out.append(dict(at=s["at"], text=f"Shot {s['id']} is only {s['dur']:.2f}s long. Too short to see."))
    looks = set(fx.LOOKS)
    graded = any(
        f.get("name") in looks for c in p["clips"].values() for f in c.get("fx", [])
    ) or any(c.get("kind") == "adjust" for c in p["clips"].values()) or bool(p.get("lut") or p.get("look"))
    if shots and not graded:
        out.append(dict(at=None, text="No colour grade yet. Add a look (for example anime-pop) to the clips or an adjust layer."))
    texts = [c for c in p["clips"].values() if c.get("kind") == "text"]
    if len(texts) >= 3 and len({(c.get("color"), c.get("font")) for c in texts}) == 1:
        out.append(dict(at=None, text="All text has one font and one colour. Give the key word its own colour or font."))
    hits = sorted(
        [s["at"] for s in shots if s["into"] in FLASHY]
        + [c["at"] for c in p["clips"].values() for f in c.get("fx", []) if f.get("name") in FLASHY]
    )
    for i in range(len(hits)):
        if len([t for t in hits[i:] if t - hits[i] < 1.0]) > 3:
            out.append(dict(at=hits[i], text="More than three flashes within one second. Three at most."))
            break
    return out[:8]


_seen = {}


def measured(root):
    """Shots, advice and length of the saved project, measured again only when the project file changed."""
    from engine.model import duration

    f = Path(root) / "project.hcut"
    try:
        st = f.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return dict(revision=0, length=0, cuts=[], advice=[])
    if _seen.get(str(f), (None,))[0] != key:
        try:
            p, rev = project(root)
            facts = dict(revision=rev, length=round(duration(p), 3), cuts=cuts(p), advice=advice(p))
        except Exception:
            facts = dict(revision=0, length=0, cuts=[], advice=[])
        _seen[str(f)] = (key, facts)
    return _seen[str(f)][1]


def state(root):
    """Everything the window needs, in one small answer."""
    s = read(root)
    out = {k: s[k] for k in ("on", "height", "every", "step", "steps", "preview", "made")}
    out["notes"] = [n for n in s["notes"]][-10:]
    out.update(measured(root))
    out["busy"] = busy(root)
    out["drawing"] = progress(root) if out["busy"] else None
    out["behind"] = bool(out["preview"]) and out["preview"]["revision"] != out["revision"]
    return out


def note(root, text, at=None):
    text = " ".join(str(text).split())[:300]
    if not text:
        raise ValueError("Write a note first")
    s = read(root)
    s["notes"] = [*s["notes"], dict(text=text, at=None if at is None else round(float(at), 2), made=time.time())][-40:]
    write(root, s)
    return s["notes"][-1]


def settings(root, on=None, height=None, every=None):
    s = read(root)
    if on is not None:
        s["on"] = bool(on)
    if height is not None:
        h = int(str(height).lower().rstrip("p"))
        if h not in SIZES:
            raise ValueError("Height must be one of " + ", ".join(f"{x}p" for x in SIZES))
        s["height"] = h
    if every is not None:
        s["every"] = every
    write(root, s)
    return s


# ---------------------------------------------------------------- the MINI command


def seconds(text):
    t = str(text).lower()
    if t in ("step", "steps"):
        return "step"
    k = 60 if t.endswith("m") else 1
    value = float(t.rstrip("ms"))
    if not 20 <= value * k <= 3600:
        raise ValueError("EVERY must be between 20s and 60m, or step")
    return round(value * k)


def browser():
    """Edge or Chrome, which can show a page as a small window of its own."""
    names = [
        os.getenv("HC_BROWSER", ""),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    return next((n for n in names if n and Path(n).is_file()), None)


def open_window(width=480, port=None):
    port = port or int(os.getenv("HC_PORT", "8765"))
    url = f"http://127.0.0.1:{port}/mini.html"
    exe = browser()
    height = round(width * 0.75 + 220)
    if exe:
        subprocess.Popen([exe, f"--app={url}", f"--window-size={width},{height}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return dict(url=url, opened=True, size=[width, height])
    return dict(url=url, opened=False, hint="Open this address in a browser and make the window small")


def command(a, root):
    """MINI on [140p|240p|320p|360p] [EVERY 4m|90s|step] | off | now | open [WIDTH] | notes | status"""
    words = [x.lower() for x in a]
    what = words[0] if words else "status"
    if what == "on":
        height = next((x for x in words[1:] if x.rstrip("p").isdigit() and x.endswith("p")), None)
        every = seconds(words[words.index("every") + 1]) if "every" in words[:-1] else None
        settings(root, True, height, every)
        draw(root)
        s = read(root)
        return dict(mini="on", height=s["height"], every=s["every"], page="/mini.html",
                    note="A small low preview follows your work. Open it with MINI open. The final export is not affected")
    if what == "off":
        settings(root, False)
        return dict(mini="off")
    if what == "now":
        started = draw(root)
        return dict(drawing=True, started=started, note=None if started else "A preview is being drawn already")
    if what == "open":
        width = int(words[1]) if len(words) > 1 and words[1].isdigit() else 480
        if not 200 <= width <= 1600:
            raise ValueError("WIDTH between 200 and 1600 pixels")
        return open_window(width)
    if what == "notes":
        s = read(root)
        return dict(notes=s["notes"][-20:])
    if what == "status":
        s = state(root)
        return {k: s[k] for k in ("on", "height", "every", "step", "preview", "busy", "behind", "advice")}
    raise ValueError("Use MINI on [240p] [EVERY 4m|step] | off | now | open [WIDTH] | notes | status")


if __name__ == "__main__":
    if sys.argv[1:2] == ["draw"]:
        drawing(sys.argv[2])
