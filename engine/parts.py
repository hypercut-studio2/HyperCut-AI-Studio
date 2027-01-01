"""A film made in parts of a few seconds that are joined at the end, without encoding them again.

On a slow computer this helps in three ways. What is finished stays finished, so a later change costs
only the parts that it touches. After a crash the same command goes on where it stopped. And finished
parts can be exported while somebody is still editing what comes after them, see Ahead.

Pictures are counted through the whole film, so a part holds exactly the pictures that a film made in
one piece has at that place. The sound is made once for the whole film, because sound that is cut into
parts clicks at every joint."""

import hashlib, json, logging, os, threading, time, uuid
from bisect import bisect_left, bisect_right
from pathlib import Path

import av
from filelock import FileLock, Timeout

from . import fx, store
from .audio import write_mix
from .export import Cancelled, EncoderFailed, CODECS, choose, command, feed, pictures, sound_options, workers
from .model import RATE, duration, ff, frames_in, safe

KINDS = {".mp4": "h264", ".mov": "prores", ".webm": "vp9"}
SHORT, LONG = 1.0, 120.0  # Seconds that a part may have
SLACK = 0.3  # A joint may lie so much earlier to fall on a cut, as a share of a part
LOOK = 3.0  # Seconds that a trail may look back
ROOM = 8_000_000_000  # Bytes of finished parts that are kept
OLD = 14 * 86400  # Seconds after which an unused part goes
QUIET = 12.0  # Seconds without a change until a part counts as finished, when nobody says so
# What can be heard, noted or linked, but not seen
UNSEEN = set("by link volume pan mute duck dsp noise preserve fadein fadeout".split())
NOTES = set("name beats markers brief memory plan pulse master".split())


def home(root):
    path = root / "cache" / "parts"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------- where the joints lie


def joints(p, seconds, fps):
    """[(first, end), ...] in pictures of the finished film.

    A part ends with a shot when one ends in its last third. The choice only looks at what comes before
    the joint, so a film that grows keeps its first parts, and after a shot was made shorter the later
    joints fall on the same cuts again."""
    if not SHORT <= seconds <= LONG:
        raise ValueError(f"A part has {SHORT:g} to {LONG:g} seconds, for example PARTS 5s")
    n, long = max(1, frames_in(duration(p), fps)), max(2, round(seconds * fps))
    cuts = set()
    for c in p["clips"].values():
        tr = p["tracks"][c["track"]]
        if tr["type"] != "audio" and not tr.get("hide") and c["kind"] != "adjust":
            cuts |= {frames_in(c["at"], fps), frames_in(c["at"] + c["dur"], fps)}
    cuts, out, a = sorted(cuts), [], 0
    while n - a > long:
        k = bisect_right(cuts, a + long) - 1
        b = cuts[k] if k >= 0 and cuts[k] >= a + long * (1 - SLACK) else a + long
        out.append((a, b))
        a = b
    return [*out, (a, n)]


# ---------------------------------------------------------------- what a part looks like


def near(points, a, b):
    """The keys that matter between two moments."""
    times = [k[0] for k in points]
    return points[max(0, bisect_right(times, a) - 1) : bisect_left(times, b) + 1]


def lasting(row):
    """Whether an effect looks different when its clip has another length."""
    return row["name"] not in fx.ALL or "length" in fx.ALL[row["name"]].draw.__code__.co_names


def seen(name, c, a, b):
    """Everything about a clip that can change its pictures between a and b. Times count from a."""
    out = {k: v for k, v in c.items() if k not in UNSEEN}
    out["at"] = round(c["at"] - a, 6)
    first, last = a - c["at"] + c["offset"] - LOOK, b - c["at"] + c["offset"] + 1
    if "keys" in c:
        out["keys"] = {k: v if k == "time" else near(v, first, last) for k, v in c["keys"].items() if k not in UNSEEN}
    if "fx" in c:  # A hit that comes later changes nothing yet
        out["fx"] = [{**r, "hits": [h for h in r["hits"] if h <= last - c["offset"]]} if "hits" in r else r for r in c["fx"]]
    simple = c["kind"] in ("clip", "adjust") and not {"intro", "outro", "remap", "reverse", "plays"} & set(c) and "time" not in c.get("keys", {})
    if simple and not any(lasting(r) for r in c.get("fx", ())):
        # How long it goes on after this part makes no difference
        for k in ("dur", "span", "length", "ends", "follow"):
            out.pop(k, None)
        out.update(stop=round(min(c["at"] + c["dur"], b) - a, 6), rate=round(c["length"] / c["span"], 9))
    if "sequence" in c:
        out["sequence"] = inner(c["sequence"])
    return [name, out]


def inner(q):
    rows = {k: {f: v for f, v in c.items() if f not in UNSEEN} for k, c in q["clips"].items()}
    for c in rows.values():
        if "sequence" in c:
            c["sequence"] = inner(c["sequence"])
    return {**{k: v for k, v in q.items() if k not in NOTES}, "clips": rows}


def letters(p, root, clips, scenes):
    """Font files that are used, because one can be replaced by another under the same name."""
    text, out = json.dumps([clips, scenes], default=str), {}
    for f in sorted((root / "fonts").iterdir()) if (root / "fonts").is_dir() else ():
        if f.is_file() and f.name in text:
            out[f.name] = [f.stat().st_mtime_ns, f.stat().st_size]
    return out


def key(p, root, first, end, fps, how):
    """The name of a finished part. Two parts with the same name hold the same pictures."""
    from dsl.schema import VERSION
    from perception.timeline import stamps
    from .registry import RESERVED
    from .scene import inside

    a, b = first / fps, end / fps
    rows, used = [], []
    over = [c for c in p["clips"].values() if c["kind"] == "adjust" and any(r["name"] in fx.ALL and fx.ALL[r["name"]].past for r in c.get("fx", ()))]
    since = a - LOOK if over else a  # A trail over everything shows what lay below it a moment ago
    for name, c in p["clips"].items():
        tr = p["tracks"][c["track"]]
        if tr["type"] == "audio" or tr.get("hide"):
            continue
        if c["at"] < b and c["at"] + c["dur"] > since:
            used.append(c)
            rows.append(seen(name, c, a, b))
    # Nodes of films and plugins may draw from the time of the film, so their place matters
    absolute = first if any(c["kind"] not in RESERVED | {"scene", "neon"} for c in used) else 0
    scenes = {k: p["scenes"][k] for c in used if "scene" in c for k in inside(p, c["scene"])}
    order = [t for t in p["tracks"] if any(c["track"] == t for c in used)]
    frame = [p.get(k) for k in "width height fps background backdrop shutter samples gpu".split()]
    files = stamps(p, root, used)
    if p.get("backdrop", [""])[0] == "image":
        path = p["assets"][p["backdrop"][1]]["path"]
        files[path] = safe(root, path).stat().st_mtime_ns
    state = [VERSION, how, end - first, fps, rows, order, scenes, frame, absolute, files, letters(p, root, used, scenes)]
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()[:40]


# ---------------------------------------------------------------- making and joining


def settled(p, path, fps=None, size=None, codec=None, crf=18, bitrate=None, hw=False, pq=False):
    """How the parts are encoded, as something that can be compared and stored."""
    ext = path.suffix.lower()
    if ext not in KINDS:
        raise ValueError("PARTS joins films, so use a name that ends in .mp4, .mov or .webm")
    codec, fps = codec or KINDS[ext], fps or p["fps"]
    w, h = size or (p["width"], p["height"])
    if codec == "gif" or not 1 <= fps <= 240 or min(w, h) < 2 or max(w, h) > 8192 or w % 2 or h % 2:
        raise ValueError("Check resolution, codec and frame rate")
    if pq and (codec not in ("h265", "av1") or hw):
        raise ValueError("PQ requires software H265 or AV1")
    enc, flags, why = choose(codec, w, h, crf, bitrate, hw)
    return dict(ext=ext, codec=codec, fps=fps, w=w, h=h, crf=crf, bitrate=bitrate, pq=pq, enc=enc, flags=flags), why


def rows(p, root, seconds, how):
    """Every part of the film as it is now: where it lies, its name, and whether it is finished."""
    out, base = [], home(root)
    said = {k: v for k, v in how.items() if k != "fps"}
    for a, b in joints(p, seconds, how["fps"]):
        path = base / (key(p, root, a, b, how["fps"], said) + how["ext"])
        out.append(dict(first=a, end=b, path=path, done=path.is_file()))
    return out


def make(p, root, part, how, progress=None, cancelled=None, gentle=False):
    """Draw and encode one part. It only appears under its name when it is complete."""
    n = part["end"] - part["first"]
    with store.scratch(root / "cache") as tmp:
        path = Path(tmp) / ("part" + how["ext"])
        args = command(path, how["enc"], how["flags"], how["codec"], how["w"], how["h"], how["fps"], how["crf"], how["bitrate"], False, how["pq"], [])
        threads = 1 if gentle else workers(p, how["w"], how["h"])
        feed(args, pictures(p, root, 0, how["fps"], n, threads, part["first"]), n, how["w"], how["h"], progress, cancelled, gentle)
        store.replace(path, part["path"])


def join(root, tmp, parts, how, path, raw, base=None):
    """One film from its parts and one sound. Nothing is encoded again, so nothing gets worse."""
    base, at = base or home(root), lambda i: round(i / how["fps"] * 1e6)
    text = ["ffconcat version 1.0"]
    for r in parts:  # The exact length keeps rounding from adding up
        text += ["file " + r["path"].name, f"duration {(at(r['end']) - at(r['first'])) / 1e6:.6f}"]
    names = base / f"list-{uuid.uuid4().hex[:12]}.tmp"
    names.write_text("\n".join(text), encoding="utf8")
    try:
        sound = ["-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", str(raw)] if raw else []
        ff(
            *("-f", "concat", "-i", names, *sound, "-map", "0:v"), *(["-map", "1:a"] if raw else []),
            *("-c:v", "copy"), *(sound_options(how["ext"]) if raw else []),
            *(["-movflags", "+faststart"] if how["ext"] == ".mp4" else []), path,
        )  # fmt: skip
    finally:
        names.unlink(missing_ok=True)
    n = parts[-1]["end"]
    with av.open(str(path)) as f:
        s = f.streams.video[0]
        times = sorted(float(x.pts * x.time_base) for x in f.demux(s) if x.pts is not None and x.size)
    off = max((abs(t - i / how["fps"]) for i, t in enumerate(times)), default=1)
    if len(times) != n or off > 0.0021:  # WebM counts in thousandths
        raise ValueError(f"The parts do not fit together ({len(times)} of {n} pictures). Export without PARTS, and please report this")


def export(p, root, path, seconds, audio=True, progress=None, cancelled=None, facts=None, **options):
    """Make what is missing, then the sound, then one file. facts receives how many parts were ready."""
    facts, began = {} if facts is None else facts, time.perf_counter()
    how, why = settled(p, path, **options)
    guard, wish = FileLock(str(home(root) / "work.lock"), thread_local=False), order(root)
    if wish:  # Nothing new is begun ahead from now on
        arrange(root, finishing=True)
    while True:  # One of us at a time. What is made ahead right now is most likely needed anyway
        try:
            guard.acquire(timeout=0.3)
            break
        except Timeout:
            if cancelled and cancelled():
                arrange(root, finishing=False)
                raise Cancelled("Export cancelled")
    try:
        while True:
            parts = rows(p, root, seconds, how)
            total, ready = parts[-1]["end"], sum(r["done"] for r in parts)
            done = sum(r["end"] - r["first"] for r in parts if r["done"])
            fresh = 0
            try:
                for i, r in enumerate(parts):
                    if r["done"]:
                        r["path"].touch()  # Used again, so it is kept
                        continue

                    def step(k, n, i=i, done=done, fresh=fresh):
                        if progress:
                            progress(done + k, total, fresh=fresh + k, parts=dict(of=len(parts), reused=ready, now=i + 1))

                    make(p, root, r, how, step, cancelled)
                    r["done"], n = True, r["end"] - r["first"]
                    done, fresh = done + n, fresh + n
                break
            except EncoderFailed as exc:
                soft = CODECS[how["codec"]]
                if how["enc"] == soft:
                    raise
                # All parts of a film come from the same encoder, so they fit together
                why, how = f"{how['enc']} stopped ({str(exc).strip().splitlines()[-1][:120]})", {**how, "enc": soft, "flags": None}
        if progress:
            progress(total, total, fresh=max(1, fresh), parts=dict(of=len(parts), reused=ready, now=len(parts)))
        with store.scratch(root / "cache") as tmp:
            raw = Path(tmp) / "audio.f32" if audio else None
            if raw:
                write_mix(p, root, 0, min(duration(p), total / how["fps"]), raw)
            join(root, tmp, parts, how, path, raw)
        if wish and wish["file"] == path.name:
            arrange(root)  # The film is finished, and so is this order
    finally:
        guard.release()
        if order(root):
            arrange(root, finishing=False)
    tidy(root, {r["path"] for r in parts})
    facts.update(encoder=how["enc"], parts=dict(count=len(parts), reused=ready, made=len(parts) - ready, seconds=[round(r["end"] / how["fps"], 3) for r in parts]))
    if why:
        aim = f"bitrate {how['bitrate']}" if how["bitrate"] else f"CRF {how['crf']}"
        facts["warnings"] = [dict(code="software_encoder", message=f"{why}, so {how['enc']} made the file at {aim}. It took longer and keeps the quality you asked for")]
    facts["took"] = round(time.perf_counter() - began, 2)
    return total


def tidy(root, keep=(), base=None):
    """Parts that nobody has used for two weeks go, and the oldest ones when there are too many."""
    files = sorted((f for f in (base or home(root)).iterdir() if f.suffix in KINDS), key=lambda f: -f.stat().st_mtime)
    total = 0
    for f in files:
        total += f.stat().st_size
        if f not in keep and (total > ROOM or time.time() - f.stat().st_mtime > OLD):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------- while somebody is editing


def order(root):
    """What the person asked for with PARTS start, or None."""
    try:
        return json.loads(store.steady(home(root) / "order.tmp"))
    except (FileNotFoundError, ValueError):
        return None


def arrange(root, **change):
    """Start with file, seconds and words, change what is ready, or end with nothing."""
    path = home(root) / "order.tmp"
    with FileLock(str(path) + ".lock", timeout=15):
        now = {**(order(root) or {}), **change} if change else None
        if now is None:
            path.unlink(missing_ok=True)
        else:
            part = path.with_name(f"order-{os.getpid()}.tmp")
            part.write_text(json.dumps(now), encoding="utf8")
            store.replace(part, path)
    return now


def news(root, row=None):
    """What is being exported ahead at this moment, for every program that looks at this workspace."""
    path = home(root) / "now.tmp"
    if row is not None:
        try:
            path.write_text(json.dumps({**row, "time": time.time()}), encoding="utf8")
        except OSError:
            pass
        return row
    try:
        found = json.loads(path.read_text(encoding="utf8"))
        return found if time.time() - found["time"] < 5 else {}
    except (OSError, ValueError, KeyError):
        return {}


def ready(part, how, said, seconds):
    """Whether everything up to the end of this part was called finished."""
    if said == "all":
        return True
    return said is not None and part["first"] + round(seconds * how["fps"]) <= frames_in(said, how["fps"])


def show(p, root):
    """The parts of the film as people see them."""
    wish = order(root)
    if not wish:
        return dict(on=False)
    from dsl.runner import wanted

    out = dict(on=True, file=wish["file"], seconds=wish["seconds"], ready=wish.get("ready"))
    if not duration(p):
        return dict(out, parts=[])
    how, _ = settled(p, Path(wish["file"]), **{k: v for k, v in wanted(p, wish["words"]).items() if k != "audio"})
    now, parts = news(root), []
    for i, r in enumerate(rows(p, root, wish["seconds"], how), 1):
        state = "done" if r["done"] else "exporting" if now.get("name") == r["path"].name else "waiting" if ready(r, how, wish.get("ready"), wish["seconds"]) else "open"
        parts.append({"part": i, "from": round(r["first"] / how["fps"], 3), "to": round(r["end"] / how["fps"], 3), "state": state, **({"progress": now["progress"]} if state == "exporting" else {})})
    return dict(out, parts=parts, done=sum(r["state"] == "done" for r in parts))


class Ahead:
    """Exports the parts that are finished while the film is still being edited.

    It is off until somebody says PARTS start. It uses one core and lets everything else go first. When
    a part is changed while it is being exported, that work stops at once, because nobody needs it."""

    def __init__(self):
        self.threads, self.stop, self.guard = {}, threading.Event(), threading.Lock()

    def start(self, root):
        with self.guard:
            t = self.threads.get(str(root))
            if t is None or not t.is_alive():
                t = self.threads[str(root)] = threading.Thread(target=self.watch, args=(root,), daemon=True, name="parts-ahead")
                t.start()

    def watch(self, root):
        from dsl.crew import gentle

        gentle()
        since = {}
        while not self.stop.wait(1):
            try:
                self.step(root, since)
            except Cancelled:
                pass
            except Exception:
                logging.exception("A part could not be exported ahead. EXPORT ... PARTS will try it again")
                self.stop.wait(20)

    def step(self, root, since):
        """Make at most one part. since remembers how long each unfinished part has not changed."""
        wish, state = order(root), root / "project.hcut"
        if not wish or wish.get("finishing") or not state.is_file():
            since.clear()
            return False
        p = store.load(state)["current"]
        if not duration(p):
            return False
        part, how = self.next(p, root, wish, since)
        if part is None:
            return False
        guard = FileLock(str(home(root) / "work.lock"), thread_local=False)
        try:
            guard.acquire(timeout=0)
        except Timeout:  # The whole film is being exported, or another program does this already
            return False
        try:
            mark, looked = state.stat().st_mtime_ns, [time.monotonic(), True]

            def outdated():
                """Asked before every picture, but it looks at the film once a second and only when it was saved."""
                if self.stop.is_set():
                    return True
                if time.monotonic() - looked[0] > 1:
                    looked[0], now = time.monotonic(), order(root)
                    if not now or [now["file"], now["seconds"], now["words"]] != [wish["file"], wish["seconds"], wish["words"]]:
                        return True
                    if state.stat().st_mtime_ns != looked[1]:
                        looked[1] = state.stat().st_mtime_ns
                        q = store.load(state)["current"]
                        if not duration(q) or part["path"] not in {r["path"] for r in rows(q, root, wish["seconds"], how)}:
                            return True
                return False

            looked[1], told = mark, [0.0]

            def step(k, n):
                if time.monotonic() - told[0] > 0.5 or k == n:
                    told[0] = time.monotonic()
                    news(root, dict(name=part["path"].name, progress=round(k / n, 3)))

            make(p, root, part, how, step, outdated, gentle=True)
        finally:
            guard.release()
        return True

    def next(self, p, root, wish, since):
        """The first part that is finished but not exported yet, and how to encode it."""
        from dsl.runner import wanted

        how, _ = settled(p, Path(wish["file"]), **{k: v for k, v in wanted(p, wish["words"]).items() if k != "audio"})
        parts, now, said = rows(p, root, wish["seconds"], how), time.monotonic(), wish.get("ready")
        names = {r["path"].name for r in parts}
        for k in [k for k in since if k not in names]:
            del since[k]
        for r in parts:
            began = since.setdefault(r["path"].name, now)
            whole = r["end"] < parts[-1]["end"]  # Something comes after it, so nobody will make it longer
            if not r["done"] and (ready(r, how, said, wish["seconds"]) if said is not None else whole and now - began >= QUIET):
                return r, how
        return None, how


AHEAD = Ahead()
