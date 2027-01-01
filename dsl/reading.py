"""The command READ: which five seconds are meant, what they are compared with, and where the pictures go."""

import hashlib, json, math, os, re, tempfile, uuid
from pathlib import Path

import cv2 as cv, numpy as np

from engine.model import duration, folder, frames_in, safe, seconds, source
from engine.store import replace
from . import pictures, query, watching
from .schema import EditError

MOST = 12  # Pages of one answer, so one minute


class Ask:
    """One READ in words: film, from, to, and the film before the edit."""

    def __init__(self, words, moment, film):
        words, self.after, self.frame = list(words), None, None
        self.large, self.speech, self.pages = False, False, MOST
        for flag, key in (("--large", "large"), ("--speech", "speech")):
            if flag in map(str.lower, words):
                words = [w for w in words if w.lower() != flag]
                setattr(self, key, True)
        pages = query.value(words, "--pages")
        if pages is not None:
            i = words.index("--pages")
            del words[i : i + 2]
            if not str(pages).isdigit() or not 1 <= int(pages) <= MOST:
                raise EditError(f"--pages is a number from 1 to {MOST}", "syntax")
            self.pages = int(pages)
        small = [w.lower() for w in words]
        if "frame" in small and not film(words[small.index("frame")]):
            i = small.index("frame")
            n = words[i + 1].lower().removeprefix("f").removeprefix(":").removesuffix("f") if len(words) == i + 2 and i < 2 else ""
            if not n.isdigit():
                raise EditError("Use READ FILM FRAME NUMBER, such as READ raw FRAME 135", "syntax")
            self.film, self.a, self.b, self.frame = words[0] if i else "timeline", None, None, int(n)
            return
        i = next((k for k, w in enumerate(small) if w == "after" and not film(words[k])), None)
        self.film, self.a, self.b = self.part(words[:i], moment, film, "timeline")
        if i is not None:
            other, a, b = self.part(words[i + 1 :], moment, film, self.film)
            if a is None:
                a, b = self.a, self.b
            self.after = (other, a, b)

    @staticmethod
    def part(words, moment, film, usual):
        words = list(words)
        name = words.pop(0) if words and (film(words[0]) or len(words) in (1, 3) and moment(words[0]) is None) else usual
        if len(words) > 2:
            raise EditError("Use READ [FILM] [START END] [AFTER [FILM] [START END]]", "syntax")
        times = [moment(w) for w in words]
        if None in times:
            raise EditError(f"'{words[times.index(None)]}' is neither a film nor a time", "syntax", "READ raw 0 5 reads the first five seconds of the asset raw")
        if len(times) == 1:
            times.append(times[0] + 5.0)
        return (name, *sorted(times)) if times else (name, None, None)


def called(name, a, b, after=False):
    base = re.sub(r"[^\w-]+", "_", Path(name).stem)[:40].strip("_") or "film"
    return f"read-{base}-{a:.2f}-{b:.2f}".replace(".", "_") + ("-after" if after else "")


def saved(root, label, a, b, after=False):
    """Where the answer about a stretch is remembered."""
    whole = json.dumps([label, a, b, after])
    return root / "cache" / f"read-{hashlib.sha256(whole.encode()).hexdigest()[:24]}.json"


def comes_from(p, a, b):
    """Which clip shows which frames of its footage in a stretch of the timeline."""
    out, fps = [], p["fps"]
    for track, row in reversed(p["tracks"].items()):
        if row.get("hide"):
            continue
        for k, c in sorted(p["clips"].items(), key=lambda x: x[1]["at"]):
            u, v = max(a, c["at"]), min(b, c["at"] + c["dur"])
            if c["track"] != track or v - u < 0.5 / fps:
                continue
            frames = f"f{round(u * fps)}-{max(round(u * fps), round(v * fps) - 1)}"
            what = f"{k} ({track}) {frames}"
            if c["kind"] == "clip":
                info = p["assets"][c["asset"]]
                rate = info.get("fps") or fps
                if info.get("still") or not info.get("width"):
                    what += f": {c['asset']}"
                else:
                    first, last = (float(source(c, c["offset"] + t - c["at"])) for t in (u, v - 1 / fps))
                    speed = abs(last - first) / max(1e-6, v - u - 1 / fps) if v - u > 1.5 / fps else 1.0
                    how = ", speed changes on the way" if "remap" in c else "" if abs(speed - 1) < 0.02 else f", speed x{speed:.2f}"
                    what += f": {c['asset']} f{math.floor(first * rate + 1e-3)} to f{math.floor(last * rate + 1e-3)}{how}"
            else:
                what += f": {c['kind']}" + (f' "{str(c["text"])[:40]}"' if c.get("text") else "")
            out.append(what.replace("\n", " "))
    return out[:24]


def holes(p, a, b):
    """Places of the timeline where nothing is on the screen, unless the film has not begun or is over."""
    fps, last = p["fps"], frames_in(duration(p), p["fps"])
    first, end = max(0, frames_in(a, fps)), min(last, frames_in(b, fps))
    full = np.zeros(max(0, end - first), bool)
    for c in p["clips"].values():
        row, info = p["tracks"][c["track"]], p["assets"].get(c.get("asset"), {})
        if row["type"] == "audio" or row.get("hide") or (c["kind"] == "clip" and not info.get("width")):
            continue
        u, v = (min(len(full), max(0, frames_in(t, fps) - first)) for t in (c["at"], c["at"] + c["dur"]))
        full[u:v] = True
    out, edges = [], np.flatnonzero(np.diff(np.r_[True, full, True].astype(int)))
    for u, v in zip(edges[::2], edges[1::2]):
        out.append(f"f{first + u}" + (f"-{first + v - 1}" if v - u > 1 else "") + f": nothing is on the screen for {v - u} frame(s). Is there a gap between two clips?")
    return out


def moved(p, label, a, b):
    """[(second of the timeline, second of the asset, how exactly)] for every frame that shows it between two moments."""
    fps, rows = p["fps"], []
    for c in p["clips"].values():
        if c["kind"] == "clip" and c["asset"] == label and p["assets"][label].get("width") and not p["tracks"][c["track"]].get("hide"):
            times = [n / fps for n in range(frames_in(max(a, c["at"]), fps), frames_in(min(b, c["at"] + c["dur"]), fps))]
            seen = [float(source(c, c["offset"] + t - c["at"])) for t in times]
            steps = [abs(y - x) for x, y in zip(seen, seen[1:])] or [1 / fps]
            rows += [(t, s, max(0.5 / fps, 0.55 * w)) for t, s, w in zip(times, seen, [*steps, steps[-1]])]
    return sorted(rows)


def pages_of(p, root, tmp, name, a, b, ask, stop=None, progress=None, spare=4):
    """(pages, facts, name to show) of one stretch. The timeline is drawn first."""
    from perception import read

    path, label = watching.meant(p, root, name)
    zero, further = 0.0, progress
    if path is None:
        a, b = bounds(p, a, b)
        u, v = max(0.0, a - read.MARGIN), min(duration(p), min(b, a + ask.pages * read.PAGE) + read.MARGIN)
        zero = round(u * p["fps"]) / p["fps"]
        path = watching.drafted(p, root, tmp, zero, v, stop, (lambda x: progress(0.6 * x)) if progress else None)
        further = (lambda x: progress(0.6 + 0.4 * x)) if progress else None
        found, facts = read.read(path, a, b, stop, further, zero, spare, ask.speech, ask.pages)
        if b > found[-1]["end"] + 1e-6 and len(found) == ask.pages:
            facts["left"] = b
        facts["size"] = f"{p['width']}x{p['height']}"
        for page in found:
            page.update(where=comes_from(p, page["start"], page["end"]), holes=holes(p, page["start"], page["end"]), assets=set(p["assets"]), moved=lambda asset, page=page: moved(p, asset, page["start"], page["end"]))
    else:
        found, facts = read.read(path, a, b, stop, further, zero, spare, ask.speech, ask.pages)
    return found, facts, label


def bounds(p, a, b):
    end = duration(p)
    if end <= 0:
        raise EditError("The timeline is empty", "empty_timeline")
    a, b = max(0.0, a or 0.0), min(end, end if b is None else b)
    if b - a < 2 / p["fps"]:
        raise EditError("Name two times inside the film, at least two pictures apart")
    return a, b


def quoted(x):
    return f'"{x}"' if re.search(r"\s", x) else x


def answered(found, facts, label, ask, stage, rate=None, old=None, film=None):
    """Draw the pages and write the texts. old is what was remembered of the film before the edit."""
    from perception import fifty, read

    grid = old["grid"] if old else fifty.layout(facts["shape"])
    out, texts = [], []
    for i, page in enumerate(found):
        before = old["pages"][i] if old and i < len(old["pages"]) else None
        way = page["moved"](old["label"]) if before and "moved" in page and old["label"] != label and old["label"] in page["assets"] else None
        changed, against = read.compared(page, before, old["label"], way) if before else (None, None)
        base = called(label, page["start"], page["end"], bool(old))
        im = fifty.draw(page, label, grid, changed, ask.large)
        image = stage(base + ".jpg", lambda path, im=im: im.save(path, quality=90, subsampling=0))
        say = lambda legend, page=page, i=i, against=against, base=base: read.text(page, label, base + ".jpg", i + 1, len(found), legend, rate, page.get("where", ()), against)  # noqa: E731
        stage(base + ".md", lambda path, say=say: path.write_text(say(True), encoding="utf8"))
        texts.append(say(i == 0))
        row = dict(url=image, shows=f"{label} {page['start']:.2f} to {page['end']:.2f} s" + (", after the edit" if old else ""), start=page["start"], end=page["end"], first_frame=page["first"], last_frame=page["last"], look_again=[*page.get("holes", ()), *read.remarks(page)])
        if changed is not None:
            row["changed_pictures"] = changed
        out.append(row)
    answer = dict(read=label, report="\n".join(texts), pictures=out, seconds_per_page=read.PAGE)
    if facts["left"]:
        at = found[-1]["end"]
        answer["next"] = f"READ {quoted(film or label)} {at:g} {min(facts['left'], at + ask.pages * read.PAGE):g}"
        answer["report"] += f"\nThis is not the whole stretch. Go on with `{answer['next']}`\n"
    return answer, dict(label=label, grid=grid, pages=[read.kept(page) for page in found])


def remember(place, data):
    part = place.with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(data), encoding="utf8")
    replace(part, place)


def recall(place):
    from perception.read import VERSION

    try:
        known = json.loads(place.read_text(encoding="utf8"))
        return known if known["version"] == VERSION else None
    except (OSError, ValueError, KeyError):
        return None


def earlier(root, label, a):
    """A longer reading of the same film that holds a page which begins here, the newest first."""
    rows = []
    for path in (root / "cache").glob("read-*.json"):
        try:
            rows.append((path.stat().st_mtime, path))
        except OSError:
            pass
    for _, path in sorted(rows, reverse=True):
        known = recall(path)
        if known and not known.get("after") and known["kept"]["label"] == label:
            i = next((i for i, page in enumerate(known["kept"]["pages"]) if abs(page["start"] - a) < 0.02), None)
            if i is not None:
                return dict(kept=dict(known["kept"], pages=known["kept"]["pages"][i:]))
    return None


def command(p, a, root, tmp, files, dry=False, stop=None, progress=None):
    """Answer one READ. New pictures and texts are staged in tmp and named in files."""
    if [w.lower() for w in a[1:]] == ["done"]:
        return dict(pictures.done(root, dry), pictures=[])

    def moment(w):
        try:
            return seconds(w, p)
        except ValueError:
            return None

    def film(w):
        return w.lower() == "timeline" or w in p["assets"] or w.lower().endswith(watching.FILMS)

    ask = Ask(a[1:], moment, film)
    _, label = watching.meant(p, root, ask.film)
    if ask.after:
        watching.meant(p, root, ask.after[0])
    if dry:
        return dict(would_read=label, pictures=[])
    made = {}

    def stage(file, write):
        path = Path(tmp) / file
        write(path)
        files[safe(root / "out", file)] = made[safe(root / "out", file)] = path
        return "/out/" + file

    if ask.frame is not None:
        answer = single(p, root, tmp, ask, label, stage)
        pictures.note(root, made)
        return answer
    from perception import read

    options = [read.VERSION, ask.large, ask.speech, ask.pages]

    def reading(name, u, v, old=None, part=None):
        """The answer about one stretch, from memory when nothing has changed since."""
        path, said = watching.meant(p, root, name)
        place = saved(root, said, u, v, bool(old))
        key = watching.key_of(p, root, path, [*options, p["fps"], old and [old["label"], old["pages"]]])
        known = recall(place)
        if known and known.get("key") == key and all((root / x["url"][1:]).is_file() for x in known["answer"]["pictures"]):
            return dict(known["answer"], remembered=True), known["kept"]
        found, facts, said = pages_of(p, root, tmp, name, u, v, ask, stop, part)
        answer, kept = answered(found, facts, said, ask, stage, p["fps"], old, name)
        remember(place, dict(key=key, answer=answer, kept=kept, after=bool(old), version=read.VERSION))
        return answer, kept

    old = None
    if ask.after:
        name, u, v = ask.after
        same = (watching.meant(p, root, name)[1], u, v) == (label, ask.a, ask.b)
        if same:  # The same place of the same film, as it was before
            known = recall(saved(root, label, u, v)) or earlier(root, label, u or 0.0)
            if not known:
                raise EditError(f"{label} was not read before the edit, so there is nothing to compare with", "not_found", "Read it before you edit, or name the footage: READ timeline 0 5 AFTER raw 0 5")
            old = known["kept"]
        else:
            first, old = reading(name, u, v, part=(lambda x: progress(0.5 * x)) if progress else None)
    last = (lambda x: progress(0.5 + 0.5 * x)) if progress and ask.after else progress
    answer, _ = reading(ask.film, ask.a, ask.b, old, last)
    if ask.after:
        answer = dict(answer, before=old["label"])
        if not same and not first.get("remembered"):
            answer["pictures_before"] = first["pictures"]
    if made:
        pictures.note(root, made)
    return answer


def one(path, n, fps, zero=0.0):
    """Frame n of a file in its full size."""
    from perception import watch

    at = n / fps
    for t, picture in watch.decoded(path, max(0.0, at - 0.5 / fps), zero=zero):
        im = watch.shrunk(picture, max(picture.width, picture.height))
        return t, im
    raise EditError(f"The film has no frame {n}", "not_found")


def single(p, root, tmp, ask, label, stage):
    from engine.model import probe

    n, path = ask.frame, watching.meant(p, root, ask.film)[0]
    if path is None:
        from .runner import output

        fps = p["fps"]
        if n / fps >= duration(p) - 1e-6:
            raise EditError(f"The timeline has no frame {n}", "not_found", f"Its last one is {math.ceil(duration(p) * fps - 1e-3) - 1}")
        name, staged = f"{uuid.uuid4().hex}.png", {}
        output(p, ["frame", f"{n / fps:.6f}", name], root, Path(tmp), staged)
        t, im = n / fps, cv.imread(str(next(iter(staged.values()))))
    else:
        fps = probe(path)["fps"] or 30
        t, im = one(path, n, fps)
    base = f"read-{re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(label).stem)[:40].strip('_') or 'film'}-f{n}"
    url = stage(base + ".jpg", lambda to: to.write_bytes(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()))
    size = f"{im.shape[1]}x{im.shape[0]}"
    return dict(read=label, report=f"Frame {n} of {label} in full size, {size}, at {t:.3f} s\n", pictures=[dict(url=url, shows=f"frame {n} of {label}, {size}")], frame=n, at=round(t, 4))


def anywhere(argv):
    """python launcher.py read FILE [START END] [after OTHER [START END]] [--to FOLDER] [--large] [--speech] [--pages N]
    python launcher.py read FILE frame NUMBER       one frame in full size
    python launcher.py read done                    the editing is completed: delete the pictures of READ and WATCH

    For a person or an AI at the command line, and for every film on the computer. Nothing is imported or changed."""
    from engine.model import probe
    from perception import read

    words, to = list(argv), query.value(list(argv), "--to")
    if to:
        i = words.index("--to")
        del words[i : i + 2]
    if not words or words[0] in ("-h", "--help"):
        raise SystemExit(anywhere.__doc__)
    root = folder()
    if [w.lower() for w in words] == ["done"]:
        r = pictures.done(root)
        print(r["message"], *(f"Left alone: {x['file']}, because {x['why']}" for x in r["kept"]), sep="\n")
        return

    def moment(w):
        try:
            parts = [float(y) for y in str(w).rstrip("s").split(":")]
        except ValueError:
            return None
        return sum(y * 60**i for i, y in enumerate(reversed(parts)))

    try:
        ask = Ask(words, moment, lambda w: Path(w).suffix.lower() in watching.FILMS)
    except EditError as exc:
        raise SystemExit(f"{exc}\n\n{anywhere.__doc__}") from None
    films = [Path(x).expanduser().resolve() for x in (ask.film, ask.after and ask.after[0]) if x]
    for f in films:
        if not f.is_file():
            raise SystemExit(f"There is no file {f}")
    place = Path(to).expanduser().resolve() if to else Path.cwd() / ("read-" + (re.sub(r"[^\w-]+", "_", films[0].stem)[:40].strip("_") or "film"))
    place.mkdir(parents=True, exist_ok=True)
    made = {}

    def stage(file, write):
        write(place / file)
        made[place / file] = place / file
        return file

    if ask.frame is not None:
        t, im = one(films[0], ask.frame, probe(films[0])["fps"] or 30)
        name = stage(f"read-frame-f{ask.frame}.jpg", lambda path: path.write_bytes(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()))
        pictures.note(root, made)
        print(f"Frame {ask.frame} at {t:.3f} s, {im.shape[1]}x{im.shape[0]}: {place / name}")
        return
    usual, answers = os.environ.get("HC_HOME"), []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        os.environ["HC_HOME"] = home  # The sound is unpacked there, never in a project
        try:
            old = None
            if ask.after:
                found, facts = read.read(films[1], ask.after[1], ask.after[2], speech=ask.speech, most=ask.pages)
                first, old = answered(found, facts, films[1].name, ask, stage)
                answers.append(first)
            found, facts = read.read(films[0], ask.a, ask.b, speech=ask.speech, most=ask.pages)
            answers.append(answered(found, facts, films[0].name, ask, stage, old=old, film=str(films[0]))[0])
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        finally:
            if usual is None:
                os.environ.pop("HC_HOME", None)
            else:
                os.environ["HC_HOME"] = usual
    pictures.note(root, made)
    print(f"The pictures are in {place}. Open every one of them\n")
    print("\n".join(x["report"] for x in answers))
