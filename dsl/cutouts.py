"""CUTOUT: exact cut-outs of eyes, people, circles and anything else, for effects inside or behind them.

A cut-out is measured once for the stretch of film that a clip shows, and kept in mattes/. After that every effect
can work only IN it or only OUT of it, and the thing itself can stand alone or in front of a title."""

import base64
from copy import deepcopy

import numpy as np

from engine import cuts
from engine.model import animated, safe, seconds, source
from .parser import number, options, vector
from .schema import EditError, closest

ROOM = 0.25  # Seconds beyond the clip that are measured as well, so that a cut can still be moved
WAIT = 240  # Pictures that an edit measures while somebody waits. More belong into a background job
FORM = "CUTOUT find CLIP eyes|whites|irises|pupils|person|subject|object X,Y|box X,Y,W,H|circle X,Y[,R] [AT X,Y] [FRAME T] [AS NAME] [QUALITY fast|fine|ultra]"
FIX = "CUTOUT fix NAME yes|no X,Y[,R] [FRAME T | SECOND S]"
SUBS = "find fix set again only front show drop".split()
SAID = dict(eyes="the opening of the eyes", whites="the white of the eyes", irises="the irises", pupils="the pupils", person="the person", subject="the subject", object="the thing", box="the thing", circle="the circle")


def kinds():
    from perception.cutout import KINDS

    return KINDS


def shown(p, c):
    """The stretch of the file that a clip shows, in seconds, with a little room."""
    info = p["assets"][c["asset"]]
    if info["still"]:
        return 0.0, 0.0
    t = np.linspace(c["offset"], c["offset"] + c["dur"], 65 if c.get("remap") else 3)
    times = [float(source(c, x)) for x in t]
    a, b = max(0.0, min(times) - ROOM), min(info["duration"], max(times) + ROOM)
    return round(a, 3), round(b, 3)


def moment(p, c, t=None):
    """The second of its file that a clip shows at a moment of its own clock, or when it begins."""
    info = p["assets"][c["asset"]]
    return 0.0 if info["still"] else max(0.0, round(float(source(c, c["offset"] if t is None else t)) - info.get("video_start", 0), 4))


def pointed(p, k, spot, when):
    """A place in the finished picture at a moment of the film: the same place in the picture of the footage, and its second.
    A box and a radius are carried over as well."""
    from engine.render import framing, placement

    c = p["clips"][k]
    if not c["at"] - 1e-6 <= when < c["at"] + c["dur"] + 1e-6:
        raise EditError(f"'{k}' is not shown at {when:g} s. It runs from {c['at']:g} to {c['at'] + c['dur']:g}", "out_of_range")
    t = min(when - c["at"], c["dur"] - 1e-3) + c["offset"]
    now, info, w, h = animated(c, t), p["assets"][c["asset"]], p["width"], p["height"]
    W, H = info["width"], info["height"]
    whole = lambda m: np.vstack([m, [0, 0, 1]])  # noqa: E731
    second = moment(p, c, t)
    m = whole(placement(now, w, h)) @ whole(framing(now, W, H, w, h, second))
    if abs(np.linalg.det(m)) < 1e-9:
        raise EditError(f"'{k}' cannot be seen at {when:g} s", "invalid")
    n, scale = np.linalg.inv(m), float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
    at = lambda x, y: (n @ [x * w, y * h, 1])[:2] / [W, H]  # noqa: E731
    if len(spot) == 4:
        x, y, u, v = spot
        corners = np.array([at(a, b) for a in (x, x + u) for b in (y, y + v)])
        (x0, y0), (x1, y1) = np.clip(corners.min(0), 0, 1), np.clip(corners.max(0), 0, 1)
        out = [x0, y0, x1 - x0, y1 - y0]
    else:
        out = [*at(*spot[:2]), *([spot[2] * w / scale / W] if len(spot) > 2 else [])]
        if not (0 <= out[0] <= 1 and 0 <= out[1] <= 1):
            raise EditError(f"'{k}' does not reach to {spot[0]:g},{spot[1]:g} at {when:g} s", "out_of_range")
    return [round(float(x), 5) for x in out], second


def footage(p, k):
    c = p["clips"].get(k)
    if c is None:
        raise EditError(f"There is no clip '{k}'", "not_found", suggestions=closest(k, p["clips"]))
    if c["kind"] != "clip" or not p["assets"][c["asset"]]["width"]:
        raise EditError(f"'{k}' is no film or photo, so nothing can be cut out of it", "invalid")
    return c


def covers(about, a, b):
    return about["from"] <= a + ROOM + 1e-3 and about["to"] >= b - ROOM - 1e-3


def free(p, base):
    name, n = base, 2
    while name in p.get("cuts", {}):
        name, n = f"{base}{n}", n + 1
    return name


def measured(p, root, about, progress=None, stop=None):
    """The file of a cut-out. It is made when it is not there."""
    from perception import cutout

    info = p["assets"][about["asset"]]
    try:
        path, facts = cutout.measure(root, info, about["what"], about["spot"], about["from"], about["to"], about["quality"], [tuple(m) for m in about.get("marks", ())], progress, stop, about.get("at"))
    except ValueError as exc:
        raise EditError(str(exc), "not_found", FORM) from None
    about.update(file=f"{cuts.FOLDER}/{path.name}", layers=cutout.EYES.get(about["what"], ["thing"]))
    return facts


def remarks(name, about, facts):
    """What somebody should know about this cut-out before relying on it."""
    out = []
    say = lambda code, text: out.append(dict(code=code, cutout=name, message=text))  # noqa: E731
    if facts.get("what") == "eyes":
        if facts.get("width_px", 99) < 20:
            say("small_eyes", f"The eyes are only {facts['width_px']:.0f} pixels wide in this film. The edge is as exact as the film allows, but strong effects suit a closer shot better")
        if facts.get("sure", 1) < 0.55:
            say("unsure", "The eyes are hard to see in a part of the film. Look at a few FRAMEs before you keep it")
    else:
        if facts.get("pictures", 1) > 3 and facts.get("steady", 1) < 0.55:
            say("unsteady", f"The size of the cut-out jumps in places. Look at a few FRAMEs. CUTOUT fix {name} yes|no X,Y FRAME T corrects it")
        if facts.get("cut") is not None:
            say("cut", f"The film cuts to another shot at {facts['cut']:.2f} s of the file. What was pointed at is followed only inside its own shot")
        elif facts.get("seen", 1) < 0.9:
            say("not_always", f"It can be seen in {100 * facts['seen']:.0f}% of the pictures. In the others nothing is cut out")
        if about["what"] == "circle" and facts.get("round", 1) < 0.7:
            say("not_round", "This is no clean circle or ellipse, so its real outline is used where it differs")
    return out


def make(p, root, k, what, spot=None, name=None, quality="fine", notes=None, when=None):
    """Measure something in the stretch that a clip shows and give it a name. when is the moment of the finished film in
    which somebody pointed at the spot. Without it, the spot is a place in the first picture of the footage."""
    from perception.cutout import QUALITY

    c = footage(p, k)
    if quality not in QUALITY:
        raise EditError(f"There is no quality '{quality}'", "syntax", "QUALITY is fast, fine or ultra", closest(quality, QUALITY))
    name = name or free(p, what if what != "box" else "object")
    if name in p["clips"] or name in p["tracks"]:
        raise EditError(f"The name '{name}' is taken", "invalid")
    about = wish(p, k, c, what, spot, quality, when)
    patient(p, root, k, about, when)
    facts = measured(p, root, about)
    p.setdefault("cuts", {})[name] = about
    if notes is not None:
        notes.extend(remarks(name, about, facts))
    return name, facts


def patient(p, root, k, about, when=None):
    """Refuse to measure a long stretch while a page or an AI app waits for the answer, and say how to do it instead."""
    from engine.jobs import JOBS
    from perception import cutout

    info = p["assets"][about["asset"]]
    count = 1 if info["still"] else round((about["to"] - about["from"]) * (info.get("fps") or 30))
    if count <= WAIT or getattr(JOBS, "foreground", False):
        return
    if cutout.named(root, info, about["what"], about["spot"], about["from"], about["to"], about["quality"], (), about.get("at")).is_file():
        return
    place = ",".join(f"{v:g}" for v in about["spot"] or ())
    spot = place and (f" {place}" if about["what"] in ("object", "box", "circle") else f" AT {place}")
    frame = f" FRAME {when:g}" if when is not None else ""
    raise EditError(f"Following it through {count} pictures takes some minutes", "takes_long", f"First run JOB submit CUTOUT find {k} {about['what']}{spot}{frame} QUALITY {about['quality']} and wait for it. The same command then finds everything ready. QUALITY fast is quicker")


def wish(p, k, c, what, spot, quality, when=None):
    a, b = shown(p, c)
    about = {"asset": c["asset"], "what": what, "spot": spot, "from": a, "to": b, "quality": quality}
    if spot:
        about["at"] = moment(p, c)
        if when is not None:
            about["spot"], about["at"] = pointed(p, k, spot, when)
    return about


def wanted(p, root, k, word, notes=None):
    """The cut-out that IN or OUT means: one with this name, or a kind such as whites, which is measured now if needed."""
    c = footage(p, k)
    have = p.get("cuts", {})
    a, b = shown(p, c)
    if word in have and have[word]["asset"] == c["asset"]:
        if not covers(have[word], a, b):
            have[word].update({"from": min(a, have[word]["from"]), "to": max(b, have[word]["to"])})
            measured(p, root, have[word])
        return word
    kind = dict(eye="eyes", white="whites", iris="irises", pupil="pupils", people="person", background="person").get(word.lower(), word.lower())
    for name, about in have.items():
        if about["what"] == kind and about["asset"] == c["asset"] and covers(about, a, b) and not about["spot"]:
            return name
    if kind in ("eyes", "whites", "irises", "pupils", "person", "subject"):
        return make(p, root, k, kind, notes=notes)[0]
    here = [n for n, about in have.items() if about["asset"] == c["asset"]]
    if word in have:
        raise EditError(f"'{word}' was cut out of another file", "invalid", f"Cut-outs for '{k}': {', '.join(here) or 'none yet'}")
    raise EditError(f"There is no cut-out '{word}'", "not_found", FORM, closest(word, [*here, *kinds()]))


def users(p, name):
    """Clips that need a cut-out."""
    from perception.timeline import cuts_of

    return [k for k, c in p["clips"].items() if name in cuts_of(c)]


def spot_of(what, a):
    """The place that belongs to a kind, as shares of the picture."""
    need = dict(object=(2,), box=(4,), circle=(2, 3)).get(what)
    if not need:
        return None
    if not a:
        raise EditError(f"Say where the {what} is", "syntax", FORM)
    v = vector(a.pop(0))
    if len(v) not in need or not all(0 <= x <= 1 for x in v):
        raise EditError(f"{what} needs {' or '.join(map(str, need))} numbers from 0 to 1, shares of the width and the height", "syntax", FORM)
    return [round(float(x), 5) for x in v]


def command(p, a, root, editable, notes=None):
    """CUTOUT as an edit. Returns the names that were changed."""
    sub = a.pop(0).lower() if a else ""
    if sub not in SUBS or (sub != "show" and not a):
        raise EditError(f"CUTOUT has no form '{sub}'" if sub else "Say what CUTOUT should do", "syntax", FORM, closest(sub, SUBS))
    if sub == "find":
        k = a.pop(0)
        editable(p, k)
        if not a:
            raise EditError("Say what to cut out", "syntax", FORM)
        what = a.pop(0).lower()
        what = dict(eye="eyes", white="whites", iris="irises", pupil="pupils", people="person").get(what, what)
        if what not in kinds():
            raise EditError(f"CUTOUT cannot find '{what}'", "syntax", FORM, closest(what, kinds()))
        spot = spot_of(what, a)
        d = options(a)
        at, name, quality = d.pop("at", None), d.pop("as", None), d.pop("quality", "fine").lower()
        when = seconds(d.pop("frame"), p) if "frame" in d else None
        if d:
            raise EditError(f"CUTOUT find has no setting '{next(iter(d))}'", "unknown_property", FORM)
        if at:
            if spot:
                raise EditError("AT is for eyes and people, to choose one of several", "syntax", FORM)
            spot = [round(float(x), 5) for x in vector(at)]
        if when is not None and not spot:
            raise EditError("FRAME says in which picture X,Y was seen, so it needs a place", "syntax", FORM)
        if name:
            old = p.get("cuts", {}).pop(name, None)
            try:
                made = make(p, root, k, what, spot, name, quality, notes, when)[0]
            except Exception:
                if old is not None:
                    p["cuts"][name] = old
                raise
        else:
            made = make(p, root, k, what, spot, None, quality, notes, when)[0]
        return [made]
    if sub == "front":
        return front(p, a, root, editable, notes)
    if sub == "only":
        k = a.pop(0)
        c = editable(p, k)
        if len(a) != 1:
            raise EditError("Use CUTOUT only CLIP NAME, or CUTOUT only CLIP off", "syntax")
        if a[0].lower() == "off":
            c.pop("cutout", None)
        else:
            c["cutout"] = wanted(p, root, k, a[0], notes)
        return [k]
    name = a.pop(0)
    have = p.get("cuts", {})
    if name not in have:
        raise EditError(f"There is no cut-out '{name}'", "not_found", "CUTOUT show lists them", closest(name, have))
    about = have[name]
    if sub == "drop":
        used = users(p, name)
        if used:
            raise EditError(f"'{name}' is still used by {', '.join(used[:5])}", "in_use", "Take the effect off first: FX remove CLIP NAME")
        del have[name]
        if not have:
            del p["cuts"]
    elif sub == "set":
        d = options(a)
        for f in ("grow", "soft"):
            if f in d:
                v = number(d.pop(f))
                if not (-60 <= v <= 60 if f == "grow" else 0 <= v <= 60):
                    raise EditError("GROW goes from -60 to 60 and SOFT from 0 to 60, in pixels of a film that is 1920 wide", "out_of_range")
                about[f] = v
                if not v:
                    del about[f]
        if d:
            raise EditError(f"CUTOUT set has no setting '{next(iter(d))}'", "unknown_property", "CUTOUT set NAME [GROW -60..60] [SOFT 0..60]")
    elif sub == "again":
        ranges = [shown(p, c) for c in p["clips"].values() if c.get("asset") == about["asset"] and c["kind"] == "clip"]
        if ranges:
            about.update({"from": min(r[0] for r in ranges), "to": max(r[1] for r in ranges)})
        d = options(a)
        about["quality"] = d.pop("quality", about["quality"]).lower()
        path = safe(root, about["file"]) if about.get("file") else None
        if path and path.is_file() and not d:
            path.unlink()
        facts = measured(p, root, about)
        notes is not None and notes.extend(remarks(name, about, facts))
    elif sub == "fix":
        if len(a) < 2 or a[0].lower() not in ("yes", "no") or about["what"] in ("eyes", "whites", "irises", "pupils"):
            raise EditError(f"Use {FIX} for a person or a thing: yes, this belongs to it, or no, it does not", "syntax")
        yes, v = a.pop(0).lower() == "yes", vector(a.pop(0))
        if len(v) not in (2, 3) or not all(0 <= x <= 1 for x in v):
            raise EditError("Point with X,Y or X,Y,R, shares of the picture from 0 to 1", "syntax", FIX)
        d = options(a)
        spot, when = [float(x) for x in v], about.get("at", about["from"])
        if "frame" in d:
            t = seconds(d.pop("frame"), p)
            k = shower(p, name, t)
            if len(spot) == 2:  # As large on the screen as the tip of a finger
                spot.append(0.02)
            spot, when = pointed(p, k, spot, t)
        elif "second" in d:
            when = round(number(d.pop("second").rstrip("s")), 4)
        if d:
            raise EditError(f"CUTOUT fix has no setting '{next(iter(d))}'", "unknown_property", FIX)
        about.setdefault("marks", []).append([*(round(x, 5) for x in spot[:2]), round(spot[2] if len(spot) > 2 else 0.02, 5), yes, when])
        facts = measured(p, root, about)
        notes is not None and notes.extend(remarks(name, about, facts))
    return [name]


def shower(p, name, t):
    """The clip that shows the footage of a cut-out at a moment of the film."""
    about, best = p["cuts"][name], None
    for k, c in p["clips"].items():
        if c["kind"] == "clip" and c["asset"] == about["asset"] and c["at"] - 1e-6 <= t < c["at"] + c["dur"]:
            if best is None or k in users(p, name):
                best = k
    if best is None:
        raise EditError(f"No clip shows the footage of '{name}' at {t:g} s", "out_of_range")
    return best


def front(p, a, root, editable, notes):
    """CUTOUT front CLIP NAME: the thing once more on a row above everything, so that titles stand behind it."""
    k = a.pop(0)
    c = editable(p, k)
    word = a.pop(0) if a and a[0].lower() != "as" else "person"
    d = options(a)
    new = d.pop("as", None) or f"{k}-front"
    if d:
        raise EditError("Use CUTOUT front CLIP [NAME] [AS NEW]", "syntax")
    if new in p["clips"]:
        raise EditError(f"The name '{new}' is taken", "invalid")
    name = wanted(p, root, k, word, notes)
    busy = lambda t: any(v["track"] == t and v["at"] < c["at"] + c["dur"] - 1e-6 and v["at"] + v["dur"] > c["at"] + 1e-6 for v in p["clips"].values())  # noqa: E731
    rows = [t for t, tr in p["tracks"].items() if tr["type"] != "audio"]
    row = next((t for t in reversed(rows) if p["tracks"][t]["type"] == "overlay" and rows.index(t) > max((rows.index(v["track"]) for v in p["clips"].values() if p["tracks"][v["track"]]["type"] == "text"), default=-1) and not busy(t)), None)
    if row is None:
        n = 2
        while f"V{n}" in p["tracks"]:
            n += 1
        row = f"V{n}"
        p["tracks"][row] = dict(type="overlay")
    v = deepcopy(c)
    v.update(track=row, cutout=name, mute=True)
    for f in ("link", "fadein", "fadeout"):
        v.pop(f, None)
    p["clips"][new] = v
    c["link"] = v["link"] = c.get("link") or k
    return [k, new]


# ---------------------------------------------------------------- looking at it


def listing(p, root, name=None):
    """What has been cut out, how exact it is, and who uses it."""
    rows = []
    for n, about in p.get("cuts", {}).items():
        if name and n != name:
            continue
        path = safe(root, about["file"])
        row = {"name": n, "what": about["what"], "asset": about["asset"], "from": about["from"], "to": about["to"], "quality": about["quality"], "used_by": users(p, n)}
        row.update({f: about[f] for f in ("grow", "soft") if f in about})
        if path.is_file():
            cut = cuts.Cut(path)
            row.update({f: cut.facts[f] for f in ("pictures", "eyes", "width_px", "sure", "seen", "share", "steady", "round", "off_px", "cut", "device", "model") if cut.facts.get(f) is not None})
            cut.close()
        else:
            row["missing"] = True
        rows.append(row)
    if name and not rows:
        raise EditError(f"There is no cut-out '{name}'", "not_found", "CUTOUT show lists them", closest(name, p.get("cuts", {})))
    return dict(cutouts=rows)


def look(p, root, name, time=None, when=None):
    """One picture with the outline of a cut-out, enlarged, and beside it the mask alone. For judging the edge.

    time is a second of the file, when a moment of the finished film."""
    import cv2 as cv
    from perception.cutout import pictures

    about = p.get("cuts", {}).get(name)
    if about is None:
        raise EditError(f"There is no cut-out '{name}'", "not_found", "CUTOUT show lists them", closest(name, p.get("cuts", {})))
    if when is not None:
        c = p["clips"][shower(p, name, when)]
        time = moment(p, c, min(when - c["at"], c["dur"] - 1e-3) + c["offset"])
    cut = cuts.Cut(safe(root, about["file"]))
    try:
        t = cut.times[len(cut.times) // 2] if time is None else time
        i, _ = cut.at(t)
        t = cut.times[i]
        rgb = next((im for _, im in pictures(safe(root, p["assets"][about["asset"]]["path"]), t, None if p["assets"][about["asset"]]["still"] else t + 1.0)), None)
        h, w = rgb.shape[:2]
        m = np.array([[w / cut.width, 0, 0.5 * w / cut.width - 0.5], [0, h / cut.height, 0.5 * h / cut.height - 0.5]])
        mask = cut.draw(i, about["layers"], m, w, h, about.get("grow", 0) * w / 1920, about.get("soft", 0) * w / 1920)
    finally:
        cut.close()
    x, y, u, v = cv.boundingRect(np.uint8(mask > 100))
    if not u:
        x, y, u, v = 0, 0, w, h
    r = int(0.18 * max(u, v)) + 6
    x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + u + r), min(h, y + v + r)
    k = min(12.0, 760 / max(x1 - x0, y1 - y0))
    size = round((x1 - x0) * k), round((y1 - y0) * k)
    a = cv.resize(rgb[y0:y1, x0:x1], size, interpolation=cv.INTER_NEAREST if k > 3 else cv.INTER_AREA)
    b = cv.resize(mask[y0:y1, x0:x1], size, interpolation=cv.INTER_LINEAR)
    lines, _ = cv.findContours(np.uint8(b > 127), cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    a = cv.drawContours(a.copy(), lines, -1, (40, 255, 120), 1, cv.LINE_AA)
    sheet = np.hstack([a, cv.cvtColor(b, cv.COLOR_GRAY2RGB)])
    code = cv.imencode(".jpg", sheet[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 92])[1]
    area = [round(v, 4) for v in (x0 / w, y0 / h, x1 / w, y1 / h)]  # What the left half shows, as shares of the picture of the footage
    return dict(cutout=name, second=round(t, 4), frame=appears(p, about, t), area=area, enlarged=round(k, 2), covers=round(float((mask > 127).mean()), 4), sheet="data:image/jpeg;base64," + base64.b64encode(code).decode())


def appears(p, about, second):
    """The moment of the finished film that shows this second of the file, or None."""
    for k, c in p["clips"].items():
        if c["kind"] == "clip" and c["asset"] == about["asset"]:
            n = max(1, round(c["dur"] * p["fps"]))
            off = [abs(moment(p, c, c["offset"] + i / p["fps"]) - second) for i in range(n)]
            i = int(np.argmin(off))
            if off[i] < 0.6 / (p["assets"][about["asset"]].get("fps") or 30) or p["assets"][about["asset"]]["still"]:
                return round(c["at"] + i / p["fps"], 4)
    return None


def job(p, a, root, progress=None, stop=None):
    """CUTOUT find in the background: it only measures. The same command as an edit then finds everything ready."""
    a = list(a)[2:]
    k = a.pop(0)
    c = footage(p, k)
    what = a.pop(0).lower()
    spot = spot_of(what, a)
    d = options(a)
    if d.get("at"):
        spot = [round(float(x), 5) for x in vector(d["at"])]
    about = wish(p, k, c, what, spot, d.get("quality", "fine").lower(), seconds(d["frame"], p) if "frame" in d else None)
    facts = measured(p, root, about, progress, stop)
    return dict(measured=what, clip=k, **{f: v for f, v in facts.items() if f not in ("version", "layers", "what")})
