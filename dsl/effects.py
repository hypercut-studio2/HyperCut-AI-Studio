"""FX and POPOUT: ready-made effects by name, and subjects that step out of their photo."""

import re
from copy import deepcopy

from engine import fx
from engine.model import duration, seconds
from .parser import flag, number, options, vector
from .schema import EditError, closest

WHOLE = "fx-all"


def known(name):
    name = name.lower().replace("_", "-").replace(" ", "-")
    if name not in fx.ALL:
        raise EditError(
            f"No effect is called '{name}'",
            "not_found",
            "FX list shows them all",
            closest(name, fx.ALL),
        )
    return name


def settle(p, command=()):
    """Keep the layer that covers everything over everything, also after later edits.

    It follows the length of the edit and stays above new tracks until somebody trims it.
    Projects saved before version 0.5 have no follow mark and keep their fixed length."""
    c = p["clips"].get(WHOLE)
    if not c or not c.get("follow") or p["tracks"][WHOLE].get("lock"):
        return
    words = [str(x).lower() for x in command]
    if words[:1] == ["clip"] and WHOLE in words and words[1:2] not in (["attributes"], ["link"], ["unlink"]):
        for v in p["clips"].values():  # Shaped by hand from now on, copies included
            v.pop("follow", None)
        return
    if words[:2] == ["track", "add"]:
        order = [k for k, t in p["tracks"].items() if t["type"] != "audio"]
        if len(order) > 1 and order[-2] == WHOLE:
            p["tracks"][WHOLE] = p["tracks"].pop(WHOLE)
    end = max((v["at"] + v["dur"] for k, v in p["clips"].items() if k != WHOLE), default=0)
    if end > 0 and abs(end - c["dur"]) > 1e-9:
        c.update(at=0, dur=end, span=end, length=end, offset=0)


PLAIN = set("kind track at dur in length span offset keys sourcefps follow ends".split())


GRIDS_SAID = dict(beat="beats", half="half beats", bar="bars", hit="strong hits")


def whole(p, add, editable, follow=True):
    """The layer over the whole film. It is made when it is needed for the first time."""
    end = max((c["at"] + c["dur"] for k, c in p["clips"].items() if k != WHOLE), default=0)
    if not end:
        raise EditError("Add a clip first", "empty_timeline")
    if WHOLE not in p["clips"]:
        if WHOLE not in p["tracks"]:
            p["tracks"][WHOLE] = dict(type="adjustment")
        add(p, WHOLE, "adjust", "", dict(on=WHOLE, at="0", dur=str(duration(p))))
    c = editable(p, WHOLE)
    c.update(at=0, dur=end, span=end, length=end, offset=0)
    c.pop("follow", None)
    if follow:
        c["follow"] = True
    return c


def rhythm(row):
    """Whether an effect does something on hits."""
    return fx.ALL[row["name"]].group == "beat" or row["name"] in fx.RHYTHM


def course(text, name):
    """A setting that changes: 0:1,2:4 means 1 at the start and 4 after two seconds. 1>4 goes from one to the other."""
    try:
        if ">" in text:
            a, b = (number(x) for x in text.split(">"))
            return a, b
        rows = [x.split(":") for x in text.replace(";", ",").replace(" ", ",").split(",") if x]
        return [[round(float(t.rstrip("s")), 6), number(v)] for t, v in rows]
    except (ValueError, KeyError):
        raise EditError(f"{name.upper()} was not understood: '{text}'", "syntax", f"Use one number, a way such as {name.upper()} 0.5>3, or a course of seconds and values such as {name.upper()} 0:0.5,2:3,4:0") from None


def fx_command(p, a, root, add, editable, notes=None):
    sub = a.pop(0).lower()
    if sub not in ("add", "remove") or len(a) < 2:
        raise EditError(
            "Use FX add CLIP NAME [AMOUNT 0.5], FX remove CLIP NAME|all, or FX list",
            "syntax",
        )
    key = a.pop(0)
    if key.lower() == "all":
        key = WHOLE
    if sub == "remove":
        c = editable(p, key)
        name = a[0].lower() if a[0].lower() == "all" else known(a[0])
        left = [r for r in c.get("fx", []) if name not in ("all", r["name"])]
        if len(left) == len(c.get("fx", [])):
            raise EditError(f"{key} has no effect '{name}'", "not_found")
        c["fx"] = left
        if not left:
            del c["fx"]
            if key == WHOLE and not set(c) - PLAIN:
                del p["clips"][WHOLE]
        return [key]
    row, follow = dict(name=known(a.pop(0))), True
    for k, v in options(a).items():
        if k == "color":
            row[k] = v
        elif k in ("in", "out"):
            if key == WHOLE:
                raise EditError(f"{k.upper()} needs a clip with footage, not all", "invalid", f"FX add CLIP {row['name']} {k.upper()} person")
            row[k] = v
        elif k in fx.BENT and not re.fullmatch(r"[-+.\d%e]+", v.lower()):
            row[k] = course(v, k)
        elif k in ("from", "to", "beat"):
            row[k] = round(seconds(v, p), 6)
        elif k == "hits":
            from .sync import GRIDS

            if v.lower().rstrip("s") in GRIDS:
                row["on"] = v.lower().rstrip("s")
            else:
                row[k] = [round(x, 6) for x in vector(v)]
        elif k in fx.DEFAULTS:
            row[k] = number(v)
        elif k == "follow" and key == WHOLE:
            follow = flag(v)
        else:
            if k == "follow":
                raise EditError("FOLLOW belongs to FX add all", "invalid")
            raise EditError(
                f"FX has no setting '{k}'",
                "unknown_property",
                "Settings: AMOUNT, SPEED, SIZE, ANGLE, COLOR, IN, OUT, FROM, TO, HITS, BPM, BEAT, SEED, and FOLLOW with all",
            )
    if p.get("pulse") and rhythm(row) and not {"hits", "on", "bpm", "beat"} & set(row):
        row["on"] = "beat"  # The film has an exact beat, so nobody has to ask for it
    span = p["clips"][key]["dur"] if key in p["clips"] else duration(p)
    for k in fx.BENT:
        if row.get(k) == "whole":
            row[k] = None
        if isinstance(row.get(k), tuple):  # From one value to another over the whole effect
            row[k] = [[0.0, row[k][0]], [round(max(0.05, row.get("to", span) - row.get("from", 0)), 4), row[k][1]]]
    fx.settings({k: v for k, v in row.items() if k != "on"} | ({"hits": [0.0]} if "on" in row else {}))
    if "in" in row or "out" in row:
        from .cutouts import wanted

        way = "in" if "in" in row else "out"
        row[way] = wanted(p, root, key, row[way], notes)
    if fx.ALL[row["name"]].group == "subject" or (fx.ALL[row["name"]].group == "inside" and not {"in", "out"} & set(row)):
        from perception.subject import model_path

        if model_path("u2netp.onnx", root) is None:
            raise EditError(f"{row['name']} needs the model that finds the subject", "missing_file", "The Windows program contains it. From source run python packaging/models.py")
    if key == WHOLE:
        whole(p, add, editable, follow)
    c = editable(p, key)
    if "on" in row:
        from .sync import aligned, moments

        row["hits"] = aligned(moments(p, root, row["on"]), c)
        if not row["hits"]:
            raise EditError(f"No {row['on']} falls into '{key}'", "not_found", "SYNC show lists the beat of the film")
        if notes is not None:
            notes.append(dict(code="on_the_beat", clip=key, message=f"{row['name']} follows {len(row['hits'])} {GRIDS_SAID[row['on']]} of {p['pulse']['clip'] if p.get('pulse') else 'the film'} exactly, also when something is moved later"))
    if p["tracks"][c["track"]]["type"] == "audio":
        raise EditError("Effects need a clip with a picture", "invalid")
    # The same effect twice replaces the first, so a change needs no removal. In another cut-out it is another one.
    place = lambda r: (r["name"], r.get("in"), r.get("out"))  # noqa: E731
    stack = [r for r in c.get("fx", []) if place(r) != place(row)]
    if len(stack) >= 12:
        raise EditError("A clip can hold 12 effects", "out_of_range")
    c["fx"] = [*stack, row]
    return [key]


# ---------------------------------------------------------------- photos whose subject steps out

STYLES = dict(sticker="A white paper edge and a shadow", shadow="A soft shadow behind the subject", glow="Light around the subject. COLOR", plain="Only the depth")
BACKS = ("blur", "dim", "grey", "keep")


def popout(p, a, root, editable, notes):
    """POPOUT PHOTO [STYLE ...]: the subject in front of its own background, both moving at another speed."""
    import cv2 as cv

    from engine.model import safe
    from perception import subject

    form = "Use POPOUT PHOTO [STYLE sticker|shadow|glow|plain] [BACK blur|dim|grey|keep] [ZOOM 1.12] [COLOR #35e0ff] [AS NEW]"
    if not a:
        raise EditError("Name a photo on the timeline", "syntax", form)
    k = a.pop(0)
    c, d = editable(p, k), options(a)
    how, back, zoom = d.pop("style", "sticker").lower(), d.pop("back", "blur").lower(), number(d.pop("zoom", "1.12"))
    color, new = d.pop("color", "#35e0ff" if how == "glow" else "#ffffff"), d.pop("as", None)
    if d:
        raise EditError(f"POPOUT has no setting '{next(iter(d))}'", "unknown_property", form)
    for value, known_ in ((how, STYLES), (back, BACKS)):
        if value not in known_:
            raise EditError(f"POPOUT knows no '{value}'", "syntax", form, closest(value, known_))
    if not 1 <= zoom <= 2:
        raise EditError("ZOOM is a number from 1 to 2", "out_of_range")
    if c["kind"] != "clip" or not p["assets"][c["asset"]]["width"] or p["tracks"][c["track"]]["type"] == "audio":
        raise EditError(f"'{k}' is no photo or film", "invalid")
    if c.get("cutout"):
        raise EditError(f"'{k}' is a cut-out already", "invalid")
    info = p["assets"][c["asset"]]
    if subject.model_path("u2netp.onnx", root) is None:
        raise EditError("The model that finds the subject is not there", "missing_file", "The Windows program contains it. From source run python packaging/models.py")
    if info["still"]:
        picture = cv.imread(str(safe(root, info["path"])), cv.IMREAD_COLOR)
        if picture is not None:
            k_ = min(1.0, 960 / max(picture.shape[:2]))
            seen = subject.clear(subject.outline(cv.cvtColor(cv.resize(picture, None, fx=k_, fy=k_, interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB), root))
            if not 0.03 < seen["share"] < 0.8 or seen["whole"] < 0.6 or seen["sure"] < 0.45:
                notes.append(dict(code="unclear_subject", clip=k, message=f"The subject of '{k}' does not stand out clearly, so look at the edge with FRAME before you keep it"))
    else:
        notes.append(dict(code="slow", clip=k, message="In a film every picture is cut out by itself, which takes about half a second each"))
    taken, base = p["clips"], new or f"{k}-pop"
    if new and new in taken:
        raise EditError(f"The name '{new}' is taken", "invalid")
    name, n = base, 2
    while name in taken:
        name, n = f"{base}{n}", n + 1
    order = list(p["tracks"])
    at = order.index(c["track"])
    busy = lambda t: any(v["track"] == t and v["at"] < c["at"] + c["dur"] - 1e-6 and v["at"] + v["dur"] > c["at"] + 1e-6 for v in taken.values())  # noqa: E731
    row = next((t for t in order[at + 1 :] if p["tracks"][t]["type"] == "overlay" and not p["tracks"][t].get("lock") and not p["tracks"][t].get("hide") and not busy(t)), None)
    if row is None:
        n = 2
        while f"V{n}" in p["tracks"]:
            n += 1
        row = f"V{n}"
        rows = {}
        for t in order:  # Directly above the photo, so that titles stay on top
            rows[t] = p["tracks"][t]
            if t == c["track"]:
                rows[row] = dict(type="overlay")
        p["tracks"].clear()
        p["tracks"].update(rows)
    front = deepcopy(c)
    front.update(track=row, cutout=True, mute=True)
    for f in ("link", "fx", "intro", "outro", "fadein", "fadeout"):
        front.pop(f, None)
    for f in ("intro", "outro"):  # Both appear and go together
        if f in c:
            front[f] = deepcopy(c[f])
    h, base_scale = p["height"], c.get("scale", 1)
    if "scale" not in c["keys"] and zoom > 1:
        long = c["offset"] + c["dur"]
        front["keys"]["scale"] = [[c["offset"], base_scale, "linear"], [long, base_scale * zoom, "gentle"]]
        c["keys"]["scale"] = [[c["offset"], base_scale * (1 + 0.55 * (zoom - 1)), "linear"], [long, base_scale * (1 + 0.2 * (zoom - 1)), "gentle"]]
    if how == "sticker":
        front["strokes"] = [[color, round(h * 0.011, 1)]]
    if how in ("sticker", "shadow"):
        front["shadow"] = f"{h * 0.004:.1f},{h * 0.009:.1f},{h * 0.02:.1f},#000000a0"
    if how == "glow":
        front["glows"] = [f"0,0,{h * 0.012:.1f},{color}", f"0,0,{h * 0.045:.1f},{color}c0" if len(color) == 7 else f"0,0,{h * 0.045:.1f},{color}"]
    if back == "blur":
        c["blur"] = round(h * 0.011, 1)
    elif back == "dim":
        c["exposure"] = round(c.get("exposure", 0) - 0.9, 2)
    elif back == "grey":
        c["saturation"] = -100
    taken[name] = front
    c["link"] = front["link"] = c.get("link") or k
    return [k, name]
