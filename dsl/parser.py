import shlex, re, json, math
from PIL import ImageColor
from engine.model import attach, seconds, ease
from engine.visual import BLENDS, EFFECTS, SHAPES

NUM = (
    "tiltx tilty stagger cycle depth x y scale sx sy ax ay rotation opacity mx my mw mh radius angle expand feather progress similarity smooth spill volume pan size tracking spacing wrap leading padding arc cps exposure contrast brightness highlights shadows whites blacks temperature tint saturation vibrance fade intensity".split()
    + EFFECTS
)
BOOL = (
    "fliph flipv mute cover flow preserve cutout invert strike underline radial".split()
)
STR = "origin unit inner texture rife fallback font color box shadow glowtext gradient align style highlight chroma blend lut text mask".split()


def number(s):
    s = str(s).lower().removesuffix("px").removesuffix("db")
    v = float(s[:-1]) / 100 if s.endswith("%") else float(s)
    if not math.isfinite(v):
        raise ValueError("Expected finite number")
    return v


def vector(s):
    return list(map(number, s.split(",")))


def flag(s):
    return {
        "true": True,
        "on": True,
        "false": False,
        "off": False,
        "1": True,
        "0": False,
    }[s.lower()]


def tokens(line):
    return shlex.split(
        re.sub(r"bezier\([^)]*\)", lambda m: m.group().replace(" ", ""), line)
    )


def options(a):
    d = {}
    while a:
        k = a.pop(0).lower()
        if not a:
            raise ValueError("Missing value for " + k)
        d[k] = a.pop(0)
        if k == "stroke" and d[k].lower() != "off":
            d["width"] = a.pop(0)
    return d


def stacked(text):
    """Soft copies behind text as ["x,y,blur,#color", ...]."""
    rows = json.loads(text)
    for row in rows:
        parts = str(row).split(",")
        if len(parts) != 4 or not 0 <= number(parts[2]) <= 400:
            raise ValueError('SHADOWS is a list of "x,y,blur,#color", blur 0..400')
        list(map(number, parts[:2]))
        ImageColor.getcolor(parts[3], "RGBA")
    return rows


# Properties that can be taken away again with "off"
OFF = {k: k for k in "box gradient inner texture shadow highlight chroma lut style crop curves wheels path fallback".split()}
OFF.update(glowtext="glowcolor", word_highlight="highlight", stroke="strokes", strokes="strokes")


def style(c, d, p):
    if "span" in c and {"fadein", "fadeout", "anim_in", "anim_out"} & set(d):
        attach(c)
    for k, v in d.items():
        if k in OFF and str(v).lower() == "off":
            c.pop(OFF[k], None)
        elif k in ("shadows", "anim_in", "anim_out") and str(v).lower() == "off":
            c.pop(dict(shadows="glows", anim_in="intro", anim_out="outro")[k], None)
        elif k == "shadows" and str(v).lstrip().startswith("["):
            # The same word is a colour control when it is given one number.
            c["glows"] = stacked(v)
        elif k in NUM:
            try:
                c[k] = number(v)
            except ValueError:
                raise ValueError(f"{k.upper()} expects one number, got '{v}'") from None
        elif k in BOOL:
            try:
                c[k] = flag(v)
            except KeyError:
                raise ValueError(f"{k.upper()} expects on or off, got '{v}'") from None
        elif k in STR:
            if k == "blend" and v not in BLENDS:
                raise ValueError("Invalid blend")
            if k == "mask" and v not in SHAPES + ["bezier"]:
                raise ValueError("Invalid mask")
            c["glowcolor" if k == "glowtext" else k] = v
        elif k in ("pos", "center"):
            x, y = vector(v)
            if k == "pos":
                c.update(x=x, y=y)
            else:
                c.update(mx=x, my=y)
        elif k in ("fadein", "fadeout"):
            c[k] = seconds(v, p)
        elif k == "stroke":
            c["strokes"] = [[v, number(d["width"])]]
        elif k == "width" and "stroke" in d:
            continue
        elif k == "crop":
            c[k] = vector(v)
        elif k in (
            "points",
            "words",
            "strokes",
            "spans",
            "curves",
            "wheels",
            "axes",
            "path",
        ):
            c[k] = json.loads(v)
        elif k == "word_highlight":
            c["highlight"] = v
        elif k in ("anim_in", "anim_out"):
            from engine.render import ANIMS

            if v not in ANIMS:
                raise ValueError("Unknown animation")
            c["intro" if k == "anim_in" else "outro"] = [v, 0.35, "ease-out"]
        else:
            raise ValueError("Unknown property " + k)


def keys(c, k, a, p, replace=False):
    if k not in NUM + ["points", "path", "crop", "wheels", "time"]:
        raise ValueError("Expected numeric property")
    pts = {} if replace else {e[0]: e for e in c["keys"].get(k, [])}
    for item in " ".join(a).split("->"):
        d = options(item.split())
        if not {"at", "value"} <= set(d):
            raise ValueError("Each key needs AT time VALUE number")
        at = seconds(d["at"], p) + c["offset"]
        val = d["value"]
        curve = d.get("ease", "linear")
        ease(0.5, curve)
        pts[at] = [at, json.loads(val) if val.startswith("[") else number(val), curve]
    entries = sorted(pts.values())
    if k == "time":
        c["remap"] = [[s / c["span"], v, e] for s, v, e in entries]
        c.pop("plays", None)  # Somebody shapes the time by hand from now on
    else:
        c["keys"][k] = entries
