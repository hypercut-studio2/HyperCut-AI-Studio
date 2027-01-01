"""Templates: a designed scene with named fields. Format: docs/TEMPLATES.md.

Filling a template builds an ordinary scene for one clip. The renderer knows nothing about
templates. The clip remembers its template and values, so sync() can rebuild the scene when
the canvas, the length, the brand or the values change.
"""

import json, re
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import ImageColor
from . import fonts, scene
from .expr import evaluate
from .type import typography_tile

BUILTIN = Path(__file__).with_name("templates")
KINDS = "text color font image number".split()
BRAND = dict(accent="color", paper="color", font="font", logo="image", name="text")
MARGIN = 0.07


@lru_cache(1)
def builtin():
    return {
        f.stem: json.loads(f.read_text(encoding="utf8"))
        for f in sorted(BUILTIN.glob("*.json"))
    }


def every(p):
    return {**builtin(), **p.get("templates", {})}


def get(p, name):
    rows = every(p)
    if name not in rows:
        raise ValueError(f"No template '{name}'. Choose from {', '.join(sorted(rows))}")
    return rows[name]


def right(kind, v, root, p):
    """Check one value and return it in stored form."""
    if kind == "number":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ValueError("needs a number")
        return v
    if not isinstance(v, str):
        raise ValueError("needs words in quotes")
    if kind == "color" and v:
        ImageColor.getcolor(v, "RGBA")
    if kind == "font" and v and not v.lower().endswith(fonts.SUFFIXES):
        fonts.pick(root, v)
    if kind == "image" and v and not p["assets"].get(v, {}).get("width"):
        raise ValueError(f"needs an imported picture. '{v}' is not one")
    return v


def values(p, root, doc, given, brand):
    """Field values: what was given, then the brand, then the default."""
    fields = doc["fields"]
    unknown = set(given) - set(fields)
    if unknown:
        raise ValueError(f"Unknown field {sorted(unknown)}. Fields: {', '.join(fields)}")
    look = p.get("brands", {}).get(brand, {}) if brand else {}
    if brand and not look:
        raise ValueError(f"No brand '{brand}'. Start with BRAND set {brand} '{{...}}'")
    out = {}
    for k, f in fields.items():
        v = given.get(k, look.get(f.get("brand"), f.get("default", "")))
        try:
            out[k] = right(f["type"], v, root, p)
        except ValueError as exc:
            raise ValueError(f"Field '{k}' {exc}") from None
    return out


def light(paint):
    c = np.array(ImageColor.getrgb(paint or "#000000")[:3]) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722]) + 0.05


def on(paint):
    """Black or white, whichever reads better on a colour."""
    return "#ffffff" if 1.05 / light(paint) > light(paint) / light("#101114") else "#101114"


def over(paint, ground):
    """The colour itself, unless it is too close to the ground to read."""
    a, b = light(paint), light(ground)
    return paint if max(a, b) / min(a, b) >= 3 else on(ground)


def resolve(node, words, names):
    """Replace {"=": "arithmetic"}, "{field}", "{on paper}" and "{accent over paper}"."""
    if isinstance(node, list):
        return [resolve(x, words, names) for x in node]
    if isinstance(node, dict):
        if set(node) == {"="}:
            v = float(evaluate(node["="], t=0, **names))
            if not np.isfinite(v):
                raise ValueError(f"'{node['=']}' has no finite value")
            return round(v, 3)
        return {k: resolve(v, words, names) for k, v in node.items() if k != "if"}
    if not isinstance(node, str):
        return node
    whole = re.fullmatch(r"\{(on )?(\w+)\}", node)
    if whole:
        v = words[whole[2]]
        return on(v) if whole[1] else v
    pair = re.fullmatch(r"\{(\w+) over (\w+)\}", node)
    if pair:
        return over(words[pair[1]], words[pair[2]])
    # One pass, so a value that contains braces stays as it was typed.
    return re.sub(r"\{(\w+)\}", lambda m: str(words.get(m[1], m[0])), node)


def ink_size(root, row, size, wrap):
    c = {k: v for k, v in row.items() if k in scene.FIELDS["text"]}
    for k in ("style", "highlight", "words", "strokes", "shadow"):
        c.pop(k, None)
    c.update(kind="text", size=size, wrap=wrap, span=1)
    alpha = typography_tile(root, c, 0, 4096, 4096).img[:, :, 3]
    ys, xs = np.nonzero(alpha > 8)
    return (int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1) if len(xs) else (0, 0)


def shrink(root, row, box, lines):
    """The largest size up to the designed one at which the words fit their box."""
    size, (w, h) = row.get("size", 80), box
    for _ in range(14):
        got = ink_size(root, row, size, w if lines > 1 else 1e6)
        if got[0] <= w + 1 and got[1] <= min(h, size * 1.3 * lines) + 1:
            return size, got
        size *= 0.92
    raise ValueError(f"'{row['text'][:40]}' is too long for its place. Use fewer words")


def build(p, root, name, given, brand, width, height, length):
    """The concrete scene for these values on this canvas."""
    doc = get(p, name)
    words = values(p, root, doc, given, brand)
    # Design pixels: the short side is always 1080, except on extreme strips.
    s = min(1080 / min(width, height), 8000 / max(width, height))
    W, H = width * s, height * s
    inset = max(MARGIN, (p.get("brief") or {}).get("safe_area", 0))
    names = dict(W=W, H=H, D=length, X=W * inset, Y=H * inset, tall=float(H > W * 1.2))
    for k, v in words.items():
        names["has_" + k] = float(bool(v))
        if isinstance(v, (int, float)):
            names[k] = v

    def wanted(rows):
        out = []
        for row in rows:
            if row.get("if") and not words[row["if"]]:
                continue
            row = dict(row)
            if "children" in row:
                row["children"] = wanted(row["children"])
            out.append(row)
        return out

    def flat(rows):
        for row in rows:
            yield row
            yield from flat(row.get("children", []))

    layers = wanted(doc["scene"]["layers"])
    # Words first: the boxes around them depend on how large they come out.
    present = {r.get("id") for r in flat(layers)}
    for row in flat(doc["scene"]["layers"]):
        if row.get("type") == "text":
            names[row["id"] + "_w"] = names[row["id"] + "_h"] = 0.0
    for row in flat(layers):
        if row.get("type") != "text" or row["id"] not in present:
            continue
        box, lines = resolve(row.pop("fit"), words, names), row.pop("lines", 1)
        for k in ("text", "font", "axes", "size", "leading", "tracking"):
            if k in row:
                row[k] = resolve(row[k], words, names)
        row["text"] = str(row["text"])
        if not row.get("font"):
            row.pop("font", None)
        fonts.settle(root, row, "axes" in row)
        row["size"], got = shrink(root, row, box, lines)
        row["size"] = round(row["size"], 2)
        if lines > 1:
            row["wrap"] = box[0]
        names[row["id"] + "_w"], names[row["id"] + "_h"] = map(float, got)
    # Words of the user must not be read as placeholders a second time.
    kept = {r["id"]: r.pop("text") for r in flat(layers) if r.get("type") == "text"}
    out = {k: v for k, v in doc["scene"].items() if k != "layers"}
    out = resolve(out, words, names)
    out["layers"] = resolve(layers, words, names)
    for row in flat(out["layers"]):
        if row.get("type") == "text":
            row["text"] = kept[row["id"]]
    out["size"] = [round(W), round(H)]
    out["duration"] = length
    scene.validate(out)
    return out


def check(p, root, name, doc):
    """Refuse a template that cannot be filled. Names the field or layer."""
    if not isinstance(doc, dict) or set(doc) - {"about", "fields", "duration", "scene"}:
        raise ValueError("A template has about, fields, duration and scene")
    fields, body = doc.get("fields"), doc.get("scene")
    if not isinstance(fields, dict) or not isinstance(body, dict):
        raise ValueError("A template needs fields and a scene")
    for k, f in fields.items():
        if not re.fullmatch(r"[a-z]\w+", k):
            raise ValueError(f"Field '{k}' needs a plain lower-case name of two letters or more")
        if not isinstance(f, dict) or f.get("type") not in KINDS:
            raise ValueError(f"Field '{k}' needs a type from {KINDS}")
        if set(f) - {"type", "default", "brand", "about"}:
            raise ValueError(f"Field '{k}' has type, default, brand and about only")
        if f.get("brand") and BRAND.get(f["brand"]) != f["type"]:
            raise ValueError(f"Field '{k}' cannot take '{f['brand']}' from a brand")

    def look(rows):
        for row in rows:
            if row.get("if") and row["if"] not in fields:
                raise ValueError(f"'if' names an unknown field '{row['if']}'")
            if row.get("type") == "text" and not {"id", "text", "fit"} <= set(row):
                raise ValueError("Text layers of a template need id, text and fit")
            look(row.get("children", []))

    look(body.get("layers", []))
    trial = {**p, "templates": {**p.get("templates", {}), name: doc}}
    for w, h in ((1920, 1080), (1080, 1920)):
        try:
            build(trial, root, name, {}, None, w, h, doc.get("duration", 4))
        except KeyError as exc:
            raise ValueError(f"Unknown name {exc} in the template") from None
    return doc


def sync(p, root):
    """Rebuild scenes whose canvas, length, brand or values changed. Returns clip IDs."""
    done = []
    for k, c in p["clips"].items():
        if "sequence" in c:
            inner = c["sequence"]
            if any("template" in x for x in inner["clips"].values()):
                for shared in ("brands", "templates"):
                    if shared in p:
                        inner[shared] = p[shared]
            done += [k] if sync(inner, root) else []
        t = c.get("template")
        if not t:
            continue
        length = round(c["span"], 6)
        state = [p["width"], p["height"], length, (p.get("brief") or {}).get("safe_area")]
        state += [t["values"], p.get("brands", {}).get(t.get("brand"))]
        state.append(get(p, t["name"]))
        seal = fonts.hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        if t.get("seal") == seal:
            continue
        # The scene belongs to this clip alone. Copies of a clip get their own.
        users = [x for x, v in p["clips"].items() if v.get("scene") == c.get("scene")]
        if not c.get("scene") or len(users) > 1:
            c["scene"] = k if k not in p.get("scenes", {}) else free(p, k)
            p.setdefault("filled", []).append(c["scene"])
        p.setdefault("scenes", {})[c["scene"]] = build(
            p, root, t["name"], t["values"], t.get("brand"), p["width"], p["height"], length
        )
        t["seal"] = seal
        done.append(k)
    if p.get("filled"):  # Scenes made here disappear with their last clip
        used = {c.get("scene") for c in p["clips"].values()}
        for name in set(p["filled"]) - used:
            p["scenes"].pop(name, None)
        p["filled"] = [name for name in p["filled"] if name in used]
    return done


def free(p, k):
    n = 2
    while f"{k}-{n}" in p["scenes"]:
        n += 1
    return f"{k}-{n}"


def listing(p):
    """Every template with its fields, for a person or an AI to choose from."""
    own = p.get("templates", {})
    return dict(
        templates=[
            dict(
                name=k,
                about=d.get("about", ""),
                source="project" if k in own else "built in",
                duration=d.get("duration", 4),
                fields=d["fields"],
            )
            for k, d in every(p).items()
        ],
        brands=p.get("brands", {}),
    )
