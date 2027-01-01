"""SCENE commands. Scenes live in the project, so undo and snapshots cover them."""

import json
from copy import deepcopy
from engine import formula
from engine.model import safe, seconds
from engine.scene import events, inside, nested, shown_at, validate
from .parser import number, options
from .schema import EditError, closest


def store(p, name, doc, root=None):
    try:
        if root is not None:
            formula.settle(root, doc)
        validate(doc)
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError) as exc:
        raise EditError(
            f"Scene '{name}' is malformed: {type(exc).__name__} {exc}",
            "invalid_scene",
            "See docs/SCENES.md",
        ) from None
    except ValueError as exc:
        raise EditError(
            f"Scene '{name}': {exc}", "invalid_scene", "See docs/SCENES.md"
        ) from None
    trial = {**p, "scenes": {**p.get("scenes", {}), name: doc}}
    try:
        nested(trial, name)
    except ValueError as exc:
        raise EditError(f"Scene '{name}': {exc}", "invalid_scene", "Define the inner scene first") from None
    p.setdefault("scenes", {})[name] = doc


def find(p, name):
    scenes = p.get("scenes", {})
    if name not in scenes:
        raise EditError(
            f"Unknown scene '{name}'", "not_found", suggestions=closest(name, scenes)
        )
    return scenes[name]


def locate(node, path):
    """Walk to the parent of a path. Lists accept an index or a layer id."""
    parts = path.split(".")
    for part in parts[:-1]:
        node = node[index(node, part)]
    return node, parts[-1]


def index(node, part):
    if isinstance(node, dict):
        if part not in node:
            raise EditError(
                f"No field '{part}' in the scene",
                "not_found",
                suggestions=closest(part, node),
            )
        return part
    if part.lstrip("-").isdigit():
        return int(part)
    for i, row in enumerate(node):
        if isinstance(row, dict) and row.get("id") == part:
            return i
    names = [r["id"] for r in node if isinstance(r, dict) and "id" in r]
    raise EditError(f"No layer '{part}'", "not_found", suggestions=closest(part, names))


def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        return text  # A bare word is a string value


def formula_command(p, a, root, add, editable, notes):
    """FORMULA add "TEX" ... and FORMULA set ID ["TEX"] ...: one formula as a clip of its own."""
    form = 'Use FORMULA add "e^{i\\pi} + 1 = 0" ON T1 AT 0 DUR 3 AS f1 [SIZE 90] [COLOR C] [FONT NAME] [WRITE T] [BACK T] [GLOW C], or FORMULA set ID ["TEX"] [SIZE ...]'
    sub = a.pop(0).lower() if a else ""
    if sub not in ("add", "set") or not a:
        raise EditError("FORMULA has no such form", "syntax", form)
    w, h = p["width"], p["height"]
    if sub == "add":
        tex, d = a.pop(0), options(a)
        k = d.pop("as", "formula" + str(len(p["clips"]) + 1))
        d.setdefault("on", next((t for t, r in p["tracks"].items() if r["type"] == "text"), "T1"))
        size, old, layer = number(d.pop("size", str(round(h * 0.1)))), None, dict(id="formula", type="formula", x=w / 2, y=h / 2, fill="#ffffff")
    else:
        k = a.pop(0)
        c = editable(p, k)
        old = deepcopy(p.get("scenes", {}).get(c.get("scene"), {}))
        layer = next((r for r in old.get("layers", []) if r.get("type") == "formula"), None)
        if not layer:
            raise EditError(f"'{k}' is no formula", "invalid", form)
        tex = a.pop(0) if len(a) % 2 else layer["tex"]
        d = options(a)
        size = number(d.pop("size", str(layer["size"])))
    font, color, glow = d.pop("font", layer.get("font")), d.pop("color", None), d.pop("glow", None)
    write, back, align = d.pop("write", None), d.pop("back", None), d.pop("align", layer.get("align", "center"))
    if align not in ("left", "center", "right"):
        raise EditError("ALIGN is left, center or right", "syntax", form)
    try:
        box = formula.outlines(root, tex, size, font, align)[1]
    except ValueError as exc:
        raise EditError(str(exc), "invalid", 'Example: FORMULA add "\\frac{a}{b} = \\sqrt{x^2}". docs/SCENES.md lists the signs') from None
    most = 0.9 * w / max(1.0, box[2] - box[0])
    if most < 1:
        size = int(size * most)
        notes.append(dict(code="fitted", clip=k, message=f"The formula is wide, so its SIZE is {size}"))
    layer.update(tex=tex, size=size, align=align, **({"font": font} if font else {}), **({"fill": color} if color else {}))
    long = seconds(d["dur"], p) if "dur" in d else p["clips"][k]["dur"] if sub == "set" else 3.0
    if write is not None or back is not None:
        spec = dict(layer.get("write") or {})
        if write is not None:
            spec.update(at=0, time=seconds(write, p))
        if back is not None:
            spec.setdefault("time", 0.001)
            spec["over"] = seconds(back, p)
            spec["back"] = round(max(0.001, long - spec["over"]), 4)
        layer["write"] = spec
        if write is not None and spec["time"] <= 0:
            del layer["write"]
    if glow:
        if glow.lower() == "off":
            layer.pop("glow", None)
        else:
            layer["glow"] = dict(color=glow, radius=round(size * 0.22, 1), strength=0.8)
    if sub == "set":
        store(p, p["clips"][k]["scene"], old, root)
        if d:
            from .parser import style

            style(editable(p, k), d, p)
        return [k]
    name, n = k, 2
    while name in p.get("scenes", {}):
        name, n = f"{k}-{n}", n + 1
    store(p, name, dict(size=[w, h], duration=long, layers=[layer]), root)
    d.setdefault("dur", str(long))
    add(p, k, "scene", "", d)
    p["clips"][k]["scene"] = name
    return [k]


def scene_command(p, a, root, add, editable):
    sub = a.pop(0).lower()
    if sub == "define":
        name, text = a
        try:
            doc = json.loads(text)
        except ValueError as exc:
            raise EditError(f"Scene JSON: {exc}", "syntax") from None
        store(p, name, doc, root)
        return [name]
    if sub == "load":
        file, tag, name = a
        if tag.lower() != "as":
            raise EditError("Use SCENE load FILE AS NAME", "syntax")
        path = safe(root / "assets", file.removeprefix("assets/"))
        if path.stat().st_size > 5_000_000:
            raise EditError("Scene file is larger than 5 MB", "too_large")
        store(p, name, json.loads(path.read_text(encoding="utf-8-sig")), root)
        return [name]
    if sub == "drop":
        find(p, a[0])
        users = [k for k, c in p["clips"].items() if c.get("scene") == a[0]]
        users += [f"scene {k}" for k in p["scenes"] if k != a[0] and a[0] in inside(p, k)]
        if users:
            raise EditError(f"Scene is used by {', '.join(users)}", "in_use")
        del p["scenes"][a[0]]
        return [a[0]]
    if sub in ("set", "remove"):
        name, path = a[:2]
        doc = deepcopy(find(p, name))
        node, last = locate(doc, path)
        if sub == "remove":
            del node[index(node, last)]
        elif isinstance(node, list) and last == "+":
            node.append(parse(a[2]))
        else:
            node[last if isinstance(node, dict) else index(node, last)] = parse(a[2])
        store(p, name, doc, root)
        return [name]
    if sub == "add":
        name = a.pop(0)
        doc = find(p, name)
        d = options(a)
        k = d.pop("as", name)
        d.setdefault("dur", str(doc.get("duration", 3)))
        add(p, k, "scene", "", d)
        p["clips"][k]["scene"] = name
        return [k]
    if sub == "align":
        from engine.action import align

        name = a[0]
        near = seconds(a[2], p) if len(a) == 3 and a[1].lower() == "within" else 0.2
        doc = deepcopy(find(p, name))
        if not align(doc, near):
            raise EditError(f"Nothing in '{name}' lies near a contact, or everything is exact already", "invalid", "INSPECT scene lists the contacts and cues")
        store(p, name, doc)
        return [name]
    if sub == "markers":
        c = editable(p, a[0])
        if c["kind"] != "scene":
            raise EditError("Choose a scene clip", "syntax")
        prefix = a[2] if len(a) > 2 else a[0]
        doc = find(p, c["scene"])
        rows = [dict(e, t=shown_at(doc, e["t"])) for e in events(doc)]
        rows = [e for e in rows if c["offset"] <= e["t"] < c["offset"] + c["dur"]]
        for i, e in enumerate(rows, 1):
            p["markers"][f"{prefix}{i}"] = c["at"] + e["t"] - c["offset"]
        return [a[0], *(f"{prefix}{i}" for i in range(1, len(rows) + 1))]
    raise EditError(
        f"Unknown scene action '{sub}'",
        "syntax",
        suggestions=closest(sub, "define load drop set remove add align markers".split()),
    )
