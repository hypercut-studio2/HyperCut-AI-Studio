"""MEMORY: what one project should remember about taste, people and decisions.

It is stored inside the project, so undo, snapshots and copies treat it like every other
edit. PROJECT new starts without it. Nothing comes from another project unless somebody
exports a file there and loads it here on purpose.
"""

import hashlib, json, re
from PIL import ImageColor
from engine import fonts, fx
from engine.model import safe
from .schema import EditError, closest

LISTS = dict(
    fonts="Preferred fonts, the most important first",
    transitions="Preferred transitions",
    effects="Preferred effects",
    restrictions="What must not happen, in plain words",
    notes="Anything else worth knowing",
)
TABLES = dict(
    colors="Colours by name, such as accent, paper and text",
    captions="Properties for titles and captions, as in SET",
    characters="Recurring people or things and how to recognise them",
    graphics="Reusable graphics by name: an asset, scene or template",
)
WORDS = dict(workflow="guided or fast", style="The editing style in plain words", language="Language of titles, such as en or hi")
KINDS = "font transition effect template color asset note".split()  # What can be rejected
OTHER = ("approved", "rejected", "choices")  # Written by APPROVE, REJECT and AB choose
MOST = 200


def syntax():
    return EditError(
        "Use MEMORY show, set KEY VALUE, add KEY VALUE, remove KEY [VALUE], approve CLIP... AS NAME, "
        "reject KIND VALUE [WHY TEXT], check, export FILE.json, load FILE.json or clear",
        "syntax",
        "Keys: " + ", ".join([*LISTS, *TABLES, *WORDS]),
    )


def key_of(name):
    name = name.lower()
    if name not in {**LISTS, **TABLES, **WORDS}:
        raise EditError(f"Memory has no '{name}'", "not_found", "Keys: " + ", ".join([*LISTS, *TABLES, *WORDS]), closest(name, [*LISTS, *TABLES, *WORDS]))
    return name


def right(root, key, name, v):
    """Check one entry, so that a wrong name is found now and not in the middle of an edit."""
    from engine.nodes import JOINS
    from engine.render import ANIMS
    from .parser import style

    if key == "workflow" and v not in ("guided", "fast"):
        raise ValueError("Choose guided or fast")
    if key == "captions":
        if isinstance(v, bool):
            v = "on" if v else "off"
        text = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
        trial = {"keys": {}}
        style(trial, {name.lower(): text, **({"width": "2"} if name.lower() == "stroke" else {})}, dict(fps=30, beats=[], markers={}))
        if name.lower() == "font":
            fonts.settle(root, trial)
        return v
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{key} holds words, not {type(v).__name__}")
    if len(v) > 2000:
        raise ValueError(f"An entry of {key} can have 2000 characters")
    if key == "fonts":
        fonts.settle(root, {"font": v})
    if key == "colors":
        ImageColor.getcolor(v, "RGBA")
    if key == "transitions" and v not in (*ANIMS, *JOINS):
        raise ValueError(f"No transition is called '{v}'. HELP enums lists them")
    if key == "effects" and v not in fx.ALL:
        raise ValueError(f"No effect is called '{v}'. FX list shows them all")
    return v


def store(p, root, key, value):
    m = p.setdefault("memory", {})
    try:
        if key in LISTS:
            rows = value if isinstance(value, list) else [value]
            if len(rows) > MOST:
                raise ValueError(f"{key} can hold {MOST} entries")
            m[key] = list(dict.fromkeys(right(root, key, None, v) for v in rows))
        elif key in TABLES:
            if not isinstance(value, dict):
                raise ValueError(f"{key} is an object of names and values")
            m[key] = {str(k): right(root, key, str(k), v) for k, v in value.items()}
        else:
            m[key] = right(root, key, None, value)
    except (ValueError, KeyError, TypeError) as exc:
        raise EditError(str(exc) or f"Check the value of {key}", "invalid_value") from None


def read(text):
    """JSON when it looks like JSON, plain words otherwise."""
    if text[:1] in "[{\"" and text[:1]:
        try:
            return json.loads(text)
        except ValueError as exc:
            raise EditError(f"The value is not valid JSON: {exc}", "syntax") from None
    return text


def digest(p, k):
    """Identity of a clip's content. Where it lies in time does not count."""
    c = {f: v for f, v in p["clips"][k].items() if f not in ("at", "track", "link", "by")}
    from engine.scene import inside

    scene = [p["scenes"][k] for k in inside(p, c["scene"])] if c.get("scene") else None
    return hashlib.sha256(json.dumps([c, scene], sort_keys=True, default=str).encode()).hexdigest()[:16]


def used(p):
    """Names in use as {(kind, name in lower case): [clips]}."""
    out = {}

    def add(kind, name, k):
        if name:
            rows = out.setdefault((kind, str(name).lower()), [])
            if k not in rows:
                rows.append(k)

    def walk(clips, outer=None):
        for k, c in clips.items():
            k = outer or k
            for side in ("intro", "outro"):
                add("transition", (c.get(side) or [None])[0], k)
            if "join" in c:
                add("transition", c["join"][2], k)
            for row in c.get("fx", []):
                add("effect", row["name"], k)
            add("template", c.get("template", {}).get("name"), k)
            add("asset", c.get("asset") or c.get("ref"), k)
            add("font", c.get("font"), k)
            for f in ("color", "box", "gradient", "highlight", "glowcolor", "inner"):
                if isinstance(c.get(f), str):
                    add("color", c[f][:7], k)
            if "sequence" in c:
                walk(c["sequence"]["clips"], k)

    walk(p["clips"])
    return out


def problems(p):
    """What contradicts the memory: changed approvals and rejected things in use."""
    m, out, now = p.get("memory") or {}, [], used(p)
    for name, row in m.get("approved", {}).items():
        for k, old in row["clips"].items():
            if k not in p["clips"]:
                out.append(dict(kind="approved", clip=k, message=f"'{name}' was approved, but its clip {k} is gone"))
            elif digest(p, k) != old:
                out.append(dict(kind="approved", clip=k, message=f"'{name}' was approved, but its clip {k} has changed since"))
    for row in m.get("rejected", []):
        if row["kind"] == "note":
            continue
        for (kind, name), clips in now.items():
            want = row["value"].lower()
            same = name == want or (kind == "font" and re.sub(r"[^a-z0-9]", "", want) in re.sub(r"[^a-z0-9]", "", name))
            if kind == row["kind"] and same:
                why = f" ({row['why']})" if row.get("why") else ""
                out.append(dict(kind="rejected", clip=clips[0], message=f"The {kind} '{row['value']}' was rejected{why}, but is used by {', '.join(clips[:5])}"))
    return out


def command(p, a, root, tmp, files, dry=False):
    """Run one MEMORY command. Returns what it has to say."""
    sub, a = (a[0].lower(), a[1:]) if a else ("show", [])
    m = p.get("memory") or {}
    if sub == "show" and len(a) < 2:
        if not a:
            return dict(memory=m, keys={**LISTS, **TABLES, **WORDS}, scope="This project only", **({"choices": "What the person chose between two versions, the newest last. AB rest uses it"} if m.get("choices") else {}))
        name = a[0].lower()
        return {name: m.get(name if name in OTHER else key_of(name))}
    if sub == "set" and len(a) == 2:
        store(p, root, key_of(a[0]), read(a[1]))
        return {a[0].lower(): p["memory"][a[0].lower()]}
    if sub == "add" and len(a) in (2, 3):
        key = key_of(a[0])
        if key in LISTS and len(a) == 2:
            store(p, root, key, [*m.get(key, []), a[1]])
        elif key in TABLES and len(a) == 3:
            store(p, root, key, {**m.get(key, {}), a[1]: read(a[2])})
        elif key in TABLES:
            raise EditError(f"Use MEMORY add {key} NAME VALUE", "syntax")
        else:
            store(p, root, key, a[1])
        return {key: p["memory"][key]}
    if sub == "remove" and len(a) in (1, 2):
        name = a[0].lower()
        key = name if name in OTHER else key_of(name)
        if key not in m:
            raise EditError(f"Memory holds nothing under '{key}'", "not_found")
        if len(a) == 1:
            del m[key]
        elif isinstance(m[key], dict):
            if a[1] not in m[key]:
                raise EditError(f"'{a[1]}' is not under {key}", "not_found", suggestions=closest(a[1], m[key]))
            del m[key][a[1]]
        elif isinstance(m[key], list):
            left = [v for v in m[key] if (v.get("value", v.get("name")) if isinstance(v, dict) else v) != a[1]]
            if len(left) == len(m[key]):
                raise EditError(f"'{a[1]}' is not under {key}", "not_found")
            m[key] = left
        else:
            raise EditError(f"Use MEMORY remove {key}", "syntax")
        return {key: m.get(key)}
    if sub == "approve" and a:
        words = [x.lower() for x in a]
        name = a[words.index("as") + 1] if "as" in words[:-1] else a[0]
        clips = a[: words.index("as")] if "as" in words else a
        p.setdefault("memory", {}).setdefault("approved", {})[name] = dict(clips={k: digest(p, k) for k in clips})
        return dict(approved=name, clips=clips)
    if sub == "reject" and len(a) in (2, 4) and a[0].lower() in KINDS:
        if len(a) == 4 and a[2].lower() != "why":
            raise syntax()
        rows = p.setdefault("memory", {}).setdefault("rejected", [])
        rows[:] = [r for r in rows if (r["kind"], r["value"]) != (a[0].lower(), a[1])]
        rows.append(dict(kind=a[0].lower(), value=a[1], **({"why": a[3]} if len(a) == 4 else {})))
        return dict(rejected=rows[-1])
    if sub == "check" and not a:
        found = problems(p)
        return dict(verdict="FAIL" if any(r["kind"] == "approved" for r in found) else "WARNING" if found else "PASS", problems=found, restrictions=m.get("restrictions", []), note="Restrictions are plain words. Read them, because no program can check them")
    if sub == "export" and len(a) == 1:
        name = a[0].removeprefix("out/")
        if not re.fullmatch(r"[\w .-]+\.json", name):
            raise EditError("Use a simple name that ends in .json", "syntax")
        if not dry:
            path = tmp / name
            path.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
            files[safe(root / "out", name)] = path
        return dict(url="/out/" + name, keys=sorted(m))
    if sub == "load" and len(a) == 1:
        path = safe(root / "assets", a[0].removeprefix("assets/"))
        if path.stat().st_size > 1_000_000:
            raise EditError("A memory file has at most 1 MB", "too_large")
        data = read(path.read_text(encoding="utf-8-sig").strip() or "{}")
        if not isinstance(data, dict):
            raise EditError("A memory file holds one JSON object", "syntax")
        extra = {k: data.pop(k) for k in OTHER if k in data}
        p["memory"] = {}
        for k, v in data.items():
            store(p, root, key_of(k), v)
        for row in extra.get("rejected", []):  # Approvals belong to clips of the other project
            if isinstance(row, dict) and row.get("kind") in KINDS and isinstance(row.get("value"), str):
                p["memory"].setdefault("rejected", []).append({k: str(row[k]) for k in ("kind", "value", "why") if k in row})
        return dict(loaded=sorted(p["memory"]), left_out=[k for k in ("approved", "choices") if extra.get(k)])
    if sub == "clear" and not a:
        p.pop("memory", None)
        return dict(memory={})
    raise syntax()
