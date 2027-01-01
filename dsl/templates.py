"""TEMPLATE and BRAND commands."""

import json
from engine import template
from engine.model import safe
from .parser import options
from .schema import EditError, closest


def parsed(text, what):
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise EditError(f"{what} is not valid JSON: {exc}", "syntax") from None
    if not isinstance(data, dict):
        raise EditError(f"{what} is a JSON object", "syntax")
    return data


def define(p, root, name, doc):
    try:
        template.check(p, root, name, doc)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise EditError(
            f"Template '{name}' is malformed: {type(exc).__name__} {exc}",
            "invalid_template",
            "See docs/TEMPLATES.md",
        ) from None
    except ValueError as exc:
        raise EditError(
            f"Template '{name}': {exc}", "invalid_template", "See docs/TEMPLATES.md"
        ) from None
    p.setdefault("templates", {})[name] = doc


def template_command(p, a, root, add, editable):
    sub = a.pop(0).lower()
    if sub in ("define", "load"):
        if sub == "define":
            name, text = a
        else:
            file, tag, name = a
            if tag.lower() != "as":
                raise EditError("Use TEMPLATE load FILE AS NAME", "syntax")
            path = safe(root / "assets", file.removeprefix("assets/"))
            if path.stat().st_size > 5_000_000:
                raise EditError("Template file is larger than 5 MB", "too_large")
            text = path.read_text(encoding="utf-8-sig")
        define(p, root, name, parsed(text, "The template"))
        return [name]
    if sub == "drop":
        users = [
            k for k, c in p["clips"].items() if c.get("template", {}).get("name") == a[0]
        ]
        if a[0] not in p.get("templates", {}):
            raise EditError(f"This project has no template '{a[0]}'", "not_found")
        if users:
            raise EditError(f"Template is used by {', '.join(users)}", "in_use")
        del p["templates"][a[0]]
        return [a[0]]
    if sub == "add":
        name = a.pop(0)
        if name not in template.every(p):
            raise EditError(
                f"No template '{name}'",
                "not_found",
                "TEMPLATE list shows them all",
                closest(name, template.every(p)),
            )
        d = options(a)
        k = d.pop("as", name)
        row = dict(name=name, values=parsed(d.pop("with", "{}"), "WITH"))
        if "brand" in d:
            row["brand"] = d.pop("brand")
        d.setdefault("dur", str(template.get(p, name).get("duration", 4)))
        add(p, k, "scene", "", d)
        p["clips"][k]["template"] = row
        return [k]
    if sub == "fill":
        c = editable(p, a[0])
        if "template" not in c:
            raise EditError(f"'{a[0]}' was not made from a template", "invalid")
        row = dict(c["template"], values=dict(c["template"]["values"]))
        rest = a[1:]
        if rest and rest[0].lstrip().startswith("{"):
            for field, v in parsed(rest.pop(0), "Values").items():
                if v is None:
                    row["values"].pop(field, None)  # Back to the brand or the default
                else:
                    row["values"][field] = v
        if len(rest) == 2 and rest[0].lower() == "brand":
            row["brand"] = rest[1]
            if rest[1].lower() == "none":
                del row["brand"]
        elif rest:
            raise EditError("Use TEMPLATE fill ID 'JSON' [BRAND NAME|none]", "syntax")
        c["template"] = row
        return [a[0]]
    raise EditError(
        f"Unknown template action '{sub}'",
        "syntax",
        suggestions=closest(sub, "list add fill define load drop".split()),
    )


def brand_command(p, a, root):
    sub, name = a[0].lower(), a[1] if len(a) > 1 else None
    if sub == "set" and len(a) == 3:
        look = parsed(a[2], "The brand")
        for k, v in look.items():
            if k not in template.BRAND:
                raise EditError(
                    f"Unknown brand entry '{k}'",
                    "invalid_value",
                    "A brand has " + ", ".join(template.BRAND),
                    closest(k, template.BRAND),
                )
            try:
                template.right(template.BRAND[k], v, root, p)
            except ValueError as exc:
                raise EditError(f"Brand entry '{k}' {exc}", "invalid_value") from None
        p.setdefault("brands", {})[name] = look
        return [name]
    if sub == "drop" and len(a) == 2:
        users = [
            k for k, c in p["clips"].items() if c.get("template", {}).get("brand") == name
        ]
        if name not in p.get("brands", {}):
            raise EditError(f"No brand '{name}'", "not_found")
        if users:
            raise EditError(f"Brand is used by {', '.join(users)}", "in_use")
        del p["brands"][name]
        return [name]
    raise EditError("Use BRAND set NAME 'JSON', BRAND drop NAME or TEMPLATE list", "syntax")
