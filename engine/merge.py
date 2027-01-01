"""Who changed what, so that several editors can work on one project at the same time.

Every saved step leaves a line in the log of the project: who made it, which clips it touched
with their place before and after, and what else it changed. That answers two questions.

Can a batch that was planned a moment ago still be applied, although others have saved
something since? It can when nobody touched what it changes, names or lies next to.

What is left when the work of one editor is taken back? Everything that others made or
changed later stays."""

from copy import deepcopy

from . import timeplay
from .revisions import restore

LOG = 400  # Steps that a late batch can look back on
CANVAS = {"width", "height", "fps"}  # Everything on the picture depends on these
TABLES = {"assets", "tracks", "markers", "scenes", "templates", "brands", "cuts"}
GONE = object()


def plain(c):
    """A clip without the note about who made it."""
    return {k: v for k, v in c.items() if k != "by"} if c and "by" in c else c


def own(c):
    """What somebody decided about a clip: without who made it, and without the hits that follow the beat by themselves."""
    c = plain(c)
    if not c or not any("on" in r for f in ("fx", "plays") for r in c.get(f, ())):
        return c
    c = {**c, **{f: [{k: v for k, v in r.items() if k != "hits" or "on" not in r} for r in c[f]] for f in ("fx", "plays") if f in c}}
    if any("on" in r for r in c.get("plays", ())):
        c.pop("remap", None)  # The curve is made from the hits
    return c


def place(c):
    return [c["track"], round(c["at"], 6), round(c["at"] + c["dur"], 6)] if c else None


def touched(old, new):
    """{clips: {ID: [place before, place after]}, other: [names of everything else]}"""
    a, b, clips, other = old["clips"], new["clips"], {}, []
    for k in {**a, **b}:
        u, v = a.get(k), b.get(k)
        if u is not v and own(u) != own(v):
            clips[k] = [place(u), place(v)]
    for k in {**old, **new}:
        x, y = old.get(k), new.get(k)
        if k == "clips" or x == y:
            continue
        if k in TABLES:
            x, y = x or {}, y or {}
            other += [f"{k}.{n}" for n in {**x, **y} if x.get(n) != y.get(n)]
        else:
            other.append(k)
    return dict(clips=clips, other=other)


def entry(revision, by, session, seen, command, at):
    row = dict(r=revision, by=by, session=session, what=command, at=at, **seen)
    return {k: v for k, v in row.items() if v not in (None, [], {})}


def covers(a, b, slack=0.0):
    """Two places share time. slack counts places that only touch as well."""
    return a and b and a[1] < b[2] + slack and b[1] < a[2] + slack


def words(rows):
    """Every name that a script mentions. title.scale means title."""
    out = set()
    for _, a in rows:
        for x in a[1:]:
            x = str(x)
            out |= {x, x.split(".")[0]} if len(x) < 80 else set()
    return out


def clashes(p, log, since, now, mine, by=None, session=None, named=(), uses=None):
    """Why a batch that was planned at revision since cannot simply be applied now.

    p is the project with the batch applied, and mine what the batch touched. Without uses, a
    change of the pictures under a title counts as well, because the title was chosen for them."""
    rows = [e for e in log if e["r"] > since]
    if len(rows) != now - since:
        return [dict(what="the project", by=None, revision=now, command="", why="Too much has changed since then")]
    eps, sound = 0.5 / p["fps"], {k for k, t in p["tracks"].items() if t["type"] == "audio"}
    wanted, out = set(uses or ()), []

    def clash(e, what, why):
        if len(out) < 6 and not any(x["what"] == what for x in out):
            out.append(dict(what=what, by=e.get("by"), revision=e["r"], command=e.get("what", ""), why=why))

    for e in rows:
        if session and e.get("session") == session and e.get("by") == by:
            continue
        other, theirs = set(e.get("other", ())), e.get("clips", {})
        if other & CANVAS and mine["clips"]:
            clash(e, "the picture format", "It decides where everything lies")
        for name in sorted(other):
            table, _, short = name.partition(".")
            if name in mine["other"] or (short and table != "tracks" and short in named) or {name, short} & wanted:
                clash(e, name.replace(".", " ", 1), "Both changed it" if name in mine["other"] else "Your edit uses it")
        if "film" in wanted and theirs:
            clash(e, "the film", "Your edit was planned for the whole film")
        for k, (before, after) in theirs.items():
            if k in mine["clips"] or k in named or k in wanted:
                clash(e, k, "Both changed it" if k in mine["clips"] else "Your edit uses it")
            if any(x and x[0] in wanted for x in (before, after)):
                clash(e, k, f"Your edit depends on row {(after or before)[0]}")
            for j, (_, here) in mine["clips"].items():
                if not here or before == after:
                    continue
                if after and after[0] == here[0] and covers(here, after, -2 * eps) and k in p["clips"]:
                    clash(e, k, f"It now lies where '{j}' should go")
                elif before and before[0] == here[0] and here[0] not in sound and (abs(before[2] - here[1]) < eps or abs(before[1] - here[2]) < eps):
                    clash(e, k, f"'{j}' was placed next to it, and it has moved")
                elif uses is None and here[0] not in sound and any(x and x[0] not in sound and covers(here, x, -2 * eps) for x in (before, after)):
                    clash(e, k, f"The picture under '{j}' has changed")
    return out


def blame(log, since, named, by=None, session=None):
    """Who changed or removed something that a batch names. For a batch that failed."""
    out = []
    for e in log:
        if e["r"] <= since or (session and e.get("session") == session and e.get("by") == by):
            continue
        for k in [*e.get("clips", {}), *(x.partition(".")[2] for x in e.get("other", ()))]:
            if k in named and len(out) < 6:
                out.append(dict(what=k, by=e.get("by"), revision=e["r"], command=e.get("what", ""), why="Your edit uses it"))
    return out


# ---------------------------------------------------------------- taking back the work of one editor


def rows_back(now, after, before):
    """The same for a list of effects. They are told apart by name, because their times change with every trim."""

    def named(rows):
        out = {}
        for r in rows:
            out[r["name"], sum(k[0] == r["name"] for k in out)] = r
        return out

    same = lambda r, s: {**r, "hits": 0} == {**s, "hits": 0}  # noqa: E731
    now, after, before = named(now), named(after), named(before)
    out = [before[k] if k in after and same(r, after[k]) else r for k, r in now.items() if k in before or k not in after]
    out += [r for k, r in before.items() if k not in after and k not in now]
    return sorted(out, key=lambda r: r["at"]) if all("at" in r for r in out) else out


def back(now, after, before):
    """now without the step that led from before to after. What was changed later stays."""
    if now == after:
        return before
    if not all(isinstance(x, dict) for x in (now, after, before)):
        return now
    out = {}
    for k, u in now.items():
        v, w = after.get(k, GONE), before.get(k, GONE)
        if k in ("fx", "plays") and isinstance(u, list) and v != w:
            rows = rows_back(u, [] if v is GONE else v, [] if w is GONE else w)
            if rows or w is not GONE:
                out[k] = rows
            continue
        if v is GONE or (w is GONE and u != v):
            out[k] = u
        elif w is not GONE:
            out[k] = back(u, v, w)
    return restored(out, now, after, before)


def restored(out, now, after, before):
    """Put back what the step had removed, where it was."""
    order = list(out)
    for i, k in enumerate(before):
        if k in after or k in now:
            continue
        ahead = [x for x in list(before)[:i] if x in order]
        order.insert(order.index(ahead[-1]) + 1 if ahead else 0, k)
        out[k] = before[k]
    return {k: out[k] for k in order}


def without(p, undo, by, session):
    """(project, clips that stay because a person changed them, number of steps taken back)"""
    out, state, kept, count = p, p, [], 0
    for item in reversed(undo):
        before = restore(state, item)
        if item.get("by") == by and item.get("session") == session:
            clips, was, old = out["clips"], state["clips"], before["clips"]
            for k in [k for k in was if k not in old and k in clips and own(clips[k]) != own(was[k])]:
                if clips[k].get("by"):  # Changed since, but only by other helpers
                    clips = {j: c for j, c in clips.items() if j != k}
                elif k not in kept:
                    kept.append(k)
            out = back({**out, "clips": clips}, state, before)
            for k, c in out["clips"].items():
                if k in clips and c.get("plays") != clips[k].get("plays"):
                    timeplay.settle(c)
            count += 1
        state = before
    out = deepcopy(out)
    for table, field in (("tracks", "track"), ("assets", "asset"), ("scenes", "scene")):
        for c in out["clips"].values():  # Others may still need what this editor had added
            k = c.get(field)
            if k and k not in out.get(table, {}) and k in p.get(table, {}):
                out.setdefault(table, {})[k] = deepcopy(p[table][k])
    for c in out["clips"].values():
        if c.get("duck") and c["duck"][0] not in out["clips"]:
            del c["duck"]
    return out, kept, count


def latest(undo, by):
    """(name, session) of the last stretch of work by an editor, by its seat or by its full name.

    Whoever never took a seat has no session, and then all steps under that name belong together."""
    want = by.lower()
    for item in reversed(undo):
        name = item.get("by")
        if name and (name.lower() == want or name.lower().endswith(f"({want})")):
            return name, item.get("session")
    return None, None


def stretch(undo):
    """How many of the last steps one team of helpers made in one go. A person undoes them at once."""
    name, n = undo[-1].get("session") if undo else None, 0
    if not str(name).startswith("team-"):
        return min(1, len(undo))
    while n < len(undo) and undo[-1 - n].get("session") == name:
        n += 1
    return n
