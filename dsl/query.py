"""Read-only questions about a project. Nothing here renders or writes."""

from engine.model import duration, ends, seconds
from .schema import EditError


def value(tokens, flag, default=None):
    if flag not in tokens:
        return default
    i = tokens.index(flag)
    if i + 1 >= len(tokens):
        raise EditError("Missing value for " + flag, "syntax")
    return tokens[i + 1]


def brief(c):
    row = dict(
        kind=c["kind"],
        track=c["track"],
        at=round(c["at"], 6),
        end=round(c["at"] + c["dur"], 6),
    )
    for k in ("asset", "text", "score", "scene", "link", "ref", "params", "template", "fx", "cutout", "by"):
        if k in c:
            row[k] = c[k][:80] if isinstance(c[k], str) else c[k]
    if c["keys"]:
        row["animated"] = sorted(c["keys"])
    if "steady" in c:
        row["steady"] = c["steady"]["mode"]
    if "sequence" in c:
        row["contains"] = list(c["sequence"]["clips"])
    return row


FLAGS = ("--compact", "--clips", "--track", "--kind", "--range", "--limit", "--offset")


def timeline(p, a):
    """Whole project by default. Selective when any filter flag is present."""
    if not any(f in a for f in FLAGS):
        return {**p, "clips": {k: written(p, c) for k, c in p["clips"].items()}}
    ids = value(a, "--clips")
    track, kind = value(a, "--track"), value(a, "--kind")
    limit, skip = int(value(a, "--limit", 200)), int(value(a, "--offset", 0))
    if limit < 1 or skip < 0:
        raise EditError("--limit must be positive and --offset nonnegative", "syntax")
    rows = p["clips"].items()
    if ids:
        ids = ids.split(",")
        missing = [k for k in ids if k not in p["clips"]]
        if missing:
            raise KeyError(missing[0])
        rows = [(k, p["clips"][k]) for k in ids]
    if track:
        if track not in p["tracks"]:
            raise KeyError(track)
        rows = [r for r in rows if r[1]["track"] == track]
    if kind:
        rows = [r for r in rows if r[1]["kind"] == kind]
    if "--range" in a:
        i = a.index("--range")
        if i + 2 >= len(a):
            raise EditError("Use --range START END", "syntax")
        s, e = seconds(a[i + 1], p), seconds(a[i + 2], p)
        rows = [r for r in rows if r[1]["at"] < e and r[1]["at"] + r[1]["dur"] > s]
    rows = sorted(rows, key=lambda r: (r[1]["at"], r[0]))
    page = rows[skip : skip + limit]
    compact = "--compact" in a
    return dict(
        name=p["name"],
        width=p["width"],
        height=p["height"],
        fps=p["fps"],
        duration=duration(p),
        tracks=p["tracks"],
        markers=p["markers"],
        assets={
            k: {f: v[f] for f in ("duration", "width", "height", "audio") if f in v}
            if compact
            else v
            for k, v in p["assets"].items()
        },
        beats=len(p["beats"]),
        **({} if compact else dict(beat_times=p["beats"])),
        **(dict(pulse={k: v for k, v in p["pulse"].items() if k in ("clip", "bpm", "beat", "steady")}) if p.get("pulse") else {}),
        **(dict(cuts={k: dict(what=a["what"], asset=a["asset"]) for k, a in p["cuts"].items()}) if p.get("cuts") else {}),
        clips={k: brief(c) if compact else written(p, c) for k, c in page},
        page=dict(
            total=len(rows),
            offset=skip,
            returned=len(page),
            next_offset=skip + limit if skip + limit < len(rows) else None,
        ),
    )


def written(p, c):
    """A clip with the text of its formula, so that it can be read and changed."""
    if "steady" in c:  # Hundreds of numbers that nobody has to read
        s = c["steady"]
        c = {**c, "steady": dict(mode=s["mode"], amount=s["amount"], crop=s["crop"], zoom=max(z for _, z in s["zooms"]), pictures=len(s["times"]))}
    if c["kind"] != "scene":
        return c
    rows = [r for r in p.get("scenes", {}).get(c.get("scene"), {}).get("layers", []) if r.get("type") == "formula"]
    return {**c, "formula": {f: rows[0][f] for f in ("tex", "size", "fill", "write") if f in rows[0]}} if len(rows) == 1 else c


def spans(p, media):
    """Occupied intervals per track of one family."""
    for track, tr in p["tracks"].items():
        sound = tr["type"] == "audio"
        if sound != (media == "audio"):
            continue
        rows = sorted(
            (c["at"], c["at"] + c["dur"], k)
            for k, c in p["clips"].items()
            if c["track"] == track
        )
        yield track, tr, rows


def gaps(p):
    """Empty picture intervals over the sequence, plus holes inside each track."""
    end, eps = duration(p), 0.5 / p["fps"]
    out = []
    covered = sorted(
        r[:2] for _, tr, rows in spans(p, "video") if not tr.get("hide") for r in rows
    )
    cursor = 0
    for a, b in [*covered, (end, end)]:
        if a - cursor > eps:
            out.append(dict(scope="picture", start=cursor, end=a))
        cursor = max(cursor, b)
    for family in ("video", "audio"):
        for track, _, rows in spans(p, family):
            cursor = None
            for a, b, _ in rows:
                if cursor is not None and a - cursor > eps:
                    out.append(dict(scope="track", track=track, start=cursor, end=a))
                cursor = max(cursor or 0, b)
    return out


def overlaps(p):
    """Clips on one track that share time. Later clips paint above earlier ones."""
    eps, out = 0.5 / p["fps"], []
    for family in ("video", "audio"):
        for track, _, rows in spans(p, family):
            open_rows = []
            for a, b, k in rows:
                open_rows = [r for r in open_rows if r[1] - a > eps]
                out += [
                    dict(track=track, clips=[r[2], k], start=a, end=min(b, r[1]))
                    for r in open_rows
                ]
                open_rows.append((a, b, k))
    return out


def conflicts(p):
    """Structural states that rarely express intent."""
    out = []
    for k, c in p["clips"].items():
        tr = p["tracks"][c["track"]]
        picture = c["kind"] != "clip" or p["assets"][c["asset"]]["width"]
        if tr["type"] == "audio" and c["kind"] != "clip":
            out.append(dict(code="picture_on_audio_track", clip=k, track=c["track"]))
        if tr["type"] == "audio" and picture and c["kind"] == "clip":
            if not p["assets"][c["asset"]]["audio"]:
                out.append(dict(code="silent_asset_on_audio_track", clip=k))
        if c.get("duck") and c["duck"][0] not in p["clips"]:
            out.append(dict(code="missing_sidechain", clip=k, target=c["duck"][0]))
        frames = c["dur"] * p["fps"]
        if frames < 1 - 1e-6:
            out.append(dict(code="shorter_than_a_frame", clip=k, frames=frames))
        edge, (first, last) = sum(c[e][1] for e in ("intro", "outro") if e in c), ends(c)
        if edge > last - first + 1e-6:
            out.append(dict(code="edges_longer_than_clip", clip=k, seconds=edge))
        if c.get("link") and not any(
            j != k and v.get("link") == c["link"] for j, v in p["clips"].items()
        ):
            out.append(dict(code="link_without_partner", clip=k))
    return out


def spoken(a):
    """One command as a person would type it."""
    text = " ".join(f'"{x}"' if not x or " " in x else x for x in (str(x).replace("\n", " ") for x in a))
    return text if len(text) <= 160 else text[:157] + "..."


def first(step):
    """The command that names an undo step. Steps from before 0.5 have none."""
    return (step.get("commands") or ["An edit from an earlier version"])[0]


def history(db, limit=20):
    """What UNDO and REDO would do, the next step first."""

    def rows(steps):
        return [
            dict(commands=s.get("commands") or [first(s)], count=s.get("count", 1), at=s.get("at"), **{k: s[k] for k in ("by", "session") if k in s})
            for s in steps[::-1][:limit]
        ]

    return dict(undo=rows(db["undo"]), redo=rows(db["redo"]), undo_steps=len(db["undo"]), redo_steps=len(db["redo"]))


def versions(db):
    """Saved versions, the oldest first."""
    when = db.get("snapshot_times", {})
    return [
        dict(name=k, saved=when.get(k), duration=round(duration(v), 3), clips=len(v["clips"]), size=f"{v['width']}x{v['height']}", project=v["name"])
        for k, v in db["snapshots"].items()
    ]


def diff(old, new, limit=200):
    """Field-level changes between two projects."""
    out = dict(added=[], removed=[], changed={}, project={})
    a, b = old["clips"], new["clips"]
    out["added"] = [k for k in b if k not in a]
    out["removed"] = [k for k in a if k not in b]
    for k in b:
        if k in a and a[k] != b[k]:
            fields = {
                f: [short(a[k].get(f)), short(b[k].get(f))]
                for f in sorted({*a[k], *b[k]} - {"by"})
                if a[k].get(f) != b[k].get(f)
            }
            if fields:
                out["changed"][k] = fields
    for f in sorted({*old, *new} - {"clips"}):
        if old.get(f) != new.get(f):
            out["project"][f] = [short(old.get(f)), short(new.get(f))]
    if len(out["changed"]) > limit:
        out["truncated"] = len(out["changed"]) - limit
        out["changed"] = dict(list(out["changed"].items())[:limit])
    return out


def short(v):
    if isinstance(v, (dict, list)) and len(str(v)) > 160:
        return f"<{type(v).__name__} of {len(v)}>"
    return v
