"""AB: two versions of the strongest moment, one after the other, and what the person chose.

A and B are the same two or three seconds and differ in one clear choice. A version is made of parts (time, cuts, camera,
shake, colour, words, sound), each a few ordinary commands, so the person can also mix: the sound of A with the camera of
B. The project does not change until somebody chooses. The choice goes into the memory of the project, and the same
commands can then be used on the rest of the film."""

import json, math, os, re, uuid
from copy import deepcopy

import numpy as np

from engine.model import duration, project, safe, seconds
from engine.store import replace
from . import pictures
from .parser import tokens
from .schema import EditError, closest

PARTS = "time cuts camera shake colour words sound".split()
ALIAS = dict(zoom="camera", zooms="camera", color="colour", colours="colour", colors="colour", grade="colour", music="sound", audio="sound", volume="sound", speed="time", slow="time", text="words", title="words", titles="words", cut="cuts")
SHORT, LONG, USUAL = 1.0, 6.0, 2.5  # Seconds of one version
GAP = 0.5  # Seconds of black between the two
FORM = "Use AB find [SECONDS], AB make [START END] [ABOUT feel|camera|colour] or AB make [START END] JSON, AB show, AB choose A|B [PART=A|B ...], AB rest [CLIP...]"
LOUD = 0.45

QUIET = "KEYFRAME replace {sound}.volume AT {quiet} VALUE {volume} -> AT {hush} VALUE {low} -> AT {still} VALUE {low} -> AT {back} VALUE {volume}"
READY = dict(
    feel=dict(
        about="What comes before the hit: a held breath, or hard rhythm",
        A=dict(name="Quiet and slow before the hit", does=dict(time=["TIME add {clip} ramp-down AT 0 FOR {until} AMOUNT 0.8"], sound=[QUIET])),
        B=dict(name="Fast jumps and shake on the beat", does=dict(cuts=["FX add {clip} zoom-steps HITS {hits} AMOUNT 0.6"], shake=["FX add {clip} shake-hit HITS {hits} AMOUNT 0.6"])),
    ),
    camera=dict(
        about="How the camera gets close",
        A=dict(name="One slow push in", does=dict(camera=["KEYFRAME replace {clip}.scale AT 0 VALUE {scale} -> AT {length} VALUE {closer} EASE ease-in-out"])),
        B=dict(name="A jump closer on the hit", does=dict(camera=["FX add {clip} punch HITS {hits} AMOUNT 0.8"])),
    ),
    colour=dict(
        about="What the light feels like",
        A=dict(name="Warm and soft", does=dict(colour=["SET {clip} TEMPERATURE {warm} CONTRAST {softer}"])),
        B=dict(name="Cold and hard", does=dict(colour=["SET {clip} TEMPERATURE {cold} CONTRAST {harder}"])),
    ),
)


# ---------------------------------------------------------------- what is remembered between two commands


def place(root):
    return root / "cache" / "ab.json"


def pending(root):
    try:
        found = json.loads(place(root).read_text(encoding="utf8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(root, data):
    part = place(root).with_suffix(f".{os.getpid()}{uuid.uuid4().hex[:6]}.part")
    part.write_text(json.dumps(data), encoding="utf8")
    replace(part, place(root))


# ---------------------------------------------------------------- the strongest moment


def measured(p, root, tmp, progress=None, cancelled=None, window=None):
    """What happens in the requested range or whole film: [[second, weight, words]], hits and beats. Measured on the quick preview, whose
    parts are then ready for the person as well."""
    from engine import quick
    from perception import watch

    known = pending(root).get("measured") or {}
    now = quick.state(p)
    if known.get("state") == now and known.get("window") == window:
        return known
    path = tmp / (uuid.uuid4().hex + ".mp4")
    half = (lambda k, n: progress(k, 2 * n)) if progress else None
    a, b = window or (0.0, None)
    quick.make(p, root, path, start=a, end=b, progress=half, cancelled=cancelled)
    r = watch.watch(path, speech=False, stop=cancelled, progress=(lambda x: progress(round(500 + 500 * x), 1000)) if progress else None)
    path.unlink(missing_ok=True)
    m, heard, rows = r["seen"]["m"], r["heard"], []
    usual = float(sorted(m["change"])[int(0.95 * (len(m["change"]) - 1))]) + 1e-6
    for c in r["seen"]["cuts"]:
        i = min(len(m["t"]) - 1, int((m["t"] < c - 1e-6).sum()))
        rows.append([round(c, 3), round(0.2 + 0.15 * min(2.0, float(m["change"][i]) / usual), 2), "cut"])  # A cut alone is not strong
    rows += [[e.get("peak", e["start"]), round(e["weight"], 2), e["words"]] for e in r["events"] if e["kind"] not in ("still", "odd", "corner", "black") and e["weight"] >= 0.5]
    hits = [[round(h[0], 4), h[1]] for h in heard["hits"]] if heard else []
    if heard:  # How suddenly something is struck, and how loud it is
        level = np.sqrt((heard["bands"] ** 2).sum(axis=0))
        most = max(1e-6, float(level.max()))
        force = lambda t: min(1.0, float(level[max(0, int(100 * t) - 1) : int(100 * t) + 7].max(initial=0)) / most)  # noqa: E731
        rows += [[h[0], round(1.6 * h[1] * (0.3 + 0.7 * force(h[0])), 2), "hit in the sound"] for h in hits if h[1] >= LOUD]
    found = dict(state=now, rows=sorted(rows), hits=hits, beats=[round(v, 4) for v in heard["beats"]] if heard and (heard["clear"] or 0) >= 0.5 else [], length=round(duration(p), 4))
    if window:
        rate = quick.rate_of(p["fps"])
        offset = quick.frames_in(a, rate) / rate
        found["window"] = window
        for item in rows + hits:
            item[0] = round(item[0] + offset, 4)
        found["beats"] = [round(t + offset, 4) for t in found["beats"]]
    remember(root, {**pending(root), "measured": found})
    return found


def strongest(found, length, fps):
    """(start, end, the second of the hit, what happens there) of the stretch in which most happens, with room before the
    hit, because a hit needs something that it can break."""
    end, rows = found["length"], found["rows"]
    if end <= length + 0.05:
        a, b = 0.0, end
    else:
        best = None
        for k in range(math.floor((end - length) * 10 + 1e-6) + 1):
            a = k / 10
            inside = [r for r in rows if a <= r[0] < a + length]
            late = [r for r in inside if 0.4 * length <= r[0] - a <= 0.8 * length]
            peak = max((sum(x[1] for x in rows if abs(x[0] - r[0]) < 0.1) for r in late), default=0.0)
            score = 3.0 * peak**2 + 0.5 * sum(min(1.5, r[1]) for r in inside)  # One strong thing counts more than many small ones
            if best is None or score > best[0] + 1e-9:
                best = (score, a)
        a, b = best[1], best[1] + length
        near = lambda t: min((r[0] for r in rows if r[2] == "cut" and abs(r[0] - t) <= 0.2), key=lambda x: abs(x - t), default=t)  # noqa: E731
        a, b = near(a), near(b)  # A stretch that begins or ends just beside a cut looks like a mistake
    a, b = (round(round(v * fps) / fps, 6) for v in (a, b))
    inside = [r for r in rows if a <= r[0] < b]
    return a, min(b, end), hit_in(found, a, b), [dict(at=r[0], what=r[2]) for r in sorted(inside, key=lambda r: -r[1])[:5]]


def hit_in(found, a, b):
    """The strongest moment between two others that has something before it."""
    inside = [r for r in found["rows"] if a <= r[0] < b]
    rows = [r for r in inside if a + 0.35 <= r[0] < b - 0.05] or inside
    if not rows:
        return None
    middle = max(rows, key=lambda r: sum(x[1] for x in rows if abs(x[0] - r[0]) < 0.1))[0]
    return max((r for r in rows if abs(r[0] - middle) < 0.1), key=lambda r: ("sound" in r[2], r[1]))[0]  # The moment of the sound is the exact one


def beats_in(found, a, b, hit):
    """What a cut or a jolt can lie on: the beat when there is a clear one, otherwise strong hits. At most eight."""
    rows = [t for t in found["beats"] if a <= t < b] or [h[0] for h in found["hits"] if h[1] >= LOUD and a <= h[0] < b] or [r[0] for r in found["rows"] if a <= r[0] < b]
    out = [hit] if hit is not None else []
    for t in rows:
        if all(abs(t - x) >= 0.17 for x in out):
            out.append(t)
    return sorted(sorted(out, key=lambda t: abs(t - (hit or a)))[:8])


# ---------------------------------------------------------------- commands for the clips that are there


def seen(p):
    return [k for k, t in p["tracks"].items() if t["type"] != "audio" and not t.get("hide")]


def mains(p, a, b):
    """The clips with the pictures of the film between two moments, and copies of the same footage above them."""
    over = [k for k, c in p["clips"].items() if c["kind"] in ("clip", "compound", "scene") and c["track"] in seen(p) and c["at"] < b - 0.04 and c["at"] + c["dur"] > a + 0.04]
    if not over:
        return []
    row = next(t for t in p["tracks"] if any(p["clips"][k]["track"] == t for k in over))
    base = [k for k in over if p["clips"][k]["track"] == row]
    files = {p["clips"][k].get("asset") for k in base} - {None}
    return sorted([k for k in over if k in base or p["clips"][k].get("asset") in files], key=lambda k: (p["clips"][k]["at"], k not in base))


def sounds(p, root, t):
    """Clips that can be heard at a moment."""
    from engine.audio import audible

    return [k for k, c in p["clips"].items() if c["kind"] == "clip" and p["assets"][c["asset"]].get("audio") and c["at"] <= t < c["at"] + c["dur"] and c.get("volume", 1) > 0.01 and audible(p, c)]


def n(x):
    return f"{x:.4f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def filled(line, words):
    """A command with its places filled in, or None when something for it is missing here."""
    need = set(re.findall(r"\{(\w+)\}", line))
    if any(words.get(k) is None for k in need):
        return None
    return re.sub(r"\{(\w+)\}", lambda m: n(words[m[1]]), line)


KNOWN = "clip sound hit until hits start end length scale closer warm cold softer harder volume low quiet hush still back".split()


def written(p, root, found, does, a, b, clips=None):
    """{part: commands} for a stretch. {clip} stands for every clip there, {sound} for everything that is heard."""
    hit, out, here = hit_in(found, a, b), {}, clips if clips is not None else mains(p, a, b)
    # The shot that leads to the hit. In a quick edit the hit itself is often the first frame of the next one
    way = lambda k: 0 if hit is None else min(b, hit, p["clips"][k]["at"] + p["clips"][k]["dur"]) - max(a, hit - 1.5, p["clips"][k]["at"])  # noqa: E731
    leads = max(here, key=way, default=None)
    leads = leads if leads is not None and way(leads) >= 0.3 else None
    for part, lines in does.items():
        rows = []
        for line in lines:
            need = set(re.findall(r"\{(\w+)\}", line))
            if "sound" in need:
                for k in sounds(p, root, hit) if hit is not None else ():
                    c = p["clips"][k]
                    at, v = hit - c["at"], float(c.get("volume", 1))
                    if at - max(0.0, a - c["at"]) >= 0.45 and "volume" not in c["keys"]:
                        first = max(0.0, a - c["at"], at - 1.3)
                        rows.append(filled(line, dict(sound=k, volume=v, low=round(0.25 * v, 4), quiet=first, hush=first + 0.2, still=at - 0.04, back=at, hit=at)))
            elif need - {"start", "end"}:
                for k in here:
                    c = p["clips"][k]
                    u, v = max(a, c["at"]), min(b, c["at"] + c["dur"])
                    own = hit if hit is not None and u - 0.01 <= hit < v else None
                    beats = [max(0.0, round(t - c["at"], 4)) for t in beats_in(found, u, v, own)]
                    size = float(c.get("scale", 1))
                    tone = lambda key, d, c=c: max(-100, min(100, round(float(c.get(key, 0)) + d, 2)))  # noqa: E731
                    if "scale" in need and "scale" in c["keys"]:
                        continue  # The clip moves already
                    rows.append(filled(line, dict(
                        clip=k, hit=None if own is None else max(0.0, own - c["at"]), until=min(hit, v) - c["at"] if k == leads else None, hits=",".join(n(t) for t in beats) or None, length=c["dur"], start=u, end=v, scale=size, closer=round(1.22 * size, 4),
                        warm=tone("temperature", 14), cold=tone("temperature", -16), softer=tone("contrast", -6), harder=tone("contrast", 16),
                    )))  # fmt: skip
            else:
                rows.append(filled(line, dict(start=a, end=b)))
        out[part] = [r for r in rows if r]
    return out


def applied(p, root, lines, strict=True):
    """Run commands on a project that nobody else sees. Returns what was refused."""
    from engine import fonts, template
    from . import sync
    from .edit import edit
    from .runner import settle, validate

    refused = []
    for line in lines:
        words, before = tokens(line), deepcopy(p) if not strict else None
        if words[0].lower() in FORBIDDEN:
            raise EditError(f"A version consists of editing commands, not of {words[0].upper()}", "invalid")
        try:
            changed = edit(p, words, root, [])
            for node in fonts.text_nodes(p, set(changed)):
                fonts.settle(root, node, "axes" in map(str.lower, words))
            template.sync(p, root)
            settle(p, words)
            sync.follow(p, root)
            validate(p)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if strict:
                raise EditError(f"'{line}' does not work here: {exc}", "invalid") from None
            p.clear()
            p.update(before)
            refused.append(f"{line}: {exc}")
    return refused


FORBIDDEN = set("ab job read watch preview export frame sheet undo redo snapshot restore project memory plan brief check quality verify inspect find team parts help import proxy relink fonts cutout".split())


def parted(p, root, a, b):
    """(a copy in which no main clip reaches over the edges, the commands for that), so that the versions change nothing
    else. One split can take linked clips along, so each one looks at the film as it is by then."""
    q, out, fps = deepcopy(p), [], p["fps"]
    for t in (a, b):
        for _ in range(60):
            k = next((k for k in mains(q, a, b) if q["clips"][k]["at"] + 1.5 / fps < t < q["clips"][k]["at"] + q["clips"][k]["dur"] - 1.5 / fps), None)
            if k is None:
                break
            new = next(f"{k}-{i}" for i in range(2, 9999) if f"{k}-{i}" not in q["clips"])
            out.append(f'CLIP split "{k}" AT {n(float(t))} AS "{new}"')
            applied(q, root, out[-1:])
    return q, out


# ---------------------------------------------------------------- the two versions


def plan_of(text):
    """What an AI or a person wrote as JSON: {"about": "...", "A": {"name": "...", "does": {"camera": ["FX add {clip} ..."]}}, "B": {...}}"""
    try:
        data = json.loads(text)
        assert isinstance(data, dict) and {"A", "B"} <= set(data)
        out = dict(about=str(data.get("about") or "Your own choice")[:200])
        for v in "AB":
            row = data[v]
            does = {part_of(k): [x] if isinstance(x, str) else list(x) for k, x in row["does"].items()}
            assert does and all(isinstance(x, str) and x.strip() for rows in does.values() for x in rows)
            unknown = {w for rows in does.values() for x in rows for w in re.findall(r"\{(\w+)\}", x)} - set(KNOWN)
            if unknown:
                raise EditError(f"There is nothing called {{{sorted(unknown)[0]}}}", "invalid", "Places that are filled in: " + ", ".join(f"{{{k}}}" for k in KNOWN))
            out[v] = dict(name=str(row.get("name") or f"Version {v}")[:60], does=does)
        return out
    except (ValueError, AssertionError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(exc, EditError):
            raise
        raise EditError("The two versions are one JSON object", "syntax", '{"about":"the hit","A":{"name":"Quiet","does":{"time":["TIME add {clip} ramp-down AT 0 FOR {until}"]}},"B":{"name":"Hard","does":{"shake":["FX add {clip} shake-hit HITS {hits}"]}}}') from None


def part_of(name):
    key = ALIAS.get(name.lower(), name.lower())
    if key not in PARTS:
        raise EditError(f"No part is called '{name}'", "not_found", "Parts: " + ", ".join(PARTS), closest(name.lower(), [*PARTS, *ALIAS]))
    return key


def labelled(q, root, letter, name, a, b):
    """The letter and the name over one version, only in the film that is shown."""
    w, h = q["width"], q["height"]
    big, small = round(0.13 * min(w, h)), round(0.036 * min(w, h))
    lines = [
        "TRACK add video ab-label",
        f"TEXT add {letter} ON ab-label AT {n(float(a))} DUR {n(float(b - a))} AS ab-letter SIZE {big} X 0.09 Y {n(0.075 if h > w else 0.12)} COLOR #ffffff STROKE #000000 {max(2, big // 16)}",
        f"TEXT add {json.dumps(name, ensure_ascii=False)} ON ab-label AT {n(float(a))} DUR {n(float(b - a))} AS ab-name SIZE {small} X 0.5 Y 0.95 COLOR #ffffff STROKE #000000 {max(2, small // 10)}",
    ]
    applied(q, root, lines)
    return q


def make(p, root, tmp, files, a, progress=None, cancelled=None, dry=False):
    from engine import quick

    words, about, own = list(a), "feel", None
    if words and words[-1].lstrip()[:1] == "{":
        own = plan_of(words.pop())
    small = [w.lower() for w in words]
    if "about" in small:
        i = small.index("about")
        about = small[i + 1] if len(small) == i + 2 else ""
        if about not in READY or own:
            raise EditError(f"AB make knows no choice '{about}'", "not_found", "Ready-made: " + ", ".join(f"{k} ({v['about']})" for k, v in READY.items()), closest(about, READY))
        del words[i:]
    if len(words) not in (0, 2):
        raise EditError(FORM, "syntax")
    if duration(p) <= 0:
        raise EditError("The timeline is empty", "empty_timeline")
    fps = p["fps"]
    span = sorted(round(seconds(w, p) * fps) / fps for w in words)
    if span and not (0 <= span[0] and span[1] <= duration(p) + 1 / fps and SHORT - 1e-6 <= span[1] - span[0] <= LONG + 1e-6):
        raise EditError(f"A version lasts {SHORT:g} to {LONG:g} seconds and lies inside the film", "out_of_range")
    name = free_name(root, files)
    if dry:
        return dict(url="/out/" + name, dry_run=True, would_write=name)
    first = (lambda k, m: progress(k, 2 * m)) if progress else None
    found = measured(p, root, tmp, first, cancelled, span or None)
    if span:
        u, v = span[0], min(span[1], duration(p))
    else:
        u, v, _, _ = strongest(found, USUAL, fps)
    choice = own or deepcopy(READY[about])
    base, split = parted(p, root, u, v)
    size, rate = quick.size_of(p), quick.rate_of(fps)
    film, notes, shown, out = None, {}, {}, {}
    for letter in "AB":
        row = choice[letter]
        commands = written(base, root, found, row["does"], u, v)
        q = deepcopy(base)
        refused = []
        for part in PARTS:
            for line in commands.get(part, []):
                no = applied(q, root, [line], strict=bool(own))
                refused += no
                if no:
                    commands[part] = [x for x in commands[part] if x != line]
        commands = {k: x for k, x in commands.items() if x}
        if not commands:
            raise EditError(f"Version {letter} ({row['name']}) changes nothing between {u:.2f} and {v:.2f} s", "invalid", "Choose another moment or write both versions as JSON. " + "; ".join(refused)[:300])
        end = v + duration(q) - duration(p)
        out[letter] = dict(name=row["name"], does={k: row["does"][k] for k in commands}, commands=commands, **({"left_out": refused} if refused else {}))
        drawn, size, rate, _ = quick.small(labelled(deepcopy(q), root, letter, row["name"], u, end))
        quick.simpler(q, notes)
        if film is None:
            film = quick.Film(root, size, rate)
        else:
            blank = project("gap", f"{size[0]}x{size[1]}", f"{round(rate)}fps")
            blank["background"] = "#000000"
            film.add(blank, None, 0, GAP)
        begin = film.add(drawn, q, u, end)
        shown[letter] = [round(begin, 3), round(film.total / rate, 3)]
    if out["A"]["commands"] == out["B"]["commands"]:
        raise EditError("A and B are the same", "invalid")
    path = tmp / name
    film.write(path, (lambda k, m: progress(m + k, 2 * m)) if progress else None, cancelled)
    dest = safe(root / "out", name)
    files[dest] = path
    pictures.note(root, {dest: path})
    hit = hit_in(found, u, v)
    data = dict(state=quick.state(p), about=choice["about"], moment=[round(u, 4), round(v, 4)], hit=hit, split=split, A=out["A"], B=out["B"], file=name, measured=found)
    remember(root, data)
    return dict(url="/out/" + name, file=str(dest), size=f"{size[0]}x{size[1]}", fps=round(rate, 3), simpler=quick.said(notes), plays=shown, **told(data),
                message="Show this film to the person. A plays first, then B. Ask: A, B or a mix, such as the sound of A with the camera of B. Then run AB choose")  # fmt: skip


def free_name(root, files):
    from .quick import free

    return free(root, "versions", files)


def told(data):
    row = lambda v: dict(name=data[v]["name"], parts=[k for k in PARTS if k in data[v]["commands"]], commands=[x for part in PARTS for x in data[v]["commands"].get(part, [])], **({"left_out": data[v]["left_out"]} if "left_out" in data[v] else {}))  # noqa: E731
    return dict(about=data["about"], moment=data["moment"], hit=data["hit"], A=row("A"), B=row("B"))


# ---------------------------------------------------------------- the answer of the person


def choose(p, root, a, change):
    """Apply what the person liked, and write it into the memory of the project."""
    from engine import quick

    data = pending(root)
    if "A" not in data:
        raise EditError("There are no two versions to choose from", "not_found", "Run AB make first")
    if data["state"] != quick.state(p):
        raise EditError("The film was changed after A and B were made", "changed_since", f"Run AB make {data['moment'][0]} {data['moment'][1]} again, so that the choice fits the film")
    words = [w for w in a if w.lower() not in ("with", "and", "mix")]
    letter = words.pop(0).upper() if words and words[0].upper() in ("A", "B") else None
    parts = {}
    for w in words:
        key, _, v = w.partition("=")
        if v.upper() not in ("A", "B"):
            raise EditError(FORM, "syntax", "A mix is written AB choose B sound=A, or AB choose mix sound=A camera=B")
        parts[part_of(key)] = v.upper()
        if part_of(key) not in data[v.upper()]["commands"] and part_of(key) not in data["B" if v.upper() == "A" else "A"]["commands"]:
            raise EditError(f"Neither version changes the {part_of(key)}", "not_found", f"A changes {', '.join(data['A']['commands'])}. B changes {', '.join(data['B']['commands'])}")
    if letter is None and not parts:
        raise EditError(FORM, "syntax")
    source = {part: parts.get(part, letter) for part in PARTS}
    lines, does, whose = list(data["split"]), {}, {}
    for part, v in source.items():
        rows = data[v]["commands"].get(part) if v else None
        if rows:
            lines += rows
            does[part], whose[part] = data[v]["does"][part], v
    if not does:
        raise EditError("This choice changes nothing", "invalid", f"A changes {', '.join(data['A']['commands'])}. B changes {', '.join(data['B']['commands'])}")
    for line in lines:
        change(tokens(line))
    mixed = letter is None or set(whose.values()) != {letter} or set(whose) != set(data[letter]["commands"])
    name = " with ".join([data[letter]["name"], *(f"the {k} of {v}" for k, v in parts.items() if v != letter)]) if letter else ", ".join(f"{k} of {data[v]['name']}" for k, v in whose.items())
    row = dict(about=data["about"], moment=data["moment"], choice="mix" if mixed else letter, name=name, parts=whose, does=does)
    m = p.setdefault("memory", {})
    m["choices"] = [*m.get("choices", []), row][-50:]
    m.setdefault("style", name)
    return dict(chosen=row["choice"], name=name, parts=whose, commands=lines, moment=data["moment"],
                message="The choice is in the memory of this project. Now edit the rest in this style. AB rest makes a beginning by rules. Look at it with READ, vary it, and follow INSPECT workflow")  # fmt: skip


def rest(p, root, tmp, a, change, progress=None):
    """Use the last choice on the clips outside of the moment, each with its own hits."""
    rows = (p.get("memory") or {}).get("choices") or []
    if not rows:
        raise EditError("Nothing was chosen in this project yet", "not_found", "Run AB make, show it to the person, then AB choose")
    row, wanted = rows[-1], set(a)
    missing = [k for k in a if k not in p["clips"]]
    if missing:
        raise KeyError(missing[0])
    does = {k: [x for x in v if re.search(r"\{(clip|sound)\}", x)] for k, v in row["does"].items()}
    if not any(does.values()):
        raise EditError("These commands name single clips, so the rest cannot follow by itself", "invalid", "Edit the rest by hand in the same style. Next time write {clip}, {hit} and {hits} into the JSON")
    found = pending(root).get("measured") or {}
    if found.get("window") or abs(found.get("length", -1) - duration(p)) > 0.02:
        found = measured(p, root, tmp)
    u, v = row["moment"]
    done, left, last = [], [], -9.0
    for k in mains(p, 0, duration(p)):
        c = p["clips"][k]
        a_, b_ = c["at"], c["at"] + c["dur"]
        if (wanted and k not in wanted) or (not wanted and a_ < v - 0.04 and b_ > u + 0.04):
            continue
        commands = written(p, root, found, does, a_, b_, [k])
        lines = [x for part in PARTS for x in commands.get(part, [])]
        hit = hit_in(found, a_, b_)
        if commands.get("sound") and hit is not None:
            if hit - last < 2.0:  # A film that holds its breath all the time has no breath left
                lines = [x for x in lines if x not in commands["sound"]]
            else:
                last = hit
        for line in lines:
            trial = deepcopy(p)
            no = applied(trial, root, [line], strict=False)
            if no:
                left += no
            else:
                change(tokens(line))
                done.append(line)
        if not lines:
            left.append(f"{k}: nothing strong happens in it")
    if not done:
        raise EditError("There is nothing in the rest of the film that this style can be used on", "not_found", "; ".join(left)[:300] or "The moment is the whole film")
    return dict(style=row["name"], commands=done, left_alone=left[:20], message="This is a beginning by rules. The same trick in every shot gets dull: look with READ, take some away, and vary")


def command(p, a, root, tmp, files, change, dry=False, progress=None, cancelled=None):
    """Answer one AB. Returns (answer, whether the project changed)."""
    sub, words = (a[0].lower(), list(a[1:])) if a else ("show", [])
    if sub == "find" and len(words) < 2:
        length = seconds(words[0], p) if words else USUAL
        if duration(p) <= 0:
            raise EditError("The timeline is empty", "empty_timeline")
        if not SHORT <= length <= LONG:
            raise EditError(f"A version lasts {SHORT:g} to {LONG:g} seconds", "out_of_range")
        found = measured(p, root, tmp, progress, cancelled)
        u, v, hit, what = strongest(found, length, p["fps"])
        return dict(moment=[u, v], frames=[round(u * p["fps"]), round(v * p["fps"]) - 1], hit=hit, why=what, next=f"AB make {n(u)} {n(v)}", choices={k: x["about"] for k, x in READY.items()}), False
    if sub == "make":
        return make(p, root, tmp, files, words, progress, cancelled, dry), False
    if sub == "show" and not words:
        data = pending(root)
        return (dict(url="/out/" + data["file"], **told(data)) if "A" in data else dict(message="No versions were made yet. Run AB make")), False
    if sub == "choose" and words:
        return choose(p, root, words, change), True
    if sub == "rest":
        return rest(p, root, tmp, words, change), True
    raise EditError(FORM, "syntax")
