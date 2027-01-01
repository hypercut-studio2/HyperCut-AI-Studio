"""PLAN: from a brief to a checked edit in steps that can be read, changed and undone.

    draft     a first plan from the brief, the memory and measurements of the footage
    set       a plan of your own, or a changed draft
    check     whether the plan can work, before anything touches the timeline
    build     ordinary clips made from the plan, and the commands that made them
    review    goals, checks and pictures of the result
    fix       safe corrections, kept only when the result measures better
    versions  snapshots compared against the same goals

No model decides anything here. The same input gives the same plan, and every choice says
why it was made. An AI or a person supplies the taste by changing the plan.
"""

import json, math, re
from copy import deepcopy
import numpy as np
from engine import fx
from engine.model import duration, safe
from . import memory
from .schema import EditError, closest

TOP = dict(title=str, seconds=(int, float), look=dict, scenes=list, music=dict, decisions=list, based_on=dict, made=dict)
SCENE = "id from to about shot card text enter exit camera effects sound why".split()
SHOT = "asset in out fill mute volume".split()
FILLS = ("fit", "cover", "blur")
PACE = 3.0  # Seconds of a scene when nobody asks for another rhythm
ACTIONS = "draft set load show check build review fix versions clear".split()


def wrong(message, hint="See docs/DIRECTOR.md"):
    return EditError(message, "invalid_plan", hint)


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def valid(plan):
    """The shape of a plan. Whether it can work is for PLAN check."""
    if not isinstance(plan, dict) or not isinstance(plan.get("scenes"), list) or not plan["scenes"]:
        raise wrong("A plan is an object with a list of scenes")
    for k, v in plan.items():
        if k not in TOP:
            raise wrong(f"A plan has no field '{k}'. Fields: {', '.join(TOP)}")
        if not isinstance(v, TOP[k]) or isinstance(v, bool):
            raise wrong(f"'{k}' has the wrong type")
    seen = set()
    for row in plan["scenes"]:
        if not isinstance(row, dict) or not re.fullmatch(r"[\w-]+", str(row.get("id", ""))):
            raise wrong("Each scene is an object with an id of letters, digits, - or _")
        name = row["id"]
        extra = set(row) - set(SCENE)
        if extra:
            raise wrong(f"Scene '{name}' has unknown fields {sorted(extra)}. Fields: {', '.join(SCENE)}")
        if name in seen:
            raise wrong(f"Two scenes are called '{name}'")
        seen.add(name)
        if not (number(row.get("from")) and number(row.get("to")) and 0 <= row["from"] < row["to"]):
            raise wrong(f"Scene '{name}' needs from < to in seconds")
        shot = row.get("shot")
        if shot is not None:
            if not isinstance(shot, dict) or not isinstance(shot.get("asset"), str) or set(shot) - set(SHOT):
                raise wrong(f"The shot of '{name}' has asset and optionally {', '.join(SHOT[1:])}")
            if shot.get("fill", "cover") not in FILLS:
                raise wrong(f"fill of '{name}' is fit, cover or blur")
            if any(not number(shot[k]) or shot[k] < 0 for k in ("in", "out", "volume") if k in shot):
                raise wrong(f"in, out and volume of '{name}' are positive numbers")
        card = row.get("card")
        if card is not None and (not isinstance(card, dict) or not isinstance(card.get("template"), str) or set(card) - {"template", "with"}):
            raise wrong(f"The card of '{name}' has template and with")
        for t in row.get("text", []):
            if not isinstance(t, dict) or not isinstance(t.get("say"), str) or set(t) - {"say", "from", "to", "at", "set"}:
                raise wrong(f"Text of '{name}' has say, and optionally from, to, at and set")
            if not isinstance(t.get("set", {}), dict):
                raise wrong(f"set of a text in '{name}' is an object of properties")
        for side in ("enter", "exit"):
            e = row.get(side)
            if e is not None and (not isinstance(e, dict) or not isinstance(e.get("name"), str) or not number(e.get("time", 0.3)) or set(e) - {"name", "time"}):
                raise wrong(f"{side} of '{name}' has name and time")
        for e in row.get("effects", []):
            if not isinstance(e, dict) or not isinstance(e.get("name"), str) or set(e) - {"name", "amount"}:
                raise wrong(f"Effects of '{name}' have name and amount")
        for s in row.get("sound", []):
            if not isinstance(s, dict) or not isinstance(s.get("asset"), str) or set(s) - {"asset", "at", "volume"}:
                raise wrong(f"Sounds of '{name}' have asset, at and volume")
        cam = row.get("camera")
        if cam is not None and (not isinstance(cam, dict) or set(cam) - {"from", "to", "feel"} or not all(isinstance(cam.get(x, {}), dict) and set(cam.get(x, {})) <= {"scale", "x", "y"} for x in ("from", "to"))):
            raise wrong(f"The camera of '{name}' has from and to with scale, x and y, and feel")
    music = plan.get("music")
    if music and (not isinstance(music.get("asset"), str) or set(music) - {"asset", "in", "volume", "fadeout"}):
        raise wrong("Music has asset, in, volume and fadeout")
    return plan


# ---------------------------------------------------------------- draft


def measured(p, root, tmp, name):
    from .runner import inspect_video

    return inspect_video(p, ["inspect", "video", name], root, tmp)


def usable(data, k):
    """A quality score for every quarter second of an asset, with the reasons behind it."""
    rows = [w for w in data["motion"] if "exposure" in w]
    if not rows:
        return None
    sharp = np.array([w["sharpness"] if w["sharpness"] is not None else 0.0 for w in rows])
    best = max(0.05, float(np.percentile(sharp, 90)))
    level = np.array([w["exposure"]["level"] for w in rows])
    lost = np.array([w["exposure"]["dark"] + w["exposure"]["blown"] for w in rows])
    light = np.clip(1 - 2.5 * lost, 0, 1) * np.clip((level - 12) / 40, 0, 1)
    move = np.clip(np.array([w["energy"] for w in rows]) / 1.5, 0, 1)
    t = np.array([w["t"] for w in rows])
    someone = np.zeros(len(rows))
    for name, worth in (("faces", 1.0), ("objects", 0.8), ("moving", 0.6)):
        for r in data.get(name, []):
            i = int(np.argmin(np.abs(t - r["t"])))
            someone[i] = max(someone[i], worth)
    parts = dict(sharp=np.clip(sharp / best, 0, 1), light=light, movement=move, subject=someone)
    score = 0.35 * parts["sharp"] + 0.25 * light + 0.2 * move + 0.2 * someone
    for b in data.get("blends", []):
        score[(t > b["start"] - 0.25) & (t < b["end"])] -= 0.5
    for o in data.get("odd_frames", []):
        score[np.abs(t - o) < 0.3] -= 0.5
    # A soft or dark moment spoils a shot, however good the rest of it is.
    spoiled = (parts["sharp"] < 0.45) | (light < 0.4)
    return dict(asset=k, t=t, score=score, spoiled=spoiled, parts=parts, prints=[w["print"] for w in rows], shots=data["shots"], length=data["media"]["duration"])


def stretches(row, need):
    """Every place inside one shot where a scene of this length fits: (score, start)."""
    for s in row["shots"]:
        if s["duration"] < need - 1e-3:
            continue
        for start in np.arange(s["start"], s["end"] - need + 1e-3, 0.25):
            inside = (row["t"] >= start - 0.13) & (row["t"] < start + need)
            if inside.any():
                yield float(row["score"][inside].mean() - 0.8 * row["spoiled"][inside].mean()), float(start), inside


def choose(films, need, taken, prints, wish=None):
    """The best free stretch for one scene."""
    from perception.motion import differing

    best = None
    for row in films:
        for score, start, inside in stretches(row, need):
            if any(k == row["asset"] and start < b and start + need > a for k, a, b in taken):
                continue
            here = [row["prints"][i] for i in np.flatnonzero(inside)]
            twin = bool(prints) and min(differing(here[len(here) // 2], x) for x in prints) <= 6
            total = score - 0.3 * twin + (wish(row["asset"], start, start + need) if wish else 0)
            # Footage usually makes sense in the order in which it was taken, and a change of
            # take is welcome. Between equal stretches the earlier one opens the film.
            total -= 0.1 * any(k == row["asset"] and a > start for k, a, _ in taken)
            total += 0.05 * bool(taken and taken[-1][0] != row["asset"]) - 0.02 * start / row["length"]
            if best is None or total > best["total"] + 1e-9:
                why = {n: round(float(v[inside].mean()), 2) for n, v in row["parts"].items()}
                best = dict(total=total, asset=row["asset"], start=start, why=why, score=round(score, 3), print=here[len(here) // 2], twin=twin)
    return best


def boundaries(brief, total, beats):
    """Scene rows from the story of the brief, or an even rhythm that prefers beats."""
    if brief.get("story"):
        rows = [dict(id=s["id"], **{"from": float(s["from"]), "to": float(s["to"])}, about=s.get("text", ""), uses=s.get("uses", []), words=[s["text"]] if s.get("text") else []) for s in brief["story"]]
        return rows, "the story in the brief"
    pace = min(PACE, brief.get("longest_shot") or PACE)
    n = max(1, math.ceil(total / pace - 1e-6))
    cuts = [total * i / n for i in range(1, n)]
    reason = f"{n} scenes of about {total / n:.1f} s"
    if beats:
        moved = [min(beats, key=lambda b: abs(b - c)) for c in cuts]
        near = [b if abs(b - c) <= 0.35 * total / n else c for b, c in zip(moved, cuts)]
        if near == sorted(set(near)):
            cuts, reason = near, reason + ", with cuts moved to sounds in the music"
    edges = [0.0, *cuts, total]
    return [dict(id=f"scene{i + 1}", **{"from": a, "to": b}, about="", uses=[], words=[]) for i, (a, b) in enumerate(zip(edges, edges[1:]))], reason


def draft(p, root, tmp):
    b, m = p.get("brief") or {}, p.get("memory") or {}
    fps, said = p["fps"], []
    films, stills, sounds = [], [], []
    for k, info in p["assets"].items():
        if info.get("graphic"):
            continue
        if info["width"] and not info["still"]:
            row = usable(measured(p, root, tmp, k), k)
            films += [row] if row else []
        elif info["width"]:
            stills.append(k)
        elif info["audio"]:
            data = measured(p, root, tmp, k)
            sounds.append(((data.get("tempo") or {}).get("confidence", 0), info["duration"], k, data))
    want = b.get("duration")
    if isinstance(want, dict):
        want = want.get("max") or want.get("min")
    if not want:
        want = max((s["to"] for s in b.get("story", [])), default=0) or min(30.0, sum(f["length"] for f in films) + 3.0 * len(stills)) or 12.0
        said.append(f"The brief names no length, so the plan has {want:.1f} s")
    total = round(round(want * fps) / fps, 6)
    music, beats = None, []
    if sounds:
        sure, length, k, data = max(sounds)
        if length >= min(total, 5) and sure > 0.15:
            music = {"asset": k, "in": 0, "volume": 0.6 if films else 1.0, "fadeout": min(1.5, total / 6)}
            beats = [t for t, v in data.get("onsets", []) if 0.3 < t < total - 0.3 and v > 0.25 * max(v for _, v in data["onsets"])]
            said.append(f"{k} is the music: its rhythm is clear ({sure:.2f}) and it lasts {length:.1f} s")
    rows, reason = boundaries(b, total, beats)
    said.append(reason[0].upper() + reason[1:])
    # Words that belong to no story row go to the scene that holds their time.
    for t in b.get("text", []):
        at = t.get("from", 0)
        host = next((r for r in rows if r["from"] - 1e-6 <= at < r["to"]), rows[-1])
        if t["text"] not in host["words"]:
            host["words"].append(t["text"])
    used, prints, scenes = [], [], []
    wishes = finder(p, root, said)
    must = [u for u in b.get("uses", []) if u in p["assets"] and p["assets"][u].get("width")]
    order = [r["uses"] for r in rows]
    for u in must:  # Required footage that no scene asks for takes the next free scene
        if not any(u in o for o in order):
            free = next((i for i, o in enumerate(order) if not o), None)
            if free is not None:
                order[free] = [u]
    for r, asks in zip(rows, order):
        a, z = (round(round(r[x] * fps) / fps, 6) for x in ("from", "to"))
        scene = {"id": r["id"], "from": a, "to": z}
        if r["about"]:
            scene["about"] = r["about"]
        need = z - a
        pool = [f for f in films if not asks or f["asset"] in asks] or ([] if asks else films)
        wish = wishes(r["about"]) if r["about"] and wishes else None
        got = choose(pool, need, used, prints, wish)
        image = next((k for k in stills if k in asks or (not asks and k not in [u[0] for u in used])), None)
        if asks and image and image in asks:
            got = None
        if got:
            used.append((got["asset"], got["start"], got["start"] + need))
            prints.append(got["print"])
            scene["shot"] = {"asset": got["asset"], "in": round(got["start"], 3), "out": round(got["start"] + need, 3), "fill": "cover"}
            scene["why"] = f"Best free {need:.1f} s, score {got['score']:.2f} of 1: " + ", ".join(f"{k} {v:.2f}" for k, v in got["why"].items())
            if got["twin"]:
                scene["why"] += ". It resembles a shot that is used already, and nothing better was left"
        elif image:
            used.append((image, 0, need))
            scene["shot"] = dict(asset=image, fill="cover")
            scene["camera"] = {"from": {"scale": 1.0}, "to": {"scale": 1.08}, "feel": "gentle"}
            scene["why"] = "A picture, with a slow push so that it does not stand still"
        else:
            words = r["words"][:1] or [p["name"] if r is rows[0] else r["id"]]
            last = r is rows[-1] and len(rows) > 1
            scene["card"] = {"template": "end-card" if last else "title", "with": {"name" if last else "headline": words[0]}}
            scene["why"] = "No footage is left that is long enough, so a designed card fills this part"
            r["words"] = r["words"][1:]
        scene["text"] = titles(p, root, tmp, r["words"], scene, m)
        if not scene["text"]:
            del scene["text"]
        if m.get("transitions") and scenes:
            scene["enter"] = {"name": m["transitions"][0], "time": round(min(0.35, need / 4), 3)}
        if m.get("effects") and "shot" in scene:
            scene["effects"] = [{"name": m["effects"][0], "amount": 0.5}]
        scenes.append(scene)
    look = {k: m["colors"][k] for k in ("accent", "paper") if k in m.get("colors", {})}
    if m.get("fonts"):
        look["font"] = m["fonts"][0]
    out = dict(title=p["name"], seconds=total, scenes=scenes, decisions=said)
    if look:
        out["look"] = look
    if music:
        out["music"] = music
    out["based_on"] = dict(brief=bool(b), memory=sorted(m), footage=[f["asset"] for f in films], pictures=stills)
    return valid(out)


def template_field(p, name):
    from engine import template

    return next(k for k, f in template.get(p, name)["fields"].items() if f["type"] == "text")


def finder(p, root, said):
    """Scores footage by its likeness to a description, when the optional model is there."""
    from perception import vision

    if vision.home(root) is None:
        return None
    said.append("Descriptions were compared with the footage by the SigLIP 2 model. That is a likeness, not a recognition")

    def ask(words):
        try:
            found = vision.find(p, root, words, "all", 12)["results"]
        except (ValueError, OSError):
            return None

        def score(asset, a, b):
            hits = [r["score"] for r in found if r["asset"] == asset and r["start"] < b and r["end"] > a]
            return 4 * max(0.0, max(hits, default=0) - 0.02)

        return score

    return ask


def titles(p, root, tmp, words, scene, m):
    """Words over a shot, in the calmest place, one after the other."""
    out, length = [], scene["to"] - scene["from"]
    if not words:
        return out
    pos, shot = "50%,82%", scene.get("shot", {})
    if "in" in shot:
        from perception import events

        zones = events.safe_zones(measured(p, root, tmp, shot["asset"]), shot["in"], shot["out"])["zones"]
        best = next(z for z in zones if z["zone"] in ("lower", "upper", "middle"))
        pos = f"{best['pos'][0]:g},{best['pos'][1]:g}"
    each = length / len(words)
    for i, w in enumerate(words):
        a = i * each + (0.15 if each > 1.2 else 0)
        out.append(dict(say=w, **{"from": round(a, 3), "to": round((i + 1) * each - (0.1 if each > 1.2 else 0), 3)}, at=pos))
    return out


# ---------------------------------------------------------------- check


def examine(p, root, plan):
    """PLAN check: every reason why the plan cannot work, found without touching the timeline."""
    from engine import template
    from engine.nodes import JOINS
    from engine.render import ANIMS
    from perception.brief import plain
    from perception.verify import Report, problem

    r, b, m = Report(), p.get("brief") or {}, p.get("memory") or {}
    scenes, frame = plan["scenes"], 1 / p["fps"]
    end = max(s["to"] for s in scenes)

    def sources():
        rows = []
        for s in scenes:
            shot, need = s.get("shot"), s["to"] - s["from"]
            for x in [*([shot] if shot else []), *s.get("sound", [])]:
                if x["asset"] not in p["assets"]:
                    near = closest(x["asset"], p["assets"])
                    rows.append(problem("FAIL", f"There is no asset '{x['asset']}'" + (f". Did you mean {near[0]}?" if near else ""), scene=s["id"]))
            if not shot or shot["asset"] not in p["assets"]:
                if not shot and not s.get("card"):
                    rows.append(problem("WARNING", "Neither a shot nor a card, so the background shows", scene=s["id"]))
                continue
            info = p["assets"][shot["asset"]]
            if not info["width"]:
                rows.append(problem("FAIL", f"'{shot['asset']}' has no picture", scene=s["id"]))
            elif not info["still"]:
                a = shot.get("in", 0)
                z = shot.get("out", a + need)
                if z > info["duration"] + 0.02 or z <= a:
                    rows.append(problem("FAIL", f"{a:g}..{z:g} s lies outside the {info['duration']:.2f} s of '{shot['asset']}'", scene=s["id"]))
                elif abs((z - a) / need - 1) > 0.02:
                    rows.append(problem("WARNING", f"{z - a:.2f} s of footage fill {need:.2f} s, so it plays at {(z - a) / need:.2f} times its speed", scene=s["id"]))
        if plan.get("music") and plan["music"]["asset"] not in p["assets"]:
            rows.append(problem("FAIL", f"There is no asset '{plan['music']['asset']}' for the music"))
        return rows, dict(shots=sum("shot" in s for s in scenes), cards=sum("card" in s for s in scenes))

    def times():
        rows, at = [], 0.0
        for s in sorted(scenes, key=lambda s: s["from"]):
            if s["from"] - at > frame:
                rows.append(problem("FAIL", f"Nothing is planned from {at:.2f} to {s['from']:.2f} s", scene=s["id"]))
            elif at - s["from"] > frame:
                rows.append(problem("FAIL", f"It begins {at - s['from']:.2f} s before the scene before it ends", scene=s["id"]))
            at = max(at, s["to"])
        want = b.get("duration")
        lo, hi = (want.get("min", 0), want.get("max", 1e18)) if isinstance(want, dict) else (want, want) if want else (0, 1e18)
        if not lo - 0.05 <= end <= hi + 0.05:
            rows.append(problem("FAIL", f"The plan lasts {end:.2f} s, the brief asks for {want}"))
        longest = b.get("longest_shot")
        for s in scenes:
            if longest and s["to"] - s["from"] > longest + 1.5 * frame:
                rows.append(problem("FAIL", f"{s['to'] - s['from']:.2f} s without a cut, the brief allows {longest:g}", scene=s["id"]))
        return rows, dict(scenes=len(scenes), seconds=round(end, 3))

    def spoken():
        """(words, from, to) of everything that the plan shows as text."""
        for s in scenes:
            for t in s.get("text", []):
                a, z = s["from"] + t.get("from", 0), min(s["to"], s["from"] + t.get("to", s["to"] - s["from"]))
                yield s["id"], t["say"], a, z
            for v in (s.get("card") or {}).get("with", {}).values():
                if isinstance(v, str):
                    yield s["id"], v, s["from"], s["to"]

    def words():
        rows, shown = [], list(spoken())
        for t in [*b.get("text", []), *(x for x in b.get("story", []) if x.get("text"))]:
            need = t.get("seconds", max(1.0, len(t["text"]) / 20))
            held = [min(z, t.get("to", 1e18)) - max(a, t.get("from", 0)) for _, say, a, z in shown if f" {plain(t['text'])} " in f" {plain(say)} "]
            if not held or max(held) <= 0:
                rows.append(problem("FAIL", f"The words '{t['text']}' are not in the plan at the right time"))
            elif max(held) < need - 0.02:
                rows.append(problem("FAIL", f"'{t['text']}' stays for {max(held):.2f} s and needs {need:.2f}"))
        for name, say, a, z in shown:
            if z - a < 0.6 * max(0.5, len(say) / 25):
                rows.append(problem("WARNING", f"'{say[:40]}' has only {z - a:.2f} s", scene=name))
        return rows, dict(texts=len(shown))

    def names():
        rows, known = [], {k: i for i, k in enumerate([*ANIMS, *JOINS])}
        for s in scenes:
            for side in ("enter", "exit"):
                e = s.get(side)
                if e and e["name"] not in known and e["name"] != "cut":
                    rows.append(problem("FAIL", f"No transition is called '{e['name']}'", scene=s["id"]))
                if e and e.get("time", 0.3) > (s["to"] - s["from"]) / 2 + 1e-6:
                    rows.append(problem("WARNING", f"{side} takes more than half of the scene", scene=s["id"]))
            for e in s.get("effects", []):
                if e["name"] not in fx.ALL:
                    rows.append(problem("FAIL", f"No effect is called '{e['name']}'", scene=s["id"]))
            card = s.get("card")
            if card:
                if card["template"] not in template.every(p):
                    rows.append(problem("FAIL", f"No template is called '{card['template']}'", scene=s["id"]))
                else:
                    odd = set(card.get("with", {})) - set(template.get(p, card["template"])["fields"])
                    if odd:
                        rows.append(problem("FAIL", f"'{card['template']}' has no field {sorted(odd)}", scene=s["id"]))
        return rows, dict(names="transitions, effects, templates and their fields")

    def asked():
        have = {s["shot"]["asset"] for s in scenes if s.get("shot")} | {x["asset"] for s in scenes for x in s.get("sound", [])}
        have |= {plan["music"]["asset"]} if plan.get("music") else set()
        wanted = [u for u in b.get("uses", []) if u in p["assets"]]
        rows = [problem("FAIL", f"The brief requires '{u}', the plan does not use it") for u in wanted if u not in have]
        for x in b.get("story", []):
            here = {s["shot"]["asset"] for s in scenes if s.get("shot") and s["from"] < x["to"] and s["to"] > x["from"]}
            rows += [problem("FAIL", f"'{x['id']}' must show '{u}'", scene=x["id"]) for u in x.get("uses", []) if u in p["assets"] and u not in here | have]
        return rows, dict(required=len(wanted))

    def repeats():
        rows, seen = [], []
        for s in scenes:
            shot = s.get("shot")
            if not shot or p["assets"].get(shot["asset"], {}).get("still", True):
                continue
            a = shot.get("in", 0)
            z = shot.get("out", a + s["to"] - s["from"])
            for name, k, u, v in seen:
                if k == shot["asset"] and min(z, v) - max(a, u) > 0.25:
                    rows.append(problem("WARNING", f"It shows {min(z, v) - max(a, u):.1f} s of footage that '{name}' shows as well", scene=s["id"]))
            seen.append((s["id"], shot["asset"], a, z))
        return rows, dict(compared=len(seen))

    def remembered():
        rows, bad = [], {(x["kind"], x["value"].lower()): x for x in m.get("rejected", [])}
        for s in scenes:
            uses = [("transition", (s.get(e) or {}).get("name")) for e in ("enter", "exit")]
            uses += [("effect", e["name"]) for e in s.get("effects", [])]
            uses += [("template", (s.get("card") or {}).get("template")), ("asset", (s.get("shot") or {}).get("asset"))]
            for kind, name in uses:
                x = bad.get((kind, str(name).lower()))
                if x:
                    rows.append(problem("FAIL", f"The {kind} '{name}' was rejected" + (f": {x['why']}" if x.get("why") else ""), scene=s["id"]))
        return rows, dict(rejected=len(bad), restrictions_to_read=m.get("restrictions", []))

    how = "reads the plan, the brief and the list of assets"
    r.check("sources", how, sources, "Every shot and sound exists and is long enough")
    r.check("times", how, times, "Scenes follow each other and fit the brief")
    r.check("words", how, words, "Required words are there long enough to be read")
    r.check("names", how, names, "Transitions, effects and templates exist")
    r.check("required", how, asked, "Required footage is used")
    r.check("repeats", how, repeats, "No footage is shown twice")
    r.check("memory", how, remembered, "Nothing that was rejected comes back")
    return r.result("plan", limits="The plan can work. Whether it is good shows only in the result")


# ---------------------------------------------------------------- build


def text(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else f"{v:.6f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def commands(p, plan, notes=None):
    """The plan as ordinary commands. Anyone can run them again by hand."""
    out, h, notes = [], p["height"], [] if notes is None else notes
    before = None  # The row of the scene that a dissolve would blend with
    look, looks = plan.get("look", {}), (p.get("memory") or {}).get("captions", {})
    if look:
        out.append(["BRAND", "set", "plan", json.dumps(look)])
    for t, kind in (("V1", "video"), ("T1", "text"), ("A1", "audio"), ("A2", "audio")):
        if t not in p["tracks"] and (t != "A2" or any(s.get("sound") for s in plan["scenes"])):
            out.append(["TRACK", "add", kind, t])
    blurred = any((s.get("shot") or {}).get("fill") == "blur" for s in plan["scenes"])
    if blurred:
        out.append(["PROJECT", "background", "blur", "24"])
    for s in sorted(plan["scenes"], key=lambda s: s["from"]):
        a, z, name = s["from"], s["to"], s["id"]
        enter, k, now = s.get("enter"), None, None
        soft = enter and enter["name"] == "dissolve"
        if s.get("shot"):
            shot, k = s["shot"], name + "-shot"
            info = p["assets"][shot["asset"]]
            row = ["CLIP", "add", shot["asset"], "ON", "V1", "AS", k]
            wanted, lead = enter.get("time", 0.3) if soft and a > 0 else 0.0, 0.0
            if info["still"]:
                lead = wanted
                row += ["AT", text(a - lead), "DUR", text(z - a + lead)]
                now = dict(row=row, spare=1e9)
            else:
                u = shot.get("in", 0)
                v = min(shot.get("out", u + z - a), info["duration"])
                rate = (v - u) / (z - a)
                lead = min(wanted, u / rate)  # A dissolve needs footage before the cut
                u -= lead * rate
                row += ["AT", text(a - lead), "IN", text(float(u)), "OUT", text(float(v))]
                now = dict(row=row, spare=info["duration"] - v)
                if abs((v - u) - (z - a + lead)) > 0.02 * (z - a):
                    row += ["DUR", text(z - a + lead)]
                    now = None
            more = wanted - lead
            if more > 1e-3 and before and before["spare"] >= more:  # Or footage after it, in the scene before
                r = before["row"]
                i = r.index("OUT") if "OUT" in r else r.index("DUR")
                r[i + 1] = text(float(r[i + 1]) + more)
                lead = wanted
            if soft and a > 0 and lead < 0.08:
                notes.append(f"'{name}' has no footage to spare for a dissolve, so it begins with a cut")
                enter = None
            elif soft and a > 0:
                enter = dict(enter, time=lead)
            if shot.get("fill", "cover") == "cover":
                row += ["COVER", "on"]
            if shot.get("mute"):
                row += ["MUTE", "on"]
            if "volume" in shot:
                row += ["VOLUME", text(shot["volume"])]
            out.append(row)
            cam = s.get("camera")
            if cam:
                for f, usual in (("scale", 1), ("x", 0.5), ("y", 0.5)):
                    if f in cam.get("from", {}) or f in cam.get("to", {}):
                        u, v = (cam.get(e, {}).get(f, usual) for e in ("from", "to"))
                        out.append(["KEYFRAME", "set", f"{k}.{f}", "AT", "0", "VALUE", text(u), "->", "AT", text(z - a), "VALUE", text(v), "EASE", cam.get("feel", "gentle")])
        elif s.get("card"):
            k = name + "-card"
            if soft:
                enter = dict(enter, name="fade")  # A card has a background of its own
            row = ["TEMPLATE", "add", s["card"]["template"], "ON", "V1", "AT", text(a), "DUR", text(z - a), "AS", k, "WITH", json.dumps(s["card"].get("with", {}), ensure_ascii=False)]
            out.append(row + (["BRAND", "plan"] if look else []))
        before = now
        if k:
            for side, e in (("in", enter), ("out", s.get("exit"))):
                if e and e["name"] != "cut":
                    kind = "fade" if e["name"] == "dissolve" else e["name"]
                    out.append(["TRANSITION", k, side, kind, text(float(e.get("time", 0.3)))])
            for e in s.get("effects", []):
                if s.get("shot"):
                    out.append(["FX", "add", k, e["name"], "AMOUNT", text(e.get("amount", 0.5))])
        for i, t in enumerate(s.get("text", []), 1):
            u, v = a + t.get("from", 0), min(z, a + t.get("to", z - a))
            style = {"size": round(h * 0.058), "box": "#0b0d12b8", "padding": round(h * 0.016), "wrap": round(p["width"] * 0.8), "anim_in": "fade", **looks, **t.get("set", {})}
            if "font" in look:
                style.setdefault("font", look["font"])
            row = ["TEXT", "add", t["say"], "ON", "T1", "AT", text(u), "DUR", text(v - u), "AS", f"{name}-text{i}", "POS", str(t.get("at", "50%,82%"))]
            for f, w in style.items():
                row += [f.upper(), *(str(w).split() if f == "stroke" else [text(w)])]
            out.append(row)
        for i, x in enumerate(s.get("sound", []), 1):
            at = a + x.get("at", 0)
            most = min(p["assets"][x["asset"]]["duration"], max(0.1, max(q["to"] for q in plan["scenes"]) - at))
            out.append(["CLIP", "add", x["asset"], "ON", "A2", "AT", text(at), "IN", "0", "OUT", text(float(most)), "AS", f"{name}-sound{i}", "VOLUME", text(x.get("volume", 1))])
    m = plan.get("music")
    if m:
        end = max(s["to"] for s in plan["scenes"])
        start = float(m.get("in", 0))
        stop = min(p["assets"][m["asset"]]["duration"], start + end)
        out.append(["CLIP", "add", m["asset"], "ON", "A1", "AT", "0", "IN", text(start), "OUT", text(float(stop)), "AS", "plan-music", "VOLUME", text(m.get("volume", 0.6)), "FADEOUT", text(float(m.get("fadeout", 1)))])
    return out


def build(p, root, apply, everything=False):
    """Turn the plan into clips. Clips from an earlier build are replaced, never your own."""
    plan = p.get("plan")
    if not plan:
        raise EditError("There is no plan yet", "no_plan", "Start with PLAN draft or PLAN set 'JSON'")
    found = examine(p, root, plan)
    if found["counts"]["FAIL"]:
        first = next(c for c in found["checks"] if c["status"] == "FAIL")
        said = "; ".join(x["message"] + (f" ({x['scene']})" if "scene" in x else "") for x in first["problems"][:3] if x["status"] == "FAIL")
        raise wrong(f"The plan cannot be built. {said}", "PLAN check lists everything")
    made = plan.get("made", {})
    changed = [k for k, old in made.items() if k in p["clips"] and memory.digest(p, k) != old]
    if changed and not everything:
        raise EditError(f"{', '.join(changed[:6])} changed since the plan was built", "in_use", "PLAN build all replaces them. Or keep them and change the rest by hand")
    for k in made:
        p["clips"].pop(k, None)
    notes = []
    rows, ids = commands(p, plan, notes), []
    taken = [r[r.index("AS") + 1] for r in rows if "AS" in r and r[r.index("AS") + 1] in p["clips"]]
    if taken:
        raise EditError(f"The plan needs the names {', '.join(taken[:5])}, which other clips have", "in_use", "Rename the scenes, or remove those clips")
    for row in rows:
        ids += apply(row)
    new = {r[r.index("AS") + 1]: r for r in rows if "AS" in r}
    plan["made"] = {k: memory.digest(p, k) for k in new if k in p["clips"]}
    return dict(script="\n".join(" ".join(quote(x) for x in r) for r in rows), clips=list(plan["made"]), replaced=[k for k in made if k not in plan["made"]], seconds=round(duration(p), 3), checks=found["counts"], notes=notes), ids


def quote(x):
    return x if re.fullmatch(r"[\w.,:%#+/>-]+", x) else "'" + x + "'" if "'" not in x else json.dumps(x, ensure_ascii=False)


# ---------------------------------------------------------------- review


def measure(p, root, tmp, snaps, level="sampled"):
    """The goals of the brief and the checks of VERIFY, as one comparable result."""
    from perception import brief, verify

    goals = brief.evaluate(p, root, tmp, snapshots=snaps) if p.get("brief") else None
    checks = verify.timeline(p, root, tmp, level)
    return goals, checks


def rank(goals, checks):
    """Higher is better. Goals come first, then what is broken, unknown and doubtful."""
    met = goals["met"] / max(1, goals["total"]) if goals else 1.0
    c = checks["counts"]
    many = sum(len(x.get("problems", [])) for x in checks["checks"])
    return (round(met, 6), -c["FAIL"], -c["UNCHECKED"], -c["WARNING"], -many)


def owner(plan, k):
    """The scene that a clip of the plan belongs to."""
    if not k or not plan:
        return None
    return next((s["id"] for s in plan["scenes"] if k.startswith(s["id"] + "-")), None)


def review(p, root, tmp, snaps, render, level="sampled"):
    """PLAN review: what is right, what is not, in which scene, and pictures to look at."""
    plan = p.get("plan")
    goals, checks = measure(p, root, tmp, snaps, level)
    todo = []
    for g in goals["goals"] if goals else []:
        if g["ok"] is not True:
            todo.append(dict(status="FAIL" if g["ok"] is False else "UNCHECKED", what=g["goal"], message=g.get("hint", ""), measured=g["measured"]))
    for c in checks["checks"]:
        if c["status"] == "UNCHECKED" and "why" in c:
            todo.append(dict(status="UNCHECKED", what=c["check"], message=c["why"]))
        for x in c.get("problems", []):
            row = dict(status=x["status"], what=c["check"], message=x["message"], clip=x.get("clip"), start=x.get("start"), fix=x.get("fix"), scene=owner(plan, x.get("clip")))
            todo.append({k: v for k, v in row.items() if v is not None})
    order = dict(FAIL=0, UNCHECKED=1, WARNING=2)
    todo.sort(key=lambda r: order[r["status"]])
    joins = sorted({round(c["at"], 3) for c in p["clips"].values() if 0.05 < c["at"] < duration(p) - 0.05 and p["tracks"][c["track"]]["type"] != "audio" and c["kind"] != "text"})
    out = dict(
        ready=not any(r["status"] in ("FAIL", "UNCHECKED") for r in todo),
        goals=None if goals is None else {k: goals[k] for k in ("met", "total", "failed", "unchecked")},
        checks=checks["counts"],
        level=level,
        todo=todo[:40],
        look_at=[] if (p.get("memory") or {}).get("workflow") == "fast" else [f"PREVIEW clip {max(0, t - 0.5):g} {min(duration(p), t + 0.5):g} 640x360" for t in joins[:12]],
        rank=list(rank(goals, checks)),
        limits="Measured facts only. Look at the sheet and the joins, and listen, before you deliver",
    )
    if goals is None:
        out["note"] = "Without a brief nobody can say whether the goals are met. Start with BRIEF set"
    if render:
        out["sheet"] = render(p, plan)
    return out


def sheet(p, root, path, plan):
    """One picture with three moments of every scene."""
    import cv2 as cv
    from perception.visibility import Look

    rows = [(s["id"], s["from"], s["to"]) for s in plan["scenes"]] if plan and plan.get("made") else []
    end = duration(p)
    if not rows:
        n = max(1, min(8, math.ceil(end / 3)))
        rows = [(f"{end * i / n:.1f} s", end * i / n, end * (i + 1) / n) for i in range(n)]
    cells = []
    with Look(p, root) as look:
        for name, a, b in rows[:24]:
            strip = []
            for f in (0.08, 0.5, 0.92):
                t = min(end - 0.5 / p["fps"], a + (b - a) * f)
                im = np.uint8(np.clip(look.frame(t), 0, 255)).copy()
                look.frames.clear()
                cv.putText(im, f"{name} {t:.2f}" if f < 0.1 else f"{t:.2f}", (6, 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv.LINE_AA)
                cv.putText(im, f"{name} {t:.2f}" if f < 0.1 else f"{t:.2f}", (6, 16), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 80), 1, cv.LINE_AA)
                strip.append(cv.copyMakeBorder(im, 2, 2, 2, 2, cv.BORDER_CONSTANT))
            cells.append(np.hstack(strip))
    across = 2 if len(cells) > 3 and cells[0].shape[1] < 1300 else 1
    while len(cells) % across:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i : i + across]) for i in range(0, len(cells), across)])
    if not cv.imwrite(str(path), grid[:, :, ::-1]):
        raise ValueError("The contact sheet could not be written")


def fix(p, root, tmp, snaps, rounds=3):
    """Safe corrections. A round is kept only when the result measures better and no goal is lost."""
    from perception import brief, quality

    goals, checks = measure(p, root, tmp, snaps)
    first, best, done = rank(goals, checks), rank(goals, checks), []
    for _ in range(rounds):
        trial, now = deepcopy(p), []
        if goals:
            r = brief.repair(trial, root, tmp, snaps)
            now += r["changes"]
        now += [dict(goal="quality", **c) for c in quality.fix(trial, root)]
        for c in checks["checks"]:
            for x in c.get("problems", []):
                k = x.get("clip")
                if k not in trial["clips"] or trial["tracks"][trial["clips"][k]["track"]].get("lock"):
                    continue
                clip = trial["clips"][k]
                if c["check"] == "contrast" and clip["kind"] == "text" and "box" not in clip:
                    clip["box"] = "#000000c0"
                    if clip.get("color", "#ffffff").lower() != "#ffffff" and quality.contrast(trial, root, k)[0] and quality.contrast(trial, root, k)[0] < 3:
                        clip["color"] = "#ffffff"
                    now.append(dict(clip=k, code="contrast", field="box", new=clip["box"]))
                if c["check"] == "reading_time" and clip["kind"] == "text":
                    room = min([v["at"] for n, v in trial["clips"].items() if n != k and v["track"] == clip["track"] and v["at"] > clip["at"] + 1e-6] + [duration(trial)])
                    want = min(room - clip["at"], max(0.8, len(clip["text"]) / 17))
                    if want > clip["dur"] + 0.05:
                        now.append(dict(clip=k, code="reading_time", field="dur", old=clip["dur"], new=round(want, 3)))
                        clip.update(dur=want, span=clip["offset"] + want, length=clip["offset"] + want)
        if not now:
            break
        g, c = measure(trial, root, tmp, snaps)
        kept = goals is None or {x["goal"] for x in goals["goals"] if x["ok"]} <= {x["goal"] for x in g["goals"] if x["ok"]}
        if not kept or rank(g, c) <= best:
            break
        p.clear()
        p.update(trial)
        goals, checks, best = g, c, rank(g, c)
        done += now
    return dict(changes=done, before=list(first), after=list(best), better=best > first, rank="share of goals met, then failed, unchecked and doubtful checks, and single problems")


def versions(p, root, tmp, snaps):
    """Every snapshot and the current edit, measured against the brief of now. Best first."""
    rows = []
    for name, v in [*list(snaps.items())[-8:], ("current", p)]:
        if not v["clips"]:
            continue
        trial = {**deepcopy(v), "brief": p.get("brief"), "memory": p.get("memory")}
        trial = {k: x for k, x in trial.items() if x is not None}
        goals, checks = measure(trial, root, tmp, snaps)
        rows.append(dict(version=name, rank=list(rank(goals, checks)), goals=None if goals is None else dict(met=goals["met"], total=goals["total"], failed=goals["failed"]), checks=checks["counts"], seconds=round(duration(v), 3)))
    if not rows:
        raise EditError("There is nothing to compare yet", "empty_timeline")
    # The current edit wins a draw, so nothing is replaced without a reason.
    rows.sort(key=lambda r: (tuple(r["rank"]), r["version"] == "current"), reverse=True)
    best = rows[0]["version"]
    return dict(best=best, versions=rows, use=None if best == "current" else f"RESTORE {best}", note="Compared by the goals of the brief first, then by the checks of VERIFY at the sampled level")


def command(p, a, root, tmp, snaps, files, apply, dry=False):
    """Run one PLAN command. Returns (answer, changed clip IDs, whether the project changed)."""
    sub = a[0].lower() if a else "show"
    rest = a[1:]
    if sub not in ACTIONS:
        raise EditError(f"PLAN has no action '{sub}'", "syntax", "Use PLAN " + ", ".join(ACTIONS), closest(sub, ACTIONS))
    if sub == "show" and not rest:
        return p.get("plan") or {}, [], False
    if sub == "clear" and not rest:
        return dict(removed=p.pop("plan", None) is not None, note="Clips made from the plan stay"), [], True
    if sub == "draft" and not rest:
        made = (p.get("plan") or {}).get("made")
        p["plan"] = draft(p, root, tmp)
        if made:
            p["plan"]["made"] = made
        return deepcopy(p["plan"]), [], True
    if sub in ("set", "load") and len(rest) == 1:
        source = rest[0]
        if sub == "load":
            source = safe(root / "assets", rest[0].removeprefix("assets/")).read_text(encoding="utf-8-sig")
        try:
            plan = json.loads(source)
        except ValueError as exc:
            raise wrong(f"The plan is not valid JSON: {exc}") from None
        plan = valid(plan)
        plan.pop("made", None)
        if (p.get("plan") or {}).get("made"):
            plan["made"] = p["plan"]["made"]
        p["plan"] = plan
        return examine(p, root, plan), [], True
    if sub == "check" and not rest:
        if not p.get("plan"):
            raise EditError("There is no plan yet", "no_plan", "Start with PLAN draft or PLAN set 'JSON'")
        return examine(p, root, p["plan"]), [], False
    if sub == "build" and [x.lower() for x in rest] in ([], ["all"]):
        answer, ids = build(p, root, apply, bool(rest))
        return answer, ids, True
    if sub == "review" and [x.lower() for x in rest] in ([], ["full"], ["structural"], ["sampled"]):
        if not p["clips"]:
            raise EditError("The timeline is empty", "empty_timeline", "PLAN build makes clips from the plan")

        def render(q, plan):
            path = tmp / "review-plan.png"
            sheet(q, root, path, plan)
            files[safe(root / "out", "review-plan.png")] = path
            return "/out/review-plan.png"

        return review(p, root, tmp, snaps, None if dry else render, rest[0].lower() if rest else "sampled"), [], False
    if sub == "fix" and not rest:
        if not p["clips"]:
            raise EditError("The timeline is empty", "empty_timeline")
        made = (p.get("plan") or {}).get("made", {})
        same = [k for k, old in made.items() if k in p["clips"] and memory.digest(p, k) == old]
        r = fix(p, root, tmp, snaps)
        for k in same:  # A correction by the plan itself is not a change by hand
            p["plan"]["made"][k] = memory.digest(p, k)
        return r, ["project"] if r["changes"] else [], bool(r["changes"])
    if sub == "versions" and not rest:
        return versions(p, root, tmp, snaps), [], False
    raise EditError(f"Check the form of PLAN {sub}", "syntax", "Look it up with HELP PLAN")
