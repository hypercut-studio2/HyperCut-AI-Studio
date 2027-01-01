"""Measured colour correction: COLOR auto, COLOR match and COLOR off.

A few pictures of a clip are measured, and the ordinary settings of HyperCut are searched for that
bring them where a good picture usually lies. Only what is needed is changed: a dark, flat or tinted
picture is corrected, a good one is left alone, and a night stays a night. The result are plain values
that anybody can see and change."""

import math

import cv2 as cv, numpy as np

from engine.draft import possible, shrink
from engine.render import Renderer
from engine.visual import GRAY, POINTWISE, points

# (lowest, highest, how much of it is a large step)
KNOBS = dict(exposure=(-1.0, 1.4, 0.7), contrast=(-20, 55, 22), highlights=(-30, 20, 18), shadows=(-12, 30, 18), temperature=(-34, 34, 20), tint=(-20, 20, 14), saturation=(-25, 30, 20))
LEAST = dict(exposure=0.06, contrast=3, highlights=3, shadows=3, temperature=3, tint=3, saturation=4)
SIDE = 128
SAID = dict(dark="too dark", bright="too bright", flat="flat, without real light and shadow", warm="a yellow cast", cool="a blue cast", green="a green cast", pink="a pink cast", pale="pale colours", loud="colours that are too strong")


def samples(p, root, names, each=4):
    """{clip: small pictures as (picture, visible) pairs} of the visible part, before any correction."""
    k = SIDE / max(p["width"], p["height"])
    q = shrink(p, k) if k < 1 and possible(p) else p
    out, r = {}, Renderer(q, root, 2)
    try:
        for name in names:
            c = q["clips"][name]
            still = c["kind"] == "clip" and p["assets"][c["asset"]]["still"]
            rows = []
            for i in range(1 if still else each):
                u = 0.5 if still else (i + 0.5) / each
                a = r.layer(c, c["offset"] + u * c["dur"], q["width"], q["height"])
                if max(a.shape[:2]) > 1.5 * SIDE:
                    a = cv.resize(a, None, fx=SIDE / max(a.shape[:2]), fy=SIDE / max(a.shape[:2]), interpolation=cv.INTER_AREA)
                x = a[:, :, :3].astype(np.float32) / 255
                rows.append((x, (a[:, :, 3] > 200) & ~(even_area(x) & (x.max(axis=2) < 0.025))))  # Black bars are no picture
            if sum(int(on.sum()) for _, on in rows) >= 60:
                out[name] = rows
    finally:
        r.close()
    return out


def even_area(x):
    """Where a pixel and all its neighbours have exactly the same colour."""
    side = np.ones((3, 3), np.uint8)
    return (cv.dilate(x, side) == cv.erode(x, side)).all(axis=2)


def drawn(rows):
    """Whether these are drawings or screens: a logo, a slide, an app. Their colours are chosen, and a white
    page must not turn grey. Exactly one colour then fills a good part of the picture. Even a plain wall gets
    a little lighter to one side, so in front of a camera none does, unless it is black or burnt out."""
    body, every = [], 0
    for a, on in rows:
        on = on & (a.max(axis=2) > 0.05)
        every += int(on.sum())
        body.append(a[on & (a.min(axis=2) < 0.985)])
    x = np.round(np.concatenate(body) * 255).astype(np.int32)
    if not len(x):
        return False
    _, often = np.unique(x[:, 0] << 16 | x[:, 1] << 8 | x[:, 2], return_counts=True)
    return int(often.max()) > 0.13 * every  # Real ones: 0.15 to 0.6 in apps, 0.11 at most in walls


def pixels(rows, most=3000):
    x = np.concatenate([a[on] for a, on in rows])
    return x[:: max(1, len(x) // most)]


def tinted(rows):
    """(red, blue) of what should be grey, against its brightness.

    Three ways to look for the colour of the light: the average of everything, the brightest parts, and
    whatever comes closest to grey. A blue sky, a green wall or a lamp fools one of them. The one in the
    middle counts, so a cast is only seen when two of them see it. sure() then has to agree, because
    seas, sunsets and forests are meant to have a colour."""
    x = pixels(rows, 6000)
    y = x @ GRAY
    body = x[(y > 0.08) & (y < 0.94)]
    signs = [(x**4).mean(axis=0) ** 0.25, x[y >= np.percentile(y, 98.5)].mean(axis=0), greyest(body, np.ones(3))]
    warm, green = (float(np.median([f(s) for s in signs])) for f in (warmth, greenness))
    warm, green = sure(x, y, warm, green)
    return warm - green / 2, -warm - green / 2


def warmth(s):
    return (s[0] - s[2]) / s.mean() / 2


def greenness(s):
    return (2 * s[1] - s[0] - s[2]) / s.mean() / 3


def greyest(body, light):
    """The colour of whatever comes closest to grey. What is nearly grey under the light found so far tells it better."""
    if len(body) >= 40:
        for _ in range(6):
            u = body / light
            far = (u.max(axis=1) - u.min(axis=1)) / np.maximum(0.05, u.max(axis=1))
            w = np.exp(-((far / 0.16) ** 2)) * body.max(axis=1)
            if w.sum() < 1e-3:
                break
            light = (w @ body) / w.sum()
            light = light / light.mean()
    return light


def sure(x, y, warm, green):
    """(warm, green) of a cast that is really one, or 0.

    A wrong light tints everything alike. So dark, middle and bright parts have to agree, or one of them
    fills nearly half of the picture. Nothing may be truly grey, and once the light is taken out there
    have to be several colours. A picture in one colour is meant like that, and nobody can tell what it
    would be in white light."""
    if max(abs(warm), abs(green)) < 0.03:
        return warm, green
    if abs(warm) > 0.42 or abs(green) > 0.16:  # So strong is only a light that was chosen, or a forest
        return 0.0, 0.0
    bands = [(y >= a) & (y < b) for a, b in ((0.08, 0.3), (0.3, 0.62), (0.62, 0.97))]
    plain = (x.max(axis=1) - x.min(axis=1)) < 0.05 * x.max(axis=1)
    greys = [float((plain & on).mean()) for on in bands]
    if sum(greys) > 0.05 and sum(g > 0.012 for g in greys) >= 2:
        return 0.0, 0.0
    light = np.array([1 + warm - green / 2, 1 + green, 1 - warm - green / 2])
    u = x / light
    sat = (u.max(axis=1) - u.min(axis=1)) / np.maximum(0.05, u.max(axis=1))
    strong = u[(sat > 0.15) & (y > 0.06)]
    hue = np.arctan2(math.sqrt(3) * (strong[:, 1] - strong[:, 2]), 2 * strong[:, 0] - strong[:, 1] - strong[:, 2])
    count = np.histogram(hue, 12, (-math.pi, math.pi))[0] / len(x)
    here = np.flatnonzero(count > 0.015)
    if not any(min((i - j) % 12, (j - i) % 12) >= 3 for i in here for j in here):
        return 0.0, 0.0
    parts = []  # What would be grey in each band, as long as enough of it would be
    for on in bands:
        if on.mean() > 0.05:
            s = greyest(x[on], light / light.mean())
            v = x[on] / s
            fits = float((v.max(axis=1) - v.min(axis=1) < 0.12 * v.max(axis=1)).mean())
            if fits > 0.25 and fits * on.mean() > 0.05:
                parts.append((s, fits, fits * on.mean()))
    parts = [q for q in parts if q[2] > 0.3 * max(r[2] for r in parts)]
    if not parts or (len(parts) == 1 and (parts[0][1] < 0.8 or parts[0][2] < 0.4)):
        return 0.0, 0.0
    if any(np.ptp([f(s) for s, _, _ in parts]) > most for f, most in ((warmth, 0.2), (greenness, 0.12))):
        return 0.0, 0.0  # Two lights, as when the sun goes down
    out = []
    for value, f in ((warm, warmth), (green, greenness)):
        each = [f(s) * (1 if value > 0 else -1) for s, _, _ in parts]
        out.append(value if min(each) > max(0.02, 0.42 * max(each)) else 0.0)
    return tuple(out)


def measured(x):
    """What the eye judges first: how bright, how deep and how colourful."""
    x = np.clip(x, 0, 1)
    y = x @ GRAY
    low, dark, mid, light, high, top = np.percentile(y, [2, 10, 50, 90, 98, 99.9])
    return dict(low=float(low), dark=float(dark), mid=float(mid), light=float(light), high=float(high), top=float(top), colour=float((x.max(axis=1) - x.min(axis=1)).mean()),
                all_red=float((x[:, 0] - y).mean()), all_blue=float((x[:, 2] - y).mean()))  # fmt: skip


def faults(m, cast):
    """What a viewer would notice, as keys of SAID."""
    out = []
    night = m["mid"] < 0.24 and m["top"] > 0.62 and m["dark"] < 0.12  # Lights in the dark are meant
    if m["mid"] < 0.25 and m["high"] < 0.8 and not night:
        out.append("dark")
    if m["mid"] > 0.74 and m["dark"] > 0.36 and m["low"] > 0.22:  # Nothing dark is left at all
        out.append("bright")
    if m["high"] - m["low"] < 0.44 and not night:
        out.append("flat")
    if cast and m["colour"] > 0.012 and not night:
        warm, green = (cast[0] - cast[1]) / 2, -(cast[0] + cast[1])
        out += ["warm"] if warm > 0.055 else ["cool"] if warm < -0.055 else []
        out += ["green"] if green > 0.04 else ["pink"] if green < -0.04 else []
    if 0.012 < m["colour"] < 0.06 and not night:
        out.append("pale")
    if m["colour"] > 0.45:
        out.append("loud")
    return out


def found(x, goal, use, weights, given=None):
    """The settings that bring the measurements closest to a goal with the smallest change."""
    from scipy.optimize import minimize

    scale = np.array([KNOBS[k][2] for k in use])
    low, high = (np.array([KNOBS[k][i] for k in use]) / scale for i in (0, 1))

    def cost(v):
        v = np.clip(v, low, high)
        m = measured(points(x[None], {**(given or {}), **{k: float(a) for k, a in zip(use, v * scale)}}, None)[0])
        return sum(weights[f] * (m[f] - goal[f]) ** 2 for f in goal) + 0.0035 * float(v @ v)

    best = minimize(cost, np.zeros(len(use)), method="Powell", bounds=list(zip(low, high)), options=dict(maxfev=420, xtol=3e-3, ftol=1e-6))
    return {k: float(a) for k, a in zip(use, np.clip(best.x, low, high) * scale)}


def tidy(values, amount=1.0):
    out = {}
    for k, v in values.items():
        v *= amount
        if abs(v) >= LEAST[k]:
            out[k] = round(v, 2) if k == "exposure" else round(v)
    return out


def improved(rows):
    """(faults, settings) of one clip. Nothing when it is fine as it is."""
    if drawn(rows):
        return [], {}
    x, cast = pixels(rows), tinted(rows)
    m = measured(x)
    wrong = faults(m, cast)
    if not wrong:
        return [], {}
    given = {}
    if {"warm", "cool", "green", "pink"} & set(wrong):
        # TEMPERATURE and TINT add the same to every pixel, so they are set for the middle of the picture
        level = min(0.6, max(0.18, m["mid"])) * 0.8  # A little of the mood stays
        given = dict(temperature=-200 * level * (cast[0] - cast[1]), tint=-600 * level * (cast[0] + cast[1]))
        given = {k: min(KNOBS[k][1], max(KNOBS[k][0], v)) for k, v in given.items()}
    goal, weights, use = {}, dict(low=0.8, mid=2.2, high=1.4, colour=1.2), []
    way = lambda now, lo, hi, share: now + share * (min(hi, max(lo, now)) - now)  # noqa: E731
    if {"dark", "bright", "flat"} & set(wrong):
        use += ["exposure", "contrast", "highlights", "shadows"]
        goal.update(mid=way(m["mid"], 0.36, 0.6, 0.8), high=way(m["high"], 0.86, 0.97, 0.65), low=way(m["low"], 0.015, 0.1, 0.55))
        if "bright" in wrong:  # Snow and paper are white. Only what lies below gets deeper
            goal.update(mid=way(m["mid"], 0.36, 0.72, 0.6), high=m["high"])
            weights["high"] = 9.0
    if {"pale", "loud"} & set(wrong):
        use += ["saturation"]
        goal["colour"] = way(m["colour"], 0.1, 0.38, 0.7)
    more = found(x, goal, use, weights, given) if use else {}
    return wrong, tidy({**given, **more})


def alike(rows, model):
    """Settings that make one clip look like another one."""
    m = measured(model)
    goal = {f: m[f] for f in ("dark", "mid", "light", "all_red", "all_blue", "colour")}
    return tidy(found(pixels(rows), goal, list(KNOBS), dict(dark=1.2, mid=2.0, light=1.2, all_red=6.0, all_blue=6.0, colour=1.0)))


def agreed(rows):
    """One light for all clips from one file. rows is {clip: (file, faults, settings)}, and it is changed.

    A tint that comes and goes from shot to shot is worse than one that stays. So a cast counts when most
    clips from a file have it, and then all of them get the same correction."""
    casts = {"warm", "cool", "green", "pink"}
    for file in {f for f, _, _ in rows.values()}:
        mine = {k: r for k, r in rows.items() if r[0] == file}
        if len(mine) < 2:
            continue
        tinted_ = [r[2] for r in mine.values() if casts & set(r[1])]
        often = len(tinted_) >= 0.6 * len(mine)
        one = {f: float(np.median([v.get(f, 0) for v in tinted_])) for f in ("temperature", "tint")} if often else {}
        for _, wrong, values in mine.values():
            for f in ("temperature", "tint"):
                values.pop(f, None)
            values.update(tidy(one))
            if not often:
                wrong[:] = [w for w in wrong if w not in casts]


def even(rows):
    """Bring clips of one film closer together. rows is {clip: (pixels, settings so far)}.

    Only those that are close already. A bright beach after a dark room is meant like that."""
    if len(rows) < 3:
        return {}
    now = {k: measured(points(x[None], v, None)[0] if v else x) for k, (x, v) in rows.items()}
    lit = {k: m for k, m in now.items() if not (m["mid"] < 0.24 and m["top"] > 0.62)}  # A night stays one
    if len(lit) < 3:
        return {}
    mid, warm = (float(np.median([f(m) for m in lit.values()])) for f in (lambda m: m["mid"], lambda m: m["all_red"] - m["all_blue"]))
    out = {}
    for k, m in lit.items():
        more = {}
        far, tint = math.log2(max(0.08, mid) / max(0.08, m["mid"])), warm - (m["all_red"] - m["all_blue"])
        if 0.3 < abs(far) < 0.9:
            more["exposure"] = 0.5 * far
        if 0.06 < abs(tint) < 0.15:
            more["temperature"] = 45 * tint
        if more:
            out[k] = more
    return out


# ---------------------------------------------------------------- the command


def written(c, values):
    """Put settings into a clip. Earlier values of the same knobs are replaced."""
    for k in KNOBS:
        c.pop(k, None)
    c.update(values)


def balanced(p, root, k, rest, form, everything):
    """COLOR balance: somebody points at something that is white or grey in reality."""
    from dsl.parser import options, vector
    from dsl.schema import EditError
    from engine.model import seconds
    from . import scopes

    if everything or not rest:
        raise EditError("Name one clip, and a place in it that is white or grey in reality", "syntax", form)
    spot, d, c = vector(rest[0]), options(rest[1:]), p["clips"][k]
    time = seconds(d.pop("frame"), p) if "frame" in d else c["at"]
    if d or len(spot) != 2 or not all(0 <= v <= 1 for v in spot):
        raise EditError("Point with X,Y, shares of the finished picture from 0 to 1", "syntax", form)
    if not c["at"] <= time < c["at"] + c["dur"]:
        raise EditError(f"'{k}' is not shown at {time:g} s", "out_of_range")
    values, colour = scopes.balance(p, root, k, *spot, time)
    if colour.max() < 0.06 or colour.min() > 0.985:
        raise EditError("This place is pure black or pure white, so it does not show the colour of the light", "invalid", "Point at something light grey, such as a wall, paper or a shirt")
    if max(abs(v) for v in values.values()) > 92:
        raise EditError("This place has a strong colour of its own, so it is probably not grey in reality", "invalid", "Point at something that is white or grey in reality")
    for f, v in values.items():
        c["keys"].pop(f, None)
        c.pop(f, None)
        if abs(v) >= 0.5:
            c[f] = v
    return dict(clip=k, was="#%02x%02x%02x" % tuple(int(round(v * 255)) for v in colour), set=values), [k]


def command(p, a, root):
    """(answer, clips that were changed) of COLOR auto, match, balance and off."""
    from dsl.edit import editable
    from dsl.parser import number, options
    from dsl.schema import EditError
    from dsl.sync import picture

    form = "Use COLOR auto CLIP|all [AMOUNT 0..1], COLOR match CLIP TO CLIP [AMOUNT 0..1], COLOR balance CLIP X,Y [FRAME T], or COLOR off CLIP|all"
    sub, rest = a[0].lower(), [str(x) for x in a[1:]]
    if not rest:
        raise EditError("Name a clip, or all", "syntax", form)
    first = rest.pop(0)
    everything = first.lower() == "all" and first not in p["clips"]
    names = [k for k, c in p["clips"].items() if c["kind"] in ("clip", "compound") and picture(p, c) and not p["tracks"][c["track"]].get("lock") and not p["tracks"][c["track"]].get("hide") and (c["kind"] == "compound" or p["assets"][c["asset"]]["width"])] if everything else [first]
    if not everything:
        c = editable(p, first)
        if not picture(p, c) and c["kind"] != "text":
            raise EditError(f"'{first}' has no picture", "invalid")
    if not names:
        raise EditError("There are no pictures yet", "empty_timeline", "Add a clip first")
    model = None
    if sub == "balance":
        return balanced(p, root, first, rest, form, everything)
    if sub == "match":
        if len(rest) < 2 or rest[0].lower() != "to" or everything:
            raise EditError("Name the clip that should be matched, and the one that it should look like", "syntax", form)
        model = rest[1]
        p["clips"][model]
        rest = rest[2:]
    d = options(rest)
    amount = number(d.pop("amount", "1"))
    if d or not 0 <= amount <= 1:
        raise EditError("COLOR takes AMOUNT from 0 to 1 here", "syntax", form)
    if sub == "off":
        done = []
        for k in names:
            c = p["clips"][k]
            gone = [f for f in POINTWISE if f in c or f in c["keys"]]
            for f in gone:
                c.pop(f, None)
                c["keys"].pop(f, None)
            done += [k] if gone else []
        return dict(taken_off=done), done
    moving = [k for k in names if any(f in p["clips"][k]["keys"] for f in KNOBS)]
    if moving and not everything:
        raise EditError(f"The colour of '{first}' is animated", "invalid", f"COLOR off {first} takes that away")
    names = [k for k in names if k not in moving]
    seen = samples(p, root, [*names, *([model] if model else [])])
    if sub == "match":
        if first not in seen or model not in seen:
            raise EditError("One of the two has too few visible pixels to measure", "invalid")
        other = {f: p["clips"][model][f] for f in POINTWISE if f in p["clips"][model]}
        like = pixels(seen[model])
        values = tidy(alike(seen[first], points(like[None], other, root)[0] if other else like), amount)
        written(p["clips"][first], values)
        return dict(clips=[dict(clip=first, like=model, set=values)]), [first]
    rows, state = [], {}
    for k in names:
        if k not in seen:
            continue
        state[k] = p["clips"][k].get("asset", k), *improved(seen[k])
    if everything:
        agreed(state)
    for k, (_, wrong, values) in state.items():
        rows.append(dict(clip=k, found=[SAID[f] for f in wrong], set=values))
    if everything:
        for k, more in even({k: (pixels(seen[k]), v[2]) for k, v in state.items() if not drawn(seen[k])}).items():
            row = next(r for r in rows if r["clip"] == k)
            merged = {**row["set"], **{f: row["set"].get(f, 0) + v for f, v in more.items()}}
            row["set"] = tidy({f: min(KNOBS[f][1], max(KNOBS[f][0], v)) for f, v in merged.items()})
            row["found"] = row["found"] or ["differs from the other shots"]
    changed = []
    for r in rows:
        r["set"] = tidy(r["set"], amount)
        c = p["clips"][r["clip"]]
        old = {f: c[f] for f in KNOBS if f in c}
        if r["set"] != old and (r["set"] or old):
            written(c, r["set"])
            changed.append(r["clip"])
    return dict(clips=rows, changed=len(changed), fine=[r["clip"] for r in rows if not r["found"]]), changed
