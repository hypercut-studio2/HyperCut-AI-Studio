"""Read-only editing guidance shared by all command clients."""
import json

from engine.export import workers
from .schema import EditError

TECHNIQUES = {
    "impact": "Anticipate, hit, hold and settle. Align the contact marker with a measured transient.",
    "ink": "Draw two strokes in opposite directions with staggered timing to lead the eye.",
    "depth": "Move the camera past three planes at different depths. Use between faster cuts.",
    "reversal": "Trace a curved gesture, briefly rewind and catch up on the same path.",
    "echo": "Offset two coloured impressions, then resolve to a single legible title.",
}


def design(p, name):
    x, y = p["width"] / 2, p["height"] / 2
    s = min(x, y)

    def keys(*points):
        return dict(keys=points, interp="glide")

    def title(**changes):
        return dict(dict(type="text", text="FOCUS", size=max(8, round(s * .39)), x=x, y=y, fill="#ffffff"), **changes)

    scene = dict(size=[2 * int(x), 2 * int(y)], duration=2)
    if name == "impact":
        scene.update(events=[dict(t=.32, name="contact")], hits=[dict(t=.32, hold=.065, catch=.25)],
                     layers=[title(scale=keys((0, .82), (.24, .74), (.32, 1.18), (.48, .98), (.61, 1), (2, 1.06)))])
    elif name == "ink":
        scene["layers"] = [title()]
        for i, direction in enumerate((1, -1)):
            d = direction * .76 * s
            scene["layers"].append(dict(type="path", x=x, y=y + direction * .3 * s,
                                        d=f"M {-d} 0 Q 0 {-d * .13} {d} 0", stroke="#ff4536",
                                        width=max(1, s * .036), trim=keys((.14 * i, 0), (.52 + .2 * i, 1))))
    elif name == "depth":
        scene["camera"] = dict(x=keys((0, x - .23 * s), (1, x + .04 * s), (2, x + .15 * s)),
                               zoom=keys((0, .86), (2, 1.12)))
        scene["layers"] = [title(z=700, scale=1.48, opacity=.23), title(),
                           dict(type="rect", w=s * .62, h=s * .04, x=x, y=y + .32 * s, z=-160, fill="#ffa218")]
    elif name == "reversal":
        path = f"M {x - .8*s} {y + .32*s} C {x - .32*s} {y - .85*s} {x + .2*s} {y + .83*s} {x + .8*s} {y - .32*s}"
        progress = keys((0, 0), (.72, .59), (1.55, 1))
        scene["layers"] = [
            dict(type="path", d=path, stroke="#ff5045", width=max(1, s * .035), trim=progress),
            dict(type="ellipse", rx=s * .06, ry=s * .06, fill="#ffffff", follow=dict(d=path, progress=progress)),
        ]
    else:
        scene["layers"] = [title(fill=color, x=keys((0, x + sign * .29 * s), (.24, x - sign * .06 * s), (.55, x)),
                                 opacity=keys((0, .85), (.36, .55), (.55, 0)))
                           for sign, color in ((1, "#fc1944"), (-1, "#09ebfc"))] + [title()]
    return scene


def describe(p, what, args):
    mode = (p.get("memory") or {}).get("workflow", "guided")
    if what == "workflow" and not args:
        steps = ["READ source", "edit", "FRAME", "READ timeline", "QUALITY"]
        if mode == "guided":
            steps += ["PREVIEW film", "PREVIEW good only after approval"]
        return dict(mode=mode, automatic_previews=False, preview="on request" if mode == "fast" else "guided",
                    ab="only on explicit user request", techniques=TECHNIQUES.copy(),
                    workers=workers(p, p["width"], p["height"]), steps=steps + ["EXPORT", "VERIFY", "READ output"])
    if what == "techniques" and not args:
        return dict(techniques=TECHNIQUES.copy())
    if what != "techniques" or len(args) != 1 or args[0] not in TECHNIQUES:
        raise EditError("Use INSPECT workflow or INSPECT techniques [" + "|".join(TECHNIQUES) + "]", "syntax")
    name = args[0]
    i = 1
    while any(f"{name}{i}" in p.get(k, {}) for k in ("tracks", "scenes", "clips")):
        i += 1
    key = f"{name}{i}"
    data = json.dumps(design(p, name), separators=(",", ":"))
    script = f"SCENE define {key} '{data}'\nTRACK add graphic {key}\nSCENE add {key} ON {key} AT 0 DUR 2s AS {key}"
    if name == "reversal":
        script += f"\nTIME add {key} rewind AT 0.72 FOR 0.52"
    return dict(technique=name, purpose=TECHNIQUES[name], script=script)
