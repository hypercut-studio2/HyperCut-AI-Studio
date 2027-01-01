"""A smaller copy of a project that looks the same. Previews draw it instead of the original."""

from copy import deepcopy

PIXELS = "lens blur glow motion aberration vhs shake pixelate halftone halation feather expand".split()
TYPE = dict(size=54, padding=10, radius=12, tracking=0, spacing=0, arc=0, depth=0)
KINDS = {"clip", "text", "shape", "adjust", "compound", "scene", "neon", "waveform", "lottie"}


def possible(p):
    """Film-specific renderers and plugins may count in pixels, so leave those alone."""
    return not p.get("gpu") and all(
        c["kind"] in KINDS and (c["kind"] != "compound" or possible(c["sequence"]))
        for c in p["clips"].values()
    )


def soft(text, k):
    x, y, r, color = text.split(",")
    return f"{float(x) * k:.4f},{float(y) * k:.4f},{float(r) * k:.4f},{color}"


def shrink(p, k):
    """Scale the canvas and everything measured in pixels."""
    p = {**p, "clips": deepcopy(p["clips"])}
    old = p["width"]
    p["width"], p["height"] = (max(2, round(p[x] * k / 2) * 2) for x in ("width", "height"))
    k = p["width"] / old
    if p.get("backdrop", [""])[0] == "blur":
        p["backdrop"] = ["blur", str(max(1, round(int((p["backdrop"] + ["16"])[1]) * k)))]
    for c in p["clips"].values():
        names = list(PIXELS)
        if c["kind"] == "text":
            names += TYPE
            for name, usual in TYPE.items():
                if usual:
                    c.setdefault(name, usual)
            if "wrap" in c:
                names.append("wrap")
            for name in ("shadow",):
                if name in c:
                    c[name] = soft(c[name], k)
            if "glows" in c:
                c["glows"] = [soft(s, k) for s in c["glows"]]
            if "strokes" in c:
                c["strokes"] = [[ink, width * k] for ink, width in c["strokes"]]
        if c["kind"] == "compound":
            c["sequence"] = shrink(c["sequence"], k)
        for node in (c, *c.get("masks", [])):
            for name in names:
                if isinstance(node.get(name), (int, float)):
                    node[name] *= k
                for key in node.get("keys", {}).get(name, []):
                    key[1] *= k
    return p
