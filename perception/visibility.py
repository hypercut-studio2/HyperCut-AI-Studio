"""How much of a clip a viewer can really see, measured on rendered pictures.

A clip can be on the timeline and still show nothing: outside the canvas, behind another
layer, transparent, or the same colour as what lies under it. The measurement draws the
picture with and without the clip and compares the two.
"""

import numpy as np
from engine.draft import possible, shrink
from engine.model import animated, duration
from engine.render import Renderer, edges, placement, transition

LONG = 360  # Longer side of the measured pictures
LEVEL = 8  # Smallest difference of 255 that counts as visible
LEAST = 0.0001  # Share of the picture that must change. About 14 x 14 pixels in 1080p


def places(p, name, a=0.0, b=1e18):
    """[(path, start, end, sound only)] of a clip, asset or scene between a and b.

    The path leads through groups to the clip. Hidden tracks do not count."""
    out = []

    def walk(q, path, lo, hi):
        for k, c in q["clips"].items():
            tr = q["tracks"][c["track"]]
            if path:  # Inside a group the outer clip gives the time
                s, e = lo, hi
            else:
                s, e = max(a, c["at"]), min(b, c["at"] + c["dur"])
            if tr.get("hide") and tr["type"] != "audio" or e - s <= 1e-9:
                continue
            names = {k, c.get("asset"), c.get("ref"), c.get("scene"), *(n for _, n in c.get("angles", []))}
            if name in names:
                asset = q["assets"].get(c.get("asset"), {})
                silent = c["kind"] == "clip" and not asset.get("width")
                out.append(((*path, k), s, e, tr["type"] == "audio" or silent))
            elif "join" in c:  # Its two halves cannot be taken apart, so it stands for them
                if name in c["sequence"]["clips"] or name in {v.get("asset") for v in c["sequence"]["clips"].values()}:
                    out.append(((*path, k), s, e, False))
            elif "sequence" in c:
                walk(c["sequence"], (*path, k), s, e)

    walk(p, (), a, b)
    return out


def without(p, path):
    """The same project with one clip taken out, also from inside a group."""
    k, *rest = path
    clips = dict(p["clips"])
    if rest:
        clips[k] = {**clips[k], "sequence": without(clips[k]["sequence"], rest)}
    else:
        del clips[k]
    return {**p, "clips": clips}


class Look:
    """Small pictures of one project, drawn when asked and remembered."""

    def __init__(self, p, root, decode=0):
        """decode limits the threads of each decoder, which saves memory when several look at once."""
        self.decode = decode
        k = LONG / max(p["width"], p["height"])
        self.p = shrink(p, k) if k < 1 and possible(p) else p
        from engine.review import Review

        self.review = Review(self.p, root)
        self.root, self.frames, self.renderers, self.readers = root, {}, {}, {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for r in self.renderers.values():
            r.close()
        for r in self.readers.values():
            r.file.close()

    def renderer(self, path=None):
        if path not in self.renderers:
            self.renderers[path] = Renderer(without(self.p, path) if path else self.p, self.root, self.decode).borrow(self.readers)
        return self.renderers[path]

    def forget(self, path):
        """Free the pictures and decoders of a question that has its answer."""
        self.frames = {k: v for k, v in self.frames.items() if k[1] != path}
        if path in self.renderers:
            self.renderers.pop(path).close()

    def frame(self, t, path=None):
        key = round(t, 6), path
        if key not in self.frames:
            if not path and self.review.folder and self.p.get("samples", 1) == 1:
                a = self.review.sample(self.renderer(), t, self.p["fps"])
            else:
                a = self.renderer(path).frame(t)
            self.frames[key] = a[:, :, :3].astype(np.int16) * (a[:, :, 3:] > 0)
        return self.frames[key]

    def changed(self, t, path):
        """Where the picture differs because of the clip."""
        return np.abs(self.frame(t) - self.frame(t, path)).max(axis=2) > LEVEL

    def outline(self, t, path):
        """(share of the clip's own pixels inside the canvas, share of the canvas they cover).

        Measured before tilt. None for layers without a shape of their own, () for one
        that is transparent at this time."""
        k, *rest = path
        c = self.p["clips"][k]
        if rest or c["kind"] == "adjust":
            return None
        r, w, h = self.renderer(), self.p["width"], self.p["height"]
        local = t - c["at"] + c["offset"]
        now = animated(c, local)
        tile = r.tile(now, local, t, w, h)
        if tile is None:
            return ()
        alpha, x0, y0 = tile.img[:, :, 3], tile.x, tile.y
        if edges(now, local):
            transition(tile.straight().img, now, local, w, h)  # Moves, fades and scales now
        if now.get("opacity", 1) <= 0.02:
            return ()
        step = max(1, int(np.sqrt(alpha.size / 20000)))
        ys, xs = np.nonzero(alpha[::step, ::step] > LEVEL)
        if not len(xs):
            return ()
        mat = placement(now, w, h)
        x, y = mat[:, :2] @ np.vstack([xs * step + x0, ys * step + y0]) + mat[:, 2:]
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        area = len(xs) * step * step * abs(np.linalg.det(mat[:, :2])) / (w * h)
        return float(inside.mean()), float(area * inside.mean())

    def moment(self, t, path):
        """What a viewer sees of one clip at one time."""
        t = min(max(0.0, t), max(0.0, duration(self.p) - 0.5 / self.p["fps"]))
        share = float(self.changed(t, path).mean())
        out = dict(t=round(t, 3), share=round(share, 5))
        shape = self.outline(t, path)
        if shape == ():
            out.update(inside=0.0, visible=0.0)
        elif shape:
            inside, area = shape
            out["inside"] = round(inside, 3)
            # Pixels of the clip that reach the viewer, out of all that it has
            out["visible"] = round(min(1.0, share / area) * inside, 3) if area > 1e-6 else 0.0
        return out

    def reason(self, t, path):
        """Why nothing of a clip is seen at a time."""
        shape = self.outline(t, path)
        if shape is None:
            return "it changes nothing in the picture"
        if shape == ():
            return "it is transparent"
        if shape[0] < 0.005:
            return "it is outside the canvas"
        above = self.above(t, path[0])
        if above:
            return "it is behind " + ", ".join(above)
        return "it looks like what is under it"

    def above(self, t, name):
        """Clips whose removal lets more of this one through, nearest the viewer first."""
        order = [k for k, _ in self.renderer().order]
        rows = [
            k for k in order[order.index(name) + 1 :]
            if self.p["clips"][k]["at"] <= t < self.p["clips"][k]["at"] + self.p["clips"][k]["dur"]
        ] if name in order else []  # fmt: skip
        out = []
        for k in rows[-8:][::-1]:
            with Look(without(self.p, (k,)), self.root) as other:
                if other.changed(t, (name,)).mean() > self.changed(t, (name,)).mean() + LEAST:
                    out.append(k)
        return out


def times(a, b, n):
    """n moments spread over a range, never exactly on an edge."""
    return [a + (b - a) * (i + 0.5) / n for i in range(n)]


def find(look, name, a=0.0, b=1e18, dense=48, quick=False):
    """The first clear sight of something between a and b, or the reason why there is none.

    A few moments are tried first, and quick is content with the first one that shows it. Only when nothing is seen are more pictures drawn.
    What cannot be seen may still be heard, such as a speaker under cutaway pictures."""
    rows = places(look.p, name, a, b)
    if not rows:
        return dict(seen=False, why="it is not on a visible track in this time")
    pictures = [r for r in rows if not r[3]]
    if not pictures:
        return heard(look.p, look.root, rows)
    r = sight(look, pictures, dense, quick)
    for path, *_ in pictures:
        look.forget(path)
    if r["seen"]:
        return r
    voice = heard(look.p, look.root, rows)
    return dict(voice, how="heard only", picture=r["why"]) if voice["seen"] else r


def sight(look, rows, dense, quick=False):
    best = None
    for n in (5, dense):
        for path, s, e, sound in rows:
            if sound:
                continue
            if n > 5 and (e - s) * look.p["fps"] <= 5:
                continue
            # Not more pictures than the clip has frames
            moments = times(s, e, min(n, max(5, round((e - s) * look.p["fps"]))))
            for t in sorted(moments, key=lambda t: abs(t - (s + e) / 2)) if quick and n == 5 else moments:
                share = float(look.changed(t, path).mean())
                if best is None or share > best["share"]:
                    best = dict(share=share, at=round(t, 3), clip="/".join(path), path=path)
                if (n > 5 or quick) and share >= LEAST:
                    break
        if best and best["share"] >= LEAST:
            break
    path = best.pop("path")
    best["share"] = round(best["share"], 5)
    if best["share"] >= LEAST:
        return dict(seen=True, **best)
    return dict(seen=False, why=look.reason(best["at"], path), **best)


def heard(p, root, rows):
    """Whether a clip that only has sound can be heard."""
    from engine.audio import audible
    from .quality import sound_checks

    why = "it is muted, or another track is on solo"
    for path, s, e, _ in rows:
        q = p
        for k in path[:-1]:
            q = q["clips"][k]["sequence"]
        c = q["clips"][path[-1]]
        if not audible(q, c):
            continue
        if len(path) > 1:
            s, e = c["at"], c["at"] + c["dur"]
        _, stats = sound_checks({**q, "clips": {path[-1]: c}}, root, s, min(e, s + 60))
        if stats.get("peak", 0) > 0.003:
            return dict(seen=True, clip="/".join(path), peak=stats["peak"], at=round(s, 3))
        why = "it is silent"
    return dict(seen=False, why=why, clip="/".join(rows[0][0]))


def part_of(look, row):
    """How much of something is visible while it is wanted. For the goal 'visible'."""
    a = row.get("from", 0.0)
    b = min(row.get("to", 1e18), duration(look.p))
    rows = [r for r in places(look.p, row["id"], a, b) if not r[3]]
    if not rows or b <= a:
        return dict(part=0.0, area=0.0, at=round(a, 3), why="it is not on a visible track in this time")
    if "from" not in row and "to" not in row:  # As long as it is there
        a, b = min(r[1] for r in rows), max(r[2] for r in rows)
    least = None
    for t in times(a, b, 9):
        now = dict(part=0.0, area=0.0, at=round(t, 3), why="it is absent")
        for path, s, e, _ in rows:
            if s <= t < e:
                m = look.moment(t, path)
                part = m.get("visible", 1.0 if m["share"] >= LEAST else 0.0)
                if part >= now["part"]:
                    now = dict(part=part, area=m["share"], at=m["t"])
                    if part < 0.9:
                        now["why"] = look.reason(t, path) if m["share"] < LEAST else "part of it is cut off or covered"
        if least is None or (now["part"], now["area"]) < (least["part"], least["area"]):
            least = now
    for path, *_ in rows:
        look.forget(path)
    return least


def survey(p, root, names=None, a=0.0, b=None, n=9):
    """INSPECT visibility: every picture clip over time, with the reason when it is unseen."""
    b = duration(p) if b is None else min(b, duration(p))
    out = {}
    with Look(p, root) as look:
        order = [k for k, _ in look.renderer().order]
        for k in names or order:
            rows = [r for r in places(look.p, k, a, b) if not r[3]]
            if not rows:
                out[k] = dict(state="absent", why="it is not on a visible track in this time")
                continue
            path, s, e, _ = rows[0]
            seen = [look.moment(t, path) for t in times(s, e, n)]
            top = max(r["share"] for r in seen)
            row = dict(
                state="visible" if top >= LEAST else "unseen",
                seen_in=round(sum(r["share"] >= LEAST for r in seen) / len(seen), 3),
                largest_share=top,
            )
            parts = [r["visible"] for r in seen if "visible" in r]
            if parts:
                row.update(least_visible=min(parts), least_inside=min(r["inside"] for r in seen))
            if top < LEAST:
                row["why"] = look.reason(seen[len(seen) // 2]["t"], path)
            elif parts and min(parts) < 0.9:
                worst = min(seen, key=lambda r: r["visible"])
                above = look.above(worst["t"], path[0]) if len(path) == 1 else []
                if above:
                    row["covered_by"] = above
            out[k] = dict(row, samples=seen)
    return dict(
        start=a,
        end=b,
        clips=out,
        method="measured: the picture with and without each clip",
        limits=f"{n} moments per clip, at most {LONG} pixels wide. visible compares what is seen "
        "with the clip's own shape before tilt",
    )
