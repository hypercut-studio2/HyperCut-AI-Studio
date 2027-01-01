"""Cutout, the seventh helper: it cuts eyes, people and backgrounds out exactly and puts effects inside or behind them.

It only works when the wish asks for it, because following an outline through every picture takes time. "Fire in the
eyes", "dark background", "glowing outline around the person" or "title behind the person" are enough. It looks for the
shots in which that is seen best, measures them, and says what it was not sure about."""

import cv2 as cv
import numpy as np

from engine.model import source
from .finish import Finisher, plural
from .helpers import main_row, seen

SHOTS = dict(eyes=2, person=2, background=3)  # How many shots get it, the best ones first
SAID = {
    "flames": "flames", "darkness": "darkness", "veins": "red veins", "lightning": "lightning", "laser": "laser beams", "shining": "light", "galaxy": "a galaxy", "ice": "ice", "lava": "lava",
    "black-smoke": "black smoke", "sparks": "sparks", "neon-line": "a neon line", "outline-waves": "waves around the outline", "dust-away": "dust", "recolour": "another colour", "wavy": "waves", "noir": "black and white",
}  # fmt: skip


class Cutter(Finisher):
    def work(self):
        crew = self.crew
        self.tidy()
        wishes = [] if crew.wish.get("effects") is False else crew.wish.get("cuts", [])
        behind = bool(crew.wish.get("behind"))
        if not wishes and not behind:
            crew.idle.add(self.k)
            self.show("Has nothing to cut out", "ready", row=main_row(self.look()) or "V1", time=0)
            crew.tell("cut")
            return
        self.show("Waits for the shots", "waiting", row=main_row(self.look()) or "V1", time=0)
        crew.learn("placed", "shots", self)
        self.done, self.seen_ = [], {}
        for w in wishes:
            self.one(w)
        if behind:
            crew.learn("done-titles", "titles", self)
            self.behind()
        crew.tell("cut")
        if self.done:
            self.say("Cut out exactly: " + "; ".join(self.done), clip=self.first, time=self.look()["clips"].get(self.first, {}).get("at", 0))

    # Which shots

    def own(self, p):
        """Shots of the team with a picture that can be cut out, and those of the person."""
        good = lambda k: p["clips"][k]["kind"] == "clip" and p["assets"][p["clips"][k]["asset"]]["width"] and not p["clips"][k].get("cutout")  # noqa: E731
        return [k for k in self.shots(p) if good(k)], [k for _, _, k in seen(p, own=False) if good(k) and " " not in k]

    def look_at(self, p, k, target):
        """How well something can be seen in a shot: its size as a share of the width, 0 when it is not there."""
        from perception import cutout, eyes, follow

        c = p["clips"][k]
        info = p["assets"][c["asset"]]
        key = target, info["path"], round(c["in"], 2), round(c["offset"], 2), round(c["dur"], 2)
        if key in self.seen_:
            return self.seen_[key]
        sizes = []
        for u in (0.5,) if info["still"] else (0.15, 0.5, 0.85):
            self.breathe()
            second = 0.0 if info["still"] else max(0.0, float(source(c, c["offset"] + u * c["dur"])) - info.get("video_start", 0))
            rgb = next((im for _, im in cutout.pictures(self.root / info["path"], second, None if info["still"] else second + 0.6, 960)), None)
            if rgb is None:
                continue
            size = 0.0
            if target == "eyes":
                for pair in eyes.pairs(rgb)[:2]:
                    (one, sure), (two, fine) = follow.both(rgb, pair)
                    if max(sure, fine) > 0.5 and eyes.agree(one, two) > 0.6:
                        size = 2 * one[eyes.HALF] / rgb.shape[1]
                        break
            else:
                box = cutout.person(rgb, self.root)
                size = 0.0 if box is None else ((box[1] - box[0]) * (box[3] - box[2]) / rgb.shape[0] / rgb.shape[1]) ** 0.5
            sizes.append(size)
        self.seen_[key] = float(np.mean(sizes)) if sum(s > 0 for s in sizes) * 2 > len(sizes) else 0.0
        return self.seen_[key]

    def best(self, p, target, count):
        mine, theirs = self.own(p)
        rows, wide = [], 0.0
        for i, k in enumerate(mine[:16]):
            self.show(f"Looks for {'eyes' if target == 'eyes' else 'people'} in {k}", step=i, of=min(16, len(mine)), clip=k)
            try:
                size = self.look_at(p, k, target)
            except (OSError, ValueError, cv.error):
                continue
            wide = max(wide, size)
            if size > (0.022 if target == "eyes" else 0.12):
                rows.append((size, k))
        return [k for _, k in sorted(rows, reverse=True)[:count]], theirs, wide

    # One wish

    def one(self, w):
        p, target = self.look(), "eyes" if w["what"] in ("whites", "eyes", "irises") else "person"
        side = "OUT" if w.get("out") else "IN"
        name = SAID.get(w["fx"], w["fx"].replace("-", " "))
        chosen, theirs, wide = self.best(p, target, SHOTS["background" if w.get("out") else target])
        where = {"whites": "in the white of the eyes", "eyes": "in the eyes", "irises": "in the irises"}.get(w["what"], "behind the person" if w.get("out") else "on the person")
        more = [*(["COLOR", w["color"]] if w.get("color") else []), *(["SPEED", str(w["speed"])] if w.get("speed") else [])]
        if not chosen:
            found = next((k for k in theirs[:6] if self.look_at(p, k, target) > 0.02), None) if not self.own(p)[0] else None
            script = f"FX add {found} {w['fx']} {side} {w['what']}" + "".join(" " + x for x in more) if found else None
            if found:
                self.say(f"I can put {name} {where} of your {found}. I leave your own clips to you", "you", clip=found, time=p["clips"][found]["at"], script=script)
            elif target == "eyes":
                self.say(f"I found no eyes that look at the camera and are large enough for {name}." + (" They are only a few pixels wide" if wide else "") + " A close picture of a face is needed", "you")
            else:
                self.say(f"I found nobody for {name} {where}", "you")
            return
        went = []
        for k in chosen:
            if self.measured(k, w["what"]):
                r = self.change(lambda q, k=k: [["CUTOUT", "find", k, w["what"], "AS", self.name(q, k, w["what"]), "QUALITY", self.level], ["FX", "add", k, w["fx"], side, self.name(q, k, w["what"]), "AMOUNT", "0.8", *more]] if q["clips"].get(k, {}).get("by") == "shots" else [])
                if r:
                    went.append(k)
                    self.first = getattr(self, "first", None) or k
                    for note in r["warnings"]:
                        if note.get("code") in ("small_eyes", "unsure", "unsteady", "not_always"):
                            self.say(f"{k}: {note['message']}", "you", clip=k, time=self.look()["clips"][k]["at"])
                elif self.refused:
                    self.say(f"{name} did not go into {k}: {self.refused['error'][:140]}", "you", clip=k)
        if went:
            self.done.append(f"{name} {where} in {plural(len(went), 'shot')}")

    def name(self, p, k, what):
        """A name of its own for each shot, and always the same one."""
        old = next((n for n, a in p.get("cuts", {}).items() if n.startswith(f"{what}-{k}")), None)
        return old or f"{what}-{k}"[:60]

    def measured(self, k, what):
        """Follow the outline through a shot, before anything is saved, so that nobody has to wait for it."""
        from . import cutouts
        from engine.export import Cancelled

        p = self.look()
        c = p["clips"][k]
        pictures = c["dur"] * (p["assets"][c["asset"]].get("fps") or 30)
        self.level = "fine" if what in ("whites", "eyes", "irises") or pictures <= 100 else "fast"
        self.show(f"Cuts out {cutouts.SAID.get(what, what)} in {k}", "editing", clip=k)

        def told(done, total):
            self.show(f"Cuts out {cutouts.SAID.get(what, what)} in {k}", "editing", step=done, of=total, clip=k)

        last = [0]

        def sometimes(done, total):
            if done - last[0] >= 5 or done == total:
                last[0] = done
                told(done, total)

        try:
            cutouts.job(p, ["cutout", "find", k, what, "QUALITY", self.level], self.root, sometimes, self.crew.over.is_set)
            return True
        except Cancelled:
            return False
        except ValueError as exc:
            self.say(f"{k}: {str(exc)[:200]}", "you", clip=k, time=c["at"])
            return False

    # Titles behind people

    def behind(self):
        p = self.look()
        titles = [(k, c) for k, c in p["clips"].items() if c["kind"] in ("text", "neon", "scene") and p["tracks"][c["track"]]["type"] != "audio" and c.get("by") in ("titles", None, "you")]
        mine, _ = self.own(p)
        for k in mine:
            c = p["clips"][k]
            over = [n for n, x in titles if x["at"] < c["at"] + c["dur"] - 0.1 and x["at"] + x["dur"] > c["at"] + 0.1]
            if not over or f"{k}-front" in p["clips"] or self.look_at(p, k, "person") < 0.12 or not self.measured(k, "person"):
                continue
            r = self.change(lambda q, k=k: [["CUTOUT", "find", k, "person", "AS", self.name(q, k, "person"), "QUALITY", self.level], ["CUTOUT", "front", k, self.name(q, k, "person")]] if q["clips"].get(k, {}).get("by") == "shots" else [])
            if r:
                self.first = getattr(self, "first", None) or k
                self.done.append(f"the title stands behind the person in {k}")
                return
        self.say("No title lies over a shot with a person, so nothing could stand in front of it", "you")

    def correct(self, asked):
        """Take off what Check does not like."""
        k = asked.get("clip")
        if asked["check"] not in ("flashing", "odd_frames", "black_frames"):
            return False
        return self.change(lambda p: [["FX", "remove", k, r["name"]] for r in p["clips"].get(k, {}).get("fx", []) if ("in" in r or "out" in r) and p["clips"][k].get("by") == "shots"][:1])
