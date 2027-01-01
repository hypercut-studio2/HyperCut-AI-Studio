"""What the two helpers do that finish a film.

    Effects    corrects colour where it is needed, cuts out the subjects of photos, and puts a few
               effects and plays with time on the music
    Precision  puts every cut, title and effect on the frame closest to the beat, looks at every single
               picture around the cuts, takes away clicks, and proves it with numbers

Both come after the others. Effects waits until the shots lie there, Precision until everybody has
finished. Neither of them touches what a person made. They only suggest, with commands that would help."""

from engine import team
from engine.model import duration
from . import sync
from .helpers import Member, main_row, seen, t

LEVEL = dict(calm=0, normal=1, fast=2)  # How many effects suit the mood when nobody has asked for any
FEW = dict(calm=1, normal=2, fast=4)  # Photos whose subject steps out
CLEAR = dict(share=(0.05, 0.62), whole=0.8, sure=0.62)


def plural(n, one, many=None):
    return f"{n} {one if n == 1 else many or one + 's'}"


class Finisher(Member):
    def shots(self, p, talk=()):
        """The footage and photos that Shots has laid on the main row, in order."""
        row = main_row(p)
        rows = [k for k, c in p["clips"].items() if c.get("by") == "shots" and c["track"] == row and k not in talk]
        return sorted(rows, key=lambda k: p["clips"][k]["at"])

    def talking(self):
        """Clips in which somebody speaks. Their time and their cuts belong to the words."""
        told = self.crew.learn("outline", "shots", self) or {}
        return {s.get("clip") for s in told.get("scenes", []) if s["kind"] == "talk"} - {None}

    def sound(self):
        """The exact beat of the music that lies on the timeline, or None."""
        self.crew.learn("playing", "sound", self)
        p = self.look()
        try:
            k = sync.music(p)
            if p["tracks"][p["clips"][k]["track"]]["type"] != "audio":
                return None  # Only what the cameras recorded
            self.crew.ear(p["assets"][p["clips"][k]["asset"]]).result()  # In the queue of the ears, not beside it
            found = sync.heard(p, self.root)
            return found if len(found["beats"]) > 1 else None  # A single tone or the sea has no beat
        except Exception:  # No sound, or one that nobody can read. Then there is nothing to follow
            return None


# ---------------------------------------------------------------- effects


class Effects(Finisher):
    def work(self):
        crew, wish = self.crew, self.crew.wish
        self.tidy()
        self.show("Waits for the shots", "waiting", row=main_row(self.look()) or "V1", time=0)
        crew.learn("placed", "shots", self)
        from .helpers import aims

        pace, talk = aims(crew, self.look())["pace"], self.talking()
        self.colour()
        if wish.get("look"):
            self.change(lambda p: [] if "fx-all" in p["clips"] or not p["clips"] else [["FX", "add", "all", wish["look"], "AMOUNT", "0.7"]])
        level = 0 if wish.get("effects") is False else LEVEL[pace] + (wish.get("effects") == "more")
        self.done = []
        if wish.get("effects") is not False:
            self.photos(pace, talk)
            self.asked(wish.get("named", []), talk)
            self.moments(level, talk)
        crew.tell("styled")
        if self.done:
            self.say("On the music: " + ", ".join(dict.fromkeys(self.done)), clip=self.first, time=self.look()["clips"].get(self.first, {}).get("at", 0))
        elif wish.get("effects") is False:
            self.say("No effects, as you wished. I only looked after the colours", None)

    # Colour

    def colour(self):
        """Measure every shot, correct what is needed, and bring the shots closer together."""
        from perception import colour

        p = self.look()
        own = [k for k, c in p["clips"].items() if c.get("by") == "shots" and c["kind"] == "clip"]
        theirs = [k for _, _, k in seen(p, own=False) if p["clips"][k]["kind"] == "clip" and not any(f in p["clips"][k] for f in colour.KNOBS)][:12]
        state, found = {}, {}
        for i, k in enumerate([*own, *theirs]):
            self.show(f"Measures the colours of {k}", step=i, of=len(own) + len(theirs), clip=k)
            try:
                rows = colour.samples(p, self.root, [k]).get(k)
                if rows and not colour.drawn(rows):  # Screens and slides stay as somebody has made them
                    found[k], values = colour.improved(rows)
                    state[k] = colour.pixels(rows), values
            except Exception:
                continue  # A picture that cannot be read shows its fault elsewhere
        mine = {k: state[k] for k in own if k in state}
        colour.agreed({k: (p["clips"][k]["asset"], found[k], v) for k, (_, v) in mine.items()})
        for k, more in colour.even(mine).items():
            merged = {**mine[k][1], **{f: mine[k][1].get(f, 0) + v for f, v in more.items()}}
            mine[k] = mine[k][0], colour.tidy({f: min(colour.KNOBS[f][1], max(colour.KNOBS[f][0], v)) for f, v in merged.items()})
        fixes = {k: v for k, (_, v) in mine.items() if v}
        if fixes:
            self.show("Corrects the colours", "editing", clip=next(iter(fixes)))
            r = self.change(lambda q: [["SET", k, *(x for f, v in fix.items() for x in (f.upper(), t(v)))] for k, fix in fixes.items() if q["clips"].get(k, {}).get("by") == "shots"])
            if r:
                said = {colour.SAID[f] for k in fixes for f in found.get(k, ())}
                self.say(f"Corrected the colour of {plural(len(fixes), 'shot')}" + (": " + ", ".join(sorted(said)[:4]) if said else ", so that they fit together better"), clip=next(iter(fixes)))
        for k in theirs:
            if found.get(k) and state[k][1] and " " not in k:
                self.say(f"Your {k} has {self.named_faults(found[k])}", "you", clip=k, time=p["clips"][k]["at"], script=f"COLOR auto {k}")

    def named_faults(self, faults):
        from perception import colour

        rows = [colour.SAID[f] for f in faults]
        adjective = [r for r in rows if r.startswith(("too", "flat"))]
        noun = [r for r in rows if r not in adjective]
        return " and ".join([*(["a picture that is " + " and ".join(adjective)] if adjective else []), *noun])

    # Photos

    def photos(self, pace, talk):
        """Let the subject of a photo step out, when it stands out clearly enough."""
        import cv2 as cv

        from perception import subject

        p = self.look()
        stills = [k for k in self.shots(p, talk) if p["assets"].get(p["clips"][k].get("asset"), {}).get("still")]
        wanted = "cutout" in self.crew.wish.get("named", [])
        if not stills or subject.model_path("u2netp.onnx", self.root) is None:
            if wanted:
                self.say("There is no photo to cut out" if not stills else "The model that finds a subject is not on this computer, so nothing is cut out", "you")
            return
        rows = []
        for i, k in enumerate(stills[:12]):
            self.show(f"Looks for the subject of {k}", step=i, of=min(12, len(stills)), clip=k)
            picture = cv.imread(str(self.root / p["assets"][p["clips"][k]["asset"]]["path"]), cv.IMREAD_COLOR)
            if picture is None:
                continue
            f = min(1.0, 720 / max(picture.shape[:2]))
            small = cv.cvtColor(cv.resize(picture, None, fx=f, fy=f, interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
            m = subject.clear(subject.outline(small, self.root))
            if CLEAR["share"][0] < m["share"] < CLEAR["share"][1] and m["whole"] >= CLEAR["whole"] and m["sure"] >= CLEAR["sure"]:
                rows.append((m["sure"] * m["whole"], k))
        chosen = {k for _, k in sorted(rows, reverse=True)[: len(stills) if wanted else FEW[pace]]}
        how = {"calm": ("shadow", "1.08"), "normal": ("shadow", "1.12"), "fast": ("sticker", "1.18")}[pace]
        n = 0
        for k in [k for k in stills if k in chosen]:
            self.show(f"Cuts out the subject of {k}", "editing", clip=k)

            def make(q, k=k):
                c = q["clips"].get(k)
                if not c or c.get("by") != "shots" or f"{k}-pop" in q["clips"]:
                    return []
                return [*([["KEYFRAME", "clear", f"{k}.scale"]] if "scale" in c["keys"] else []), ["POPOUT", k, "STYLE", how[0], "ZOOM", how[1]]]

            n += bool(self.change(make))
        if n:
            self.say(f"The subject steps out of {plural(n, 'photo')}", clip=next(k for k in stills if k in chosen))

    # On the music

    def free(self, p, talk):
        """Shots that can take an effect: footage or photos without a title over them and without effects."""
        texts = [(c["at"], c["at"] + c["dur"]) for c in p["clips"].values() if c["kind"] in ("text", "neon")]
        out = []
        for k in self.shots(p, talk):
            c = p["clips"][k]
            if c.get("fx") or c.get("plays") or "remap" in c or c.get("cutout") or any(a < c["at"] + c["dur"] - 0.05 and b > c["at"] + 0.05 for a, b in texts):
                continue
            out.append(k)
        return out

    def footage(self, p, k):
        c = p["clips"][k]
        return c["kind"] == "clip" and not p["assets"][c["asset"]]["still"]

    def lively(self, p, k):
        """How much moves in a shot, 0 to about 1."""
        try:
            data, a, b = self.facts(p, k)
            rows = [w["energy"] for w in (data or {}).get("motion", []) if a <= w["t"] <= b]
            return min(1.5, sum(rows) / len(rows)) if rows else 0.0
        except Exception:
            return 0.0

    def put(self, name, k, make):
        """Add one thing to one shot, if the shot still belongs to the team."""
        r = self.change(lambda p: make(p) if p["clips"].get(k, {}).get("by") == "shots" else [])
        if r:
            self.first = getattr(self, "first", None) or k
            self.done.append(name)
        return bool(r)

    def back_and_on(self, k, end, long):
        """The shot runs back and shoots forward again, and arrives exactly at a moment of the music."""

        def make(p):
            c = p["clips"][k]
            at = end - long - c["at"]
            if at < 0.25 or not self.footage(p, k):
                return []
            quiet = [["SET", k, "MUTE", "on"]] if p["assets"][c["asset"]].get("audio") and not c.get("mute") else []
            return [["TIME", "add", k, "rewind", "AT", t(at), "FOR", t(min(long, c["dur"] - at))], *quiet]

        self.show(f"Lets {k} run back and forward again", "editing", clip=k, time=end - long)
        return self.put("one shot runs back and forward again", k, make)

    def asked(self, names, talk):
        """Effects that the wish names."""
        from engine import fx, timeplay

        for name in names:
            p = self.look()
            if name == "cutout" or not p["clips"]:
                continue
            self.show(f"Adds {name.replace('-', ' ')}", "editing", row=main_row(p) or "V1", time=0)
            if name in timeplay.PLAYS:
                own = [k for k in self.free(p, talk) if self.footage(p, k) and p["clips"][k]["dur"] >= 0.7]
                own = sorted(own, key=lambda k: -(0.4 + self.lively(p, k)) * min(1.0, p["clips"][k]["dur"] / 1.6))[: 2 if name != "velocity" else 4]
                went = 0
                for k in own:
                    d, long, at = p["clips"][k]["dur"], timeplay.PLAYS[name]["long"], []
                    if long:  # A rewind arrives with the cut, which lies on the beat. Everything else sits in the middle
                        long = min(long, 0.55 * d)
                        at = ["AT", t((d - long) * (1.0 if name == "rewind" else 0.55)), "FOR", t(long)]
                    went += self.put(name.replace("-", " "), k, lambda q, k=k, at=at: [["TIME", "add", k, name, *at], *([["SET", k, "MUTE", "on"]] if q["assets"][q["clips"][k]["asset"]].get("audio") else [])])
                if not went:
                    self.say(f"There is no shot that {name.replace('-', ' ')} suits" + (f": {self.refused['error'][:120]}" if own and self.refused else ""), "you")
            elif name in fx.ALL:
                extra = ["HITS", "beat"] if fx.ALL[name].group == "beat" and self.beat(p) else []
                if fx.ALL[name].group == "subject":
                    for k in self.free(p, talk)[:2]:
                        self.put(name.replace("-", " "), k, lambda q, k=k: [["FX", "add", k, name]])
                    continue
                r = self.change(lambda q: [["FX", "add", "all", name, "AMOUNT", "0.45", *extra]])
                if r:
                    self.done.append(name.replace("-", " "))
                    self.first = getattr(self, "first", None) or next(iter(self.shots(p)), None)
                elif self.refused:
                    self.say(f"{name} did not go in: {self.refused['error'][:120]}", "you")

    def beat(self, p):
        if not hasattr(self, "_beat"):
            self.show("Listens for the exact beat", row=next((k for k in p["tracks"] if p["tracks"][k]["type"] == "audio"), "A1"), time=0)
            self._beat = self.sound()
        return self._beat if self._beat and len(self._beat["beats"]) > 3 else None

    def moments(self, level, talk):
        """A few effects where the music asks for them. The more restless the film, the more of them."""
        p = self.look()
        if level < 1 or not self.shots(p, talk):
            return
        beat = self.beat(p)
        if not beat:
            return
        song = self.crew.learn("music", "sound", self) or {}
        end, long = duration(p), beat["beat"]
        own = self.free(p, talk)
        cuts = {k: p["clips"][k]["at"] for k in own if p["clips"][k]["at"] > 0.3}
        rise = song.get("rise")
        near = lambda x: sync.nearest(beat["beats"], x)  # noqa: E731
        hits = [h for h in beat["hits"] if 1.0 < h[0] < end - 0.4]
        if rise and 1.5 < rise < end - 1:
            top = near(rise)
            before = next((k for k in own if p["clips"][k]["at"] < top - 0.6 and abs(p["clips"][k]["at"] + p["clips"][k]["dur"] - top) < 0.2), None)
            after = next((k for k in own if abs(p["clips"][k]["at"] - top) < 0.2), None)
            if before:
                self.back_and_on(before, p["clips"][before]["at"] + p["clips"][before]["dur"], min(1.1, max(0.6, 2 * long)))
            if after:
                self.show("Marks the moment when the music opens up", "editing", clip=after)
                self.put("a jump closer when the music opens up", after, lambda q: [["FX", "add", after, "punch", "AMOUNT", "0.6", "HITS", "0"], *([["FX", "add", after, "flash", "AMOUNT", "0.35", "HITS", "0"]] if level > 1 else [])])
        elif level == 1 and cuts:  # No rise, so the strongest hit at a cut gets a small accent
            strong = lambda x: max((h[1] for h in hits if abs(h[0] - x) < 0.08), default=0)  # noqa: E731
            k = max(cuts, key=lambda k: strong(cuts[k]))
            if strong(cuts[k]) > 0.5:
                self.put("a jump closer on the strongest hit", k, lambda q: [["FX", "add", k, "punch", "AMOUNT", "0.4", "HITS", "0"]])
        if level < 2:
            return
        p = self.look()
        rest = [k for k in self.free(p, talk) if self.footage(p, k) and p["clips"][k]["dur"] >= 1.9 * long]
        rest = sorted(rest, key=lambda k: -self.lively(p, k))
        for k in rest[: max(1, len(self.shots(p)) // 5) * (level - 1)]:
            self.show(f"Lets {k} go with the beat", "editing", clip=k)
            self.put("speed that follows the beat", k, lambda q, k=k: [["TIME", "add", k, "velocity", "AMOUNT", "0.55"], *([["SET", k, "MUTE", "on"]] if q["assets"][q["clips"][k]["asset"]].get("audio") else [])])
        p = self.look()
        accents = ["shake-hit", "rgb-hit", "zoom-steps", "light-hit"] if level > 2 else ["shake-hit", "rgb-hit"]
        rest = [k for k in self.free(p, talk) if p["clips"][k]["at"] > 1]
        for i, k in enumerate(rest[1 :: 3 if level == 2 else 2][: 2 * level]):
            name = accents[i % len(accents)]
            self.show(f"Puts {name.replace('-', ' ')} on {k}", "editing", clip=k)
            self.put("small jolts and split colours on hits", k, lambda q, k=k, name=name: [["FX", "add", k, name, "AMOUNT", "0.4", "HITS", "beat"]])
        if level > 2:
            p = self.look()
            rest = [k for k in self.free(p, talk) if self.footage(p, k)]
            if rest:
                k = max(rest, key=lambda k: self.lively(p, k))
                self.put("one shot with an echo", k, lambda q: [["FX", "add", k, "echo", "AMOUNT", "0.6"]])

    def correct(self, asked):
        """Take off what Check does not like."""
        k = asked.get("clip")
        self.show(f"Corrects {k}", "editing", clip=k)

        def make(p):
            c = p["clips"].get(k, {})
            if c.get("by") not in ("shots", "effects"):
                return []
            if asked["check"] in ("flashing", "black_frames", "odd_frames"):
                return [["FX", "remove", k, r["name"]] for r in c.get("fx", []) if r["name"] in ("flash", "negative-hit", "strobe", "glitch-hit")]
            if asked["check"] == "frozen_frames" and c.get("plays"):
                return [["TIME", "off", k]]
            return []

        return self.change(make)


# ---------------------------------------------------------------- precision


class Precision(Finisher):
    def work(self):
        crew = self.crew
        self.show("Waits until everything lies there", "waiting", part="exact")
        for name, source in (("placed", "shots"), ("styled", "effects"), ("cut", "cutout"), ("done-titles", "titles"), ("looked", "check")):
            crew.learn(name, source, self)
        self.show("Listens to the music in steps of a millisecond", row="A1", time=0)
        self.beat = self.sound()
        self.holes()
        before, after, moved = self.align()
        self.seams()
        self.edges()
        self.numbers = dict(before=before, after=after, moved=moved)
        self.report(before, after, moved)
        crew.tell("exact", after)

    def team_edges(self, p, talk=()):
        """Clips whose beginning the team may move: their own, and only against a shot of their own."""
        out = []
        for e in sync.edges(p):
            c = p["clips"][e["clip"]]
            left = p["clips"].get(e["left"]) if e["left"] else None
            if c.get("by") in team.SEATS and (left is None or left.get("by") in team.SEATS) and e["clip"] not in talk and e["left"] not in talk:
                out.append(e["clip"])
        return list(dict.fromkeys(out))

    def table(self, p, only=None):
        rows = sync.table(p, self.beat, only=only) if only is None or only else []
        reach = max(sync.WITHIN, 0.26 * self.beat["beat"])
        return [r for r in rows if abs(r["off_ms"]) <= 1000 * reach]  # A title in the middle of a bar is meant

    def align(self):
        """Put everything of the team on the frame closest to the beat, and measure before and after."""
        if not self.beat or len(self.beat["beats"]) < 2:
            return None, None, 0
        talk = self.talking()
        p = self.look()
        only = set(self.team_edges(p, talk))
        before = sync.summary(p, self.table(p, only))
        if not only:
            return before, before, 0
        self.show(f"Measures {plural(len(only), 'edge')} against the beat", part="exact")
        r = self.change(lambda q: [["SYNC", "fix", *self.team_edges(q, talk)]] if self.team_edges(q, talk) else [])
        moved = len(r["results"][0]["moved"]) if r else 0
        words = lambda q: [k for k in self.team_edges(q, talk) if q["clips"][k]["kind"] in ("text", "neon")]  # noqa: E731
        more = self.change(lambda q: [["SYNC", "fix", *words(q), "WITHIN", t(0.45 * self.beat["beat"])]] if words(q) else [])  # Words may come a little later
        moved += len(more["results"][0]["moved"]) if more else 0
        if r:
            for m in r["results"][0]["moved"][:6]:
                self.show(f"Moves {m['clip']} by {m['off_ms'] - m['was_ms']:+.0f} ms", "editing", clip=m["clip"])
        elif self.refused:
            self.say(f"The cuts stay where they are: {self.refused['error'][:140]}", "you")
        if not self.look().get("pulse"):  # So that beat:N and snapping on the page mean the exact beat
            self.change(lambda q: [] if q.get("beats") else [["SYNC", "beats"]])
        p = self.look()
        self.beat = self.sound() or self.beat
        return before, sync.summary(p, self.table(p, set(self.team_edges(p, talk)))), moved

    def holes(self):
        """Close holes of a few pictures between shots."""
        from perception import detail

        p, closed = self.look(), 0
        for x, y, left, right, n in detail.holes(p, 0, duration(p)):
            line = detail.closing(p, left, right, y - x)
            other = ["CLIP", "nudge", right, "start", "BY", f"{-1000 * (y - x):.3f}ms"]
            done = False
            for a in (line, other):
                k = a[2]
                if not done and p["clips"][k].get("by") in team.SEATS:
                    self.show(f"Closes a hole of {plural(n, 'picture')}", "editing", clip=k)
                    done = bool(self.change(lambda q, a=a, k=k: [a] if q["clips"].get(k, {}).get("by") in team.SEATS else []))
            closed += done
            if not done and " " not in left + right:
                self.say(f"There is a hole of {plural(n, 'picture')} between {left} and {right}", "you", clip=right, time=round(x, 3), script=" ".join(line))
        if closed:
            self.say(f"Closed {plural(closed, 'hole')} between the shots")

    def seams(self):
        """Look at every single picture around the cuts."""
        from perception import detail

        p = self.look()
        cuts = [e for e in sync.edges(p) if e["what"] == "cut" and p["clips"][e["clip"]]["kind"] == "clip"][:80]
        self.looked, self.strays = 0, []
        if not cuts:
            return
        for i, (e, bad, n) in enumerate(detail.seams(p, self.root, cuts)):
            self.show(f"Looks at every picture around {e['clip']}", step=i, of=len(cuts), clip=e["clip"], time=e["at"])
            self.looked += n
            if bad is None:
                continue
            k = e["clip"] if bad > 0 else e["left"]
            by = p["clips"].get(k, {}).get("by")
            if not k or p["clips"][k]["kind"] != "clip":
                continue
            step = f"{abs(bad)}f" if bad > 0 else f"-{abs(bad)}f"
            if by in team.SEATS and self.change(lambda q, k=k, step=step: [["CLIP", "nudge", k, "content", "BY", step]] if q["clips"].get(k, {}).get("by") in team.SEATS else []):
                self.say(f"{plural(abs(bad), 'picture')} of another shot {'was' if abs(bad) == 1 else 'were'} at the {'beginning' if bad > 0 else 'end'} of {k}. {'It is' if abs(bad) == 1 else 'They are'} gone", clip=k, time=round(e["at"], 3))
            elif by not in team.SEATS and " " not in k:
                self.strays.append(k)
                self.say(f"{plural(abs(bad), 'picture')} of another shot {'is' if abs(bad) == 1 else 'are'} at the {'beginning' if bad > 0 else 'end'} of your {k}", "you", clip=k, time=round(e["at"], 3), script=f"CLIP nudge {k} content BY {step}")

    def edges(self):
        """Sounds that begin or stop in the middle of a wave get a fade that nobody hears."""
        from perception import detail

        p = self.look()
        self.show("Listens to the edges of every sound", part="sound")
        rows = detail.clicks(p, self.root, 0, duration(p))
        self.clicks = 0
        for r in rows[:40]:
            field = "FADEOUT" if r["side"] == "end" else "FADEIN"
            self.clicks += bool(self.change(lambda q, r=r, field=field: [["SET", r["clip"], field, "0.005"]] if r["clip"] in q["clips"] and not q["clips"][r["clip"]].get(field.lower()) else []))

    def report(self, before, after, moved):
        p = self.look()
        frame = 1000 / p["fps"]
        parts = []
        if after and after["edges"]:
            n, on = after["edges"], after["on_the_beat"]
            parts.append(f"{'All ' + str(n) if on == n and n > 1 else f'{on} of {n}'} cuts and titles lie on the beat, {after['largest_ms']:.0f} ms away at the most" + (f", before it was {before['largest_ms']:.0f} ms" if moved and before.get("largest_ms", 0) > after["largest_ms"] + 1 else ""))
        elif self.beat is None:
            parts.append("There is no music with a beat, so I only looked at the pictures and the edges")
        if getattr(self, "looked", 0):
            parts.append(f"{self.looked} single pictures looked at")
        if getattr(self, "clicks", 0):
            parts.append(f"{plural(self.clicks, 'click')} taken away")
        if parts:
            self.say(". ".join(parts), None)
        if after and after["edges"] > 2 and p["fps"] < 50 and after["largest_ms"] > 10 and self.crew.wish.get("pace") != "calm":
            self.say(f"A picture lasts {frame:.0f} ms at {p['fps']:g} pictures a second, so more is not possible. With 60 it is 8 ms at the most, and the export takes about twice as long", "you", script="PROJECT rate 60fps\nSYNC fix")
        if self.beat:
            theirs = [r for r in self.table(p) if p["clips"][r["clip"]].get("by") not in team.SEATS and abs(r["off_ms"]) > frame / 2 + 1 and not sync.exact(r) and " " not in r["clip"]]
            if theirs:
                names = list(dict.fromkeys(r["clip"] for r in theirs))[:20]
                worst = max(abs(r["off_ms"]) for r in theirs)
                self.say(f"{plural(len(theirs), 'of your cuts and titles is', 'of your cuts and titles are')} beside the beat, up to {worst:.0f} ms", "you", clip=names[0], time=round(theirs[0]["at"], 3), script="SYNC fix " + " ".join(names))

    def correct(self, asked):
        """Somebody has corrected something since, so the edges are put right once more."""
        self.show("Checks the beat once more", part="exact")
        _, after, moved = self.align()
        if after:
            self.crew.tell("exact", after)
        return bool(moved)
