"""What the first four helpers of HyperCut do in their seats. The two that finish a film are in finish.py.

    Shots    looks at all footage, decides the order and the lengths, and puts the film together
    Titles   writes titles and captions where they can be read
    Sound    chooses music and its beginning, finds speech, and balances everything
    Check    notes the goals, looks for weak footage, measures the result, and asks for corrections

They work at the same time and depend on each other as people do. The cuts follow the beat that
Sound finds, titles wait for the shot under them, and the music is as long as the pictures.
What a person made or changed is never moved, cut or removed."""

import json, math, threading, time
from pathlib import Path

from engine import store, team
from engine.model import duration
from . import arrange, outline, wishes
from .crew import NAMELESS, Helper, Stopped, usable_id
from .director import usable

FONTS = dict(  # Tried in this order. (name, size against the usual one)
    calm=(("Cormorant Garamond SemiBold", 1.2), ("Playfair Display SemiBold", 1.0), ("Lora SemiBold", 1.0), ("Georgia Bold", 1.0)),
    normal=(("Montserrat Bold", 0.95), ("Poppins SemiBold", 0.98), ("Inter Bold", 1.0)),
    fast=(("Bebas Neue", 1.35), ("Anton", 1.15), ("Oswald Bold", 1.15), ("Impact", 1.15)),
)
NOT_PICTURES = {"text", "neon", "adjust", "shape", "wave"}
QUIET = 0.22  # Volume of what a camera recorded by itself, when there is music


def t(v):
    return f"{v:.6f}".rstrip("0").rstrip(".")


def clock(v):
    return f"{int(v // 60)}:{v % 60:04.1f}"


def quoted(text, most=40):
    return "“" + (text if len(text) <= most else text[: most - 1] + "…") + "”"


def main_row(p):
    """The lowest row with pictures. It carries the film."""
    return next((k for k, r in p["tracks"].items() if r["type"] not in ("audio", "text", "adjustment")), None)


def free_row(p, kind):
    """The first row of a kind that the person has neither locked nor hidden."""
    return next((k for k, r in p["tracks"].items() if r["type"] == kind and not r.get("lock") and not r.get("hide") and not (kind == "audio" and r.get("mute"))), None)


def seen(p, own=None):
    """[(start, end, ID)] of everything that fills the picture. own False leaves out what the team made."""
    rows = []
    for k, c in p["clips"].items():
        r = p["tracks"][c["track"]]
        if r["type"] in ("audio", "text", "adjustment") or r.get("hide") or c["kind"] in NOT_PICTURES:
            continue
        if c["kind"] == "clip" and not p["assets"][c["asset"]]["width"] or (own is False and c.get("by") in team.SEATS):
            continue
        rows.append((c["at"], c["at"] + c["dur"], k))
    return sorted(rows)


def heard(p, k):
    """Whether a clip can be heard."""
    from engine.audio import audible

    c = p["clips"][k]
    return c["kind"] == "clip" and p["assets"][c["asset"]]["audio"] and audible(p, c) and c.get("volume", 1) > 0.001


def aims(crew, p):
    """What the film should fulfil: the goals of the project, and what the wish adds."""
    from perception.brief import FORMATS

    w, old = crew.wish, dict(p.get("brief") or {})
    new = dict(old)
    if w.get("format"):
        a, b, most, inset = FORMATS[w["format"]]
        new.update(size=f"{a}x{b}", safe_area=max(inset, old.get("safe_area", 0)), fill_frame=True)
        if any((r["info"] or {}).get("audio") for r in crew.files.values()) or any(i.get("audio") for i in p["assets"].values()):
            new.setdefault("loudness", -14)  # A silent film cannot be loud
        if "length" not in w and "duration" not in old:
            new["duration"] = {"max": most}
    if w.get("size"):
        new["size"] = w["size"]
    if w.get("length"):
        new["duration"] = w["length"]
    if w.get("words") and w.get("titles") is not False:
        kept = [r for r in old.get("text", []) if r["text"] not in {*w["words"], *crew.old_words}]  # New words replace those of the last wish
        new["text"] = [*kept, *({"text": x} for x in w["words"])]
    want = new.get("duration")
    fixed = isinstance(want, (int, float))
    most = want.get("max") if isinstance(want, dict) else None
    least = want.get("min") if isinstance(want, dict) else None
    pace = w.get("pace")
    if not pace:
        mood = " ".join([str(old.get("style", "")), *([old["mood"]] if isinstance(old.get("mood"), str) else old.get("mood", []))])
        pace = wishes.read(mood).get("pace", "normal")
    return dict(brief=new if new != old else None, total=float(want) if fixed else None, fixed=fixed, most=most, least=least, longest=new.get("longest_shot"), size=new.get("size"), pace=pace, loudness=new.get("loudness"))


def shape(crew, p):
    """The picture size when nobody has chosen one: that of most of the footage."""
    rows = {}
    for r in crew.files.values():
        if r["kind"] in ("film", "picture"):
            i = r["info"]
            k = 1 if i["width"] > 1.05 * i["height"] else -1 if i["height"] > 1.05 * i["width"] else 0
            rows.setdefault(k, []).append((i["duration"] if r["kind"] == "film" else 2, i["width"], i["height"]))
    if not rows:
        return None
    best = max(rows.values(), key=lambda v: sum(x[0] for x in v))
    _, w, h = max(best)
    k = min(1.0, 1920 / max(w, h))
    w, h = (2 * round(x * k / 2) for x in (w, h))
    return f"{w}x{h}" if min(w, h) >= 240 else None


class Member(Helper):
    """A helper with what several seats need."""

    def agree(self):
        """Write down the goals and choose the picture format. Check does it, or Shots without Check."""

        def make(p):
            aim, rows = aims(self.crew, p), []
            size = aim["size"] if aim["size"] and "x" in aim["size"] else None
            if not size and not p["clips"] and not p.get("brief") and p["width"] / p["height"] > 1.7:  # Any other shape was chosen
                size = shape(self.crew, p)
            if aim["brief"]:
                rows.append(["BRIEF", "set", json.dumps(aim["brief"], ensure_ascii=False)])
            if size and size != f"{p['width']}x{p['height']}":
                rows.append(["PROJECT", "resize", size])
            return rows

        self.change(make)
        return aims(self.crew, self.look())

    def bring(self, *kinds):
        """Import the files of these kinds that the project does not know. {file name: asset ID}"""
        names = [n for n, r in self.crew.files.items() if r["kind"] in kinds]

        def make(p):
            known, taken, rows = {i["path"] for i in p["assets"].values()}, {**p["assets"]}, []
            for n in names:
                if "assets/" + n not in known:
                    k = usable_id(Path(n).stem, taken)
                    taken[k] = 1
                    rows.append(["IMPORT", n, "AS", k])
            return rows

        self.change(make)
        ids = {i["path"]: k for k, i in self.look()["assets"].items()}
        return {n: ids["assets/" + n] for n in names if "assets/" + n in ids}

    def follow(self, jobs, doing):
        """Wait for measurements of files and show which ones are looked at. {name: result or None}"""
        out, shown, last = {}, None, 0
        while len(out) < len(jobs):
            for n, j in jobs.items():
                if n not in out and j.done():
                    try:
                        out[n] = j.result()
                    except Exception as exc:
                        if self.crew.over.is_set():
                            raise Stopped from None
                        out[n] = None
                        self.say(f"{n} cannot be read, so it is left out. {str(exc)[:80]}", "you", asset=n)
            busy = [n for n, j in jobs.items() if j.running()] or [n for n in jobs if n not in out]
            if busy:
                n = busy[int(time.time() / 1.1) % len(busy)]
                if (n, len(out)) != shown or time.time() - last > 2:
                    self.show(f"{doing} {n}", step=len(out), of=len(jobs), asset=n)
                    shown, last = (n, len(out)), time.time()
                self.breathe()
                time.sleep(0.12)
        return out

    def listen(self):
        """What is said in the films. {file name: words}"""
        for n, r in self.crew.files.items():
            if r["kind"] == "film" and r["info"]["audio"] and r["info"]["duration"] > 900:
                self.say(f"{n} is longer than 15 minutes, so nobody listened to it. Cut out the part that you need first", "you", asset=n)
        jobs = {n: self.crew.words(r["info"]) for n, r in self.crew.files.items() if r["kind"] == "film" and r["info"]["audio"]}
        from perception.index import forget_speech

        out = {n: w for n, w in self.follow(jobs, "Listens to").items() if w}
        forget_speech()  # Its memory is needed for other things now
        return out

    def hearing(self):
        """The sound of the finished film: neither silent nor clipped, and as loud as wanted."""
        from perception import quality

        p = self.look()
        sounding = [k for k in p["clips"] if heard(p, k)]
        if not sounding:
            return dict(lufs=None, problems=[])
        self.show("Listens to the whole film", row=p["clips"][sounding[-1]]["track"], time=0)
        rows, stats = quality.sound_checks(p, self.root, 0, min(duration(p), 180))
        return dict(lufs=stats.get("lufs"), problems=[r["message"] for r in rows if r["severity"] != "info"])

    def facts(self, p, k):
        """The measurements of the footage of a clip, and the part of it that is used."""
        c = p["clips"][k]
        info = p["assets"].get(c.get("asset"))
        if not info or info["still"] or not info["width"]:
            return None, 0, 0
        rate = c["length"] / c["span"]
        a = c["in"] + c["offset"] * rate
        return self.crew.film(c["asset"], info).result(), a, a + c["dur"] * rate


# ---------------------------------------------------------------- shots


class Shots(Member):
    def work(self):
        crew = self.crew
        self.tidy()
        if "check" in crew.seats:
            self.show("Waits for the goals", "waiting", part="goals")
            crew.learn("goals", "check", self)
        else:
            self.agree()
        aim = aims(crew, self.look())
        self.ids = self.bring("film", "picture")
        films = {n: r["info"] for n, r in crew.files.items() if r["kind"] == "film"}
        jobs = {n: crew.film(n, i) for n, i in films.items()}
        data = {n: d for n, d in self.follow(jobs, "Looks at").items() if d}
        self.show("Waits for the music and the voices", "waiting", row=main_row(self.look()) or "V1", time=0)
        music = crew.learn("music", "sound", self)
        voices = crew.learn("speech", "sound", self)
        if voices is None:
            voices = self.listen()
        self.show("Decides the order")
        p = self.look()
        row = p["tracks"].get(main_row(p), {})
        if row.get("lock") or row.get("hide"):
            self.say(f"The row {main_row(p)} is {'locked' if row.get('lock') else 'hidden'}, so I leave it as it is", "you")
            crew.tell("outline", dict(scenes=[], total=duration(p)))
            crew.tell("placed", dict(total=duration(p)))
            return
        scenes, total = self.decide(p, aim, data, music or {}, voices)
        crew.tell("outline", dict(scenes=scenes, total=total))
        self.build(scenes, data)
        self.finish(scenes, data, aim, music or {})
        crew.tell("placed", dict(total=total))

    # Deciding

    def decide(self, p, aim, data, music, voices):
        crew, wish = self.crew, self.crew.wish
        films = [r for r in (usable(d, n) for n, d in data.items()) if r]
        self.edges = {r["asset"]: outline.framed(r, data[r["asset"]]) for r in films}
        stills = [n for n, r in crew.files.items() if r["kind"] == "picture"]
        yours = seen(p, own=False)
        if yours:
            return self.fill(p, aim, films, stills, yours, music)
        said, story = [], (p.get("brief") or {}).get("story")
        if wish.get("talk") is not False and not story:
            for n, words in voices.items():
                if n in data and outline.speaks(words):
                    said += outline.blocks(words, n, data[n]["media"]["duration"], aim["pace"])
        if said:
            others = [f for f in films if f["asset"] not in {b["asset"] for b in said}]
            total, fixed = aim["total"], aim["fixed"]
            if not fixed and aim["most"]:
                spoken = sum(b["to"] - b["from"] for b in said) + 2 * outline.OPEN[aim["pace"]]
                total, fixed = (aim["most"], True) if spoken > aim["most"] else (None, False)
            scenes, long = outline.talk(said, others, stills, total or 0, fixed, aim["pace"])
            self.say(f"Somebody speaks, so the words lead. {sum(s['kind'] == 'talk' for s in scenes)} parts, {len(said)} were recorded", None)
        else:
            most = sum(s["duration"] for f in films for s in f["shots"])
            total = aim["total"] or max(aim["least"] or 0, min(aim["most"] or 40, max(6.0, 0.55 * most + 3 * len(stills)), music.get("rest") or 1e9))
            scenes, long = self.assemble(films, stills, total, aim, music, p)
            for s in scenes:  # Half a sentence in between would only disturb
                s["silent"] = outline.speaks(voices.get(s["asset"], [])) and wish.get("sound") is not True
        if aim["fixed"] and long < aim["total"] - 0.2:
            self.say(f"There is good footage for {long:.1f} s, not for {aim['total']:g} s. I would rather be short than repeat something", "you")
        fps = p["fps"]
        for s in scenes:  # Whole frames, and no holes from rounding
            a, b = round(s["at"] * fps), round((s["at"] + s["dur"]) * fps)
            s.update(at=a / fps, dur=max(1, b - a) / fps)
        return scenes, round(long * fps) / fps

    def assemble(self, films, stills, total, aim, music, p):
        """A film without speech. When footage is scarce, it is cut without scraps, and then into shorter shots."""
        story, look = (p.get("brief") or {}).get("story"), wishes.about(self.crew.wish)
        like = self.alike(p) if story or look else None
        best, many = None, len(films) + len(stills)
        turn = max(outline.SHORTEST[aim["pace"]], total / max(1, many))
        if turn < min(outline.PACE[aim["pace"]], aim["longest"] or 1e9):  # Everything that was given should be seen
            aim = dict(aim, longest=turn)
        for k, tight in ((1, 0.04), (1, 0.8), (0.72, 0.8), (0.5, 0.8)):
            if story:
                times = sorted({0.0, total, *(float(s[x]) for s in story for x in ("from", "to") if s[x] <= total)})
                k = 0
            else:
                longest = min(aim["longest"] or 1e9, outline.PACE[aim["pace"]] * k) if k < 1 else aim["longest"]
                times = outline.cuts(total, aim["pace"], music.get("beat"), music.get("rise"), longest, music.get("phase", 0.0))
            parts = [next((s for s in story if s["from"] <= a < s["to"]), {}) for a in times[:-1]] if story else ()
            words, names = [s.get("text") or s.get("id", "") for s in parts], {k: n for n, k in self.ids.items()}
            only = [[names.get(u, u) for u in s.get("uses", [])] for s in parts]
            rows = outline.montage(films, stills, times, like, words or [look] * len(times), tight=tight, only=only)
            if not story:
                outline.mixed(rows)
            scenes, long = outline.close(rows, total, aim["fixed"])
            if best is None or long > best[1] + 0.3:
                best = scenes, long
            if long > total - 0.3 or not k:
                break
        return best

    def alike(self, p):
        """How well stretches of footage look like some words, or None without the optional model."""
        if not self.crew.seeing:
            return None
        from .director import finder

        ask, known = finder(p, self.root, []), {}

        def words(text):
            if text not in known:
                self.show(f"Looks for “{text[:40]}” in the footage")
                known[text] = ask(text)
            score = known[text]
            return score and (lambda name, a, b: score(self.ids.get(name, name), a, b))

        return words

    def fill(self, p, aim, films, stills, yours, music):
        """The person has pictures on the timeline already. Only empty places are filled."""
        end = max([aim["total"] or 0, *(b for _, b, _ in yours)])
        free, x = [], 0.0
        for a, b, _ in yours:
            if a - x > 0.3:
                free.append((x, a))
            x = max(x, b)
        if end - x > 0.3:
            free.append((x, end))
        used = [(Path(p["assets"][c["asset"]]["path"]).name, c["in"], c["in"] + c["length"]) for c in p["clips"].values() if c.get("asset") in p["assets"]]
        prints, scenes = [], []
        stills = [n for n in stills if n not in {u[0] for u in used}]
        beat = music.get("beat")
        for a, b in free:
            times = outline.cuts(b - a, aim["pace"], beat, None, aim["longest"], (music.get("phase", 0.0) - a) % beat if beat else 0.0)
            rows = outline.montage(films, stills, [a + v for v in times], used=used, prints=prints, name="fill", tight=0.4)
            for s in filter(None, rows):
                stills = [n for n in stills if n != s["asset"]]
                scenes.append({**s, "id": f"fill{len(scenes) + 1}"})
        self.say("Your shots stay as they are" + (f". I fill {len(free)} empty {'places' if len(free) > 1 else 'place'}" if scenes else ""), "you")
        return scenes, end

    # Building

    def build(self, scenes, data):
        order = sorted(scenes, key=lambda s: (s.get("layer") == "over", s["at"]))
        self.names = {}
        if order:
            team.claim(self.root, "shots", rows=[main_row(self.look()) or "V1"], seconds=600)
        for i, s in enumerate(order):
            n = s["asset"]
            self.show(f"Puts {n} at {clock(s['at'])}", "editing", step=i, of=len(order), row=main_row(self.look()) or "V1", time=s["at"])
            r = self.change(lambda p: self.lay(p, s, data.get(n)))
            if r:
                self.names[s["id"]] = s["clip"]
                self.say(f"{clock(s['at'])} {n} from {clock(s['start'])}: {s['why']}" if s["kind"] == "shot" else f"{clock(s['at'])} {n}: {s['why']}", clip=s["clip"], time=s["at"])
            elif self.refused:
                self.say(f"{n} did not go in at {clock(s['at'])}: {self.refused['error'][:120]}", "you", time=s["at"])
            self.crew.tell("laid-" + s["id"], s.get("clip") if r else None)

    def lay(self, p, s, data):
        """The commands for one scene."""
        fps, a, b = p["fps"], s["at"], s["at"] + s["dur"]
        if any(x < b - 1 / fps and y > a + 1 / fps for x, y, k in seen(p, own=False)) and s.get("layer") != "over":
            s["clip"] = None  # The person has put something there meanwhile
            return []
        rows, main = [], main_row(p)
        if not main:
            main = "V1"
            rows.append(["TRACK", "add", "video", main])
        row = main
        if s.get("layer") == "over":
            above = list(p["tracks"])[list(p["tracks"]).index(main) + 1 :] if main in p["tracks"] else []
            row = next((k for k in above if p["tracks"][k]["type"] in ("video", "overlay") and not any(c["track"] == k and c["at"] < b and c["at"] + c["dur"] > a for c in p["clips"].values())), None)
            if not row:
                row = usable_id("V2", p["tracks"])
                rows.append(["TRACK", "add", "overlay", row])
                rows += [["TRACK", "raise", k] for k, x in p["tracks"].items() if x["type"] == "text"]  # Words stay on top
        k = s["clip"] = usable_id(s["id"], p["clips"])
        asset, info = self.ids[s["asset"]], p["assets"][self.ids[s["asset"]]]
        frame, long = round(a * fps), round(s["dur"] * fps) / fps
        add = ["CLIP", "add", asset, "ON", row, "AT", f"f:{frame}"]
        if s["kind"] == "still":
            add += ["DUR", t(long), "AS", k]
        else:
            start = min(s["start"], max(0.0, info["duration"] - long))
            add += ["IN", t(start), "OUT", t(start + long), "AS", k]
        if s.get("layer") == "over" or s.get("silent"):
            add += ["MUTE", "on"]
        if s.get("closer"):
            add += ["SCALE", "1.12"]
        place = outline.centre(data, s["start"], s["start"] + s["dur"]) if data else None
        how, point, _ = outline.framing(info, p["width"], p["height"], place)
        bars = self.edges.get(s["asset"]) if how == "cover" else None
        if bars:  # Black edges that belong to the file are cut away
            add += ["CROP", ",".join(t(v) for v in (bars[0], bars[1], 1 - bars[2], 1 - bars[3]))]
        rows.append(add + (["COVER", "on"] if how != "blur" else []))
        if how == "crop":
            rows.append(["CROP", k, f"{p['width']}:{p['height']}", f"{point[0]},{point[1]}"])
        if how == "blur" and not p.get("backdrop"):
            rows.append(["PROJECT", "background", "blur", "24"])
        if s["kind"] == "still":
            u, v = (1, 1.08) if int(s["id"][-1]) % 2 else (1.08, 1) if s["id"][-1].isdigit() else (1, 1.08)
            rows.append(["KEYFRAME", "set", f"{k}.scale", "AT", "0", "VALUE", t(u), "->", "AT", t(long), "VALUE", t(v), "EASE", "gentle"])
        return rows

    # Finishing touches

    def finish(self, scenes, data, aim, music):
        wish, own = self.crew.wish, [s for s in scenes if s.get("clip")]
        looks = {s["clip"]: outline.light(data[s["asset"]], s["start"], s["start"] + s["dur"]) for s in own if s["asset"] in data and s["kind"] != "still"}
        fixes = outline.matching(looks) if "effects" not in self.crew.seats else {}
        if fixes:
            self.show("Matches the colours of the shots", "editing", clip=next(iter(fixes)))
            r = self.change(lambda p: [["SET", k, *(x for f, v in fix.items() for x in (f.upper(), t(v)))] for k, fix in fixes.items() if p["clips"].get(k, {}).get("by") == "shots"])
            if r:
                self.say(f"Brightness and warmth of {len(fixes)} shots now fit together better", clip=next(iter(fixes)))
        self.show("Joins the shots", "editing", row=main_row(self.look()) or "V1", time=own[0]["at"] if own else 0)
        self.join(own, aim)
        if wish.get("look") and "effects" not in self.crew.seats:
            self.change(lambda p: [] if "fx-all" in p["clips"] else [["FX", "add", "all", wish["look"], "AMOUNT", "0.7"]])
        team.release(self.root, "shots")

    def join(self, own, aim):
        """Dissolves for a calm film, cuts for the others, and a beginning and an end."""
        p = self.look()
        memory, wish = p.get("memory") or {}, self.crew.wish
        bad = {r["value"].lower() for r in memory.get("rejected", []) if r["kind"] == "transition"}
        liked = next((x for x in memory.get("transitions", []) if x.lower() not in bad and x.lower() in arrange.TRANSITIONS), None)
        name = {"cut": None, "dissolve": "dissolve"}.get(wish.get("joins"), liked or ("dissolve" if aim["pace"] == "calm" else None))
        name = None if name in bad else name
        row = [s for s in own if s.get("layer") != "over" and s["kind"] != "talk"]
        done = 0
        if name:
            for x, y in zip(row, row[1:]):
                if abs(x["at"] + x["dur"] - y["at"]) > 0.02:
                    continue

                def make(q, x=x["clip"], y=y["clip"]):
                    a, b = q["clips"].get(x), q["clips"].get(y)
                    if not a or not b or a.get("by") != "shots" or b.get("by") != "shots":
                        return []
                    long = min(0.6 if aim["pace"] == "calm" else 0.4, a["dur"] / 3, b["dur"] / 3)
                    if name not in arrange.DIPS and arrange.spare(q, a)[1] + arrange.spare(q, b)[0] < 0.25:
                        return []
                    return [["TRANSITION", "between", x, y, name, t(long)]]

                done += bool(self.change(make))
            if done:
                self.say(f"{done} soft changes between the shots")
        if row and own and not seen(p, own=False):
            ends = [s for s in own if s.get("layer") != "over"]
            rows = []
            if aim["pace"] == "calm":
                rows.append(["TRANSITION", ends[0]["clip"], "in", "fade", "0.7"])
            if aim["pace"] != "fast" and ends[-1]["dur"] > 1.6:
                rows.append(["TRANSITION", ends[-1]["clip"], "out", "fade", "0.8"])
            self.change(lambda q: [r for r in rows if q["clips"].get(r[1], {}).get("by") == "shots"])

    def correct(self, asked):
        k = asked["clip"]
        self.show(f"Corrects {k}", "editing", clip=k, time=asked.get("start") or 0)

        def make(p):
            c = p["clips"].get(k, {})
            if c.get("by") != "shots":
                return []
            if asked["check"] == "transitions":
                return [["TRANSITION", k, side, "off"] for side, f in (("in", "intro"), ("out", "outro")) if f in c]
            if asked["check"] == "inside":
                return self.elsewhere(p, k, c, asked)
            if asked["check"] == "borders" and not c.get("cover"):
                return [["PROJECT", "background", "blur", "24"]] if not p.get("backdrop") else [["SET", k, "COVER", "on"]]
            return []

        return self.change(make)


    def elsewhere(self, p, k, c, asked):
        """The nearest stretch of the same shot without the cut or the flash that Check found."""
        n = asked["scene"]["asset"]
        data, long, f = self.crew.film(n, self.crew.files[n]["info"]).result(), c["length"], 1.5 / p["fps"]
        used = [(v["in"], v["in"] + v["length"]) for j, v in p["clips"].items() if j != k and v.get("asset") == c["asset"]]
        options = [x for bad in asked["bad"] for x in (bad + f, bad - long - f)]
        for x in sorted(options, key=lambda x: abs(x - c["in"])):
            whole = any(s["start"] - 1e-3 <= x and x + long <= s["end"] + 1e-3 for s in data["shots"])
            if whole and not any(x < bad < x + long for bad in asked["bad"]) and not any(x < b and x + long > a for a, b in used):
                return [["CLIP", "slip", k, t(x - c["in"])]]
        return []


# ---------------------------------------------------------------- titles


class Titles(Member):
    def work(self):
        crew, wish = self.crew, self.crew.wish
        self.tidy()
        self.row = free_row(self.look(), "text") or "T1"
        self.show("Waits for the order of the shots", "waiting", row=self.row, time=0)
        told = crew.learn("outline", "shots", self)
        p = self.look()
        scenes = [s for s in (told or {}).get("scenes", []) if s.get("layer") != "over"]
        total = told["total"] if told else duration(p)
        rows = [] if wish.get("titles") is False else self.words(p, scenes, total)
        for i, r in enumerate(rows):
            for s in scenes:  # The picture under it has to be there first
                if s["at"] < r["to"] and s["at"] + s["dur"] > r["from"]:
                    self.show(f"Waits for the shot under {quoted(r['say'], 24)}", "waiting", row=self.row, time=r["from"])
                    crew.learn("laid-" + s["id"], "shots", self)
            self.write(r, i, len(rows))
        if not rows and wish.get("titles") is not False:
            self.say('No title, because nobody said what it should be. Put the words in quotes: "Our summer"', "you")
        if wish.get("captions") is not False:
            self.captions()

    def words(self, p, scenes, total):
        """What should be written and when, from the goals, the wish and the name of the project."""
        have = {c["text"].strip().lower() for c in p["clips"].values() if c["kind"] == "text"}
        rows = [dict(r) for r in (p.get("brief") or {}).get("text", [])] or [dict(text=x) for x in self.crew.wish.get("words", [])]
        story = [dict(text=s["text"], **{"from": s["from"], "to": s["to"]}) for s in (p.get("brief") or {}).get("story", []) if s.get("text")]
        rows += [s for s in story if s["text"] not in {r["text"] for r in rows}]
        if not rows and p["name"].strip().lower() not in NAMELESS and not seen(p, own=False):
            rows = [dict(text=p["name"].strip())]
        rows = [r for r in rows if r["text"].strip().lower() not in have]
        out, last = [], total - 0.25
        for i, r in enumerate(rows):
            need = max(2.4, 0.8 + len(r["text"]) / 12, r.get("seconds", 0))
            if "from" in r or "to" in r:
                a, b = r.get("from", max(0.0, min(r.get("to", total), total) - need - 0.5)), min(r.get("to", 1e9), total)
                a, b = (a + 0.1, b - 0.1) if b - a > need + 0.4 else (a, b)
                b = min(b, a + max(need, 4.5)) if "to" not in r else b
            elif i == 0:
                first = scenes[0]["dur"] if scenes else total
                a = 0.35 if total > 3 else 0.0
                b = min(last, a + max(need, min(first - 0.5, 4.0)))
            elif i == len(rows) - 1:  # The last words close the film
                b = last
                a = max(out[-1]["to"] + 0.2, b - max(need, min(3.2, scenes[-1]["dur"] - 0.4 if scenes else 3.2)))
            else:
                a = max(out[-1]["to"] + 0.2, total * i / len(rows))
                b = min(last, a + max(need, 2.4))
            if b - a > 0.5:
                out.append({"say": r["text"], "from": round(a, 3), "to": round(b, 3), "role": "title" if i == 0 and a < 1.5 else "end" if i == len(rows) - 1 and i else "words"})
        return out

    def place(self, p, a, b, tall):
        """The calmest place for words between two moments: (x, y, name of the zone)."""
        from perception import events

        best = None
        for u, v, k in seen(p):
            if u >= b or v <= a:
                continue
            data, x, y = self.facts(p, k)
            if not data:
                continue
            spot = outline.centre(data, x, y)
            try:
                for z in events.safe_zones(data, x, y)["zones"]:
                    if z["zone"] in ("middle", "lower", "upper"):
                        left, top, wide, high = z["box"]
                        on = spot and left < spot[0] < left + wide and top - 0.08 < spot[1] < top + high + 0.08
                        best = best or {}
                        best.setdefault(z["zone"], []).append(z["score"] - 0.3 * bool(on))  # Not over what the shot is about
            except ValueError:
                continue
        spots = dict(middle=(0.5, 0.5), lower=(0.5, 0.74 if tall else 0.8), upper=(0.5, 0.2 if tall else 0.17))
        if not best:
            return *spots["lower"], "lower"
        extra = dict(middle=0.12, lower=0.06, upper=0.0)  # Between equally calm places the middle looks best
        name = max(best, key=lambda z: min(best[z]) + extra[z])
        return *spots[name], name

    def write(self, r, i, of):
        text, a, b = r["say"], r["from"], r["to"]
        self.show(f"Writes {quoted(text, 24)}", "editing", step=i, of=of, row=self.row, time=a)
        info, now = {}, self.look()
        pace = aims(self.crew, now)["pace"]
        face, larger = self.lettering(now, pace, text)

        def make(p):
            w, h = p["width"], p["height"]
            row = next((k for k, x in p["tracks"].items() if x["type"] == "text" and k != "Captions" and not x.get("lock") and not x.get("hide") and not any(c["track"] == k and c["at"] < b and c["at"] + c["dur"] > a for c in p["clips"].values())), None)
            rows = []
            if not row:
                row = usable_id("T1", p["tracks"])
                rows.append(["TRACK", "add", "text", row])
            k = info["clip"] = usable_id("title", p["clips"])
            x, y, info["zone"] = self.place(p, a, b, h > w)
            m = p.get("memory") or {}
            size = min(h * 0.135, w * 0.115) * (1 if len(text) <= 14 else 0.8 if len(text) <= 24 else 0.6 if len(text) <= 48 else 0.45)
            size *= larger * (1 if r["role"] == "title" else 0.8)
            s = max(1, round(size / 24))
            look = {"size": round(size), "wrap": round(0.84 * w), "shadow": f"0,{s},{4 * s},#000000c0", "leading": 1.1, **{f: v for f, v in m.get("captions", {}).items() if f != "size"}}
            if face:
                look.setdefault("font", face)
            add = ["TEXT", "add", text, "ON", row, "AT", t(a), "DUR", t(b - a), "AS", k, "POS", f"{x},{y}"]
            for f, v in look.items():
                add += [f.upper(), json.dumps(v) if isinstance(v, (list, dict)) else str(v)]
            if pace == "fast":
                add += ["STYLE", "pop", "UNIT", "word", "STAGGER", "0.06"]
            rows.append(add)
            soft = 0.7 if pace == "calm" else 0.35
            if pace != "fast" and b - a > 2 * soft + 0.6:
                rows.append(["TRANSITION", k, "in", "fade", t(soft)])
            rows.append(["TRANSITION", k, "out", "fade", t(min(0.4, (b - a) / 5))])
            return rows

        if not self.change(make):
            if self.refused:
                self.say(f"{quoted(text)} did not go in: {self.refused['error'][:120]}", "you", time=a)
            return
        k = info["clip"]
        ratio = self.readable(k)
        self.say(f"{quoted(text)} stands {dict(middle='in the middle', lower='at the bottom', upper='at the top')[info['zone']]}, where the picture is calm. {ratio}", clip=k, time=a)

    def lettering(self, p, pace, text):
        """(font, size against the usual one): what the project remembers, or what suits the mood."""
        from engine import fonts

        m = p.get("memory") or {}
        if m.get("fonts") or m.get("captions", {}).get("font"):
            return (m.get("fonts") or [None])[0], 1.0
        bad = [r["value"].lower() for r in m.get("rejected", []) if r["kind"] == "font"]
        rows = [r for r in FONTS[pace] if not any(b in r[0].lower() for b in bad)]
        name = fonts.handy(self.root, [r[0] for r in rows], text)
        return name, dict(rows).get(name, 1.0)

    def readable(self, k, least=3.2):
        """Measure how well a title stands out, and darken what lies behind it when it does not.

        WCAG asks for 3 to 1 for large letters."""
        from perception import quality

        p = self.look()
        if k not in p["clips"]:
            return ""
        now = quality.contrast(p, self.root, k)[0]
        if now is None or now >= least or p["clips"][k].get("box"):
            return "" if now is None else f"Contrast {now:.1f} to 1"
        h = p["height"]
        for shade in ("#0b0d1290", "#0b0d12c8"):
            r = self.change(lambda q: [["SET", k, "BOX", shade, "PADDING", str(round(h * 0.02))]] if q["clips"].get(k, {}).get("by") == "titles" else [])
            if not r:
                return f"Contrast {now:.1f} to 1"
            better = quality.contrast(self.look(), self.root, k)[0]
            if better and better >= least:
                return f"The picture was too bright behind it ({now:.1f} to 1), so it got a dark ground ({better:.1f} to 1)"
        return f"Contrast {better or now:.1f} to 1"

    def captions(self):
        """Words for everybody who speaks and has no captions yet."""
        crew = self.crew
        crew.learn("placed", "shots", self)
        p = self.look()
        voices = crew.learn("speech", "sound", self)
        if voices is None:
            voices = {}
        speaking = []
        for a, b, k in sorted((c["at"], c["at"] + c["dur"], k) for k, c in p["clips"].items()):
            c = p["clips"][k]
            if not heard(p, k) or any(x in c for x in ("remap", "reverse", "freeze")) or abs(c["length"] - c["span"]) > 1e-6:
                continue
            info = p["assets"][c["asset"]]
            if info["width"]:
                words = voices.get(Path(info["path"]).name)
                words = crew.words(info).result() if words is None else words
                if outline.speaks(words):
                    speaking.append((a, b, k))
        texts = [(c["at"], c["at"] + c["dur"]) for c in p["clips"].values() if c["kind"] == "text"]
        speaking = [s for s in speaking if sum(max(0, min(s[1], v) - max(s[0], u)) for u, v in texts) < 0.4 * (s[1] - s[0])]
        tall, h, done = p["height"] > p["width"], p["height"], 0
        look = {"size": round(h / (28 if tall else 16)), "pos": "50%,72%" if tall else "50%,86%", "box": "#0b0e11b8", "padding": round(h / 90), "highlight": "#ffd60a", **(p.get("memory") or {}).get("captions", {})}
        for i, (a, _, k) in enumerate(speaking):
            self.show(f"Writes down what is said in {k}", "editing", step=i, of=len(speaking), row="Captions", time=a)

            def make(q):
                rows = [] if "Captions" in q["tracks"] else [["TRACK", "add", "text", "Captions"]]
                if k not in q["clips"]:
                    return []
                return [*rows, ["CAPTIONS", "auto", k, "ON", "Captions", "PREFIX", f"cap-{k}-", *(str(x) for f, v in look.items() for x in (f, v))]]

            r = self.change(make)
            done += bool(r)
        if done:
            self.say("Captions are in. Please read them once, names are often misheard", "you", row="Captions", time=speaking[0][0])

    def correct(self, asked):
        k, kind = asked["clip"], asked["check"]
        self.show(f"Corrects {k}", "editing", clip=k, time=asked.get("start") or 0)

        def make(p):
            c = p["clips"].get(k, {})
            if c.get("by") != "titles":
                return []
            if kind == "contrast":
                return [["SET", k, "BOX", "#0b0d12d8", "PADDING", str(round(p["height"] * 0.02))]] if c.get("box") != "#0b0d12d8" else []
            if kind == "titles_on_canvas":
                return [["SET", k, "SIZE", str(round(c.get("size", 54) * 0.82)), "WRAP", str(round(0.8 * p["width"]))]]
            if kind == "reading_time":
                others = [v["at"] for j, v in p["clips"].items() if j != k and v["track"] == c["track"] and v["at"] > c["at"]]
                end = min([duration(p), c["at"] + max(1.0, len(c["text"]) / 14), *others])
                return [["CLIP", "trim", k, t(c["at"]), t(end)]] if end > c["at"] + c["dur"] + 0.05 else []
            if kind == "title_collisions":
                y = c.get("y", 0.5)
                return [["SET", k, "Y", t(0.2 if y > 0.45 else 0.78)]]
            if kind == "every_clip_seen":
                return [["CLIP", "delete", k]] if not c["text"].strip() else [["TRACK", "raise", c["track"]]]
            return []

        return self.change(make)


# ---------------------------------------------------------------- sound


class Sound(Member):
    def work(self):
        crew, wish = self.crew, self.crew.wish
        self.tidy()
        p = self.look()
        songs = {n: r["info"] for n, r in crew.files.items() if r["kind"] == "sound"}
        theirs = [k for k, c in p["clips"].items() if p["tracks"][c["track"]]["type"] == "audio"]
        self.song = None
        if songs and not theirs and wish.get("music") is not False:
            self.choose(songs, aims(crew, p))
        elif theirs:
            self.follow_theirs(p, theirs)
        crew.tell("music", self.song)
        self.voices = self.listen()
        crew.tell("speech", self.voices)
        speaking = [n for n, w in self.voices.items() if outline.speaks(w)]
        if speaking:
            self.say(f"In {', '.join(speaking[:3])} somebody speaks", "shots" if "shots" in crew.seats else None, asset=speaking[0])
        audio = free_row(p, "audio") or usable_id("A1", p["tracks"])
        self.show("Waits for the pictures", "waiting", row=audio, time=0)
        crew.learn("placed", "shots", self)
        if not theirs:
            self.underlay(audio)
        crew.tell("playing")
        self.balance(aims(crew, self.look()))
        crew.tell("heard", self.hearing())  # While Check still measures the pictures

    def choose(self, songs, aim):
        """The clearest rhythm wins. The film begins where the music opens up soon after."""
        data = {n: d for n, d in self.follow({n: self.crew.film(n, i) for n, i in songs.items()}, "Listens to").items() if d}
        long = {n: d for n, d in data.items() if d["media"]["duration"] >= 8} or data
        if not long:
            return
        name = max(long, key=lambda n: ((long[n].get("tempo") or {}).get("confidence", 0) + min(long[n]["media"]["duration"], aim["total"] or 30) / 60, n))
        d = long[name]
        beat, total = self.exactly(name, songs[name]) or outline.pulse(d), aim["total"] or min(30.0, d["media"]["duration"])
        start, rise = outline.section(d, beat, min(total, d["media"]["duration"]))
        self.song = dict(name=name, beat=beat and beat["beat"], start=start, rise=rise, rest=d["media"]["duration"] - start)
        text = f"{name} begins at {clock(start)}" + (f" and opens up after {rise:.1f} s" if rise else "")
        self.say(text + (f". {beat['bpm']:.0f} beats a minute, cuts fit there" if beat else ". It has no clear beat, so the cuts are free"), "shots" if "shots" in self.crew.seats else None, asset=name)

    def exactly(self, name, info):
        """The beat of a piece to a tenth of a millisecond, or None when it has no clear one."""
        data = self.follow({name: self.crew.ear(info)}, "Finds the exact beat of").get(name)
        beat = data and data["pulse"]
        return dict(beat=beat["beat"], first=beat["first"], bpm=beat["bpm"], clear=beat["clear"]) if beat and beat["steady"] else None

    def follow_theirs(self, p, clips):
        """The person has chosen the music already. The cuts can still follow its beat."""
        k = max(clips, key=lambda k: p["clips"][k]["dur"])
        c = p["clips"][k]
        if c["dur"] < 5 or c.get("remap") or c.get("reverse") or abs(c["length"] - c["span"]) > 1e-6 or not heard(p, k):
            return
        info = p["assets"][c["asset"]]
        name = Path(info["path"]).name
        beat = self.exactly(name, info) or outline.pulse(self.follow({name: self.crew.film(name, info)}, "Listens to").get(name) or {})
        if beat:
            first = c["at"] + beat["first"] - c["in"] - c["offset"]
            self.song = dict(name=name, beat=beat["beat"], phase=first % beat["beat"], rise=None, rest=1e9)
            self.say(f"Your music has {beat['bpm']:.0f} beats a minute. Cuts fit there", "shots" if "shots" in self.crew.seats else None, clip=k)

    def underlay(self, row):
        """Put the music under the pictures, as long as they last."""
        if not self.song:
            return
        asset, song = self.bring("sound").get(self.song["name"]), self.song
        self.show("Puts the music under the film", "editing", row=row, time=0)

        def make(p):
            end = max((b for _, b, _ in seen(p)), default=0) or duration(p)
            if not end or not asset:
                return []
            rows = [] if row in p["tracks"] else [["TRACK", "add", "audio", row]]
            info, x, a, n = p["assets"][asset], song["start"], 0.0, 0
            taken = dict(p["clips"])
            while end - a > 0.3 and n < 40:  # A short piece begins again, with a soft seam
                stop = min(info["duration"], x + end - a)
                k, last, seam = usable_id("music", taken), a + stop - x > end - 0.3, min(0.4, (stop - x) / 4)
                taken[k] = 1
                rows.append(["CLIP", "add", asset, "ON", row, "AT", t(a), "IN", t(x), "OUT", t(stop), "AS", k, "VOLUME", "0.8",
                             "FADEIN", t(0.05 if n == 0 else seam), "FADEOUT", t(min(1.8, (stop - x) / 5) if last else seam)])  # fmt: skip
                a, x, n = a + stop - x - (0 if last else seam), 0.0, n + 1
            return rows

        r = self.change(make)
        if not r and self.refused:
            self.say(f"The music did not go in: {self.refused['error'][:120]}", "you")

    def talking(self, p):
        """[(start, end)] on the timeline in which somebody speaks, and the clips that speak."""
        spans, clips = [], []
        for k, c in p["clips"].items():
            if not heard(p, k) or not p["assets"][c["asset"]]["width"] or any(x in c for x in ("remap", "reverse", "freeze")):
                continue
            info = p["assets"][c["asset"]]
            words = self.voices.get(Path(info["path"]).name)
            words = self.crew.words(info).result() if words is None else words
            if not outline.speaks(words):
                continue
            rate, first = c["length"] / c["span"], c["in"] + c["offset"] * c["length"] / c["span"]
            rows = [(c["at"] + (a - first) / rate, c["at"] + (b - first) / rate) for row in words for a, b, _ in row]
            rows = [(max(a, c["at"]), min(b, c["at"] + c["dur"])) for a, b in rows if b > c["at"] and a < c["at"] + c["dur"]]
            if rows:
                clips.append(k)
                spans += rows
        out = []
        for a, b in sorted(spans):
            if out and a - out[-1][1] < 1.2:
                out[-1][1] = max(b, out[-1][1])
            else:
                out.append([a, b])
        return out, clips

    def balance(self, aim):
        """Voices clear and equally loud, music under them, the noise of cameras low, and one level for all."""
        from engine.audio import analyze_file, noise_floor

        p = self.look()
        sounding = [k for k in p["clips"] if heard(p, k)]
        if not sounding:
            self.say("There is no sound in these files. A piece of music would help", "you")
            return
        spans, voices = self.talking(p)
        music = [k for k in sounding if p["clips"][k].get("by") == "sound"]
        rows, keep = [], self.crew.wish.get("sound")
        for k in voices:
            c = p["clips"][k]
            floor = analyze_file(self.root / p["assets"][c["asset"]]["path"], noise_floor)
            if floor > -62 and "dsp" not in c:
                rows.append(["AUDIO", "dsp", k, "voice", "clean"])
        for k in sounding:
            c = p["clips"][k]
            if k in voices or k in music or p["tracks"][c["track"]]["type"] == "audio":
                continue
            if "volume" not in c:
                rows.append(["SET", k, "VOLUME", "0" if keep is False else t(0.7 if keep else QUIET if music else 1), "FADEIN", "0.08", "FADEOUT", "0.08"])
        if rows:
            self.show("Cleans the voices" if voices else "Turns down what the cameras recorded", "editing", clip=(voices or sounding)[0])
            there = lambda q, r: (r[2] if r[0] == "AUDIO" else r[1]) in q["clips"]  # noqa: E731
            if not self.change(lambda q: [r for r in rows if there(q, r)]):
                for r in rows:  # One clip that the person has set already does not hold up the others
                    self.change(lambda q, r=r: [r] if there(q, r) else [])
        if spans and music:
            self.under(spans, voices, music)
        target = aim["loudness"]["target"] if isinstance(aim["loudness"], dict) else aim["loudness"] or -14
        if not self.look().get("master"):
            self.show("Sets the level of the whole film", "editing", row=p["clips"][(music or sounding)[0]]["track"], time=0)
            self.change(lambda q: [] if q.get("master") else [["AUDIO", "master", "LUFS", t(target), "PEAK", "-1"]])
        self.say(f"The film is set to {target:g} LUFS" + (f". The voice stands {self.gap:.0f} dB above the music" if getattr(self, "gap", None) else ""))

    def under(self, spans, voices, music):
        """Turn the music down while somebody speaks, measured on this voice and this music."""
        from perception import quality

        p = self.look()
        a, b = max(spans, key=lambda s: s[1] - s[0])
        b = min(b, a + 6)
        only = lambda ks: {**{k: v for k, v in p.items() if k != "master"}, "clips": {k: p["clips"][k] for k in ks}}  # noqa: E731
        voice, song = (quality.sound_checks(only(ks), self.root, a, b)[1].get("lufs") for ks in (voices, music))
        if voice is None or song is None:
            return
        base, gap = 0.8, 15.0
        low = max(0.02, min(0.6, base * 10 ** ((voice - gap - song) / 20)))
        self.gap = voice - song - 20 * math.log10(low / base)
        self.show("Turns the music down under the voice", "editing", clip=music[0], time=a)

        def make(q):
            rows = []
            for k in music:
                c = q["clips"].get(k)
                if not c or c.get("by") != "sound":
                    continue
                keys, long = [(0.0, base)], c["dur"]
                for u, v in spans:
                    u, v = u - c["at"], v - c["at"]
                    if v < 0 or u > long:
                        continue
                    for x, y in ((u - 0.5, base), (u - 0.05, low), (v + 0.15, low), (v + 0.9, base)):
                        x = min(long, max(0.0, x))
                        if x > keys[-1][0] + 1e-3:
                            keys.append((x, y))
                        else:
                            keys[-1] = (keys[-1][0], min(y, keys[-1][1]))
                out = ["KEYFRAME", "replace", f"{k}.volume"]
                for i, (x, y) in enumerate(keys):
                    out += [*(["->"] if i else []), "AT", t(x), "VALUE", t(y), *(["EASE", "gentle"] if i else [])]
                if len(keys) > 1:
                    rows.append(out)
            return rows

        self.change(make)

    def correct(self, asked):
        self.show("Sets the level again", "editing", part="sound")
        target = asked.get("target", -14)
        return self.change(lambda p: [["AUDIO", "master", "LUFS", t(target), "PEAK", "-1"]] if (p.get("master") or {}).get("lufs") != target else [])


# ---------------------------------------------------------------- check


SEAT_OF = dict(
    contrast="titles", title_collisions="titles", titles_on_canvas="titles", reading_time="titles", moving_titles="titles", fonts="titles",
    transitions="shots", borders="shots", transparency="shots", every_clip_seen=None, sound="sound", silence="sound",
    flashing="effects", frozen_frames="effects",
)  # fmt: skip


class Check(Member):
    def work(self):
        crew = self.crew
        p = self.look()
        self.show("Reads the goals", part="goals")
        if any(c.get("by") not in team.SEATS for c in p["clips"].values()):
            name = "Before the team " + time.strftime("%d %b %H.%M")
            self.change(lambda q: [["SNAPSHOT", name]])
            self.say(f"Your film as it was is saved as the version {quoted(name)}", "you")
        aim = self.agree()
        crew.tell("goals")
        self.say(self.goals(aim, self.look()), None)
        self.inspect()
        self.closely()
        crew.tell("looked")
        self.wait_for("shots", "titles", "effects", "cutout", "precision")
        found, checks = self.rounds()
        self.wait_for("sound")
        self.report(found, checks, crew.learn("heard", "sound", self) or self.hearing())

    def goals(self, aim, p):
        parts = [f"{aim['total']:g} s" if aim["total"] else f"at most {aim['most']:g} s" if aim["most"] else "as long as the material carries", f"{p['width']} × {p['height']}"]
        return f"Goals: {', '.join(parts)}, {aim['pace']}" + (f", {len(p['brief']['text'])} {'phrases' if len(p['brief']['text']) > 1 else 'phrase'} to show" if (p.get("brief") or {}).get("text") else "")

    def inspect(self):
        """Look for weak footage while the others prepare."""
        crew = self.crew
        jobs = {n: crew.film(n, r["info"]) for n, r in crew.files.items() if r["kind"] == "film"}
        for n, d in self.follow(jobs, "Examines").items():
            if not d:
                continue
            rows = [w for w in d["motion"] if "exposure" in w]
            bad = []
            for what, test in (
                ("out of focus", lambda w, best=max([x["sharpness"] or 0 for x in rows] or [0]): (w["sharpness"] or 0) < 0.4 * best and best > 0.3),
                ("very dark", lambda w: w["exposure"]["level"] < 26),
                ("washed out", lambda w: w["exposure"]["blown"] > 0.25),
            ):
                times = [w["t"] for w in rows if test(w)]
                if len(times) >= 4:
                    bad.append(f"{what} {'from' if times[-1] - times[0] < 0.35 * len(times) else 'at times between'} {clock(times[0])} {'to' if times[-1] - times[0] < 0.35 * len(times) else 'and'} {clock(times[-1] + 0.25)}")
            if bad:
                self.say(f"{n} is {' and '.join(bad)}", "shots" if "shots" in crew.seats else "you", asset=n)

    def closely(self):
        """Look at every picture of the seconds that were chosen. The quick look before could miss a cut."""
        crew = self.crew
        told = crew.learn("outline", "shots", self)
        jobs, scenes = {}, {}
        for s in (told or {}).get("scenes", []):
            r = crew.files.get(s["asset"])
            if r and r["kind"] == "film" and crew.film(s["asset"], r["info"]).result().get("glance"):
                scenes[s["id"]] = s
                jobs[s["id"]] = crew.closer(r["info"], s["start"], s["start"] + s["dur"])
        asks = []
        for i, (k, job) in enumerate(jobs.items()):
            s = scenes[k]
            self.show(f"Looks at every picture of {s['asset']} from {clock(s['start'])}", step=i, of=len(jobs), asset=s["asset"])
            while not job.done():
                self.breathe()
                time.sleep(0.1)
            bad = [x for x in [*job.result()["cuts"], *job.result()["odd"]] if s["start"] + 0.01 < x < s["start"] + s["dur"] - 0.01]
            if bad and crew.learn("laid-" + k, "shots", self):
                self.say(f"{s['asset']} has a cut or a flash at {clock(bad[0])}, in the middle of this shot", "shots", clip=s["clip"], time=s["at"])
                asks.append(self.ask(dict(check="inside", seat="shots", clip=s["clip"], start=s["at"], bad=bad, scene=s)))
        self.await_answers(asks)

    def ask(self, problem):
        ask = dict(problem, done=threading.Event(), answer=False)
        self.crew.told["inbox-" + problem["seat"]].put(ask)
        return ask

    def await_answers(self, asks, most=90):
        if asks:
            self.show("Waits for the corrections", "waiting", part="check")
        end = time.monotonic() + most
        while not all(a["done"].is_set() or a["seat"] in self.crew.gone for a in asks) and time.monotonic() < end:
            self.breathe()
            time.sleep(0.15)
        return any(a["answer"] for a in asks)

    def wait_for(self, *seats):
        for k in seats:
            if k in self.crew.seats and k not in self.crew.gone:
                self.show(f"Waits for {team.SEATS[k]['name']}", "waiting", part="check")
                self.crew.learn("done-" + k, k, self)

    def measure(self, p):
        """Everything that is not in order, with the seat that can correct it."""
        from perception import verify

        out = []
        with store.scratch(self.root / "cache") as tmp:
            checks = verify.timeline(p, self.root, Path(tmp), "sampled", self.crew.pool)
        for c in checks["checks"]:
            if c["status"] == "UNCHECKED" and "why" in c:
                out.append(dict(status="UNCHECKED", check=c["check"], message=f"{c['about']}: could not be checked", seat=None, ours=False))
            for x in c.get("problems", []):
                k = x.get("clip")
                seat = SEAT_OF.get(c["check"]) or ({"text": "titles"}.get(p["clips"][k]["kind"], "shots") if k in p["clips"] else None)
                out.append(dict(x, check=c["check"], seat=seat, ours=k in p["clips"] and p["clips"][k].get("by") in team.SEATS))
        return out, checks

    def rounds(self):
        """Measure, ask for corrections, and measure again, at most three times."""
        crew, told = self.crew, set()
        for i in range(3):
            p = self.look()
            self.show("Measures the film" if not i else "Measures it again", part="check")
            found, checks = self.measure(p)
            mine = [f for f in found if f["ours"] and f["seat"] in crew.seats and f["seat"] not in crew.gone]
            for f in found:
                if not f["ours"] and f.get("clip") and (f["check"], f["clip"]) not in told:
                    told.add((f["check"], f["clip"]))
                    self.suggest(p, f)
            if not i:
                self.overhang(p)
            if not mine or i == 2:
                break
            asks = []
            for f in mine[:12]:
                self.say(f["message"], f["seat"], **{k: v for k, v in (("clip", f.get("clip")), ("time", f.get("start"))) if v is not None})
                asks.append(self.ask(f))
            if not self.await_answers(asks):
                break
            if "precision" in crew.seats and "precision" not in crew.gone:  # What was corrected has to be on the beat again
                self.await_answers([self.ask(dict(check="beat", seat="precision", clip=None))])
        return found, checks

    def overhang(self, p):
        """Music of the person that goes on after the last picture. Only the person may cut it."""
        end = max((b for _, b, _ in seen(p)), default=0)
        for k, c in p["clips"].items():
            more = c["at"] + c["dur"] - end
            if end and more > 0.3 and p["tracks"][c["track"]]["type"] == "audio" and c.get("by") not in team.SEATS and c["at"] < end - 0.5:
                script = f"CLIP trim {k} {t(c['at'])} {t(end)}\nSET {k} FADEOUT {t(min(1.8, (end - c['at']) / 5))}"
                self.say(f"Your {k} goes on for {more:.1f} s after the last picture", "you", clip=k, time=round(end, 3), **({"script": script} if " " not in k else {}))

    def suggest(self, p, f):
        """Something about a clip of the person. It is only said, together with commands that would help."""
        k, h = f["clip"], p["height"]
        c = p["clips"][k]
        script = {
            "contrast": f"SET {k} BOX #0b0d12c8 PADDING {round(h * 0.02)}",
            "reading_time": f"CLIP trim {k} {t(c['at'])} {t(c['at'] + max(1.0, len(c.get('text', '')) / 14))}" if c["kind"] == "text" else None,
            "borders": "PROJECT background blur 24",
        }.get(f["check"]) if " " not in k else None  # fmt: skip
        name = quoted(c["text"], 24) if c["kind"] == "text" else k
        self.say(f"Your {name}: {f['message']}", "you", clip=k, **({"time": f["start"]} if f.get("start") is not None else {}), **({"script": script} if script else {}))

    def report(self, found, checks, sound):
        from perception import brief

        p = self.look()
        if not p["clips"]:
            self.crew.summary = dict(seconds=0, text="The timeline is empty")
            return
        goals = None
        if p.get("brief"):
            self.show("Compares the film with the goals", part="goals")
            with store.scratch(self.root / "cache") as tmp:
                goals = brief.evaluate(p, self.root, Path(tmp))
        shots = [k for _, _, k in seen(p)]
        texts = [c for c in p["clips"].values() if c["kind"] == "text"]
        titles = [c for c in texts if c["track"] != "Captions"]
        rows = [f"{clock(duration(p))} long", f"{len(shots)} {'shots' if len(shots) != 1 else 'shot'}"]
        rows += [f"{len(titles)} {'titles' if len(titles) != 1 else 'title'}"] if titles else []
        rows += ["captions"] if len(texts) > len(titles) else []
        rows += ["music"] if any(c.get("by") == "sound" and c["kind"] == "clip" for c in p["clips"].values()) else []
        n = dict(checks["counts"])
        n["FAIL" if sound["problems"] else "PASS"] += 1  # What is heard is a check like the others
        text = ", ".join(rows) + f". {n['PASS']} of {sum(n.values())} checks passed"
        if goals:
            text += f", {goals['met']} of {goals['total']} goals met"
        if sound["lufs"] is not None:
            text += f", {sound['lufs']:.0f} LUFS"
        exact = self.crew.learn("exact", "precision", self, 1)
        if exact and exact["edges"]:
            text += f", {exact['on_the_beat']} of {exact['edges']} cuts and titles on the beat"
        open_ = [f["message"] for f in found if f["status"] != "PASS"] + sound["problems"]
        open_ += [f"{team.SEATS[k]['name']} could not finish" for k in self.crew.seats if team.read(self.root)["seats"][k]["state"] == "failed"]
        open_ += [f"The goal {g['goal']}: {g.get('hint') or g['measured']}" for g in (goals["goals"] if goals else []) if g["ok"] is not True]
        open_ = list(dict.fromkeys(open_))
        silent = [k for k in p["clips"] if heard(p, k)] if sound["lufs"] is None else []
        if silent:  # The files have a sound track in which nothing can be heard
            self.say("These files have a sound track, but nothing can be heard in it, so the film is silent. Do you want to keep it like that? Otherwise add music and start again", "you", clip=silent[0])
        self.crew.summary = dict(seconds=round(duration(p), 2), shots=len(shots), titles=len(titles), checks=n, goals=goals and dict(met=goals["met"], total=goals["total"], failed=goals["failed"]), open=open_[:6], text=text)
        self.say("Finished. " + text + (". Still open: " + "; ".join(open_)[:200] if open_ else ""), "you")


HELPERS = dict(shots=Shots, titles=Titles, sound=Sound, check=Check)
