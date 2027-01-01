from copy import deepcopy
import re
from engine.curves import smooth as smoothed
from engine.model import EDGES, attach, divided, seconds, project, probe, safe, RAMPS
from engine.visual import COLORS, SHAPES
from engine.render import ANIMS
from engine.audio import metrics, analyze_file
from perception.index import track, transcript
from .effects import WHOLE
from .parser import NUM, options, style, flag, keys, vector, number
from .schema import PROPERTIES, EditError, closest
import pysubs2


def check(condition, msg="Check command syntax"):
    if not condition:
        raise ValueError(msg)


def editable(p, k):
    c = p["clips"][k]
    check(not p["tracks"][c["track"]].get("lock"), "Track locked")
    return c


def put(p, k, c):
    check(
        re.fullmatch(r"[\w.-]+", k) and k not in p["clips"], "Choose an unused clip ID"
    )
    p["clips"][k] = c
    editable(p, k)


def trim(c, a, b):
    if any(k in c for names in EDGES for k in names):
        attach(c)
    c.update(offset=c["offset"] + a - c["at"], at=a, dur=b - a)


def extend(p, c, a, b):
    """Grow a clip into unused source before or after it. Animation keeps its place."""
    head = max(0.0, c["at"] - a - c["offset"])
    tail = max(0.0, c["offset"] + b - c["at"] - c["span"])
    if max(head, tail) < 1e-6 or any(
        k in c for k in ("remap", "freeze", "sequence", "reverse")
    ):
        return
    rate = c["length"] / c["span"]
    if c["kind"] == "clip" and not p["assets"][c["asset"]]["still"]:
        before = c["in"] / rate
        after = (p["assets"][c["asset"]]["duration"] - c["in"] - c["length"]) / rate
        check(
            head <= before + 1e-3 and tail <= after + 1e-3,
            f"Only {before:.3f}s before and {after:.3f}s after this clip remain in its source",
        )
        c["in"] = max(0.0, c["in"] - head * rate)
        # Camera switches stay at the same moment of the recording.
        lag = c.get("angle_offsets", {})
        for stamp, name in c.get("angles", []):
            check(
                p["assets"][name]["duration"]
                >= c["in"]
                + c["length"]
                + (head + tail) * rate
                + lag.get(str(stamp), 0)
                - 1e-3,
                f"Camera '{name}' is too short for this trim",
            )
        if "angles" in c:
            c["angle_offsets"] = {str(float(t) + head): v for t, v in lag.items()}
            c["angles"] = [[t + head, name] for t, name in c["angles"]]
    check(not (head and "words" in c), "Word timings start with this clip")
    c["length"] += (head + tail) * rate
    c["span"] += head + tail
    c["offset"] += head
    for rows in c["keys"].values():
        for row in rows:
            row[0] += head


def add(p, k, kind, value, d):
    trackid = d.pop("on", "T1" if kind == "text" else "V1")
    at = seconds(d.pop("at", "0"), p)
    start = seconds(d.pop("in", "0"), p)
    asset = p["assets"][value] if kind == "clip" else {}
    length = seconds(d.pop("out", asset.get("duration", d.get("dur", "3"))), p) - start
    dur = seconds(d.pop("dur", length), p)
    if kind != "clip" or asset.get("still"):
        length = dur
    check(length > 0 and dur > 0 and start >= 0, "Invalid duration or source interval")
    if kind == "clip" and not asset["still"]:
        check(start + length <= asset["duration"] + 0.001, "OUT exceeds source")
    c = {
        "kind": kind,
        "track": trackid,
        "at": at,
        "dur": dur,
        "in": start,
        "length": length,
        "span": dur,
        "offset": 0,
        "keys": {},
        "sourcefps": asset.get("fps") or p["fps"],
    }
    if kind == "clip":
        c["asset"] = value
    if kind == "shape":
        check(value in SHAPES)
        c["mask"] = value
    if kind == "text":
        c["text"] = value
    style(c, d, p)
    put(p, k, c)


def loosened(c):
    """Take off what was measured on another file: a steady picture, a cut-out, and effects inside or outside of one."""
    c.pop("steady", None)
    if isinstance(c.get("cutout"), str):
        del c["cutout"]
    if any("in" in r or "out" in r for r in c.get("fx", ())):
        c["fx"] = [r for r in c["fx"] if "in" not in r and "out" not in r]
        if not c["fx"]:
            del c["fx"]


def edit(p, a, root, notes=None):
    """Apply one command and name the clips it changed. notes collects remarks."""
    notes = [] if notes is None else notes
    op = a.pop(0).lower()
    clips = p["clips"]
    tracks = p["tracks"]

    def sec(x):
        return seconds(x, p)

    def asset(k):
        return safe(root, p["assets"][k]["path"])

    if op == "project":
        sub = a.pop(0).lower()
        if sub == "new":
            state = project(*a)
            p.clear()
            p.update(state)
        elif sub == "gpu":
            import cv2

            p["gpu"] = flag(a[0])
            check(not p["gpu"] or cv2.ocl.useOpenCL(), "OpenCL is unavailable")
        elif sub == "rename":
            check(len(a) == 1 and 0 < len(a[0].strip()) <= 120, 'Use PROJECT rename "NAME"')
            p["name"] = a[0].strip()
        elif sub == "resize":
            dims = project(size=a[0])
            p.update(width=dims["width"], height=dims["height"])
        elif sub == "rate":
            from engine.model import frame_rate

            check(len(a) == 1, "Use PROJECT rate 60fps")
            p["fps"] = frame_rate(a[0])
        elif sub == "background":
            p["background"] = a[0]
            p.pop("backdrop", None)
            if a[0] in ("image", "gradient", "blur"):
                p["backdrop"] = a
                p["background"] = "#000000"
        elif sub == "shutter":
            check(1 <= int(a[1]) <= 32)
            p.update(shutter=number(a[0]), samples=int(a[1]))
        else:
            raise ValueError(
                "Use PROJECT new, rename, resize, rate, background, shutter, gpu or recover"
            )
        return ["project"]
    if op == "import":
        path, tag, k = a
        check(tag.lower() == "as" and k not in p["assets"])
        path = safe(root, path if "/" in path else "assets/" + path)
        check(path.parent == root / "assets", "Place source in assets/")
        p["assets"][k] = probe(path)
        return [k]
    if op == "relink":
        k, path = a
        old = p["assets"][k]
        path = safe(root, path if "/" in path else "assets/" + path)
        check(path.parent == root / "assets", "Place source in assets/")
        new = probe(path)
        used = max(
            (c["in"] + c["length"] for c in clips.values() if c.get("asset") == k),
            default=0,
        )
        check(
            new["still"] == old["still"] and bool(new["width"]) == bool(old["width"]),
            "The replacement has a different media type",
        )
        check(
            new["still"] or new["duration"] >= used - 0.001, "Replacement is too short"
        )
        p["assets"][k] = new
        return [k]
    if op == "nested":
        k = a.pop(0)
        parent = editable(p, k)
        seq = parent["sequence"]
        check(
            "join" not in parent and a[0].lower() not in ("project", "import"),
            "Edit the source clips before joining",
        )
        ids = edit(seq, a, root, notes)
        validate(seq)
        from engine.model import duration

        check(
            abs(duration(seq) - parent["length"]) < 1e-6,
            "Keep the nested duration unchanged",
        )
        return [k, *ids]
    if op == "multicam":
        auto = len(a) == 5 and a[-1].lower() == "sync"
        k, name, tag, at = a[:4] if auto else a
        c = editable(p, k)
        stamp = sec(at) + c["offset"] - c["at"]
        check(
            tag.lower() == "at" and "asset" in c and 0 <= stamp < c["span"],
            "Use MULTICAM clip asset AT timelineTime",
        )
        delay = 0
        if auto:
            from engine.audio import sync_sources

            check(
                not any(c.get(k) for k in ("reverse", "remap", "freeze"))
                and abs(c["span"] - c["length"]) < 1e-6,
                "Sync before retiming",
            )
            delay = sync_sources(root, p["assets"][c["asset"]], p["assets"][name])
            check(
                c["in"] + stamp + delay >= 0, "Switch later so camera two has started"
            )
        check(
            p["assets"][name]["width"]
            and p["assets"][name]["duration"] >= c["in"] + c["length"] + delay - 0.0001,
            "Angle too short. Trim master source OUT or use a longer angle",
        )
        offsets = (
            c.setdefault("angle_offsets", {}) if auto else c.get("angle_offsets", {})
        )
        offsets.pop(str(stamp), None)
        if auto:
            offsets[str(stamp)] = delay
        c["angles"] = sorted(
            [v for v in c.get("angles", []) if v[0] != stamp] + [[stamp, name]]
        )
        return [k]
    if op == "join":
        from engine.nodes import JOINS
        from engine.model import ease

        first, second, kind, tag, key, *rest = a
        curve = rest[0] if rest else "linear"
        ease(0.5, curve)
        l, r = editable(p, first), editable(p, second)
        check(
            kind in JOINS
            and tag.lower() == "as"
            and l["at"] <= r["at"] < l["at"] + l["dur"] <= r["at"] + r["dur"] + 1e-8,
            "Overlap the outgoing and incoming clips before JOIN",
        )
        edit(p, ["compound", key, "on", l["track"], first, second], root)
        clips[key]["join"] = [first, second, kind, curve]
        overlap = l["at"] + l["dur"] - r["at"]
        nodes = clips[key]["sequence"]["clips"]
        nodes[first]["joinout"] = overlap
        nodes[second]["joinin"] = overlap
        return [key, first, second]
    if op == "duel":
        import json

        check(a.pop(0) == "add")
        ref = a.pop(0)
        data = json.loads(safe(root / "assets", ref).read_text(encoding="utf8"))
        check(
            all(data.get(key) for key in ("a", "b", "shots", "hits", "splashes")),
            "Invalid duel choreography",
        )
        d = options(a)
        k = d.pop("as", "duel")
        add(p, k, "duel", "", d)
        clips[k]["score"] = ref
        return [k]
    if op == "gauge":
        check(a.pop(0) == "add")
        d = options(a)
        k = d.pop("as", "gauge")
        add(p, k, "gauge", "", d)
        return [k]
    if op == "node":
        import json
        from engine.registry import get

        check(a.pop(0).lower() == "add", "Use NODE add KIND")
        kind = a.pop(0)
        check(
            get(kind) and kind not in ("scene", "duel", "gauge"),
            f"Node '{kind}' is not registered. See HELP nodes",
        )
        d = options(a)
        k = d.pop("as", kind)
        params = json.loads(d.pop("params", "{}"))
        if kind == "neon":
            from engine import fonts, neon

            fonts.settle(root, params, "axes" in params)
            neon.params(params)
        add(p, k, kind, "", d)
        clips[k]["params"] = params
        return [k]
    if op == "fx":
        from .effects import fx_command

        return fx_command(p, a, root, add, editable, notes)
    if op == "cutout":
        from .cutouts import command as cutout_command

        return cutout_command(p, a, root, editable, notes)
    if op == "popout":
        from .effects import popout

        return popout(p, a, root, editable, notes)
    if op == "formula":
        from .scenes import formula_command

        return formula_command(p, a, root, add, editable, notes)
    if op == "chart":
        from .charts import command as chart_command

        return chart_command(p, a, root, add, editable, notes)
    if op == "template":
        from .templates import template_command

        return template_command(p, a, root, add, editable)
    if op == "brand":
        from .templates import brand_command

        return brand_command(p, a, root)
    if op == "scene":
        from .scenes import scene_command

        return scene_command(p, a, root, add, editable)
    if op in ("lottie", "waveform"):
        check(a.pop(0) == "add")
        ref = a.pop(0)
        d = options(a)
        k = d.pop("as", op + str(len(clips) + 1))
        if op == "lottie":
            from engine.nodes import animation

            file = safe(root / "assets", ref)
            anim = animation(file)
            check(file.parent == root / "assets" and file.suffix == ".json")
            ref = "lottie_" + k
            check(ref not in p["assets"])
            p["assets"][ref] = dict(
                path="assets/" + file.name,
                duration=anim.lottie_animation_get_duration(),
                audio=False,
                width=0,
                graphic=True,
            )
        info = p["assets"][ref]
        if op == "waveform":
            check(info["audio"], "Waveform needs an audio stream")
        d.setdefault("dur", info["duration"])
        add(p, k, op, "", d)
        clips[k]["ref"] = ref
        return [k]
    if op == "crop":
        k, ratio = a[:2]
        c = editable(p, k)
        info = p["assets"][c["asset"]]
        x, y = vector(a[2]) if len(a) > 2 else (0.5, 0.5)
        u, v = map(float, ratio.split(":"))
        check(min(u, v) > 0)
        factor = u * info["height"] / (v * info["width"])
        w, h = min(1.0, factor), min(1.0, 1 / factor)
        left = max(0, min(1 - w, x - w / 2))
        top = max(0, min(1 - h, y - h / 2))
        c["crop"] = [left, top, left + w, top + h]
        return [k]
    if op == "compound":
        from engine.analysis_edits import compound

        k, tag, target, *ids = a
        check(tag.lower() == "on" and ids)
        q, start, dur = compound(p, ids)
        add(p, k, "compound", "", dict(at=start, dur=dur, on=target))
        clips[k]["sequence"] = q
        return [k, *ids]
    if op in ("stabilize", "reframe", "desilence"):
        from engine.analysis_edits import analyze_edit, silence_cut

        k = a[0]
        c = editable(p, k)
        if op == "desilence":
            return silence_cut(p, k, c, root, sec(a[1]) if len(a) > 1 else 0.08)
        if op == "stabilize":
            from perception.steady import command as steady_command

            steady_command(p, k, c, a[1:], root, notes)
            return [k]
        analyze_edit(
            p,
            c,
            root,
            a[1] if len(a) > 1 else True,
        )
        return [k]
    if op == "beats":
        from perception import ear

        # The same onsets as always, but each one at the moment where it really begins
        rows, hits = analyze_file(asset(a[0]), metrics)["beats"], [h[0] for h in ear.listen(root, p["assets"][a[0]])["hits"]]
        lag = p["assets"][a[0]].get("audio_start", 0)
        near = [min(hits, key=lambda h: abs(h - lag - t), default=t + lag) - lag for t in rows]
        p["beats"] = sorted({round(h, 4) if abs(h - t) < 0.025 else t for h, t in zip(near, rows)})
        p.pop("pulse", None)
        return a
    if op == "time":
        return time_command(p, a, root, notes)
    if op == "audio" and a[0].lower() == "master":
        rest = a[1:]
        if [x.lower() for x in rest] == ["off"]:
            p.pop("master", None)
            return ["project"]
        d = options(rest)
        goal = dict(lufs=number(d.pop("lufs", "-14")), peak=number(d.pop("peak", "-1")))
        check(not d and -40 <= goal["lufs"] <= -5 and -20 <= goal["peak"] <= 0, "Use AUDIO master LUFS -14 PEAK -1, with LUFS -40..-5 and PEAK -20..0, or AUDIO master off")
        p["master"] = goal
        return ["project"]
    if op == "marker":
        if len(a) == 2 and a[0].lower() == "drop":
            del p["markers"][a[1]]
            return [a[1]]
        p["markers"][a[0]] = sec(a[-1])
        return [a[0]]
    if op == "track":
        if a[0] in ("raise", "drop") and len(a) == 2:
            a.append("")
        sub, value, k = a
        if sub == "add":
            check(k not in tracks)
            tracks[k] = dict(type=value)
        elif sub in ("lock", "mute", "hide", "solo"):
            tracks[value][sub] = flag(k)
            k = value
        elif sub == "volume":
            check(0 <= number(k) <= 10, "Use a volume from 0 to 10. 1 changes nothing")
            tracks[value][sub] = number(k)
            k = value
        elif sub == "pan":
            check(-1 <= number(k) <= 1, "Use a pan from -1 (left) to 1 (right)")
            tracks[value][sub] = number(k)
            k = value
        elif sub == "drop":
            left = [j for j, c in clips.items() if c["track"] == value]
            check(not left, f"Track {value} still holds {', '.join(left[:5])}")
            check(len(tracks) > 1, "Keep at least one track")
            del tracks[value]
            k = value
        elif sub == "raise":
            tracks[value] = tracks.pop(value)
            k = value
        else:
            raise ValueError("Unknown track action")
        return [k]
    if op == "captions":
        sub, file = a[:2]
        d = options(a[2:])
        ids = []
        if sub == "import":
            doc = pysubs2.load(str(safe(root / "assets", file)))
            rows = [
                dict(start=e.start / 1000, end=e.end / 1000, text=e.plaintext)
                for e in doc
            ]
            if file.lower().endswith(".ass"):
                p.setdefault("ass", {})[file] = doc.to_string("ass")
                for i, row in enumerate(rows):
                    row["ass"] = [file, i]
        elif sub == "auto" and file in clips:
            from perception.words import phrases

            most = number(d.pop("max", "7" if p["width"] >= p["height"] else "4"))
            check(1 <= most <= 20 and most == int(most), "Use MAX 1 to 20 words at a time")
            check(d.pop("model", "tiny") == "tiny", "For a clip the model is tiny. Name the asset to use another one")
            rows = phrases(p, root, file, int(most))
            check(rows, f"No speech was recognised in '{file}'")
            d.setdefault("wrap", str(round(0.86 * p["width"])))
        elif sub == "auto":
            rows = transcript(asset(file), d.pop("model", "tiny"))
        elif sub == "style":
            for k, c in clips.items():
                if c["track"] == file and c["kind"] == "text":
                    style(editable(p, k), d, p)
                    ids.append(k)
            return ids
        else:
            raise ValueError("Invalid caption command")
        prefix = d.pop("prefix", "caption")
        for i, row in enumerate(rows):
            k = prefix + str(i)
            s = row["start"]
            add(p, k, "text", row["text"], {**d, "at": s, "dur": row["end"] - s})
            if "ass" in row:
                clips[k]["ass"] = row["ass"]
            if "words" in row:
                clips[k]["words"] = [[x - s, y - s] for x, y, _ in row["words"]]
            ids.append(k)
        return ids
    if op == "adjust" and a[0].lower() == "all":
        from .effects import WHOLE as layer, whole

        d = options(a[1:])
        check(d, "Say what to change, for example ADJUST all CONTRAST 10")
        style(whole(p, add, editable, p["clips"].get(layer, {}).get("follow", layer not in p["clips"])), d, p)
        return [layer]
    if op in ("text", "shape", "clip", "adjust") and a[0].lower() == "add":
        a.pop(0)
        value = a.pop(0) if op != "adjust" else ""
        d = options(a)
        k = d.pop("as", op + str(len(clips) + 1))
        room = d.pop("insert", None) if op == "clip" else None
        add(p, k, op, value, d)
        if room:
            from .arrange import make_room, mode

            return [k, *make_room(p, k, mode(room), notes)]
        return [k]
    if op == "keyframe":
        return keyframe(p, a, root)
    if op == "transition" and a[0].lower() == "between":
        from .arrange import between

        return between(p, a[1:], editable, notes)
    if op in ("set", "effect", "transition", "attach"):
        k = a.pop(0)
        c = editable(p, k)
        if op == "set":
            style(c, options(a), p)
        elif op == "effect":
            style(c, {a[0]: a[1]}, p)
        elif op == "attach":
            src, box = a
            pts = track(asset(src), c["at"], c["at"] + c["dur"], p["fps"], vector(box))
            check(pts, "No tracking frames")
            for i, axis in enumerate("xy"):
                c["keys"][axis] = [
                    [pt[0] + c["offset"], pt[i + 1], "linear"] for pt in pts
                ]
        else:
            from engine.model import ease

            side, name, *rest = a
            side = side.lower()
            check(side in ("in", "out"), "Use TRANSITION ID in|out NAME T, or TRANSITION between LEFT RIGHT NAME T")
            field = "intro" if side == "in" else "outro"
            if name.lower() == "off" and not rest:
                c.pop(field, None)
                return [k]
            if name not in ANIMS:
                raise EditError(f"No transition is called '{name}'", "not_found", "TRANSITION list shows them", closest(name, ANIMS))
            check(rest and sec(rest[0]) > 0, "Say how long, for example TRANSITION title in fade 0.4")
            curve = rest[1] if len(rest) > 1 else "ease-in-out"
            ease(0.3, curve)
            attach(c)
            c[field] = [name, sec(rest[0]), curve]
        return [k]
    sub = a.pop(0).lower()
    k = a.pop(0)
    c = editable(p, k)
    if op == "color" and sub == "hsl":
        d = options(a)
        ch = d.pop("channel")
        check(ch in COLORS)
        c.setdefault("hsl", {})[ch] = [
            number(d.get(v, 0)) for v in ("hue", "sat", "lum")
        ]
    elif op == "mask" and sub == "clear":
        c.pop("masks", None)
        if c["kind"] != "shape":
            c.pop("mask", None)
    elif op == "mask" and sub == "stack":
        mode = a.pop(0)
        check(mode in ("union", "subtract", "intersect", "xor"))
        d = options(a)
        d["mask"] = d.pop("shape")
        node = {"operation": mode}
        style(node, d, p)
        c.setdefault("masks", []).append(node)
    elif op == "mask" and sub == "add":
        d = options(a)
        d["mask"] = d.pop("shape")
        style(c, d, p)
    elif op == "audio" and sub == "duck" and [x.lower() for x in a] == ["off"]:
        c.pop("duck", None)
    elif op == "audio" and sub == "duck":
        check(a[0].lower() == "under" and a[1] in clips)
        d = options(a[3:])
        c["duck"] = [
            a[1],
            number(a[2]),
            sec(d.get("attack", ".12")),
            sec(d.get("release", ".4")),
        ]
    elif op == "audio" and sub == "dsp":
        from engine.audio import SIDES, VOICES

        key, v = a[0].lower(), a[1]
        known = "voice mono eq highpass lowpass gate deess compress limit lufs denoise pitch echo reverb vocals formant".split()
        check(len(a) == 2 and key in known, "AUDIO dsp has " + ", ".join(known))
        if v.lower() == "off":
            c.get("dsp", {}).pop(key, None)
            return [k]
        if key == "voice":
            check(v in VOICES, "Voices are " + ", ".join(VOICES))
        if key == "mono":
            check(v in SIDES, "Use mono left, right or mix")
        if key in ("voice", "denoise") and "asset" in c:
            from engine.audio import noise_floor

            c["noise"] = analyze_file(asset(c["asset"]), noise_floor)
        if key in ("highpass", "lowpass"):
            check(20 <= number(v) <= 20000, f"Use {key} 20..20000 Hz")
        if key in ("gate", "deess"):
            check(0 < number(v) <= 1, f"Use {key} above 0 and up to 1")
        if key == "eq":
            bands = [vector(x) for x in v.split(";") if x.strip()]
            check(1 <= len(bands) <= 12 and all(len(b) == 3 and 10 <= b[0] <= 22000 and b[1] > 0 and abs(b[2]) <= 40 for b in bands), "eq is Hz,Q,dB, and more bands after a semicolon")
            c.setdefault("dsp", {})[key] = bands if len(bands) > 1 else bands[0]
            return [k]
        if key == "vocals":
            check(0 <= number(v) <= 1, "Use vocals 0..1")
        if key == "formant":
            check(-12 <= number(v) <= 12, "Use formant -12..12 semitones")
        c.setdefault("dsp", {})[key] = v if key in ("voice", "mono") else number(v)
    elif op == "speed":
        if sub == "curve":
            d = options(a)
            check(d["preset"] in RAMPS, "Speed curves: " + ", ".join(RAMPS))
            vals = RAMPS[d["preset"]]
            # The speed changes smoothly and never drops to zero between two points
            c["remap"] = smoothed([[i / (len(vals) - 1), v, "linear"] for i, v in enumerate(vals)], "flow")
            c.pop("plays", None)
            method = d.get("hyperframe", "optical_flow")
            check(method in ("optical_flow", "rife", "off"))
            c["flow"] = method == "optical_flow"
            if method == "rife":
                c["rife"] = "rife49.onnx"
            else:
                c.pop("rife", None)
        elif sub == "set":
            if "ripple" in [str(x).lower() for x in a]:
                from .arrange import retimed

                return retimed(p, k, a, lambda x: edit(p, x, root, notes), notes)
            v = number(a.pop(0))
            check(0.1 <= v <= 100)
            factor = c["length"] / v / c["span"]
            for field in ("offset", "dur", "span"):
                c[field] *= factor
            c.pop("remap", None)
            c.pop("plays", None)
            style(c, options(a), p)
        else:
            raise ValueError("Use SPEED set or curve")
    elif op == "clip":
        from .arrange import arrange

        if sub == "nudge":
            from .sync import nudge

            return nudge(p, k, a, root, notes)
        done = arrange(p, sub, k, a, lambda x: edit(p, x, root, notes), notes)
        if done is not None:
            return done
        at = c["at"]
        end = at + c["dur"]
        if c.get("link") and sub in (
            "split",
            "trim",
            "delete",
            "lift",
            "ripple",
            "slip",
            "reverse",
        ):
            group = c["link"]
            members = [j for j, v in clips.items() if v.get("link") == group]
            if len(members) > 1:
                suffix = (
                    options(a.copy()).get("as", k + "_R") if sub == "split" else None
                )
                for j in members:
                    editable(p, j).pop("link")
                result = []
                for j in members:
                    args = a.copy()
                    if suffix:
                        args = [
                            "at",
                            options(args)["at"],
                            "as",
                            suffix if j == k else j + "_R",
                        ]
                    if sub == "trim" and j != k:
                        v = clips[j]
                        args = [
                            str(v["at"] + sec(a[0]) - at),
                            str(v["at"] + v["dur"] + sec(a[1]) - end),
                        ]
                    affected = edit(p, ["clip", sub, j, *args], root)
                    result.extend(affected)
                    if j in clips:
                        clips[j]["link"] = group
                    if suffix:
                        clips[affected[-1]]["link"] = suffix
                return result
        if sub == "split":
            d = options(a)
            s = sec(d["at"])
            check(at < s < end, "Split inside clip")
            j = d.get("as", k + "_R")
            r = deepcopy(c)
            trim(r, s, end)
            trim(c, at, s)
            divided(c, r)
            put(p, j, r)
            return [k, j]
        elif sub in ("duplicate", "loop", "boomerang", "extract"):
            d = options(a)
            j = d["as"]
            r = deepcopy(c)
            r.pop("link", None)
            r["at"] = sec(d.get("at", at if sub == "extract" else end))
            r["track"] = d.get("on", "A1" if sub == "extract" else c["track"])
            if sub == "boomerang":
                r["reverse"] = not c.get("reverse")
            if sub == "extract":
                c["link"] = r["link"] = k
                c["mute"] = True
                r["mute"] = False
            put(p, j, r)
            return [k, j]
        elif sub == "attributes":
            dest = editable(p, a[-1])
            dest.update(
                deepcopy(
                    {
                        key: v
                        for key, v in c.items()
                        if key
                        not in "kind track at dur in length span offset sourcefps asset text follow by".split()
                    }
                )
            )
            if dest.get("asset") != c.get("asset"):
                loosened(dest)
        elif sub == "replace":
            info = p["assets"][a[-1]]
            need = c["in"] + c["length"]
            if not info["still"] and info["duration"] < need - 1.01 / (info["fps"] or 30):  # One picture more or less is rounding
                raise EditError(f"'{a[-1]}' is {info['duration']:.2f} s long, and the clip shows it up to {need:.2f} s", "out_of_range", "Trim the clip first, or choose a longer file")
            if c["asset"] != a[-1]:
                loosened(c)
            c.update(asset=a[-1], sourcefps=info["fps"] or p["fps"])
        elif sub == "reverse":
            c["reverse"] = not c.get("reverse")
        elif sub == "freeze":
            from engine.model import source

            c["in"] = float(source(c, sec(a[-1]) - at + c["offset"]))
            c.update(freeze=True, reverse=False)
            c["remap"] = [[0, 0, "hold"]]
            c.pop("plays", None)
        elif sub == "move":
            d = options(a)
            t = sec(d["at"])
            edges = [
                s
                for j, v in clips.items()
                if j != k
                for s in (v["at"], v["at"] + v["dur"])
            ] + list(p["markers"].values())
            if "snap" in d and edges:
                nearest = min(edges, key=lambda e: abs(t - e))
                if abs(nearest - t) <= sec(d["snap"]):
                    t = nearest
            for j, v in clips.items():
                if j == k or (c.get("link") and c["link"] == v.get("link")):
                    editable(p, j)["at"] += t - at
            c["track"] = d.get("on", c["track"])
            editable(p, k)
        elif sub == "link":
            c["link"] = editable(p, a[-1])["link"] = k
        elif sub == "unlink":
            c.pop("link", None)
        elif sub == "slip":
            c["in"] += sec(a[-1])
        elif sub == "trim":
            extend(p, c, sec(a[0]), sec(a[1]))
            trim(c, sec(a[0]), sec(a[1]))
            alone = [x for x in clips.values() if x.get("scene") == c.get("scene")] == [c]
            if (c["kind"] == "neon" or "template" in c and alone) and not any(c["keys"].values()):
                # A design or a neon word plays its entrance and exit within its new length.
                c.update(offset=0, span=c["dur"], length=c["dur"])
        elif sub == "roll":
            r = editable(p, a[0])
            s = sec(a[-1])
            check(abs(end - r["at"]) < 1e-6)
            trim(c, at, s)
            trim(r, s, r["at"] + r["dur"])
        elif sub == "slide":
            l, r = editable(p, a[0]), editable(p, a[1])
            dt = sec(a[-1])
            trim(l, l["at"], at + dt)
            trim(r, end + dt, r["at"] + r["dur"])
            c["at"] += dt
        elif sub in ("lift", "delete", "ripple"):
            del clips[k]
            if sub == "ripple":
                for v in clips.values():
                    if v["track"] == c["track"] and v["at"] >= end:
                        v["at"] -= c["dur"]
        else:
            raise ValueError("Unknown clip operation")
    else:
        raise ValueError("Unknown command " + op + " " + sub)
    return [k]


def time_command(p, a, root, notes):
    """TIME add CLIP NAME [AT T] [FOR T] ..., TIME off CLIP [NAME]: ready-made plays with time."""
    from engine import timeplay

    form = "Use TIME add CLIP NAME [AT T] [FOR T], TIME off CLIP [NAME], or TIME list"
    sub = a.pop(0).lower() if a else ""
    if sub not in ("add", "off") or not a:
        raise EditError("TIME has no such form", "syntax", form)
    k = a.pop(0)
    c = editable(p, k)
    if sub == "off":
        name = a.pop(0).lower() if a else "all"
        left = [r for r in c.get("plays", []) if name not in ("all", r["name"])]
        if a or len(left) == len(c.get("plays", [])):
            raise EditError(f"'{k}' has no play with time" + (f" called '{name}'" if name != "all" else ""), "not_found", form)
        c["plays"] = left
        timeplay.settle(c)
        return [k]
    if not a:
        raise EditError("Name a play with time", "syntax", form)
    name = a.pop(0).lower().replace("_", "-")
    if name not in timeplay.PLAYS:
        raise EditError(f"No play with time is called '{name}'", "not_found", "TIME list shows them", closest(name, timeplay.PLAYS))
    if p["tracks"][c["track"]]["type"] == "audio" or c["kind"] in ("shape", "adjust", "waveform"):
        raise EditError("Plays with time need a clip that moves", "invalid")
    if c.get("freeze"):
        raise EditError(f"'{k}' is a frozen picture", "invalid", "CLIP freeze cannot be combined with TIME")
    if "remap" in c and not c.get("plays"):
        raise EditError(f"'{k}' has a time curve of its own", "invalid", f"Take it off first: KEYFRAME clear {k}.time")
    row, d = dict(name=name), options(a)
    if "at" in d:
        row["at"] = seconds(d.pop("at"), p) + c["offset"]
    if "for" in d:
        row["long"] = seconds(d.pop("for"), p)
    if "beat" in d:
        row["beat"] = seconds(d.pop("beat"), p) + c["offset"]
    if d.get("hits", "").lower().rstrip("s") in ("beat", "half", "bar", "hit"):
        from .sync import aligned, moments

        row["on"] = d.pop("hits").lower().rstrip("s")
        row["hits"] = [round(t + c["offset"], 6) for t in aligned(moments(p, root, row["on"]), c)]
    elif "hits" in d:
        row["hits"] = [round(x + c["offset"], 6) for x in vector(d.pop("hits"))]
    for f in ("back", "times", "amount", "rate", "bpm"):
        if f in d:
            row[f] = number(d.pop(f))
    if d:
        raise EditError(f"TIME has no setting '{next(iter(d))}'", "unknown_property", "Settings are AT, FOR, BACK, TIMES, AMOUNT, RATE, BPM, BEAT and HITS")
    if timeplay.PLAYS[name].get("beats") and not {"hits", "bpm"} & set(row):  # The beat of the film, exactly
        from .sync import aligned, moments

        try:
            row["hits"], row["on"] = [round(t + c["offset"], 6) for t in aligned(moments(p, root, "beat"), c)], "beat"
        except (EditError, KeyError):
            row.pop("hits", None)  # There is no music, so checked() says what is missing
    try:
        row = timeplay.checked(row, c)
        stack = [r for r in c.get("plays", []) if r["name"] != name or r["at"] + r["long"] <= row["at"] + 1e-6 or r["at"] >= row["at"] + row["long"] - 1e-6]
        check(len(stack) < timeplay.MOST, f"A clip can hold {timeplay.MOST} plays with time")
        c["plays"] = sorted([*stack, row], key=lambda r: r["at"])
        timeplay.settle(c)
    except ValueError as exc:
        raise EditError(str(exc), "invalid", form) from None
    from engine.audio import audible

    if c["kind"] == "clip" and p["assets"][c["asset"]].get("audio") and audible(p, c) and c.get("volume", 1) > 0.02:
        notes.append(dict(code="sound_bent", clip=k, message=f"The sound of '{k}' is bent as well. SET {k} MUTE on silences it"))
    return [k]


MASKKEYS = "points mx my mw mh radius feather angle expand".split()


def animated_part(p, path):
    """Resolve CLIP.PROPERTY or CLIP.maskN.PROPERTY for editing."""
    check("." in path, "Use CLIP.PROPERTY, for example title.scale")
    k, prop = path.rsplit(".", 1)
    match = re.fullmatch(r"(.+)\.mask(\d+)", k)
    if not match:
        return k, editable(p, k), prop
    k, index = match.groups()
    parent = editable(p, k)
    check(int(index) < len(parent.get("masks", [])), "That mask does not exist")
    check(prop in MASKKEYS, "That mask property cannot be animated")
    target = parent["masks"][int(index)]
    target.setdefault("keys", {})
    target["offset"], target["span"] = parent["offset"], parent["span"]
    return k, target, prop


def follow_sound(p, a, root):
    """KEYFRAME audio CLIP.PROPERTY FROM CLIP: a value that moves with what is heard."""
    import numpy as np
    from engine.audio import BANDS, eased, envelope, thinned
    from engine.model import source

    k, c, prop = animated_part(p, a.pop(0))
    d = options(a)
    check("from" in d, "Use KEYFRAME audio CLIP.PROPERTY FROM SOUNDCLIP [BAND bass|mid|high|all] [LOW V] [HIGH V] [FALL T]")
    s = p["clips"][d.pop("from")]
    info = p["assets"].get(s.get("asset"), {})
    check(info.get("audio"), "FROM names a clip with sound")
    check(prop in NUM, "Expected numeric property")
    base = c.get(prop, PROPERTIES[prop].get("default", 0))
    band, fall = d.pop("band", "bass").lower(), seconds(d.pop("fall", "0.18"), p)
    check(band in BANDS, "BAND is " + ", ".join(BANDS))
    low, high = number(d.pop("low", str(base))), number(d.pop("high", str(base * 1.25 if base else 1)))
    check(not d and 0 < fall <= 5, "Settings are BAND, LOW, HIGH and FALL up to 5 s")
    rate = 60
    e = analyze_file(safe(root, info["path"]), lambda x: envelope(x, band, rate))
    owner = p["clips"][k]
    t = np.arange(0, owner["dur"] + 0.5 / rate, 1 / rate)
    at = owner["at"] + t - s["at"]  # Seconds since the sound clip begins
    heard = (at >= 0) & (at < s["dur"])
    where = (source(s, at + s["offset"]) - info.get("audio_start", 0)) * rate
    v = np.where(heard, np.interp(where, np.arange(len(e)), e), 0)
    v = low + (high - low) * eased(v, rate, fall)
    keep = thinned(t, v, 0.02 * max(1e-9, abs(high - low)))
    check(len(keep) <= 4000, "The movement needs more than 4000 keys. Raise FALL or shorten the clip")
    c["keys"][prop] = [[round(float(t[i]) + c["offset"], 5), round(float(v[i]), 5), "linear"] for i in keep]
    return [k]


def keyframe(p, a, root=None):
    from engine import curves

    sub = a.pop(0).lower()
    subs = ("set", "replace", "insert", "remove", "smooth", "clear", "audio")
    check(sub in subs, "Use KEYFRAME " + ", ".join(subs))
    if sub == "audio":
        return follow_sound(p, a, root)
    k, c, prop = animated_part(p, a.pop(0))
    if sub in ("set", "replace"):
        keys(c, prop, a, p, sub == "replace")
        return [k]
    rows = curves.rows_of(c, prop)
    if sub == "insert" and not rows:
        if prop == "time":
            rows = [[0, 0, "linear"], [c["span"], 1, "linear"]]
        else:
            check(prop in NUM, "Expected numeric property")
            start = c.get(prop, PROPERTIES[prop].get("default"))
            check(start is not None, f"Use KEYFRAME set to give {prop} a first value")
            at = seconds(a[1], p) + c["offset"]
            curves.store(c, prop, [[at, start, "linear"]])
            return [k]
    check(rows, "That property has no keyframes")
    if sub in ("insert", "remove"):
        check(len(a) == 2 and a[0].lower() == "at", f"Use KEYFRAME {sub} ID.PROP AT T")
        at = seconds(a[1], p) + c["offset"]
    if sub == "insert":
        rows = curves.insert(rows, at)
    elif sub == "smooth":
        ends = a[0].lower() if a else "rest"
        check(ends in ("rest", "open"), "Ends are rest or open")
        rows = curves.smooth(rows, ends)
    elif sub == "remove":
        kept = [r for r in rows if abs(r[0] - at) > 0.5 / p["fps"]]
        check(len(kept) < len(rows), "There is no key at that time")
        rows = kept
    if prop == "time":
        c.pop("plays", None)
    if rows and sub != "clear":
        curves.store(c, prop, rows)
    elif prop == "time":
        c.pop("remap")
    else:
        del c["keys"][prop]
    return [k]


def validate(p):
    from PIL import ImageColor
    from engine.nodes import bezier

    ImageColor.getcolor(p["background"], "RGBA")
    for c in p["clips"].values():
        for m in [c, *c.get("masks", [])]:
            if m.get("mask") == "bezier":
                bezier(m["points"])
            if m.get("mask") == "polygon":
                check(len(m["points"]) >= 3, "A polygon needs three vertices")
            if "crop" in m:
                x, y, r, b = m["crop"]
                check(
                    0 <= x < r <= 1 and 0 <= y < b <= 1,
                    "Crop bounds must increase within 0..1",
                )
            check(
                m.get("radius", 0) >= 0 and m.get("feather", 0) >= 0,
                "Radius and feather must be nonnegative",
            )
        for field in (
            "color",
            "inner",
            "chroma",
            "box",
            "gradient",
            "highlight",
            "glowcolor",
        ):
            if field in c:
                ImageColor.getcolor(c[field], "RGBA")
        check(
            c.get("align", "center") in ("left", "center", "right"),
            "Expected left, center or right",
        )
        check(
            c.get("style", "wave") in PROPERTIES["style"]["choices"],
            "Unknown text animation",
        )
        check(
            c.get("origin", "center") in ("left", "center", "right"),
            "ORIGIN is left, center or right",
        )
        check(c.get("unit", "word") in ("char", "word", "line"), "Unknown stagger unit")
        for span in c.get("spans", []):
            ImageColor.getcolor(span["color"], "RGBA")
            check(0 <= span["from"] < span["to"], "SPANS need from < to")
        check(
            0 < c.get("size", 1) <= 4096 and c.get("leading", 1) > 0,
            "Invalid font metrics",
        )
        check(
            c["track"] in p["tracks"]
            and c["at"] >= -1e-8
            and c["dur"] > 0
            and c["offset"] >= -1e-8
            and c["offset"] + c["dur"] <= c["span"] + 1e-6,
            "Invalid edit or insufficient handles",
        )
        if "asset" in c and not c.get("freeze"):
            info = p["assets"][c["asset"]]
            check(
                info["still"] or 0 <= c["in"] <= info["duration"] - c["length"] + 0.001,
                "Slip outside source",
            )


SPLICE = 0.006  # Seconds of fade on each side of a speech cut


def ripple_words(p, cuts):
    """Apply the original boundaries from right to left, retaining local clocks."""
    changed = []
    clips = p["clips"]

    def soften(c, start=False, stop=False):
        """A cut in the middle of a sound clicks unless both sides meet at silence."""
        a, b = c.get("splice", [0, 0])
        c["splice"] = [SPLICE if start else a, SPLICE if stop else b]

    if any(c.get("duck") or "joinin" in c or "joinout" in c for c in clips.values()):
        raise ValueError(
            "Make transcript cuts before ducking or adding joined transitions"
        )
    for a, b in reversed(cuts):

        def shift(t):
            return t - max(0, min(b, t) - a)

        for k, c in list(clips.items()):
            lo, hi = c["at"], c["at"] + c["dur"]
            if hi <= a or (k == WHOLE and c.get("follow")):
                continue  # A layer over everything takes its new length afterwards
            editable(p, k)
            changed.append(k)
            if lo >= b:
                c["at"] = shift(lo)
            elif lo >= a and hi <= b:
                del clips[k]
            elif lo >= a:
                trim(c, b, hi)
                c["at"] = a
                soften(c, start=True)
            else:
                if hi > b:
                    right = deepcopy(c)
                    trim(right, b, hi)
                    right["at"] = a
                    soften(right, start=True)
                    divided(c, right)
                    suffix = 1
                    while f"{k}_word{suffix}" in clips:
                        suffix += 1
                    name = f"{k}_word{suffix}"
                    if right.get("link"):
                        right["link"] += f"_word{round(a * p['fps'])}"
                    put(p, name, right)
                    changed.append(name)
                trim(c, lo, a)
                soften(c, stop=True)
        p["beats"] = sorted(set(shift(t) for t in p["beats"] if not a <= t < b))
        p["markers"] = {k: shift(t) for k, t in p["markers"].items()}
    return changed
