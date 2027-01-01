"""The very small timeline: up to five seconds of the film, picture by picture and in steps of 0.01 s.

INSPECT detail gives it as numbers, SHEET ... --detail as one picture that an AI can look at. Both
measure the finished film: what is drawn and what is mixed, not what the clips were meant to do."""

import base64, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv, numpy as np

from engine.audio import audible, write_mix
from engine.model import RATE, duration, frames_in
from engine.store import scratch
from . import ear, visibility

MOST = 5.0  # Seconds in one look
AROUND = 4.0  # Seconds before and after that say what loud means here
STEP = RATE // 100
BLACK, SAME = 3.0, 0.03
HOLE = 0.1  # Seconds. Longer empty places are meant


def stretch(p, a, b):
    end = duration(p)
    if end <= 0:
        raise ValueError("Add a clip first")
    a, b = max(0.0, min(a, b)), min(end, max(a, b))
    if b - a < 1 / p["fps"]:
        raise ValueError("Name two times inside the film, at least one picture apart")
    if b - a > MOST + 1e-6:
        raise ValueError(f"The very small timeline shows up to {MOST:g} seconds at once")
    return a, b


def sound(p, root, a, b):
    """The mix between two moments: levels every 10 ms in dB, and every hit to the millisecond."""
    end = duration(p)
    u, v = max(0.0, a - AROUND), min(end, b + AROUND)
    with scratch(root / "cache") as tmp:
        raw = Path(tmp) / "mix.f32"
        write_mix(p, root, u, v, raw)
        x = np.fromfile(raw, "<f4").reshape(-1, 2)
    if not len(x) or float(np.abs(x).max()) < 1e-5:
        return None
    mono = x.mean(axis=1)
    first, n = round((a - u) * RATE), round((b - a) * 100)
    part = np.pad(mono[first : first + n * STEP], (0, max(0, n * STEP - len(mono[first:]))))
    level = np.sqrt((part.reshape(n, STEP) ** 2).mean(axis=1))
    hits = [[round(float(h[0]) + u, 4), h[1], h[2]] for h in ear.hits(x)]
    return dict(wave=part, levels=[round(max(-80.0, 20 * math.log10(max(1e-4, float(v)))), 1) for v in level], hits=[h for h in hits if a - 1e-6 <= h[0] <= b])


def pictures(p, root, a, b, thumbs=False):
    """Every picture between two moments: number, time, how much it changed in percent, and its light."""
    fps, rows, marks = p["fps"], [], {}
    first, last = frames_in(a, fps), min(frames_in(b, fps), frames_in(duration(p), fps) - 1)
    images, light = [], []
    with visibility.Look(p, root) as look:
        for n in range(max(0, first - 1), last + 1):
            images.append(look.frame(n / fps).astype(np.uint8))
            look.frames.clear()
            light.append(float(images[-1].mean()))
    skip = 1 if first > 0 else 0
    change = [0.0] + [float(cv.absdiff(x, y).mean()) for x, y in zip(images, images[1:])]
    small = [cv.resize(im, (32, 18), interpolation=cv.INTER_AREA).astype(np.int16) for im in images]
    for i in range(1, len(images) - 1):  # One picture that belongs to neither side
        sides = float(np.abs(small[i - 1] - small[i + 1]).mean())
        alone = min(float(np.abs(small[i] - small[i - 1]).mean()), float(np.abs(small[i + 1] - small[i]).mean()))
        if alone > 9 and alone > 4 * sides + 3:
            marks[i] = "stray"
    moving = np.median(change[1:]) if len(change) > 1 else 0.0
    for i in range(1, len(images)):
        if i in marks:
            continue
        if light[i] < BLACK and max(light) > 12:
            marks[i] = "black"
        elif change[i] < SAME and moving > 6 * SAME:
            marks[i] = "repeat"
    if sum(m == "repeat" for m in marks.values()) > 0.25 * len(images):  # The footage has fewer pictures a second than the film
        marks = {i: m for i, m in marks.items() if m != "repeat"}
    for i in range(skip, len(images)):
        n = first - skip + i
        rows.append([n, round(n / fps, 4), round(change[i] / 2.55, 2), round(light[i] / 2.55, 1), marks.get(i, "")])
    out = dict(rows=rows, images=images[skip:])
    if thumbs:
        out["thumbs"] = [packed(im) for im in images[skip:]]
    return out


def packed(im, wide=176):
    k = wide / im.shape[1]
    im = cv.resize(im, (wide, max(2, round(im.shape[0] * k))), interpolation=cv.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv.imencode(".jpg", im[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 74])[1]).decode()


def holes(p, a, b):
    """[(from, to, clip before, clip after)] where the lowest row with pictures is empty for a moment."""
    from dsl.sync import picture

    rows = {}
    for k, c in p["clips"].items():
        if picture(p, c) and not p["tracks"][c["track"]].get("hide"):
            rows.setdefault(c["track"], []).append((c["at"], c["at"] + c["dur"], k))
    if not rows:
        return []
    main = sorted(rows[next(k for k in p["tracks"] if k in rows)])
    out, fps = [], p["fps"]
    for (_, x, left), (y, _, right) in zip(main, main[1:]):
        n = frames_in(y, fps) - frames_in(x, fps)
        if 0 < n <= HOLE * fps + 1e-6 and x < b and y > a:
            others = any(u <= x + 1e-6 and v >= y - 1e-6 for t, r in rows.items() if t != p["clips"][left]["track"] for u, v, _ in r)
            if not others:
                out.append((x, y, left, right, n))
    return out


def clicks(p, root, a, b):
    """Edges at which a sound is cut in the middle of a wave, without a fade that hides it."""
    from engine.audio import analyze_file
    from engine.model import ends, safe, source

    asks = {}
    for k, c in p["clips"].items():
        if c["kind"] != "clip" or not p["assets"][c["asset"]].get("audio") or not audible(p, c) or c.get("volume", 1) < 0.01 or any(c.get(x) for x in ("remap", "reverse", "freeze", "preserve")):
            continue
        lag = p["assets"][c["asset"]].get("audio_start", 0) or 0
        first, last = ends(c)
        for side, t, fade in ((0, c["at"], c.get("fadein") or c.get("joinin") or (c.get("splice") or [0, 0])[0]), (1, c["at"] + c["dur"], c.get("fadeout") or c.get("joinout") or (c.get("splice") or [0, 0])[1])):
            local = c["offset"] + (c["dur"] if side else 0)
            if (fade and abs(local - (last if side else first)) < 0.02) or not a - 1e-6 <= t <= b + 1e-6:
                continue
            at = float(source(c, local)) - lag
            if any(  # The sound goes on in the next clip without a break
                j != k and v.get("asset") == c["asset"] and v["track"] == c["track"] and abs((v["at"] if side else v["at"] + v["dur"]) - t) < 1e-4
                and abs(float(source(v, v["offset"] + (0 if side else v["dur"]))) - lag - at) < 2 / RATE
                for j, v in p["clips"].items()
            ):  # fmt: skip
                continue
            asks.setdefault(c["asset"], []).append((k, side, t, at, c.get("volume", 1)))
    out = []
    for asset, rows in asks.items():

        def jumps(x):
            found = []
            for _, side, _, at, volume in rows:
                i = round(at * RATE) - side
                found.append(float(np.abs(np.asarray(x[i : i + 1])).max()) * volume if 0 <= i < len(x) else 0.0)
            return found

        for (k, side, t, _, _), jump in zip(rows, analyze_file(safe(root, p["assets"][asset]["path"]), jumps)):
            if jump > 0.015:
                out.append(dict(clip=k, side="end" if side else "start", at=round(t, 4), jump=round(jump, 3)))
    return sorted(out, key=lambda r: r["at"])


def closing(p, left, right, d):
    """The command that closes a hole of d seconds. The shot before it gets longer, because the one after
    it may lie on the beat. Without footage for that the one after it begins earlier."""
    from dsl.arrange import spare

    c = p["clips"][left]
    if c["kind"] != "clip" or spare(p, c)[1] >= d:
        return ["CLIP", "nudge", left, "end", "BY", f"{1000 * d:.3f}ms"]
    return ["CLIP", "nudge", right, "start", "BY", f"{-1000 * d:.3f}ms"]


def seams(p, root, cuts, reach=3):
    """Look at every picture around each cut. Yields (cut, stray, number of pictures looked at).

    stray is 2 when the first two pictures after the cut belong to another shot, -1 when the last one
    before it does, and None when all is well. Effects are left out, because they change pictures on purpose."""
    fps, bare = p["fps"], {}
    for k, c in p["clips"].items():
        if c["kind"] in ("clip", "compound") and p["tracks"][c["track"]]["type"] != "audio":
            bare[k] = {f: v for f, v in c.items() if f not in ("fx", "intro", "outro", "cutout", "strokes", "shadow", "glows", "blur")}
    end = frames_in(duration(p), fps)
    small = lambda a: cv.resize(a.astype(np.uint8), (48, 27), interpolation=cv.INTER_AREA).astype(np.int16)  # noqa: E731
    gap = lambda x, y: float(np.abs(x - y).mean())  # noqa: E731
    with visibility.Look({**p, "clips": bare}, root) as look:
        for e in cuts:
            n0 = frames_in(e["at"], fps)
            right, left = p["clips"][e["clip"]], p["clips"].get(e.get("left") or "")
            stray, count = None, 0
            for side, c in ((1, right), (-1, left)):
                if c is None or c["kind"] != "clip" or any(c.get(f) for f in ("plays", "remap", "freeze", "intro" if side > 0 else "outro")) or p["assets"][c["asset"]]["still"]:
                    continue
                numbers = [n0 + i for i in range(reach + 2)] if side > 0 else [n0 - 1 - i for i in range(reach + 2)]
                first, last = frames_in(c["at"], fps), min(end, frames_in(c["at"] + c["dur"], fps))
                numbers = [n for n in numbers if first <= n < last]
                if len(numbers) < 4:
                    continue
                pictures_ = {n: small(look.frame(n / fps)) for n in sorted(numbers)}
                look.frames.clear()
                count += len(numbers)
                steps = [gap(pictures_[x], pictures_[y]) for x, y in zip(numbers, numbers[1:])]
                for i in range(1, len(numbers) - 1):
                    others = max(steps[i:] + [0.5])
                    if steps[i - 1] > 14 and steps[i - 1] > 4 * others:
                        stray = side * i
                        break
                if stray:
                    break
            yield e, stray, count


def look(p, root, a, b, thumbs=False):
    """INSPECT detail: everything about a short stretch, with remarks and commands that would help."""
    from dsl import sync

    a, b = stretch(p, a, b)
    with ThreadPoolExecutor(1) as beside:
        heard = beside.submit(sound, p, root, a, b)
        fps, seen, noise = p["fps"], pictures(p, root, a, b, thumbs), heard.result()
    try:
        beat = sync.heard(p, root)
    except Exception:
        beat = None
    grid = [t for t in (beat or {}).get("beats", []) if a - 1e-6 <= t <= b + 1e-6]
    edges = []
    for e in sync.edges(p):
        if a - 0.5 / fps <= e["at"] <= b + 0.5 / fps:
            t = e["at"] if sync.exact(e) else sync.shown(p, e["at"])
            row = dict(clip=e["clip"], what=e["what"], at=round(e["at"], 4), shown=round(t, 4), picture=frames_in(t, fps))
            if e.get("left"):
                row["left"] = e["left"]
            if beat and beat["beats"]:
                row["beat_ms"] = round(1000 * (t - sync.nearest(beat["beats"], t)), 1)
            loud = [h for h in (noise or {}).get("hits", []) if h[1] >= 0.3]
            if loud:
                h = min(loud, key=lambda h: abs(h[0] - t))
                if abs(h[0] - t) < 0.25:
                    row["hit_ms"] = round(1000 * (t - h[0]), 1)
            edges.append(row)
    out = dict(start=round(a, 4), end=round(b, 4), fps=fps, picture_ms=round(1000 / fps, 2), columns=["picture", "seconds", "change_percent", "light_percent", "mark"], pictures=seen["rows"], edges=edges)
    if noise:
        out.update(level_db=noise["levels"], level_step=0.01, hits=noise["hits"])
        if thumbs:
            out["wave"] = wave(noise["wave"])
    if beat and beat["beats"]:
        out.update(beats=[round(t, 4) for t in grid], bpm=beat["bpm"], beat_from=beat["clip"], beat_exact_ms=beat["exact_ms"])
    if thumbs:
        out["thumbs"] = seen["thumbs"]
    strange, cuts = [], [e for e in sync.edges(p) if e["what"] == "cut" and a <= e["at"] <= b]
    for e, bad, _ in seams(p, root, cuts):
        k = e["clip"] if (bad or 0) > 0 else e["left"]
        if not bad or p["clips"][k]["kind"] != "clip":
            continue
        n0, n = frames_in(e["at"], fps), abs(bad)
        near = [n0 + i if bad > 0 else n0 - 1 - i for i in range(n)]
        for r in seen["rows"]:
            r[4] = r[4] or ("stray" if r[0] in near else "")
        strange.append(dict(
            at=round(min(near) / fps, 4), clip=k, pictures=near,
            message=f"The {'first' if bad > 0 else 'last'} {'picture' if n == 1 else f'{n} pictures'} of {k} {'belongs' if n == 1 else 'belong'} to another shot",
            script=f"CLIP nudge {k} content BY {'' if bad > 0 else '-'}{n}f",
        ))  # fmt: skip
    out["remarks"] = remarks(p, root, a, b, seen["rows"], edges, strange)
    return out


def wave(x, rate=1000):
    """The highest swing of every millisecond, 0..255."""
    step = RATE // rate
    n = len(x) // step
    top = np.abs(x[: n * step].reshape(n, step)).max(axis=1)
    return np.clip(top * 255, 0, 255).astype(int).tolist()


def remarks(p, root, a, b, rows, edges, strange=()):
    out, fps = [*strange], p["fps"]
    known = {n for r in strange for n in r["pictures"]}
    starts = {round(e["shown"] * fps): e for e in edges}
    for n, t, _, _, mark in rows:
        if mark == "stray" and n not in known:
            near = next((starts[m] for m in (n, n + 1, n - 1) if m in starts), None)
            out.append(dict(at=t, message=f"Picture {n} fits neither the one before nor the one after" + (f". It lies at the edge of {near['clip']}" if near else ""), **({"clip": near["clip"], "script": f"CLIP nudge {near['clip']} content BY {'1f' if n >= round(near['shown'] * fps) else '-1f'}"} if near and p["clips"][near["clip"]]["kind"] == "clip" else {})))
        elif mark == "black":
            if not out or out[-1].get("mark") != "black" or out[-1]["until"] < t - 1.5 / fps:
                out.append(dict(at=t, until=t, mark="black", message=f"Black from {t:.3f} s"))
            else:
                out[-1]["until"] = t
    for x, y, left, right, n in holes(p, a, b):
        out.append(dict(at=round(x, 4), clip=right, message=f"A hole of {n} {'pictures' if n > 1 else 'picture'} between {left} and {right}", script=" ".join(closing(p, left, right, y - x))))
    for e in edges:
        if abs(e.get("beat_ms", 0)) > 500 / fps + 1 and abs(e["beat_ms"]) < 150 and e["what"] in ("cut", "title"):
            out.append(dict(at=e["at"], clip=e["clip"], message=f"The {e['what']} {e['clip']} comes {math.floor(abs(e['beat_ms']) + 0.5)} ms {'after' if e['beat_ms'] > 0 else 'before'} the beat", script=f"SYNC fix {e['clip']}"))
    for r in clicks(p, root, a, b):
        out.append(dict(at=r["at"], clip=r["clip"], message=f"The sound of {r['clip']} {'stops' if r['side'] == 'end' else 'begins'} in the middle of a wave, which clicks", script=f"SET {r['clip']} {'FADEOUT' if r['side'] == 'end' else 'FADEIN'} 0.005"))
    return [{k: v for k, v in r.items() if k not in ("mark", "pictures") and not (k == "script" and " " in r.get("clip", ""))} for r in out][:40]


# ---------------------------------------------------------------- one picture for eyes and AIs

INK, FAINT, GROUND, MINT, AMBER, RED = (235, 240, 245), (130, 142, 155), (16, 20, 25), (97, 237, 189), (255, 196, 84), (255, 110, 110)


def sheet(p, root, a, b, path, wide=1920):
    """Every picture of a stretch, its sound, a ruler of 0.01 s and all edges on one sheet."""
    from PIL import Image, ImageDraw, ImageFont

    a, b = stretch(p, a, b)
    data, fps = look(p, root, a, b), p["fps"]
    seen, noise = pictures(p, root, a, b), sound(p, root, a, b)
    edges = {e["picture"] for e in data["edges"]}
    rows = data["pictures"]
    every = max(1, math.ceil(len(rows) / 48))  # At most 48 pictures, but never without those around an edge
    keep = [i for i, r in enumerate(rows) if i % every == 0 or r[4] == "stray" or any(abs(r[0] - n) <= 1 for n in edges)][:72]
    columns = 8 if len(keep) <= 24 else 12
    cell = (wide - 40) // columns
    im0 = seen["images"][0]
    high = round((cell - 8) * im0.shape[0] / im0.shape[1])
    if high > 0.75 * cell:  # Upright films
        columns, cell = 16, (wide - 40) // 16
        high = round((cell - 8) * im0.shape[0] / im0.shape[1])
    lines = math.ceil(len(keep) / columns)
    font, bold = ImageFont.load_default(size=15), ImageFont.load_default(size=17)
    lanes = sorted({p["clips"][k]["track"] for k, c in p["clips"].items() if c["at"] < b and c["at"] + c["dur"] > a}, key=list(p["tracks"]).index, reverse=True)
    top = 52 + lines * (high + 30)
    page = Image.new("RGB", (wide, top + 60 + 150 + 34 * len(lanes) + 26 * min(6, len(data["remarks"])) + 40), GROUND)
    d = ImageDraw.Draw(page)
    beat = f", {data['bpm']:g} beats a minute" if data.get("bpm") else ""
    d.text((20, 16), f"{a:.3f} to {b:.3f} s, {fps:g} pictures a second, one picture lasts {1000 / fps:.1f} ms{beat}", fill=INK, font=bold)
    for i, k in enumerate(keep):
        x, y = 20 + (i % columns) * cell, 52 + (i // columns) * (high + 30)
        n, t, change, _, mark = rows[k]
        page.paste(Image.fromarray(cv.resize(seen["images"][k], (cell - 8, high), interpolation=cv.INTER_AREA)), (x, y))
        tone = AMBER if n in edges else RED if mark in ("stray", "black") else FAINT
        if n in edges or mark in ("stray", "black"):
            d.rectangle((x - 2, y - 2, x + cell - 7, y + high + 1), outline=tone, width=2)
        d.text((x, y + high + 4), f"{n}  {t:.3f}" + (f" {mark}" if mark else f"  {change:.0f}%"), fill=tone, font=font)
    left, right = 110, wide - 20
    at = lambda t: left + (t - a) / (b - a) * (right - left)  # noqa: E731
    y = top + 10
    pixel = (right - left) / (b - a)
    big = next(s for s in (0.05, 0.1, 0.2, 0.5, 1.0) if s * pixel >= 62)
    for i in range(math.ceil(a * 100 - 1e-6), math.floor(b * 100 + 1e-6) + 1):
        t = i / 100
        major = abs(t / big - round(t / big)) < 1e-6
        if major or 0.01 * pixel >= 3:
            d.line((at(t), y + (14 if major else 24), at(t), y + 30), fill=INK if major else FAINT)
        if major:
            d.text((at(t) + 3, y), f"{t:.2f}", fill=INK, font=font)
    y += 34
    d.text((20, y + 60), "Sound", fill=FAINT, font=font)
    if noise:
        x = noise["wave"]
        span = max(1, right - left)
        cut = np.linspace(0, len(x), span + 1).astype(int)
        gain = 68 / max(0.05, float(np.abs(x).max()))
        for i in range(span):
            part = x[cut[i] : max(cut[i] + 1, cut[i + 1])]
            d.line((left + i, y + 72 - float(part.max()) * gain, left + i, y + 72 - float(part.min()) * gain), fill=(120, 196, 168))
        for t, strength, kind in noise["hits"]:
            d.line((at(t), y + 140, at(t), y + 140 - 40 * strength), fill=AMBER, width=2)
    else:
        d.text((left, y + 60), "silent", fill=FAINT, font=font)
    bottom = y + 150 + 34 * len(lanes)
    for t in data.get("beats", []):
        d.line((at(t), y, at(t), bottom), fill=MINT, width=1)
        d.text((at(t) + 3, y - 2), "beat", fill=MINT, font=font)
    y += 150
    for r, lane in enumerate(lanes):
        ry = y + r * 34
        d.text((20, ry + 6), lane[:11], fill=FAINT, font=font)
        for k, c in p["clips"].items():
            u, v = max(a, c["at"]), min(b, c["at"] + c["dur"])
            if c["track"] != lane or v <= u:
                continue
            d.rounded_rectangle((at(u) + 1, ry, at(v) - 1, ry + 28), 4, fill=(44, 56, 68), outline=(84, 100, 116))
            e = next((e for e in data["edges"] if e["clip"] == k and e["what"] in ("cut", "title", "layer", "soft cut")), None)
            note = f"  {e['beat_ms']:+.0f} ms" if e and "beat_ms" in e and c["at"] >= a else ""
            d.text((at(u) + 6, ry + 5), (c.get("text") or k)[: max(3, int((at(v) - at(u)) / 9))] + note, fill=INK, font=font)
    y = bottom + 10
    for r in data["remarks"][:6]:
        d.text((20, y), f"{r['at']:.3f}  {r['message']}", fill=AMBER, font=font)
        y += 26
    page.save(path)
    return dict(pictures=len(keep), of=len(rows), remarks=data["remarks"], edges=data["edges"])
