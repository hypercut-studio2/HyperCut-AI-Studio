"""Map source speech to a visible clip and plan timeline-wide ripple cuts."""

import hashlib, json, re
import numpy as np
from engine import store
from engine.model import RATE, safe

HOP = RATE // 100
KEEP = 20
AUDITION = re.compile(r"splice-[0-9a-f]{12}\.wav")


def spoken(root, path):
    """Recognise a file once. Later questions about the same file read the result."""
    from . import index
    from engine.audio import analyze_file

    info = path.stat()
    key = json.dumps([str(path), info.st_size, info.st_mtime_ns, "tiny", 1])
    saved = root / "cache" / f"speech-{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
    if saved.is_file():
        try:
            return json.loads(saved.read_text(encoding="utf8"))
        except ValueError:
            pass  # A damaged cache file is only recomputed

    def envelope(x):
        parts = [
            np.sqrt(
                np.add.reduceat(
                    (x[i : i + HOP * 1024] ** 2).mean(axis=1),
                    np.arange(0, min(HOP * 1024, len(x) - i), HOP),
                )
                / HOP
            )
            for i in range(0, len(x), HOP * 1024)
        ]
        return np.concatenate(parts or [[]])

    level = analyze_file(path, envelope)
    rows = [
        [[float(a), float(b), text] for a, b, text in tighten(row["words"], level)]
        for row in index.transcript(path, "tiny")
    ]
    import uuid

    tmp = saved.with_suffix("." + uuid.uuid4().hex[:8] + ".part")
    store.write(tmp, rows)
    store.replace(tmp, saved)
    return rows


def tighten(words, level):
    """Recognisers stretch words over pauses. Pull each edge in to the actual sound."""
    if not len(level) or not np.any(level > 1e-3):
        return words
    loud = level > 0.06 * np.percentile(level[level > 1e-3], 95)
    out = []
    for a, b, text in words:
        hits = np.flatnonzero(loud[int(a * 100) : int(np.ceil(b * 100))])
        if len(hits):
            first = int(a * 100) + hits[0]
            last = int(a * 100) + hits[-1] + 1
            a, b = max(a, first / 100 - 0.03), min(b, last / 100 + 0.05)
        out.append([a, b, text])
    return out


def plan(p, root, args):
    from . import subject

    if len(args) < 2:
        raise ValueError("Use TRANSCRIPT list CLIP first")
    action, key, *opts = args
    action = action.lower()
    clip = p["clips"][key]
    asset = p["assets"].get(clip.get("asset"), {})
    if not asset.get("audio"):
        raise ValueError("Select a source clip containing speech")
    if (
        any(clip.get(k) for k in ("reverse", "freeze", "remap", "mute"))
        or abs(clip["length"] - clip["span"]) > 1e-7
    ):
        raise ValueError("Edit speech before retiming or muting this clip")
    if not subject.model_path("tiny"):
        raise ValueError("Install the offline tiny model in models/tiny first")
    rows = spoken(root, safe(root, asset["path"]))
    begin = clip["at"]
    end = begin + clip["dur"]
    origin = begin - clip["in"] - clip["offset"] + asset.get("audio_start", 0)
    words = []
    sentence = 1
    for row in rows:
        for start, stop, text in row:
            a = max(begin, start + origin)
            b = min(end, stop + origin)
            if b <= a:
                continue
            words.append(
                dict(
                    id=len(words) + 1,
                    start=round(a, 6),
                    end=round(b, 6),
                    text=text.strip(),
                    sentence=sentence,
                )
            )
            if re.search(r"[.!?。！？][’'”]*$", text.strip()):
                sentence += 1
    result = dict(clip=key, words=words, cuts=[], scope="all tracks")
    result["fillers"] = [
        w["id"]
        for w in words
        if w["text"].strip(".,!?;:").casefold() in ("um", "uh", "erm", "umm", "uhh")
    ]
    if action == "list" and not opts:
        return result
    if action == "delete" and len(opts) in (1, 2):
        i, j = int(opts[0]), int(opts[-1])
        if not 1 <= i <= j <= len(words):
            raise ValueError(
                "Check the first and last word numbers with TRANSCRIPT list"
            )
        spans = [(words[i - 1]["start"], words[j - 1]["end"])]
    elif action == "select" and opts:
        chosen = set(map(int, opts))
        if min(chosen) < 1 or max(chosen) > len(words):
            raise ValueError("Choose existing word IDs from TRANSCRIPT list")
        spans = [(w["start"], w["end"]) for w in words if w["id"] in chosen]
    elif action == "sentence" and len(opts) == 1:
        group = [w for w in words if w["sentence"] == int(opts[0])]
        if not group:
            raise ValueError("Choose a sentence number from TRANSCRIPT list")
        spans = [(group[0]["start"], group[-1]["end"])]
    elif action == "fillers":
        terms = {x.casefold() for x in opts or ["um", "uh", "erm", "umm", "uhh"]}
        spans = [
            (w["start"], w["end"])
            for w in words
            if w["text"].strip(".,!?;:").casefold() in terms
        ]
    elif action == "pauses" and len(opts) in (1, 2):
        gap = float(opts[0])
        keep = float(opts[1]) if len(opts) == 2 else min(0.2, gap / 2)
        if not 0 <= keep < gap < clip["dur"]:
            raise ValueError(
                "Use pauses CLIP SECONDS [KEEP], with KEEP below SECONDS and SECONDS below the clip length"
            )
        spans = [
            (a["end"] + keep / 2, b["start"] - keep / 2)
            for a, b in zip(words, words[1:])
            if b["start"] - a["end"] >= gap
        ]
    else:
        raise ValueError("See HELP TRANSCRIPT for supported word edits")
    fps = p["fps"]
    for start, stop in sorted(spans):
        a = max(begin, round(start * fps) / fps)
        b = min(end, round(stop * fps) / fps)
        if b <= a:
            raise ValueError("Word too short to cut alone. Include a neighbouring word")
        if result["cuts"] and result["cuts"][-1][1] >= a:
            result["cuts"][-1][1] = max(b, result["cuts"][-1][1])
        else:
            result["cuts"].append([a, b])
    return result


def phrases(p, root, key, most):
    """What is said in a clip, in short pieces at the time where it is heard.

    A piece ends with a sentence, at a pause, after most words, or when a line would be full."""
    words = plan(p, root, ["list", key])["words"]
    letters = 42 if p["width"] >= p["height"] else 28
    long = lambda row: len(" ".join(x["text"] for x in row))  # noqa: E731
    runs = []
    for w in words:
        if not runs or w["sentence"] != runs[-1][-1]["sentence"] or w["start"] - runs[-1][-1]["end"] > 0.6:
            runs.append([])
        runs[-1].append(w)
    out = []
    for run in runs:
        row, rows = [], []
        for w in run:
            if row and (len(row) >= most or long([*row, w]) > letters):
                rows.append(row)
                row = []
            row.append(w)
        rows.append(row)
        # A single word that is left over looks lost, so the last two pieces share their words
        while len(rows) > 1 and len(rows[-1]) < len(rows[-2]) - 1 and long([rows[-2][-1], *rows[-1]]) < long(rows[-2]):
            rows[-1].insert(0, rows[-2].pop())
        out += rows
    rows, last = [], p["clips"][key]["at"] + p["clips"][key]["dur"]
    for i, row in enumerate(out):
        # A piece stays a moment longer, so that it can be read, but never into the next one
        limit = out[i + 1][0]["start"] if i + 1 < len(out) else last
        end = min(limit, max(row[-1]["end"] + 0.25, row[0]["start"] + 0.7))
        rows.append(dict(
            start=row[0]["start"], end=max(end, row[-1]["end"]), text=" ".join(x["text"] for x in row),
            words=[[x["start"], x["end"], x["text"]] for x in row],
        ))  # fmt: skip
    return rows


def hear(p, root, tmp, args, files, dry):
    from copy import deepcopy
    import uuid
    from dsl.edit import ripple_words
    from engine.model import duration, ff, RATE
    from engine.audio import write_mix

    report = plan(p, root, args[1:])
    i = int(args[0]) - 1
    cuts = report["cuts"]
    if not 0 <= i < len(cuts):
        raise ValueError("Choose a cut number starting at 1 from the dry run")
    trial = deepcopy(p)
    ripple_words(trial, cuts)
    at = cuts[i][0] - sum(b - a for a, b in cuts[:i])
    start, end = max(0, at - 0.25), min(duration(trial), at + 0.25)
    if end <= start:
        raise ValueError("No audio remains around this cut")
    if not dry:
        dest = root / "out" / ("splice-" + uuid.uuid4().hex[:12] + ".wav")
        raw = tmp / "splice.f32"
        write_mix(trial, root, start, end, raw)
        ff("-f", "f32le", "-ar", RATE, "-ac", 2, "-i", raw, tmp / dest.name)
        files[dest] = tmp / dest.name
        report["audio"] = "/out/" + dest.name
        # Auditions are throwaway. Exports with similar names do not match this form.
        old = [f for f in dest.parent.iterdir() if AUDITION.fullmatch(f.name)]
        for f in sorted(old, key=lambda f: f.stat().st_mtime)[:-KEEP]:
            f.unlink(missing_ok=True)
    return report
