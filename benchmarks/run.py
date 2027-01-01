"""Prepare, solve and score the editing benchmark.

    python benchmarks/run.py make FOLDER [TASKS]        one folder per task: media and prompt.txt
    python benchmarks/run.py score FOLDER [TASKS]       score FOLDER/TASK.mp4 files from any editor
    python benchmarks/run.py compare FIRST CORRECTED    first attempts and corrected ones, side by side
    python benchmarks/run.py reference FOLDER [TASKS]   solve every task with known HyperCut commands
    python benchmarks/run.py untouched FOLDER [TASKS]   hand in the first source file unedited
    python benchmarks/run.py validate FOLDER [TASKS]    prove the scorer: the references pass, the
                                                        untouched files and the near misses fail

The scorer reads only the finished file, so every editor is judged by the same rules.
The reference run shows that the tasks can be done. It is not a result for an AI agent.

A folder of results may hold notes.json with what the scorer cannot see:
{"TASK": {"tool_calls": 7, "seconds": 41, "human_help": false}, ...}
"""

import json, os, shutil, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "benchmarks")]
import numpy as np  # noqa: E402
from tasks import FPS, TASKS, Film, disc_at, media  # noqa: E402
from more_tasks import MADE  # noqa: E402

FILM = (".mp4", ".wav", ".png")


def wanted(ids):
    unknown = set(ids or ()) - {t["id"] for t in TASKS}
    if unknown:
        raise SystemExit("No such task: " + ", ".join(sorted(unknown)))
    return [t for t in TASKS if not ids or t["id"] in ids]


def make(folder, ids=None):
    """Media and prompts. A file is made once and only when a task needs it."""
    stock, tasks = folder / "media", wanted(ids)
    stock.mkdir(parents=True, exist_ok=True)
    need = {name for t in tasks for name in t["files"]}
    if any(name not in MADE and not (stock / name).is_file() for name in need):
        media(stock)
    for name in sorted(need & set(MADE)):
        if not (stock / name).is_file():
            MADE[name](stock / name)
    for t in tasks:
        d = folder / "tasks" / t["id"]
        d.mkdir(parents=True, exist_ok=True)
        for name in t["files"]:
            shutil.copyfile(stock / name, d / name)
        (d / "prompt.txt").write_text(t["prompt"] + f"\nSave the result as {t['id']}.mp4.\n", encoding="utf8")
    return stock


def score(folder, ids=None):
    rows, notes = [], {}
    if (folder / "notes.json").is_file():
        notes = json.loads((folder / "notes.json").read_text(encoding="utf8"))
    for t in wanted(ids):
        path = folder / (t["id"] + ".mp4")
        row = dict(task=t["id"], kind=t["kind"], passed=False, checks=[], **({"notes": notes[t["id"]]} if t["id"] in notes else {}))
        if path.is_file():
            try:
                for name, ok, got in t["score"](Film(path)):
                    row["checks"].append(dict(check=name, ok=bool(ok), measured=repr(got) if got is not None else None))
                row["passed"] = bool(row["checks"]) and all(c["ok"] for c in row["checks"])
            except Exception as exc:
                row["checks"].append(dict(check="readable", ok=False, measured=f"{type(exc).__name__}: {exc}"))
        else:
            row["checks"].append(dict(check="delivered", ok=False, measured=None))
        rows.append(row)
    return rows


def fill(text):
    """Numbers an editor would read off the picture: the ball's path and the card."""
    ts = np.arange(0, 6.01, 0.25)
    zoom = (1920 / 360 * 640) / 1080
    keys = " -> ".join(f"AT {t:g} VALUE {0.5 + (0.5 - disc_at(t)) * zoom:.4f}" for t in ts)
    gain = [round(118 / v, 3) for v in (118 * 0.42, 118 * 0.5, 118 * 0.68)]
    wheels = json.dumps([[0, 0, 0], [1, 1, 1], gain]).replace(" ", "")
    return text.replace("{follow}", "KEYFRAME set x.x " + keys).replace("{wheels}", wheels)


def reference(folder, ids=None, miss=False):
    """Make every film with known commands. miss makes the edits that only look right."""
    stock, times, name = make(folder, ids), {}, "near-misses" if miss else "reference"
    out = folder / name
    out.mkdir(exist_ok=True)
    os.environ["HC_AUTO_INDEX"] = "0"
    from dsl.runner import run
    from engine.model import folder as workspace

    for t in wanted(ids):
        if miss and not t.get("miss"):
            continue
        os.environ["HC_HOME"] = str(folder / "work" / name / t["id"])
        root = workspace()
        for file in t["files"]:
            shutil.copyfile(stock / file, root / "assets" / file)
        lines = [
            f"PROJECT new bench 640x360 {FPS}fps",
            *(f"IMPORT {n} AS {Path(n).stem}" for n in t["files"] if n.endswith(FILM)),
            *fill(t["miss" if miss else "solution"]).splitlines(),
        ]
        export = t.get("miss_export", t["export"]) if miss else t["export"]
        lines.append(export.format(out=t["id"] + ".mp4"))
        began = time.perf_counter()
        r = run("\n".join(lines))
        if r["status"] != "ok":
            print(t["id"], "failed at line", r["line"], r["error"])
            continue
        times[t["id"]] = dict(commands=len(lines), seconds=round(time.perf_counter() - began, 2))
        shutil.copyfile(root / "out" / (t["id"] + ".mp4"), out / (t["id"] + ".mp4"))
    return out, times


def untouched(folder, ids=None):
    stock, out = make(folder, ids), folder / "untouched"
    out.mkdir(exist_ok=True)
    for t in wanted(ids):
        shutil.copyfile(stock / t["files"][0], out / (t["id"] + ".mp4"))
    return out


def table(rows, times=(), only_bad=False):
    for r in rows:
        bad = [f"{c['check']} ({c['measured']})" for c in r["checks"] if not c["ok"]]
        t = {**(times[r["task"]] if r["task"] in times else {}), **r.get("notes", {})}
        if not only_bad or bad:
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['task']:22}", *(f"{k} {v}" for k, v in t.items()), "; ".join(bad))


def summary(rows):
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r["passed"])
    return dict(passed=sum(r["passed"] for r in rows), tasks=len(rows), by_kind={k: [sum(v), len(v)] for k, v in kinds.items()})


def tell(title, rows):
    s = summary(rows)
    print(f"{title}: {s['passed']} of {s['tasks']} tasks passed")
    print("  " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in s["by_kind"].items()))


def keep(folder, name, **data):
    (folder / name).write_text(json.dumps(data, indent=2), encoding="utf8")


def validate(folder, ids=None):
    """The scorer is trusted only when it accepts right films and refuses wrong ones."""
    good, times = reference(folder, ids)
    right = score(good, ids)
    missed, _ = reference(folder, ids, miss=True)
    with_miss = [t["id"] for t in wanted(ids) if t.get("miss")]
    wrong = score(missed, with_miss) if with_miss else []
    raw = score(untouched(folder, ids), ids)
    made = {r["task"] for r in wrong if (missed / (r["task"] + ".mp4")).is_file()}
    bad = [f"{r['task']}: the reference fails" for r in right if not r["passed"]]
    bad += [f"{r['task']}: the near miss passes" for r in wrong if r["passed"]]
    bad += [f"{k}: the near miss could not be made" for k in with_miss if k not in made]
    bad += [f"{r['task']}: the untouched file passes" for r in raw if r["passed"]]
    table(right, times, only_bad=True)
    tell("Reference", right)
    if wrong:
        tell("Near misses", wrong)
    tell("Untouched", raw)
    keep(folder, "validation.json", reference=right, near_misses=wrong, untouched=raw, effort=times, problems=bad)
    print("\n".join(bad) if bad else "The scorer accepts every reference and refuses every near miss and every untouched file.")
    return bad


def main(mode, folder, rest):
    if mode == "compare":
        first, second = score(folder), score(Path(rest[0]).resolve())
        fixed = [a if a["passed"] else b for a, b in zip(first, second)]
        table(first)
        tell("First attempt", first)
        tell("After correction", fixed)
        keep(folder, "comparison.json", first=summary(first), corrected=summary(fixed), first_attempts=first, second_attempts=second)
        return
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "make":
        make(folder, rest)
        print(f"{len(wanted(rest))} tasks are ready in {folder / 'tasks'}")
        return
    if mode == "validate":
        raise SystemExit(bool(validate(folder, rest)))
    times = {}
    if mode == "reference":
        folder, times = reference(folder, rest)
    if mode == "untouched":
        folder = untouched(folder, rest)
    rows = score(folder, rest)
    table(rows, times)
    tell("Result", rows)
    keep(folder, "scores.json", **summary(rows), rows=rows, effort=times)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("make", "score", "compare", "reference", "untouched", "validate"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "compare" and len(sys.argv) != 4:
        raise SystemExit("Use compare FIRST CORRECTED")
    main(sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:])
