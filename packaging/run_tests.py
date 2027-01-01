"""Run every test file in a few parallel groups, each with its own temporary folder.

    python packaging/run_tests.py [FILE...] [--groups 2] [--home FOLDER]

Prints one summary for all groups. The exit code is 0 only when nothing failed. Logs and the
time of each file stay in FOLDER, which defaults to a folder in the system's temporary place.
Each group can need more than a gigabyte of memory, because some tests load models and a
browser. More groups than the memory holds make the run slower, not faster.
"""

import json, os, subprocess, sys, tempfile, time
from pathlib import Path
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parents[1]


def value(args, name, usual):
    if name not in args:
        return usual
    i = args.index(name)
    found = args[i + 1]
    del args[i : i + 2]
    return found


def share(files, known, count):
    """Longest files first, each to the group that has the least to do."""
    groups = [[0.0, []] for _ in range(min(count, len(files)))]
    usual = sorted(known.values())[len(known) // 2] if known else 10.0
    for f in sorted(files, key=lambda f: -known.get(f.name, usual)):
        least = min(groups, key=lambda g: g[0])
        least[0] += known.get(f.name, usual)
        least[1].append(f)
    return [g[1] for g in groups]


def start(files, home, number):
    place = home / f"group{number}"
    for d in ("temp", "studio"):
        (place / d).mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ, HC_HOME=str(place / "studio"), TEMP=str(place / "temp"),
        TMP=str(place / "temp"), TMPDIR=str(place / "temp"), PYTHONUTF8="1",
    )  # fmt: skip
    log = (place / "log.txt").open("w", encoding="utf8")
    command = [
        sys.executable, "-m", "pytest", "-q", "-rs", "--tb=short", "-o", f"cache_dir={place / 'cache'}",
        "-o", "truncation_limit_lines=0", "-o", "truncation_limit_chars=0",  # Whole messages in the log
        f"--junitxml={place / 'result.xml'}", *map(str, files),
    ]  # fmt: skip
    (place / "result.xml").unlink(missing_ok=True)
    return place, log, subprocess.Popen(command, cwd=BASE, env=env, stdout=log, stderr=subprocess.STDOUT)


def main(args):
    count = int(value(args, "--groups", max(1, min(4, (os.cpu_count() or 2) // 4))))
    home = Path(value(args, "--home", Path(tempfile.gettempdir()) / "hypercut-tests")).resolve()
    home.mkdir(parents=True, exist_ok=True)
    files = [Path(a).resolve() for a in args] or sorted((BASE / "tests").glob("test_*.py"))
    book = home / "seconds.json"
    known = json.loads(book.read_text(encoding="utf8")) if book.is_file() else {}
    began = time.perf_counter()
    running = [start(g, home, i) for i, g in enumerate(share(files, known, count), 1)]
    total, bad, skipped = dict(passed=0, failed=0, errors=0, skipped=0), [], []
    seen = {}
    for place, log, proc in running:
        code = proc.wait()
        log.close()
        result = place / "result.xml"
        if not result.is_file():
            bad.append(f"{place.name} stopped with code {code}. See {place / 'log.txt'}")
            total["errors"] += 1
            continue
        for case in ElementTree.parse(result).iter("testcase"):
            name = f"{case.get('classname')}::{case.get('name')}"
            kinds = {c.tag for c in case}
            kind = "failed" if "failure" in kinds else "errors" if "error" in kinds else "skipped" if "skipped" in kinds else "passed"
            total[kind] += 1
            if kind in ("failed", "errors"):
                bad.append(name)
            if kind == "skipped":
                skipped.append(f"{name}: {case.find('skipped').get('message')}")
            file = case.get("classname").split(".")[-1] + ".py"
            seen[file] = round(seen.get(file, 0) + float(case.get("time") or 0), 1)
        if code and not any(place.name in b for b in bad) and not bad:
            bad.append(f"{place.name} ended with code {code}. See {place / 'log.txt'}")
    book.write_text(json.dumps({**known, **seen}, indent=1), encoding="utf8")
    for row in skipped:
        print("skipped", row)
    for row in bad:
        print("FAILED", row)
    print(", ".join(f"{n} {k}" for k, n in total.items()), f"in {time.perf_counter() - began:.0f} s, {len(running)} groups, logs in {home}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
