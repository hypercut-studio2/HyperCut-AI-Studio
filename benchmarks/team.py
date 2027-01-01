"""How long the four helpers need, beside the ways without them. Uses footage that is made here.

    python benchmarks/team.py [WORKFOLDER] [ROUNDS]

Three ways to a first film from the same files, each from a cold start in a folder of its own:

    plan   PLAN draft, build and review, which work one after the other
    line   the four helpers, but only one file at a time is looked at
    team   the four helpers as they are

A warm laptop can be a third slower than a cool one, so the ways take turns, and only runs of the
same sitting can be compared. It measures time and memory, and what the results contain. It does
not measure taste."""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "tests")]
WISH = "20 seconds, title 'Harbour morning'"


def footage(home):
    """Five films of 8 to 14 seconds in 720p with one key picture a second, a picture and a song."""
    import cv2
    import numpy as np
    from engine.model import ff
    from footage import clicks, save, shot, texture

    a = home / "assets"
    a.mkdir(parents=True)
    films = [
        ("harbour", 420, 31, (0.6, 0), [(40, 80, 0.4, 0, 24)], (1280, 720)),
        ("market", 360, 33, (0, 0.4), [(40, 60, 0.6, 0.1, 20)], (1280, 720)),
        ("street", 300, 37, (-0.7, 0), [], (1280, 720)),
        ("upright", 240, 41, (0, 0.6), [(150, 80, 0, 0.3, 30)], (720, 1280)),
        ("wall", 330, 45, (0.1, 0), [(160, 90, 0.1, 0, 30)], (1280, 720)),
    ]
    for name, n, seed, camera, balls, size in films:
        save(a / "raw.mp4", (cv2.resize(f, size, interpolation=cv2.INTER_CUBIC) for f in shot(n, seed, camera, balls)), clicks([1, 3, 5], n / 30))
        ff("-i", a / "raw.mp4", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "30", "-c:a", "copy", a / (name + ".mp4"))
    (a / "raw.mp4").unlink()
    cv2.imwrite(str(a / "photo.jpg"), cv2.resize(texture(77), (1800, 1200)))
    t = np.arange(48000 * 40) / 48000
    beat = t % (60 / 112)
    np.asarray(0.6 * np.where(t > 14, 1, 0.4) * np.exp(-beat * 30) * np.sin(2 * np.pi * 70 * beat) + 0.03 * np.sin(2 * np.pi * 220 * t), "<f4").tofile(a / "m.f32")
    ff("-f", "f32le", "-ar", 48000, "-ac", 1, "-i", a / "m.f32", a / "song.wav")
    (a / "m.f32").unlink()


def one(way):
    """Runs inside a process of its own and prints what came out."""
    from dsl.runner import run

    def ok(script):
        r = run(script)
        assert r["status"] == "ok", r
        return r

    from engine.model import duration, folder
    from engine import store

    root = folder()
    ok('PROJECT new "Harbour" 1280x720 30fps')
    began = time.perf_counter()
    if way == "plan":
        ok("\n".join(f"IMPORT {f.name} AS {f.stem}" for f in sorted((root / "assets").iterdir())))
        ok("""BRIEF set '{"duration":20,"text":[{"text":"Harbour morning"}]}'""")
        ok("PLAN draft")
        ok("PLAN build")
        ok("PLAN review")
    else:
        from dsl import crew
        from engine.jobs import JOBS

        JOBS.foreground = True
        crew.EYES = 1 if way == "line" else crew.EYES
        r = ok([dict(command="TEAM", args=["start", WISH])])["results"][0]
        assert r["state"] == "done", r
    took, memory = time.perf_counter() - began, peak()
    p = store.load(root / "project.hcut")["current"]
    checks = ok("VERIFY timeline sampled")["results"][0]["counts"]
    out = dict(way=way, seconds=round(took, 1), film=round(duration(p), 2), clips=len(p["clips"]), checks=checks, loudness=ok("INSPECT loudness")["results"][0]["mix"]["lufs"], matched=sum("exposure" in c or "temperature" in c for c in p["clips"].values()))
    print("RESULT " + json.dumps(dict(out, memory_mb=memory)))


def peak():
    """The most memory that this process has used so far, in MB. None where that is not known."""
    if os.name != "nt":
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3))
    import ctypes
    from ctypes import wintypes

    class Memory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *((n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f"))]

    m = Memory()
    m.cb = ctypes.sizeof(m)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(ctypes.windll.kernel32.GetCurrentProcess()), ctypes.byref(m), m.cb)
    return round(m.peak / 1e6)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        return one(sys.argv[2])
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    if not (work / "source/assets").is_dir():
        os.environ["HC_HOME"] = str(work / "source")
        footage(work / "source")
    rows, rounds = [], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for way in ("plan", "line", "team") * rounds:
        home = work / way
        shutil.rmtree(home, ignore_errors=True)
        shutil.copytree(work / "source/assets", home / "assets")
        env = dict(os.environ, HC_HOME=str(home), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
        r = subprocess.run([sys.executable, __file__, "--one", way], env=env, cwd=BASE, capture_output=True, text=True, encoding="utf8")
        line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
        if not line:
            raise SystemExit(r.stderr[-2000:])
        rows.append(json.loads(line[7:]))
        print(rows[-1], flush=True)
    for way in ("plan", "line", "team"):
        times = [r["seconds"] for r in rows if r["way"] == way]
        print(f"{way}: median {statistics.median(times):.1f} s of {times}, at most {max(r['memory_mb'] or 0 for r in rows if r['way'] == way)} MB")


if __name__ == "__main__":
    main()
