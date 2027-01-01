"""Peak memory of real work, with every program that HyperCut starts, FFmpeg included.

    python benchmarks/memory.py [sound|picture] [--minutes 5 20]

Windows only. The work runs inside a job object, and Windows itself keeps the peak of the
memory committed by all processes in it. Two lengths of the same work show whether the need
grows with the length of the film.
"""

import ctypes, json, os, subprocess, sys, tempfile, time
from ctypes import wintypes
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


class Basic(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
    ]  # fmt: skip


class Extended(ctypes.Structure):
    _fields_ = [
        ("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]  # fmt: skip


def job():
    """Put this process into a job of its own. Children join it on their own."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.GetCurrentProcess.restype = wintypes.HANDLE
    handle = k.CreateJobObjectW(None, None)
    if not k.AssignProcessToJobObject(wintypes.HANDLE(handle), wintypes.HANDLE(k.GetCurrentProcess())):
        raise OSError(ctypes.get_last_error(), "Windows refused the job object")

    def peak():
        info = Extended()
        if not k.QueryInformationJobObject(wintypes.HANDLE(handle), 9, ctypes.byref(info), ctypes.sizeof(info), None):
            raise OSError(ctypes.get_last_error(), "No answer about the job object")
        return dict(all_processes_mb=round(info.PeakJobMemoryUsed / 1e6), largest_process_mb=round(info.PeakProcessMemoryUsed / 1e6))

    return peak


def ok(script):
    from dsl.runner import run

    r = run(script)
    if r["status"] != "ok":
        raise SystemExit(r["error"])
    return r


def sound(minutes, root, seen):
    """A long voice with noise reduction and equaliser over ducked, pitch-kept music."""
    from engine.model import ff

    s = minutes * 60
    ff("-f", "lavfi", "-i", f"sine=220:d={s}", "-f", "lavfi", "-i", f"anoisesrc=d={s}:a=0.02", "-filter_complex", "amix=2,tremolo=f=2:d=0.8", "-c:a", "aac", "-b:a", "96k", root / "assets/voice.m4a")
    ff("-f", "lavfi", "-i", f"sine=440:d={s}", "-ac", "2", "-c:a", "aac", "-b:a", "96k", root / "assets/music.m4a")
    seen("made the material")
    ok(f"PROJECT new m 320x180 24fps\nIMPORT voice.m4a AS voice\nIMPORT music.m4a AS music\nTRACK add audio A2\nCLIP add voice ON A1 AT 0 OUT {s - 1} AS v\nCLIP add music ON A2 AT 0 OUT {s - 1} AS m VOLUME 0.5\nAUDIO dsp v denoise 12\nAUDIO dsp v eq 3000,1,3\nAUDIO duck m UNDER v -12dB")
    ok("EXPORT mix.mp3")
    seen("mixed and encoded")
    ok("INSPECT video voice")
    seen("analysed")


def picture(minutes, root, seen):
    """Footage with titles at 1080p, drawn by several workers and encoded."""
    from engine.model import ff

    s = minutes * 60
    ff("-f", "lavfi", "-i", f"testsrc2=s=1920x1080:r=30:d={s}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-g", "60", root / "assets/a.mp4")
    seen("made the material")
    ok(f"PROJECT new m 1920x1080 30fps\nIMPORT a.mp4 AS a\nCLIP add a ON V1 AT 0 AS c\nTEXT add Title AS t AT 0 DUR {s} SIZE 90\nKEYFRAME set t.x AT 0 VALUE .4 -> AT {s} VALUE .6\nEXPORT a.mp4")
    seen("drawn and encoded")


def child(kind, minutes):
    peak, began = job(), time.perf_counter()
    root = Path(os.environ["HC_HOME"])
    rows = []

    def seen(step):
        rows.append(dict(step=step, seconds=round(time.perf_counter() - began, 1), **peak()))

    sys.path.insert(0, str(BASE))
    from engine.model import folder

    folder()
    seen("started")
    dict(sound=sound, picture=picture)[kind](minutes, root, seen)
    print("RESULT" + json.dumps(rows))


def main(args):
    if os.name != "nt":
        raise SystemExit("This measurement needs Windows")
    if args[:1] == ["--child"]:
        return child(args[1], float(args[2]))
    minutes = [float(x) for x in args[args.index("--minutes") + 1 :]] if "--minutes" in args else None
    for kind in [a for a in args if a in ("sound", "picture")] or ["sound", "picture"]:
        for m in minutes or dict(sound=[5, 20], picture=[0.1, 0.4])[kind]:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
                env = dict(os.environ, HC_HOME=home, PYTHONUTF8="1")
                r = subprocess.run([sys.executable, __file__, "--child", kind, str(m)], capture_output=True, text=True, env=env, encoding="utf8", cwd=BASE)
            if "RESULT" not in r.stdout:
                raise SystemExit(r.stderr[-800:])
            for row in json.loads(r.stdout.split("RESULT")[1]):
                print(f"{kind:8} {m:5g} min  {row['step']:20} {row['seconds']:7} s  all programs {row['all_processes_mb']:5} MB  largest {row['largest_process_mb']:5} MB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
