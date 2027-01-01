"""Windows test. Run python -m benchmarks.audio_memory with HC_HOME set to an empty folder."""

import ctypes, tempfile
from pathlib import Path
from engine.audio import ff, write_mix, metrics, loudness, analyze_file, RATE
from engine.model import folder

root = folder()
with tempfile.TemporaryDirectory(dir=root / "cache") as d:
    d = Path(d)
    path = d / "hour.wav"
    ff(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "3600",
        "-c:a",
        "pcm_u8",
        path,
    )
    c = dict(
        track="A", at=0, dur=3600, length=3600, span=3600, offset=0, keys={}, asset="a"
    )
    c["in"] = 0
    p = dict(
        tracks={"A": {}},
        assets={"a": dict(path=path.relative_to(root).as_posix(), audio=True)},
        clips={"s": c},
    )

    def peak(stage):
        m = (ctypes.c_size_t * 12)()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(m), ctypes.sizeof(m)
        )
        print(stage, m[1], flush=True)
        if m[1] >= 10**9:
            raise MemoryError(stage)

    peak("before")
    import sys

    if "--review" in sys.argv:
        from types import SimpleNamespace
        from engine.nodes import graphic
        from perception.quality import sound_checks

        frame = graphic(
            SimpleNamespace(root=root, p=p),
            dict(ref="a", kind="waveform", span=3600),
            0,
            2,
            64,
        )
        assert frame.any()
        peak("waveform")
        print(sound_checks(p, root, 0, 3600)[1])
        peak("quality")
        sys.exit(0)
    assert len(analyze_file(path, metrics)["rms"]) == 14400
    peak("metrics")
    print(analyze_file(path, loudness))
    peak("loudness")
    c.update(reverse=True, duck=["voice", -10, 0.02, 0.12])
    p["clips"]["voice"] = dict(
        c,
        reverse=False,
        preserve=True,
        span=1800,
        dur=1800,
        dsp={"eq": [440, 1, -3], "compress": 0.15},
    )
    del p["clips"]["voice"]["duck"]
    write_mix(p, root, 0, 3600, d / "m.f32")
    assert (d / "m.f32").stat().st_size == 3600 * RATE * 8
    peak("mixed")
