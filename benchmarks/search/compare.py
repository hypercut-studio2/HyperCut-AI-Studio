"""Compare FIND with the measured search on one film made of labelled pictures.

    python benchmarks/search/compare.py FOLDER

A question counts when the best answer lies inside the labelled shot.
"""

import json, os, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE), str(BASE / "benchmarks" / "search")]
import av  # noqa: E402
from labelled import pictures  # noqa: E402

LONG, FPS = 1.5, 24


def film(path, rows):
    with av.open(str(path), "w") as f:
        v = f.add_stream("libx264", rate=FPS, options=dict(crf="16"))
        v.height, v.width = rows[0][1].shape[:2]
        v.pix_fmt = "yuv420p"
        for _, im, *_ in rows:
            for _ in range(int(LONG * FPS)):
                f.mux(v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
        f.mux(v.encode())


def main(folder):
    os.environ.update(HC_HOME=str(folder), HC_AUTO_INDEX="0")
    from dsl.runner import run
    from engine.model import folder as workspace

    root, rows = workspace(), pictures()
    film(root / "assets/set.mp4", rows)
    assert run("PROJECT new s 480x270 24fps\nIMPORT set.mp4 AS set")["status"] == "ok"
    began, out = time.perf_counter(), {}
    first = run('FIND "warm up" IN set')
    assert first["status"] == "ok", first["error"]
    out["seconds_to_look_through"] = round(time.perf_counter() - began, 1)
    out["film_seconds"] = len(rows) * LONG

    def score(command, column):
        hits = dict(asked=0, first=0, top5=0)
        for i, row in enumerate(rows):
            for q in [row[2]] if column == "english" else row[3]:
                r = run(
                    [
                        dict(
                            command=command[0],
                            args=[x.format(q=q) for x in command[1:]],
                        )
                    ]
                )
                assert r["status"] == "ok", r["error"]
                inside = [
                    min(x["end"], (i + 1) * LONG) - max(x["start"], i * LONG)
                    > 0.5 * min(LONG, x["end"] - x["start"])
                    for x in r["results"][0]["results"][:5]
                ]
                hits["asked"] += 1
                hits["first"] += inside[:1] == [True]
                hits["top5"] += any(inside)
        return hits

    for column in ("english", "other_languages"):
        out[column] = dict(
            find=score(["FIND", "{q}", "IN", "set"], column),
            measured=measured(score, column),
        )
    print(json.dumps(out, indent=2))
    (root / "scores.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    return out


def measured(score, column):
    """The search of version 0.3, without its new fallback to FIND."""
    from perception import vision

    keep, vision.home = vision.home, lambda root=None: None
    try:
        return score(["INSPECT", "search", "set", "{q}"], column)
    finally:
        vision.home = keep


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
