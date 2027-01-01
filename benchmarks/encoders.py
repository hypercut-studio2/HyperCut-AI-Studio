"""Compare the video chip of this computer with the software encoder.

    python benchmarks/encoders.py [FOLDER] [--seconds 2]

Encodes the same generated 1080p pictures twice at each quality and prints processor time,
clock time, file size and similarity to the original (SSIM of brightness, 1 is identical).
"""

import json, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
from engine import export
from engine.model import FF

W, H, FPS = 1920, 1080, 30


def pictures(n):
    """Drifting texture with camera-like noise, sharp moving shapes and a soft gradient."""
    r = np.random.default_rng(5)
    coarse = cv.resize(r.integers(30, 220, (30, 60, 3), np.uint8), (W * 2, H), interpolation=cv.INTER_CUBIC)
    fine = cv.resize(r.integers(0, 60, (H // 4, W // 2, 3), np.uint8), (W * 2, H), interpolation=cv.INTER_LINEAR)
    wall = cv.addWeighted(coarse, 0.75, fine, 0.6, 0)
    grain = r.normal(0, 3, (H + 64, W + 64)).astype(np.float32)
    for i in range(n):
        a = wall[:, i * 7 : i * 7 + W].copy()
        x = int(200 + i * 23) % W
        cv.circle(a, (x, 420), 130, (240, 235, 225), -1, cv.LINE_AA)
        cv.putText(a, "HyperCut 1234", (180 + i * 4, 860), cv.FONT_HERSHEY_DUPLEX, 4, (255, 255, 255), 9, cv.LINE_AA)
        dx, dy = r.integers(0, 64, 2)
        yield np.clip(a + grain[dy : dy + H, dx : dx + W, None], 0, 255).astype(np.uint8)


def encode(path, raw, codec, crf, hw):
    enc, flags, why = export.choose(codec, W, H, crf, None, hw)
    args = export.command(path, enc, flags, codec, W, H, FPS, crf, None, False, False, [])
    args[args.index("pipe:0")] = str(raw)
    args.insert(1, "-benchmark")
    args[args.index("error")] = "info"
    began = time.perf_counter()
    r = subprocess.run(args, capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise SystemExit(r.stderr[-500:])
    line = next(x for x in r.stderr.splitlines() if "utime=" in x)
    cpu = sum(float(x.split("=")[1].rstrip("s")) for x in line.split() if x.startswith(("utime", "stime")))
    return enc, why, cpu, time.perf_counter() - began


def similar(path, raw):
    r = subprocess.run(
        [FF, "-v", "info", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw),
         "-lavfi", f"[1:v]{export.MATRIX},format=yuv420p[a];[0:v]format=yuv420p[b];[b][a]ssim", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace",
    )  # fmt: skip
    return float(r.stderr.split("SSIM Y:")[1].split()[0])


def main(folder, seconds):
    folder.mkdir(parents=True, exist_ok=True)
    raw, n, rows = folder / "frames.rgba", round(seconds * FPS), []
    with raw.open("wb") as f:
        for a in pictures(n):
            f.write(cv.cvtColor(a, cv.COLOR_RGB2RGBA).tobytes())
    for codec in ("h264", "h265"):
        for crf in (16, 23, 30):
            for hw in (False, True):
                path = folder / f"{codec}-{crf}-{'chip' if hw else 'software'}.mp4"
                enc, why, cpu, wall = encode(path, raw, codec, crf, hw)
                rows.append(dict(codec=codec, crf=crf, asked="chip" if hw else "software", encoder=enc, note=why,
                    cpu_ms_per_frame=round(cpu / n * 1000, 1), ms_per_frame=round(wall / n * 1000, 1),
                    megabytes=round(path.stat().st_size / 1e6, 2), similarity=round(similar(path, raw), 4)))  # fmt: skip
                r = rows[-1]
                print(f"{codec} CRF {crf:2} {enc:10} {r['cpu_ms_per_frame']:7} ms processor  {r['ms_per_frame']:7} ms clock  {r['megabytes']:6} MB  {r['similarity']}", flush=True)
    raw.unlink()
    (folder / "encoders.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    seconds = float(args.pop(args.index("--seconds") + 1)) if "--seconds" in args else 2
    args = [a for a in args if a != "--seconds"]
    main(Path(args[0]) if args else Path(tempfile.mkdtemp()), seconds)
