from copy import deepcopy
import numpy as np, cv2 as cv
from scipy.ndimage import gaussian_filter1d
from .model import EDGES, attach, safe, source, duration, project
from .render import Reader
from .audio import metrics, analyze_file


def analyze_edit(p, c, root, reframe=True):
    """REFRAME: move the crop with a face, a subject or a kind of thing."""
    a = p["assets"][c["asset"]]
    reader = Reader(safe(root, a["path"]))
    fps = p["fps"]
    w, h = p["width"], p["height"]
    face = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    path = []
    center = [0.0, 0.0, 0.0]
    found = False
    W, H = 480, max(8, round(480 * a["height"] / a["width"]))
    try:
        for i in range(max(1, round(c["dur"] * fps))):
            im = cv.cvtColor(
                cv.resize(reader.read(source(c, c["offset"] + i / fps)), (W, H)),
                cv.COLOR_RGBA2GRAY,
            )
            if isinstance(reframe, str) and reframe not in ("subject", "face"):
                from perception.objects import detect, CLASSES

                if reframe not in CLASSES:
                    raise ValueError("Choose face, subject or a COCO class")
                rows = detect(
                    reader.read(source(c, c["offset"] + i / fps))[:, :, :3]
                )
                faces = [
                    np.array(r["box"]) * [W, H, W, H]
                    for r in rows
                    if r["label"] == reframe
                ]
            elif reframe == "subject":
                from perception.subject import subject

                frame = cv.resize(
                    reader.read(source(c, c["offset"] + i / fps)), (W, H)
                )
                fg = subject(frame[:, :, :3], root)
                faces = (
                    [cv.boundingRect(np.uint8(fg > 0.45))]
                    if fg.max() > 0.45
                    else []
                )
            else:
                faces = face.detectMultiScale(im, 1.1, 5)
            if len(faces):
                x, y, u, v = max(faces, key=lambda f: f[2] * f[3])
                found = True
                ratio = max(w / W, h / H)
                center = [
                    float(
                        np.clip(
                            (W / 2 - x - u / 2) * ratio / w,
                            -(W * ratio / w - 1) / 2,
                            (W * ratio / w - 1) / 2,
                        )
                    ),
                    float(
                        np.clip(
                            (H / 2 - y - v / 2) * ratio / h,
                            -(H * ratio / h - 1) / 2,
                            (H * ratio / h - 1) / 2,
                        )
                    ),
                    0.0,
                ]
            path.append(center)
    finally:
        reader.file.close()
    if not found:
        raise ValueError("No subject detected")
    path = gaussian_filter1d(np.array(path), max(1, fps * 0.18), axis=0)
    c["cover"] = True
    c["keys"]["framecenter"] = [
        [i / fps + c["offset"], [float(x), float(y)], "linear"]
        for i, (x, y, _) in enumerate(path)
    ]


def silence_cut(p, k, c, root, pad):
    if c.get("reverse") or c.get("remap") or c["span"] != c["length"]:
        raise ValueError("Cut silence before retiming")
    start = c["in"] + c["offset"]
    rows = analyze_file(safe(root, p["assets"][c["asset"]]["path"]), metrics)["silence"]
    pos = 0
    out = 0
    parts = {}
    for a, b in rows + [[start + c["dur"] + pad, start + c["dur"] + pad]]:
        left = min(c["dur"], a - start + pad)
        right = min(c["dur"], b - start - pad)
        if right <= pos or left > right + 1e-8:
            continue
        if left > pos:
            node = deepcopy(c)
            node.update(offset=c["offset"] + pos, dur=left - pos, at=c["at"] + out)
            name = k if not parts else k + "_talk" + str(len(parts))
            if name != k and name in p["clips"]:
                raise ValueError("Duplicate segment ID")
            parts[name] = node
            out += left - pos
        pos = right
    if not parts:
        raise ValueError("No speech-level audio found")
    for i, node in enumerate(parts.values()):
        if any(f in node for names in EDGES for f in names):
            attach(node)
            for names in (EDGES[0] if i else (), EDGES[1] if i < len(parts) - 1 else ()):
                for f in names:
                    node.pop(f, None)
    for other in p["clips"].values():
        if other["track"] == c["track"] and other["at"] >= c["at"] + c["dur"]:
            other["at"] -= c["dur"] - out
    p["clips"].update(parts)
    return list(parts)


def compound(p, ids):
    nodes = {k: deepcopy(p["clips"][k]) for k in ids}
    start = min(n["at"] for n in nodes.values())
    q = project("Nested", f"{p['width']}x{p['height']}", str(p["fps"]))
    q.update(
        background="#00000000",
        tracks=deepcopy(p["tracks"]),
        assets=deepcopy(p["assets"]),
        clips=nodes,
    )
    if "scenes" in p:
        q["scenes"] = deepcopy(p["scenes"])
    if "cuts" in p:
        q["cuts"] = deepcopy(p["cuts"])
    for k, n in nodes.items():
        if p["tracks"][n["track"]].get("lock"):
            raise ValueError("Track locked")
        n["at"] -= start
        del p["clips"][k]
    return q, start, duration(q)
