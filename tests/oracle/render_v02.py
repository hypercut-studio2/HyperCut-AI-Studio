"""Frozen 0.2 implementation kept only as a pixel reference for regression tests."""
import av, math, numpy as np, cv2 as cv
from PIL import ImageColor
from engine.hdr import rgba
from oracle.type_v02 import typography
from engine.nodes import gpu_over, perspective, combine, graphic, masks, interpolate_onnx
from engine.model import animated, source, ease, safe
from oracle.visual_v02 import grade, matte, rgb, blend, sat, blur

ANIMS = "fade pop zoom zoom-out slide push whip spin glitch burn flash wipe luma leak black white shake swing pendulum distort bounce flip".split()


def flow(a, b, u):
    x, y = [cv.cvtColor(i, cv.COLOR_RGBA2GRAY) for i in (a, b)]
    if np.mean(cv.absdiff(x, y)) > 75:
        return a if u < 0.5 else b
    grid = np.indices(x.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)

    def warp(im, p, q, t):
        d = cv.calcOpticalFlowFarneback(p, q, None, 0.5, 4, 19, 4, 5, 1.2, 0)
        return cv.remap(
            im,
            grid - np.float32(t) * d,
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    return cv.addWeighted(warp(a, x, y, u), 1 - u, warp(b, y, x, 1 - u), u, 0)


class Reader:
    def __init__(self, path):
        self.file = av.open(str(path), options={"protocol_whitelist": "file,pipe"})
        self.stream = self.file.streams.video[0]
        self.start = self.stream.start_time or 0
        self.a = None

    def read(self, t, optical=False, model=None):
        s = self.stream
        if self.a is None or t < self.a[0] - 1e-8 or (self.b and t > self.b[0] + 2):
            if self.a is not None or t > 2:
                self.file.seek(
                    self.start + int(t / s.time_base), stream=s, backward=True
                )
            self.it = (
                ((f.pts - self.start) * float(s.time_base), rgba(f))
                for f in self.file.decode(s)
            )
            self.a = next(self.it)
            self.b = next(self.it, None)
        while self.b and self.b[0] <= t + 1e-8:
            self.a = self.b
            self.b = next(self.it, None)
        if optical and self.b and t > self.a[0] + 1e-8:
            u = (t - self.a[0]) / (self.b[0] - self.a[0])
            return (
                interpolate_onnx(model, self.a[1], self.b[1], u)
                if model
                else flow(self.a[1], self.b[1], u)
            )
        return self.a[1]


def transition(layer, c, t, w, h):
    for key, q in [("intro", t), ("outro", c["span"] - t)]:
        if key not in c:
            continue
        name, d, curve = c[key]
        if q >= d:
            continue
        f = ease(q / d, curve)
        v = 1 - f
        if name in (
            "fade",
            "pop",
            "zoom",
            "zoom-out",
            "spin",
            "bounce",
            "shake",
            "swing",
            "pendulum",
            "flip",
            "distort",
        ):
            c["opacity"] = c.get("opacity", 1) * f
        if name in ("pop", "zoom", "zoom-out", "bounce"):
            c["scale"] = (
                c.get("scale", 1)
                * (
                    {
                        "pop": 0.6 + 0.4 * ease(q / d, "spring"),
                        "bounce": 0.5 + 0.5 * ease(q / d, "bounce"),
                        "zoom": 0.4 + 0.6 * f,
                        "zoom-out": 1 + v,
                    }[name]
                )
            )
        if name in ("slide", "push", "whip"):
            c["x"] = c.get("x", 0.5) + v * (-1 if key == "intro" else 1)
        if name == "whip":
            layer = cv.blur(layer, (max(1, int(70 * v)), 1))
        if name == "spin":
            c["rotation"] = 360 * v
        if name in ("pendulum", "swing"):
            c["rotation"] = v * 40 * math.sin(10 * f)
        if name == "flip":
            c["sx"] = math.cos(v * math.pi * 0.5)
        if name == "shake":
            c["shake"] = 30 * v
        if name in ("glitch", "distort"):
            layer = layer.copy()
            layer[::3] = np.roll(layer[::3], int(v * w * 0.2), axis=1)
            c["aberration"] = v * 12
        if name == "wipe":
            layer = layer.copy()
            layer[:, int(f * w) :, 3] = 0
        if name == "luma":
            layer = layer.copy()
            layer[cv.cvtColor(layer, cv.COLOR_RGBA2GRAY) < 255 * v, 3] = 0
        if name in ("black", "white", "flash", "burn", "leak"):
            color = {
                "black": [0] * 3,
                "burn": [255, 83, 0],
                "leak": [255, 180, 125],
            }.get(name, [255] * 3)
            layer = layer.copy()
            layer[:, :, :3] = (
                sat(layer[:, :, :3] / 255 * f + np.array(color) / 255 * v) * 255
            )
    return layer


class Renderer:
    def __init__(self, p, root):
        self.p = p
        self.root = root
        self.readers = {}
        self.children = {}

    def close(self):
        for r in self.readers.values():
            r.file.close()
        for r in self.children.values():
            r.close()

    def layer(self, c, t, w, h):
        if c["kind"] == "duel":
            from engine.duel import render_action
            return render_action(self.root, c["score"], t, w, h)
        if c["kind"] in ("waveform", "lottie"):
            return graphic(self, c, t, w, h)
        if c["kind"] == "compound":
            if "join" in c:
                seq = c["sequence"]
                first, second, kind, curve = c["join"]
                start = seq["clips"][second]["at"]
                stop = seq["clips"][first]["dur"]
                clock = source(c, t)

                def branch(k):
                    key = (id(seq), k)
                    if key not in self.children:
                        self.children[key] = Renderer(
                            {**seq, "clips": {k: seq["clips"][k]}}, self.root
                        )
                    return self.children[key].frame(clock)

                if clock <= start:
                    return branch(first)
                if clock >= stop:
                    return branch(second)
                return combine(
                    branch(first),
                    branch(second),
                    ease((clock - start) / (stop - start), curve),
                    kind,
                )
            key = id(c["sequence"])
            if key not in self.children:
                self.children[key] = Renderer(c["sequence"], self.root)
            return self.children[key].frame(source(c, t))
        if c["kind"] == "text":
            return typography(self.root, c, t, w, h)
        if c["kind"] == "shape":
            a = np.empty((h, w, 4), np.uint8)
            a[:, :, :3] = rgb(c.get("color", "#ffffff"))
            a[:, :, 3] = matte(c, w, h)
            c.pop("mask")
            return a
        asset = c["asset"]
        for switch, name in c.get("angles", []):
            if t >= switch:
                asset = name
        info = self.p["assets"][asset]
        path = safe(self.root, info["path"])
        if path not in self.readers:
            self.readers[path] = Reader(path)
        ts = source(c, t, 1e-6 if c.get("reverse") else None) - info.get(
            "video_start", 0
        )
        if ts < 0:
            return np.zeros((h, w, 4), np.uint8)
        model = None
        if c.get("rife", "off") != "off":
            from perception.subject import model_path

            model = safe(self.root / "models", c["rife"])
            if not model.is_file() and c["rife"] == "rife49.onnx":
                model = model_path("rife49.onnx", self.root)
            if not model or not model.is_file():
                raise ValueError("Missing RIFE weights in models/")
        a = self.readers[path].read(
            ts, c.get("flow", False) or model is not None, model
        )
        if "crop" in c:
            l, top, r, b = c["crop"]
            H, W = a.shape[:2]
            a = a[int(top * H) : int(b * H), int(l * W) : int(r * W)]
        H, W = a.shape[:2]
        f = (max if c.get("cover") else min)(w / W, h / H)
        dx, dy = c.get("framecenter", [0.0, 0.0])
        if (H, W) == (h, w) and not (dx or dy):
            return a
        return cv.warpAffine(
            a,
            np.float32(
                [[f, 0, (w - W * f) / 2 + dx * w], [0, f, (h - H * f) / 2 + dy * h]]
            ),
            (w, h),
        )

    def frame(self, time):
        p = self.p
        w, h = p["width"], p["height"]
        if any(c["kind"] == "duel" for c in p["clips"].values()):
            visible = [c for c in p["clips"].values()
                       if p["tracks"][c["track"]]["type"] != "audio"
                       and not p["tracks"][c["track"]].get("hide")
                       and 0 <= time-c["at"] < c["dur"]]
            if len(visible) == 1 and visible[0]["kind"] == "duel":
                v = visible[0]
                if not v["keys"] and set(v) <= set("kind track at dur in length span offset keys sourcefps score".split()):
                    return self.layer(v, time-v["at"]+v["offset"], w, h)
        canvas = np.empty((h, w, 4), np.float32)
        canvas[:] = np.float32(ImageColor.getcolor(p["background"], "RGBA")) / 255
        if "backdrop" in p:
            mode, *values = p["backdrop"]
            if mode == "gradient":
                f = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
                canvas[:, :, :3] = ((1 - f) * rgb(values[0]) + f * rgb(values[1])) / 255
            elif mode == "image":
                layer = self.layer(
                    dict(
                        kind="clip",
                        asset=values[0],
                        cover=True,
                        span=1,
                        length=1,
                        **{"in": 0},
                    ),
                    0,
                    w,
                    h,
                )
                canvas[:] = layer.astype(np.float32) / 255
            else:
                base = next(
                    (
                        v
                        for v in p["clips"].values()
                        if v["kind"] == "clip"
                        and v["at"] <= time < v["at"] + v["dur"]
                        and p["assets"][v["asset"]]["width"]
                        and not p["tracks"][v["track"]].get("hide")
                        and p["tracks"][v["track"]]["type"] != "audio"
                    ),
                    None,
                )
                if base:
                    layer = self.layer(
                        {**base, "cover": True},
                        time - base["at"] + base["offset"],
                        w,
                        h,
                    )
                    canvas[:] = (
                        blur(layer, int(values[0]) if values else 16).astype(np.float32)
                        / 255
                    )
        for track, tr in p["tracks"].items():
            if tr.get("hide") or tr["type"] == "audio":
                continue
            for item in p["clips"].values():
                rel = time - item["at"]
                if item["track"] != track or rel < -1e-9 or rel >= item["dur"] - 1e-9:
                    continue
                t = rel + item["offset"]
                c = animated(item, t)
                if c["kind"] == "adjust":
                    canvas[:, :, :3] += (
                        grade(canvas[:, :, :3].copy(), c, t, self.root)
                        - canvas[:, :, :3]
                    ) * c.get("opacity", 1)
                    continue
                if "asset" in c and not p["assets"][c["asset"]]["width"]:
                    continue
                layer = (
                    transition(self.layer(c, t, w, h), c, t, w, h).astype(np.float32)
                    / 255
                )
                if "mask" in c or c.get("masks"):
                    layer[:, :, 3] *= masks(c, w, h)
                if "chroma" in c:
                    col = np.float32(rgb(c["chroma"])) / 255
                    dist = np.linalg.norm(layer[:, :, :3] - col, axis=2)
                    layer[:, :, 3] *= sat(
                        (dist - c.get("similarity", 0.24))
                        / max(0.001, c.get("smooth", 0.15))
                    )
                    k = col.argmax()
                    layer[:, :, k] *= 1 - c.get("spill", 0) * (1 - layer[:, :, 3])
                if c.get("cutout"):
                    from perception.subject import subject

                    layer[:, :, 3] *= subject(layer[:, :, :3], self.root)
                layer[:, :, :3] = grade(layer[:, :, :3], c, t, self.root)
                center = (w * c.get("ax", 0.5), h * c.get("ay", 0.5))
                mat = cv.getRotationMatrix2D(
                    (0, 0), c.get("rotation", 0), c.get("scale", 1)
                )
                mat[:, :2] *= [
                    c.get("sx", 1) * (-1 if c.get("fliph") else 1),
                    c.get("sy", 1) * (-1 if c.get("flipv") else 1),
                ]
                mat[:, 2] = [w * c.get("x", 0.5), h * c.get("y", 0.5)] - mat[
                    :, :2
                ] @ center
                layer[:, :, :3] *= layer[:, :, 3:]
                if c.get("tiltx") or c.get("tilty"):
                    layer = perspective(layer, c)
                if p.get("gpu") and c.get("blend", "normal") == "normal":
                    canvas = gpu_over(
                        canvas, layer, mat, max(0, min(1, c.get("opacity", 1)))
                    )
                    continue
                layer = cv.warpAffine(layer, mat, (w, h))
                b = layer[:, :, :3] / np.maximum(layer[:, :, 3:], 1e-7)
                a = canvas[:, :, :3]
                aa = canvas[:, :, 3:]
                ba = sat(layer[:, :, 3:] * c.get("opacity", 1))
                alpha = aa + ba - aa * ba
                color = (
                    a * aa * (1 - ba)
                    + b * ba * (1 - aa)
                    + blend(a, b, c.get("blend", "normal")) * aa * ba
                )
                canvas[:, :, :3] = color / np.maximum(alpha, 1e-7)
                canvas[:, :, 3:] = alpha
        return np.uint8(sat(canvas) * 255 + 0.5)

    def sample(self, t, fps):
        n = self.p.get("samples", 1)
        if n == 1:
            return self.frame(t)
        return np.uint8(
            np.mean(
                [
                    self.frame(t + i * self.p["shutter"] / (360 * n * fps))
                    for i in range(n)
                ],
                axis=0,
            )
        )
