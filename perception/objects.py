"""YOLOX detections with per-shot constant-velocity association."""

from functools import lru_cache
import cv2 as cv
import numpy as np
from engine.nodes import load_session
from .subject import model_path

CLASSES = """person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush""".split()


@lru_cache(1)
def anchors():
    cells = []
    for stride in (8, 16, 32):
        y, x = np.indices((640 // stride,) * 2)
        cells.append(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, stride)]))
    return np.vstack(cells)


def detect(rgb, threshold=0.38):
    path = model_path("yolox.onnx")
    if not path:
        raise ValueError("Install yolox.onnx under models/")
    session = load_session(path)
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    image = np.full((640, 640, 3), 114, np.float32)
    image[:height, :width] = cv.resize(rgb, (width, height))
    predictions = session.run(
        None, {session.get_inputs()[0].name: image.transpose(2, 0, 1)[None]}
    )[0][0]
    labels = predictions[:, 5:].argmax(1)
    scores = predictions[:, 4] * predictions[:, 5:].max(1)
    keep = scores > threshold
    if not keep.any():
        return []
    cells = anchors()[keep]
    rows = predictions[keep]
    labels = labels[keep]
    scores = scores[keep]
    factor = cells[:, 2:] / [width, height]
    center = (rows[:, :2] + cells[:, :2]) * factor
    extent = np.exp(rows[:, 2:4]) * factor
    start = np.clip(center - extent * 0.5, 0, 1)
    end = np.clip(center + extent * 0.5, 0, 1)
    boxes = np.hstack((start, end - start))
    indices = cv.dnn.NMSBoxesBatched(
        (boxes * 10000).astype(int).tolist(),
        scores.tolist(),
        labels.tolist(),
        threshold,
        0.48,
    )
    return [
        {
            "label": CLASSES[labels[i]],
            "confidence": float(scores[i]),
            "box": boxes[i].tolist(),
        }
        for i in indices
        if boxes[i, 2:].min() > 0
    ]


class Tracks:
    def __init__(self):
        self.last = {}
        self.next_id = 0
        self.heat = np.zeros((9, 16), int)

    def update(self, frame, t, cut):
        if cut:
            self.last.clear()
        active = {k: r for k, r in self.last.items() if t - r["t"] <= 0.8}
        fresh = {}
        for row in detect(frame):
            x, y, w, h = row["box"]
            self.heat[
                int(y * 9) : int((y + h) * 9) + 1, int(x * 16) : int((x + w) * 16) + 1
            ] += 1
            costs = []
            for k, old in active.items():
                if old["label"] != row["label"]:
                    continue
                u, v, a, b = old["box"]
                dt = t - old["t"]
                vx, vy = old["velocity"]
                cost = np.hypot(x - u - vx * dt, y - v - vy * dt) + 0.3 * (
                    abs(w - a) + abs(h - b)
                )
                costs.append((cost, k))
            cost, k = min(costs, default=(1, None))
            if cost > 0.22:
                self.next_id += 1
                k = self.next_id
                velocity = [0.0, 0.0]
            else:
                previous = active.pop(k)
                u, v = previous["box"][:2]
                dt = max(0.001, t - previous["t"])
                velocity = [(x - u) / dt, (y - v) / dt]
            fresh[k] = dict(row, id=k, t=t, velocity=velocity)
        self.last = {**active, **fresh}
        return list(fresh.values())
