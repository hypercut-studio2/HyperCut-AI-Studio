"""Convert tagged BT.2020 PQ/HLG pictures to the SDR compositing space."""

import numpy as np


def rgba(frame):
    transfer = int(frame.color_trc or 0)
    if transfer not in (16, 18):
        return frame.to_ndarray(format="rgba")
    x = frame.to_ndarray(format="rgb48le").astype(np.float32) / 65535
    if transfer == 16:
        y = x ** (32 / 2523)
        linear = 10000 * (
            np.maximum(y - 3424 / 4096, 0) / (2413 / 128 - 2392 * y / 128)
        ) ** (16384 / 2610)
    else:
        linear = (
            1000
            * np.where(
                x <= 0.5,
                x * x / 3,
                (np.exp((x - 0.55991073) / 0.17883277) + 0.28466892) / 12,
            )
            ** 1.2
        )
    if int(frame.color_primaries or 0) == 9:
        linear = (
            linear
            @ np.float32(
                [
                    [1.6605, -0.5876, -0.0728],
                    [-0.1246, 1.1329, -0.0083],
                    [-0.0182, -0.1006, 1.1187],
                ]
            ).T
        )
    # A soft shoulder maps highlights without clipping each channel independently.
    mapped = np.maximum(linear, 0) / (
        100 + np.maximum(linear.max(axis=2, keepdims=True), 0)
    )
    out = np.full((*x.shape[:2], 4), 255, np.uint8)
    out[:, :, :3] = np.uint8(255 * np.clip(mapped, 0, 1) ** (1 / 2.2) + 0.5)
    return out
