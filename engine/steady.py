"""Hold a shaky picture still: where each picture of a file has to be moved, turned and enlarged.

The rows belong to the seconds of the file, not to the clip. So a clip stays steady when it is cut, moved, slowed down
or reversed, and its own position and size stay free for the user."""

import math

import numpy as np

FIELDS = ("times", "x", "y", "turn")


def matrix(steady, second, w, h):
    """The way from the pixels of the shaky picture to those of the steady one, as a 3 x 3 matrix.

    x and y are shares of the width, turn is in degrees, and zoom is the same for a whole shot."""
    t = steady["times"]
    x, y, turn = (float(np.interp(second, t, steady[f])) * k for f, k in (("x", w), ("y", w), ("turn", math.pi / 180)))
    zoom = next((z for until, z in reversed(steady["zooms"]) if second >= until - 1e-6), steady["zooms"][0][1])
    c, s, cx, cy = zoom * math.cos(turn), zoom * math.sin(turn), (w - 1) / 2, (h - 1) / 2
    return np.array([[c, -s, cx - c * cx + s * cy + x * zoom], [s, c, cy - s * cx - c * cy + y * zoom], [0, 0, 1]])


def needed(x, y, turn, w, h):
    """The zoom at which nothing beyond the edge of the picture can be seen, for each row."""
    c, s = np.cos(turn), np.sin(turn)
    out = np.ones(len(x))
    for px in (-w / 2, w / 2):
        for py in (-h / 2, h / 2):
            # A corner of the canvas, back in the shaky picture: zoom * (R p + d) = corner
            for z in range(3):
                u, v = px / out - x, py / out - y
                far = np.maximum(np.abs(c * u + s * v) / (w / 2), np.abs(c * v - s * u) / (h / 2))
                out = np.maximum(out, out * far)
    return out
